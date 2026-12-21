"""Glimmer 1.5 text decoder. Stream the frozen GGUF through MLX, one layer at a time."""
from pathlib import Path

import gguf
import mlx.core as mx
import numpy as np

from gguf_llama import ARCH, LIMIT

RANK = 8
ALPHA = 16.0
PROJECTIONS = ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
NORMS = ("attn_norm", "attn_q_norm", "attn_k_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm")

# Glimmer Q4_K_M stores 256 coefficients per block. Decode directly to a transient
# Metal buffer to avoid expanding a 30B backbone to a permanent 60 GB allocation.
# The bit layouts are defined in llama.cpp b13489 ggml/src/ggml-common.h.
_UNPACK = {
    "Q4_K": """
        uint b = (i / 256) * 144, group = (i % 256) / 32, lane = group % 4;
        float d = float(as_type<half>(ushort(raw[b] | (raw[b+1] << 8))));
        float m = float(as_type<half>(ushort(raw[b+2] | (raw[b+3] << 8))));
        int lo = raw[b+4+lane], hi = raw[b+8+lane], extra = raw[b+12+lane];
        int scale = group < 4 ? lo & 63 : (extra & 15) | ((lo >> 2) & 48);
        int bias = group < 4 ? hi & 63 : (extra >> 4) | ((hi >> 2) & 48);
        int q = (raw[b+16+(group/2)*32+i%32] >> (4*(group%2))) & 15;
        out[i] = half(d * scale * q - m * bias);
    """,
    "Q6_K": """
        uint b = (i / 256) * 210, lane = (i % 256) / 128;
        float d = float(as_type<half>(ushort(raw[b+208] | (raw[b+209] << 8))));
        int scale = as_type<char>(raw[b+192+(i%256)/16]);
        int lo = (raw[b+64*lane+i%64] >> (4*((i/64)%2))) & 15;
        int hi = (raw[b+128+32*lane+i%32] >> (2*((i/32)%4))) & 3;
        out[i] = half(d * scale * ((lo | (hi << 4)) - 32));
    """,
}
KERNELS = {kind: mx.fast.metal_kernel(
    name="unpack_" + kind, input_names=["raw"], output_names=["out"],
    source="uint i = thread_position_in_grid.x;\n" + src) for kind, src in _UNPACK.items()}


def unpack(tensor, rows=None):
    data = tensor.data.squeeze()
    if rows is not None:
        data = data[rows]
    kind = tensor.tensor_type.name
    if kind == "F32":
        return mx.array(data)
    width = int(tensor.shape[0])
    count = data.shape[0] * width
    if kind not in KERNELS or width % 256 or data.nbytes != count // 256 * gguf.GGML_QUANT_SIZES[tensor.tensor_type][1]:
        raise ValueError("Unsupported Glimmer storage for " + tensor.name)
    return KERNELS[kind](inputs=[mx.array(data)], output_shapes=[(len(data), width)],
                         output_dtypes=[mx.float16], grid=(count, 1, 1), threadgroup=(256, 1, 1))[0]


def linear(x, frozen, pair):
    a, b = pair
    # Q4_K/Q6_K unpack to float16. Do not round the activations of a
    # float32 projection before its matrix product or backward pass.
    base = (x.astype(frozen.dtype) @ frozen.T).astype(mx.float32)
    return base + ((x @ a.T) @ b.T) * (ALPHA / RANK)


class Decoder:
    def __init__(self, base: Path):
        if not mx.metal.is_available():
            raise ValueError("Glimmer multi-layer LoRA requires MLX with Metal on Apple silicon.")
        mx.set_cache_limit(768 * 1024**2)
        self.reader = gguf.GGUFReader(base)
        self.weights = {t.name: t for t in self.reader.tensors}
        def meta(key):
            return self.reader.fields[ARCH + "." + key].contents()
        self.layers = int(meta("block_count"))
        self.heads = int(meta("attention.head_count"))
        self.kv_heads = int(meta("attention.head_count_kv"))
        self.dim = int(meta("attention.key_length"))
        self.eps = float(meta("attention.layer_norm_rms_epsilon"))
        self.pattern = meta("attention.sliding_window_pattern")
        self.theta = float(meta("rope.freq_base"))
        self.scale = float(meta("logit_scale"))
        self.cap = float(meta("final_logit_softcapping"))
        if (self.layers != 52 or len(self.pattern) != self.layers or LIMIT > meta("attention.sliding_window")
                or self.dim != meta("attention.value_length") or self.heads % self.kv_heads):
            raise ValueError("Unexpected Glimmer attention layout or sliding window.")
        self.targets = [tuple(f"blk.{i}.{k}.weight" for k in PROJECTIONS) for i in range(self.layers)]
        self.targets.append(("output.weight",))

    def initialize(self, path=None):
        # Old head-only jobs retain their learned projection and start every new
        # residual at zero. Reject other incomplete sets instead of silently filling gaps.
        saved = {}
        if path:
            reader = gguf.GGUFReader(path)
            saved = {t.name: t.data for t in reader.tensors}
            full = {name + ".lora_" + suffix for group in self.targets for name in group for suffix in "ab"}
            head = {"output.weight.lora_a", "output.weight.lora_b"}
            if (set(saved) not in (head, full) or reader.fields["adapter.lora.alpha"].contents() != ALPHA
                    or reader.fields["general.architecture"].contents() != ARCH):
                raise ValueError("Unexpected tensors in the previous Glimmer adapter.")
        rng = np.random.default_rng(0)
        params = {}
        for group in self.targets:
            for key in group:
                inputs, outputs = map(int, self.weights[key].shape[:2])
                if key + ".lora_a" in saved:
                    a, b = (saved[key + ".lora_" + k] for k in "ab")
                    if (a.shape != (RANK, inputs) or b.shape != (outputs, RANK) or
                            any(x.dtype != np.float32 or not np.isfinite(x).all() for x in (a, b))):
                        raise ValueError("Incompatible previous Glimmer projection " + key)
                else:
                    a = rng.standard_normal((RANK, inputs), dtype=np.float32) / np.sqrt(np.float32(inputs))
                    b = np.zeros((outputs, RANK), dtype=np.float32)
                params[key] = (mx.array(a), mx.array(b))
        return params

    def embedding(self, tokens):
        # The embedding table stays frozen. Read only the token rows in this batch.
        return mx.fast.rms_norm(unpack(self.weights["token_embd.weight"], tokens).astype(mx.float32), None, self.eps)

    def block(self, layer, batch_size=1):
        # Captures only one layer's frozen weights. Autodiff sees the residual
        # and low-rank factors as inputs, never the dequantized backbone.
        weights = {name: unpack(self.weights[f"blk.{layer}.{name}.weight"]) for name in PROJECTIONS + NORMS}
        def forward(x, *pairs):
            pairs_by_name = dict(zip(PROJECTIONS, zip(pairs[::2], pairs[1::2])))
            def project(name, values):
                return linear(values, weights[name], pairs_by_name[name])

            def norm(name, values, eps=self.eps):
                return mx.fast.rms_norm(values, weights[name], eps)

            length = x.shape[0] // batch_size
            pre = norm("attn_norm", x)
            def heads(name, num):
                return project(name, pre).reshape(batch_size, length, num, self.dim).swapaxes(1, 2)
            q = norm("attn_q_norm", heads("attn_q", self.heads))
            k = norm("attn_k_norm", heads("attn_k", self.kv_heads))
            v = heads("attn_v", self.kv_heads)
            if self.pattern[layer]:
                def rotate(h):
                    return mx.fast.rope(h, self.dim, traditional=True, base=self.theta, scale=1.0, offset=0)
                q, k = rotate(q), rotate(k)
            # LIMIT is at most one sliding window. The full and local masks are
            # therefore identical within every training sequence.
            attention = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.dim**-0.5, mask="causal")
            gated = attention.swapaxes(1, 2).reshape(x.shape[0], -1) * mx.sigmoid(project("attn_gate", pre))
            hidden = x + norm("post_attention_norm", project("attn_output", gated), 1e-8)
            pre_ffn = norm("ffn_norm", hidden)
            gate = project("ffn_gate", pre_ffn)
            ff = project("ffn_down", gate * mx.sigmoid(gate) * project("ffn_up", pre_ffn))
            return hidden + norm("post_ffw_norm", ff, 1e-8)
        return forward

    def head(self, hidden, pair, labels, coefficients):
        # The projection is larger than any transformer block. Slice the vocabulary
        # when decoding the Q6_K weights and retain only supervised positions.
        norm = unpack(self.weights["output_norm.weight"])
        output = self.weights["output.weight"]
        def loss(x, a, b):
            x = mx.fast.rms_norm(x, norm, self.eps)
            parts = []
            for start in range(0, int(output.shape[1]), 16384):
                chunk = slice(start, start + 16384)
                parts.append(linear(x, unpack(output, chunk), (a, b[chunk])))
            logits = self.cap * mx.tanh(mx.concatenate(parts, axis=1) * (self.scale / self.cap))
            return mx.sum(mx.fast.cross_entropy(logits, mx.array(labels)) * mx.array(coefficients))
        return mx.value_and_grad(loss, argnums=(0, 1, 2))(hidden, *pair)

    def gradients(self, params, prompt, target):
        return self.batch_gradients(params, [(prompt, target, 1.0)])

    def batch_gradients(self, params, examples):
        # Separate attention batches reset RoPE and prevent a later function
        # from seeing another solution. Right padding is after every causal
        # target, and never participates in the loss. Give each task equal
        # weight regardless of answer length, preserving signed role rewards.
        size = len(examples)
        length = max(len(p) + len(t) - 1 for p, t, _ in examples)
        tokens, positions, labels, coefficients = [], [], [], []
        for prompt, target, weight in examples:
            start = len(tokens) + len(prompt) - 1
            row = prompt + target[:-1]
            tokens.extend(row + [0] * (length - len(row)))
            positions.extend(range(start, start + len(target)))
            labels.extend(target)
            coefficients.extend([weight / (size * len(target))] * len(target))
        selected = mx.array(positions)
        # Checkpoint the residuals and rematerialize each layer once in reverse.
        # This is full causal backpropagation, including all prompt positions.
        def arguments(layer):
            return [p for key in self.targets[layer] for p in params[key]]
        residuals = [self.embedding(tokens)]
        for i in range(self.layers):
            out = self.block(i, size)(residuals[-1], *arguments(i))
            mx.eval(out)
            residuals.append(out)
        hidden = residuals.pop()
        loss, (suffix, da, db) = self.head(hidden[selected], params["output.weight"], labels, coefficients)
        delta = mx.zeros_like(hidden).at[selected].add(suffix)
        mx.eval(loss, delta, da, db)
        grads = {"output.weight": (da, db)}
        for i in reversed(range(self.layers)):
            _, (delta, *local) = mx.vjp(self.block(i, size), [residuals.pop(), *arguments(i)], [delta])
            mx.eval(delta, *local)
            grads.update(zip(self.targets[i], zip(local[::2], local[1::2])))
        return loss.item(), grads

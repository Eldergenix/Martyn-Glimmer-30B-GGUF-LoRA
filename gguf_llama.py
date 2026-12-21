"""Small, private llama.cpp b13489 binding for the Muse Glimmer training worker."""
import ctypes as c
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
from jinja2.sandbox import ImmutableSandboxedEnvironment


LIMIT = 2048
BATCH = 64
ARCH = "muse-glimmer"
P, I, F, B, S = c.c_void_p, c.c_int32, c.c_float, c.c_bool, c.c_size_t


# These two structures are passed by value. Keep the version check in load_library
# ahead of any call using their layouts, including the default parameter getters.
# https://github.com/ggml-org/llama.cpp/blob/b13489/include/llama.h
class ModelParams(c.Structure):
    _fields_ = [
        ("devices", P), ("tensor_buft_overrides", P), ("n_gpu_layers", I),
        ("split_mode", I), ("load_mode", I), ("lazy_mode", I), ("main_gpu", I),
        ("tensor_split", P), ("progress_callback", P), ("progress_callback_user_data", P),
        ("kv_overrides", P), ("vocab_only", B), ("check_tensors", B), ("use_extra_bufts", B),
        ("no_host", B), ("no_alloc", B), ("load_mtp", B),
    ]


class ContextParams(c.Structure):
    _fields_ = [
        ("n_ctx", c.c_uint32), ("n_batch", c.c_uint32), ("n_ubatch", c.c_uint32),
        ("n_seq_max", c.c_uint32), ("n_rs_seq", c.c_uint32), ("n_outputs_max", c.c_uint32),
        ("n_outputs_max_per_seq", c.c_uint32), ("n_threads", I), ("n_threads_batch", I),
        ("ctx_type", I), ("rope_scaling_type", I), ("pooling_type", I), ("attention_type", I),
        ("flash_attn_type", I), ("rope_freq_base", F), ("rope_freq_scale", F),
        ("yarn_ext_factor", F), ("yarn_attn_factor", F), ("yarn_beta_fast", F),
        ("yarn_beta_slow", F), ("yarn_orig_ctx", c.c_uint32), ("cb_eval", P),
        ("cb_eval_user_data", P), ("type_k", I), ("type_v", I), ("moe_cache_size", S),
        ("moe_cache_cpu_share", F), ("abort_callback", P), ("abort_callback_data", P),
        ("embeddings", B), ("offload_kqv", B), ("no_perf", B), ("op_offload", B),
        ("swa_full", B), ("kv_unified", B), ("samplers", P), ("n_samplers", S), ("ctx_other", P),
    ]


def load_library(path: Path):
    if not path.is_absolute() or not path.is_file() or path.name != "libllama.dylib":
        raise ValueError("Set MARTYN_TRAINER_LLAMA to the absolute path of b13489/libllama.dylib.")
    try:
        lib = c.CDLL(str(path))
        common = c.CDLL(str(path.with_name("libllama-common.dylib")))
        build = I.in_dll(common, "LLAMA_BUILD_NUMBER").value
    except (ValueError, OSError) as exc:
        raise ValueError("The complete llama.cpp b13489 library directory is required.") from exc
    if build != 13489 or c.sizeof(P) != 8:
        raise ValueError("Glimmer training requires the 64-bit llama.cpp b13489 libraries.")

    def bind(name, result, *args):
        func = getattr(lib, "llama_" + name)
        func.argtypes = args
        func.restype = result

    bind("log_set", None, P, P)
    bind("backend_init", None)
    bind("backend_free", None)
    bind("model_default_params", ModelParams)
    bind("model_load_from_file", P, c.c_char_p, ModelParams)
    bind("model_free", None, P)
    bind("model_meta_val_str", I, P, c.c_char_p, c.c_char_p, S)
    bind("model_chat_template", c.c_char_p, P, c.c_char_p)
    bind("model_get_vocab", P, P)
    bind("vocab_n_tokens", I, P)
    bind("vocab_eot", I, P)
    bind("tokenize", I, P, c.c_char_p, I, c.POINTER(I), I, B, B)
    bind("context_default_params", ContextParams)
    bind("init_from_model", P, P, ContextParams)
    bind("free", None, P)
    bind("get_memory", P, P)
    bind("memory_clear", None, P, B)
    bind("memory_seq_rm", B, P, I, I, I)
    bind("batch_ext_init", P, P)
    bind("batch_ext_free", None, P)
    bind("batch_ext_clear", None, P)
    bind("batch_ext_add_token", I, P, I, I)
    bind("batch_ext_set_pos", B, P, I, c.POINTER(I))
    bind("batch_ext_set_output_logits", B, P, I, B)
    bind("process", I, P, I, P)
    bind("get_logits", c.POINTER(F), P)
    bind("adapter_lora_init", P, P, c.c_char_p)
    bind("set_adapters_lora", I, P, c.POINTER(P), S, c.POINTER(F))
    return lib


@contextmanager
def open_model(base: Path, library: Path):
    lib = load_library(library)
    with ExitStack() as stack:
        # The native debug dump alone can exceed the host's bounded stderr.
        quiet = c.CFUNCTYPE(None, I, c.c_char_p, P)(lambda *_: None)
        lib.llama_log_set(quiet, None)
        stack.callback(lib.llama_log_set, None, None)
        lib.llama_backend_init()
        stack.callback(lib.llama_backend_free)
        params = lib.llama_model_default_params()
        # Share read-only file-backed pages with other processes. Repacking the
        # entire 30B model would allocate a separate copy of the weights.
        params.load_mode = 1  # LLAMA_LOAD_MODE_MMAP
        params.n_gpu_layers = 99
        params.use_extra_bufts = False
        model = lib.llama_model_load_from_file(bytes(base), params)
        if not model:
            raise ValueError("llama.cpp could not open the selected Glimmer GGUF.")
        stack.callback(lib.llama_model_free, model)
        settings = lib.llama_context_default_params()
        settings.n_ctx = LIMIT
        settings.n_batch = settings.n_ubatch = settings.n_outputs_max_per_seq = BATCH
        settings.n_threads = settings.n_threads_batch = 6
        settings.embeddings = False
        settings.offload_kqv = settings.op_offload = True
        settings.pooling_type = 0    # LLAMA_POOLING_TYPE_NONE
        settings.attention_type = 0  # LLAMA_ATTENTION_TYPE_CAUSAL
        ctx = lib.llama_init_from_model(model, settings)
        if not ctx:
            raise ValueError("llama.cpp could not allocate a causal context.")
        stack.callback(lib.llama_free, ctx)
        batch = lib.llama_batch_ext_init(ctx)
        if not batch:
            raise ValueError("llama.cpp could not allocate a token batch.")
        stack.callback(lib.llama_batch_ext_free, batch)
        yield Glimmer(lib, model, ctx, batch)


def escape(text):
    # Glimmer's text-only chat template escapes control tokens and media tags.
    return text.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")


class Glimmer:
    def __init__(self, lib, model, ctx, batch):
        self.lib, self.model, self.ctx, self.batch = lib, model, ctx, batch
        self.adapters = {}
        self.cached_prompt = []
        self.active = None

        def metadata(key):
            value = c.create_string_buffer(128)
            if lib.llama_model_meta_val_str(model, key.encode(), value, len(value)) < 0:
                raise ValueError("Missing Glimmer model metadata for " + key)
            return value.value.decode()

        if metadata("general.architecture") != ARCH:
            raise ValueError("The GGUF worker supports Muse Glimmer only.")
        template = lib.llama_model_chat_template(model, None)
        if not template:
            raise ValueError("Missing the Glimmer chat template.")
        # The two Transformers generation markers only annotate label masks.
        source = template.decode().replace("{%- generation %}", "").replace("{%- endgeneration %}", "")
        self.template = ImmutableSandboxedEnvironment().from_string(source)
        self.scale = float(metadata(ARCH + ".logit_scale"))
        self.cap = float(metadata(ARCH + ".final_logit_softcapping"))
        self.vocab = lib.llama_model_get_vocab(model)
        self.size = lib.llama_vocab_n_tokens(self.vocab)
        self.end = lib.llama_vocab_eot(self.vocab)
        if self.end < 0 or self.cap <= 0 or self.scale <= 0:
            raise ValueError("Invalid Glimmer output head or end-of-turn token.")

    def select(self, path):
        # llama_model_free owns loaded adapters until the worker exits.
        if path == self.active:
            return
        # A changed decoder invalidates every cached K/V pair, even for an
        # identical prefix. Never score an adapter using the baseline cache.
        self.cached_prompt = []
        self.lib.llama_memory_clear(self.lib.llama_get_memory(self.ctx), True)
        if path is None:
            status = self.lib.llama_set_adapters_lora(self.ctx, None, 0, None)
        else:
            if path not in self.adapters:
                handle = self.lib.llama_adapter_lora_init(self.model, bytes(path))
                if not handle:
                    raise ValueError("llama.cpp could not load the GGUF adapter.")
                self.adapters[path] = handle
            status = self.lib.llama_set_adapters_lora(
                self.ctx, (P * 1)(self.adapters[path]), 1, (F * 1)(1.0))
        if status:
            raise ValueError("llama.cpp could not switch adapters.")
        self.active = path

    def tokenize(self, text, special):
        encoded = text.encode("utf8")
        tokens = (I * LIMIT)()
        n = self.lib.llama_tokenize(self.vocab, encoded, len(encoded), tokens, LIMIT, False, special)
        if n <= 0:
            raise ValueError(f"Choose nonempty examples of at most {LIMIT} tokens.")
        return tokens[:n]

    def tokens(self, row):
        # A verified answer says nothing about when to stop using tools or
        # enter the final channel. Keep the entire routing header in the
        # context, so training and evaluation score only answer tokens and EOT.
        rendered = self.template.render(messages=[{"role": "user", "content": row["prompt"]}],
                                        bos_token="<|begin_of_text|>", add_generation_prompt=True,
                                        reasoning_effort="low")
        if not rendered.endswith("<|start|>assistant"):
            raise ValueError("Glimmer's final answer header is unavailable.")
        prompt = self.tokenize(rendered + " to=user<|message|>", True)
        target = self.tokenize(escape(row["answer"]), False) + [self.end]
        if len(prompt) + len(target) > LIMIT:
            raise ValueError(f"Choose shorter Glimmer examples of at most {LIMIT} tokens including framing.")
        return prompt, target

    def blocks(self, row):
        """Yield answer-only logits. Views expire on the next decode."""
        prompt, target = self.tokens(row)
        lib, batch = self.lib, self.batch
        # Only reuse entire matching prompt blocks within the same adapter.
        memory = lib.llama_get_memory(self.ctx)
        keep = 0
        while (keep + BATCH < len(prompt) and
               prompt[keep:keep + BATCH] == self.cached_prompt[keep:keep + BATCH]):
            keep += BATCH
        if not keep or not lib.llama_memory_seq_rm(memory, 0, keep, -1):
            lib.llama_memory_clear(memory, True)
            keep = 0
        self.cached_prompt = prompt
        sequence = prompt + target[:-1]
        for start in range(keep, len(sequence), BATCH):
            chunk = sequence[start:start + BATCH]
            lib.llama_batch_ext_clear(batch)
            for i, token in enumerate(chunk):
                if (lib.llama_batch_ext_add_token(batch, 0, token) != i or
                        not lib.llama_batch_ext_set_pos(batch, i, c.byref(I(start + i))) or
                        not lib.llama_batch_ext_set_output_logits(batch, i, True)):
                    raise ValueError("Could not append a token to the Glimmer batch.")
            if lib.llama_process(self.ctx, 1, batch) != 0:  # LLAMA_PROCESS_TYPE_DECODE
                raise ValueError("Glimmer failed to decode a training example.")
            offset = max(0, len(prompt) - 1 - start)
            if offset >= len(chunk):
                continue
            logits = lib.llama_get_logits(self.ctx)
            if not logits:
                raise ValueError("llama.cpp did not return evaluation logits.")
            index = start + offset - (len(prompt) - 1)
            yield (np.ctypeslib.as_array(logits, (len(chunk), self.size))[offset:],
                   np.asarray(target[index:index + len(chunk) - offset]), len(target))

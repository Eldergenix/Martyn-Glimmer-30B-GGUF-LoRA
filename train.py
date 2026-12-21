"""Rebuild the two adapter branches sequentially from the shared GGUF training base."""
import argparse
import json
from pathlib import Path
import sys
import gguf
import mlx.core as mx
import numpy as np
from gguf_llama import ARCH, open_model
from glimmer_layers import ALPHA, Decoder

def stop(message):
    raise RuntimeError(message)

def progress(message):
    print(message, file=sys.stderr, flush=True)

def write_adapter(path, params):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(path, ARCH)
    try:
        writer.add_type("adapter")
        writer.add_string("adapter.type", "lora")
        writer.add_float32("adapter.lora.alpha", ALPHA)
        for key, (a, b) in params.items():
            writer.add_tensor(key + ".lora_a", np.asarray(a))
            writer.add_tensor(key + ".lora_b", np.asarray(b))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


def minibatches(examples):
    # Keep small interactive updates sequential. Larger runs reuse one
    # dequantization across up to four tasks within the activation budget.
    examples = [item for item in examples if item[2]]
    if len(examples) == 1:
        examples *= 2
    if len(examples) < 12:
        return [[row] for row in examples]
    rng = np.random.default_rng(0)
    rng.shuffle(examples)
    groups = []
    batch, width = [], 0
    for row in examples:
        length = len(row[0]) + len(row[1]) - 1
        if batch and (len(batch) == 4 or max(length, width) * (len(batch) + 1) > 1280):
            groups.append(batch)
            batch, width = [], 0
        batch.append(row)
        width = max(width, length)
    if batch:
        groups.append(batch)
    return groups


def optimize(decoder, params, examples, name, learning_rate):
    # Per-role Adam moments stay local to this job. The first step changes B,
    # so make a second pass for a single example to train both factors.
    initial = dict(params)
    moments = {}
    losses = []
    steps = 0
    batches = minibatches(examples)
    for index, batch in enumerate(batches, 1):
        progress(f"Training {name} · {decoder.layers} layers · batch {index} of {len(batches)}")
        loss, grads = decoder.batch_gradients(params, batch)
        norm = mx.sqrt(sum(mx.sum(g * g) for pair in grads.values() for g in pair)).item()
        if not np.isfinite(loss) or not np.isfinite(norm) or not norm:
            stop("Non-finite or missing Glimmer gradients. Candidate discarded.")
        losses.append(loss)
        steps += 1
        scale = 1.0 / max(1.0, norm)
        for key in params:
            updated = []
            for side, (p, g) in enumerate(zip(params[key], grads[key])):
                m, v = moments.get((key, side), (0, 0))
                g = g * scale
                m = 0.9 * m + 0.1 * g
                v = 0.999 * v + 0.001 * (g * g)
                direction = (m / (1 - 0.9 ** steps)) / (mx.sqrt(v / (1 - 0.999 ** steps)) + 1e-8)
                updated.append(p - learning_rate * direction)
                moments[key, side] = m, v
            params[key] = tuple(updated)
        mx.eval(list(params.values()), list(moments.values()))
    changes = {key: [mx.linalg.norm(new - old) for new, old in zip(params[key], initial[key])]
               for key in params}
    mx.eval(list(changes.values()))
    measured = {key: [x.item() for x in pair] for key, pair in changes.items()}
    if not steps or any(not np.isfinite(delta) or delta <= 0 for pair in measured.values() for delta in pair):
        stop("An adapter projection did not update both factors. Candidate discarded.")
    return {"steps": steps, "batchSizes": list(map(len, batches)), "losses": losses, "deltaNorms": measured}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["initial","gguf","pte"])
    cli.add_argument("base", type=Path)
    cli.add_argument("library", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--parent", type=Path)
    args = cli.parse_args()
    if args.output.exists() or args.output.is_symlink():
        cli.error("Choose a fresh output filename")
    if (args.stage == "initial") == bool(args.parent):
        cli.error("Pass --parent for continuation stages only")
    examples = json.loads((Path(__file__).parent / "study/training.json").read_text())
    stage = "initial" if args.stage == "initial" else "continuation"
    with open_model(args.base, args.library.absolute()) as model:
        batches = [(*model.tokens(row), 1.0) for row in examples if row["stage"] == stage]
    decoder = Decoder(args.base)
    params = decoder.initialize(args.parent)
    result = optimize(decoder,params,batches,args.stage,{"initial":5e-5,"gguf":2.5e-5,"pte":5e-7}[args.stage])
    if len(params) != 417 or result["steps"] != (12 if args.stage=="initial" else 2):
        raise ValueError("Unexpected projection or batch count")
    write_adapter(args.output, params)
    print(json.dumps({k:v for k,v in result.items() if k != "deltaNorms"}))

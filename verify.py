"""Verify the released sidecar on CPU, without mapping the base network."""
import hashlib
import json
import sys
from pathlib import Path
import gguf
import numpy as np

cfg = json.loads(Path(__file__).with_name("martyn-adapter.json").read_text())
path = Path(sys.argv[1] if len(sys.argv) > 1 else "adapter.gguf")
def require(ok, label):
    if not ok:
        raise ValueError("Unexpected " + label)

with path.open("rb") as f:
    require(hashlib.file_digest(f,"sha256").hexdigest() == cfg["sha256"], "adapter checksum")
model = gguf.GGUFReader(str(path))
for name, value in [("general.architecture","muse-glimmer"), ("general.type","adapter"),
                    ("adapter.type","lora"), ("adapter.lora.alpha", cfg["alpha"])]:
    require(model.fields[name].contents() == value, name)
projections = "attn_q attn_k attn_v attn_gate attn_output ffn_gate ffn_up ffn_down".split()
expected = {"output.weight"} | {f"blk.{i}.{p}.weight" for i in range(cfg["layers"]) for p in projections}
names = {base + ".lora_" + side for base in expected for side in "ab"}
require(len(model.tensors) == 2 * cfg["pairs"] and names == {t.name for t in model.tensors}, "tensor list")
for t in model.tensors:
    require(t.data.ndim == 2 and t.data.shape[0 if t.name.endswith("_a") else 1] == cfg["rank"], t.name)
    require(t.data.dtype == np.float32 and np.isfinite(t.data).all(), "float values")
print(cfg["id"], "verified", len(expected), "pairs at rank", cfg["rank"], "scale", cfg["adapter_scale"])

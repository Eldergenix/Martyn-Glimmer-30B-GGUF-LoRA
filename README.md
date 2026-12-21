# Martyn Glimmer 1.5 30B · GGUF with llama.cpp

**This GGUF release passed 20 of 28 Python checks, up from 19, with no lost passes.** It solved one additional task that asked which owners could resume work after a dependency cleared.

[Research paper](https://doi.org/10.5281/zenodo.25468219) · [Weights](https://huggingface.co/eldergenix/Martyn-Glimmer-30B-GGUF-LoRA/tree/main) · [Benchmark data](study/README.md) · [Companion adapter](https://huggingface.co/eldergenix/Martyn-Glimmer-30B-PTE-MLX-LoRA) · [Tutorial](https://eldergenix.com/portfolio/index.html?view=writing&post=martyn-local-coding)

## What improved

| Coding benchmark | Before | After | Change |
| --- | ---: | ---: | ---: |
| Base → initial LoRA · passing solutions | 3/12 (25%) | 6/12 (50%) | **2× as many passes** |
| Base → initial LoRA · answers cut off at 768 tokens | 9/12 | 2/12 | **78% fewer cutoffs** |
| Initial LoRA → this release · repeated checks | 19/28 | 20/28 | **+1 pass, 0 lost** |

![Base vs. initial GGUF adapter. Passes rose from 3 to 6 and cutoffs fell from 9 to 2 on 12 exercises.](study/martyn-gguf.svg)

All three initial gains came from tasks where the base model ran out of tokens. Excluding three tasks with rules similar to the training examples narrowed the improvement to **3/9 → 4/9**.

### Two repairs in Martyn

With weights held fixed, the two verified repairs took **7.7% less time in total**. Project memory and a tool-output fix also let a new chat name the edited file after both repairs.

| Application benchmark | Before | After |
| --- | ---: | ---: |
| Repeated media tags | 232.5 s | **108.2 s** |
| Graph expansion | 121.7 s | 218.6 s |
| Total time | 354.2 s | **326.8 s** |
| Correct filename in a fresh chat | 0/2 | **2/2** |

Both versions finished each repair within ten minutes. These two cases moved in opposite directions, so the total cannot predict latency for other tasks.

## Model and requirements

Use this file with the Q4_K_M edition from AtomicChat and llama.cpp. The adapter adds floating-point corrections to the existing quantized model at inference time.

**Download** · This 216 MB rank-8 LoRA requires the separate 30B base checkpoint below. I evaluated English prompts and Python code on one 36 GB M3 Max.

| Property | Value |
| --- | --- |
| Inference base | [AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/tree/8ef2a4b676103e8541a885c86f28203a9b0e49d4) |
| Base file | `Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf` |
| Adapter architecture | 52 decoder layers, 417 matrix pairs, alpha 16 |
| Runtime scale | 1 |
| Tested context | 8,192 tokens |
| SHA-256 | `c867a671143be0907008260cbd560af87986485a3380f0b63f55d13a5c6ab812` |

## Run a local request

Use an Apple Silicon Mac with the full llama.cpp [b13489 distribution](https://github.com/ggml-org/llama.cpp/releases/tag/b13489) on PATH. Keep the accompanying libraries in place. Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) first. Allow at least 17 GB for the base file alone and leave space for the environment, caches and swap. Run one model at a time.

```bash
git clone https://github.com/Eldergenix/Martyn-Glimmer-30B-GGUF-LoRA.git
cd Martyn-Glimmer-30B-GGUF-LoRA
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf download eldergenix/Martyn-Glimmer-30B-GGUF-LoRA adapter.gguf --local-dir .
python verify.py adapter.gguf
BASE=$(hf download AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF \
  Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf \
  --revision 8ef2a4b676103e8541a885c86f28203a9b0e49d4)
llama-server -m "$BASE" --lora adapter.gguf --offline --no-webui \
  --host 127.0.0.1 --port 8080 --alias glimmer --ctx-size 8192 \
  --parallel 1 --jinja --reasoning-effort low
```

In another terminal, check the adapter and send a short prompt.

```bash
curl -sS http://127.0.0.1:8080/lora-adapters
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glimmer","messages":[{"role":"user","content":"Write a Python function that returns the last nonempty line of a string."}],"temperature":0,"reasoning_effort":"low","max_tokens":768,"stream":false}'
```

Expect one adapter at scale 1. Inspect generated code before use and execute it only in an isolated guest. The [manifest](https://github.com/Eldergenix/Martyn-Glimmer-30B-GGUF-LoRA/blob/main/martyn-adapter.json) includes both checkpoints' hashes.

## Evaluation

The immediate comparison is against a shared **parent adapter**. Every case had a 768-token completion budget, greedy generation and an independent offline Python check. The former holdout had already informed selection by the time these release checks ran.

| Function suite | Parent | This file |
| --- | ---: | ---: |
| Original regression | 10/10 | 10/10 |
| Development | 3/6 | 3/6 |
| Former holdout | 6/12 | 7/12 |
| Additional confirmation | 6/6 | 6/6 |

**Initial training.** The parent learned from 40 functions. The 12-task comparison yielded an exact two-sided paired p-value of 0.25. The small sample leaves the size of the gain on new tasks uncertain.

**Team baseline.** Martyn completed 1/6 multi-agent repairs on GGUF. Three requests encountered HTTP 400 and two goals were blocked. [Case data](https://github.com/Eldergenix/Martyn-Glimmer-30B-GGUF-LoRA/tree/main/study) include failures. The team block is a baseline, with no claim of an optimization speedup.

## How training worked

The initial fit used Adam for 12 steps with learning rate 5e-5, answer and end-token loss, rank 8 and a frozen GGUF base. The two-step continuation used an interval-merging solution and its routing target. The learning rate for this variant was 2.5e-5. Both variants used gradients from the GGUF backbone. The transfer variant was then checked on the PTE/MLX route. [Training source](https://github.com/Eldergenix/Martyn-Glimmer-30B-GGUF-LoRA/blob/main/train.py) and [the full protocol](https://github.com/Eldergenix/Martyn-Glimmer-30B-GGUF-LoRA/blob/main/REPRODUCE.md) explain the separation.

## Intended use and limitations

Use for local coding experiments, quantized adapter research and controlled comparisons. The sample is small, task families overlap and the study contains no safety or deployment qualification. The training backbone was an uncensored third-party variant. Keep credentials and private project data out of tests. Generated programs can be wrong or unsafe. The wiki, task claims and verification service live in Martyn and are separate from the weights.

This independent release by Stefan Giovanni Creadore uses Meta's [Glimmer export](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch) and [AtomicChat's GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF). Each base is distributed by its original publisher. OpenAI Codex assisted with implementation, evaluation and manuscript preparation.

## Citation

```bibtex
@misc{creadore2026martyn,
  author = {Creadore, Stefan Giovanni},
  title = {Local coding agents on Apple silicon: Separating adapter gains from project memory in Martyn},
  year = {2026},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.25468219},
  url = {https://doi.org/10.5281/zenodo.25468219}
}
```

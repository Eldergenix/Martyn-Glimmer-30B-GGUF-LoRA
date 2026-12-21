# Repeating the Martyn comparisons

## 1. Recompute the tables

Run `python3 study/summarize.py` without downloading a model. The input [dictionary](study/README.md) distinguishes a task from a model–task check. Each row in the paired tests is matched on task ID and, when present, runtime and suite. The initial fresh set later became a regression set.

The initial unmodified GGUF passes three exercises. Its adapter passes six, with three gains and no losses. All three gains replace output-limit stops. Remove the three IDs in `study/weights.json` and the difference is one pass. The two release files jointly add one pass to the parent's 35 of 50 repeated checks. Study data include failures and interruption records.

## 2. Rebuild both adapters on the same training base

Use the [GGUF repository](https://github.com/Eldergenix/Martyn-Glimmer-30B-GGUF-LoRA) for this section. The PTE release uses the same training process and a separate inference implementation. Follow its GGUF counterpart's README through the base download. Leave the model server stopped while training. Use the complete llama.cpp b13489 macOS ARM64 distribution with its adjacent libraries. The binding checks the build number before opening the model.

```bash
# In the GGUF repository and its virtual environment
LIB="$(dirname "$(command -v llama-server)")/libllama.dylib"
python train.py initial "$BASE" "$LIB" outputs/parent.gguf
python train.py gguf "$BASE" "$LIB" outputs/gguf.gguf --parent outputs/parent.gguf
python train.py pte "$BASE" "$LIB" outputs/pte.gguf --parent outputs/parent.gguf
```

Both final commands start from the same parent. The initial fit averages the answer loss per sequence. It uses a NumPy shuffle with seed 0, up to four sequences and 1,280 padded positions per batch. The continuation examples are one verified interval merge and a tool-routing label. Adam restarts for each branch. The adapter stores the residual in float32. Hardware, library and numerical differences can change output bytes. The supplied verifier checks the published artifact only. These scripts adapt the original workers into standalone programs. They do not launch the private desktop application.

## 3. Re-run a function

Start the chosen server as in the corresponding README. For GGUF, omit `--lora adapter.gguf` to measure the unmodified base. To test a locally trained child, supply its own path. For PTE/MLX use the matching adapter at scale 0.5. Use a separate server process per condition.

```bash
python prompts.py heldout > requests.jsonl
# For llama.cpp
head -1 requests.jsonl | curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @- > reply.json
# For the MLX service, use instead
head -1 requests.jsonl | curl -fsS --unix-socket "$HOME/.martyn-demo/glimmer.sock" \
  http://localhost/v1/chat/completions -H 'Content-Type: application/json' \
  --data-binary @- > reply.json
```

Use the prompts script from the corresponding model repository so the request names the correct alias. Keep response files for each arm separate. Only the public message is graded. A length stop fails even when partial code appears to work.

Transfer just the response, tasks and grader into a disposable, offline Linux VM using Python 3.13. Inside that guest, without host mounts, secrets or network access, run the following command. The grader executes untrusted generated Python. Python isolated mode alone provides no sandbox.

```bash
python3 -I grade_in_vm.py heldout-tasks.json 0 reply.json
```

Require normal exit and a final line of `MARTYN_CHECKS_FINISHED`. The index is zero-based. Destroy the guest and repeat with the next index and the matching request. Do not retry failed generations selectively. When comparing new models, freeze fresh tasks first and keep tests unavailable to the model.

## 4. Test memory independently

Hold the model and adapter fixed. Start with separate empty project profiles for a baseline and a persistent memory condition. Give each the same broken file and an independent check. Record elapsed time through verification, file diff, status and calls. Only after a successful patch, open a fresh conversation with no history or file tools and ask for the exact changed filename. Report both eligible denominators and the subset successful in both arms. For assignment ownership, submit the same task identifier concurrently and count requests entering inference. A lookup hit, a completed checklist and a passing patch are different observations.

The paper describes the two installed-runtime scenarios and a six-case team baseline. The public exercise scripts cover function generation. Recreating the app experiments requires a compatible orchestration environment. No native ExecuTorch runtime speed comparison is claimed.

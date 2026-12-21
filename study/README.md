# Martyn study data

Run `python3 summarize.py` from this folder with Python 3.10 or newer. No network, base weights or third-party modules are required. The script recomputes the numerical comparisons from the retained observations. It does not run inference. Times use milliseconds.

| File | Unit | Scope |
| --- | --- | --- |
| weights.json | One checkpoint lineage | SHA-256 hashes, rates, scales and related-task IDs |
| training.json | One prompt and verified answer or routing target | 40 initial examples and two continuations from one task |
| initial.json | One function attempt | Corrected initial GGUF comparison. Elapsed time excludes VM grading |
| regression.json | One model, suite and function | Parent and released adapters on shared, selection-exposed suites |
| confirmation.json | One function attempt | Parent and release on six additional tasks per backend |
| *-tasks.json | One Python exercise | Send only the instructions, signature and prompt. Keep checks separate |
| coordination.json | One scripted round | overlap=1 when both requests entered inference. success counts three criteria |
| followup.json | One new thread | Four codes from a shared synthetic message per condition, live Codex provider |
| runtime.json | One retained patch attempt | executorch means PTE weights through MLX. Null recall means no eligible query |
| interruptions.json | One excluded attempt | In order, disk interruption, verifier timeout, incomplete stream |
| teams.json | One team job | Completed pre-optimization baseline only. pte refers to the MLX path |

For E1 use the three IDs in weights.json for the related-task exclusion. For E2 match by model, suite and ID. The initial 12 tasks then become regression checks. For E4 match by model and case. The original arms use a common repaired inference service. Model load time is excluded. The 600-second sensitivity analysis censors observed runs and does not rerun them. Original model outputs, private paths and agent journals are intentionally omitted.

The model repositories include the exact prompt constructor and a single-case grader. Only run generated code in a disposable offline guest without credentials or mounts. Two new task families with independent fixtures are preferable for measuring generalization after looking at these tests.

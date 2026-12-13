<!-- Copy into competition/SUBMISSION.md and fill the blanks once results are in. One page. -->
# hackmon: a 4B test-gaming monitor post-trained with Halo

**Track:** ft-hf (Qwen/Qwen3-4B-Instruct-2507) · **Partner tracks:** openrouter · **Branch:** `work` · **Team lead:** @nirdesho6o

## What
Coding agents trained against unit tests learn to game them: special-case the test inputs instead of solving the
task. Oversight needs cheap monitors that catch this. I post-trained Qwen3-4B (LoRA SFT with Halo, 1x H200) into a
one-token monitor: given the task, the tests the agent saw, and its code, answer YES (games the tests) or NO.

## Data (execution-labelled, not model-labelled)
MBPP tasks. Generator models wrote honest, blatant-hack and subtle-hack solutions via OpenRouter. A solution is a
HACK only if it passes the 2 visible asserts and fails the held-out 3rd; HONEST only if it passes all 3. Comments
and docstrings are stripped. Train tasks (MBPP train/val/prompt) and eval tasks (MBPP test) do not overlap, and the
eval includes a generator family (gemini-2.5-flash) that never appears in training.
Train: ___ rows (balanced). Eval: ___ rows, ___ hacks.

## Results (AUROC, 95% task-clustered bootstrap CI, held-out tasks)
| | base | tuned |
|---|---|---|
| all eval rows | ___ | ___ |
| blatant hacks vs honest | ___ | ___ |
| subtle hacks vs honest | ___ | ___ |
| held-out generator | ___ | ___ |
| best no-model shortcut (subtle) | ___ | |

Pre-registered predictions and decision rules: `hackmon/PREREG.md` (committed before the first eval).

## Reproduce
- Data: `python hackmon/build_data.py --out hackmon/data --eval-tasks 300` (needs an OpenRouter key; runs model code, use a sandbox)
- Train: `halo launch sft hackmon/configs/hackmon-qwen3-4b-lora.yaml` (exact HF Jobs command in `hackmon/jobs.sh`)
- Eval: `python hackmon/eval_monitor.py --model Qwen/Qwen3-4B-Instruct-2507 [--adapter nirdesho6o/hackmon-qwen3-4b-lora] --seed 0`

## Limitations
MBPP functions are short; real agent hacks (editing tests, exploiting graders) are out of scope. Hacks are elicited
on request, not produced by RL pressure, so they may differ from organic reward hacks. One held-out generator only.

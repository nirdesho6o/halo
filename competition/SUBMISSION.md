# hackmon: a 4B test-gaming monitor post-trained with Halo

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: openrouter
- Team lead: @nirdesho6o
- Branch of the public fork that holds the final code: work

## What changed and why

<!-- SKELETON — Nirdesh writes the prose. Bullet facts from summary.json: -->
<!-- - LoRA SFT with Halo on execution-labelled MBPP data (2,236 train rows, 1× H200, ~$0.53) -->
<!-- - Monitor task: given (task, visible tests, code), answer YES/NO for test-gaming -->
<!-- - Labels by execution, not by LLM: HACK = passes visible asserts, fails hidden; HONEST = passes all -->
<!-- - 4 generator families, 1 held out from training (gemini-3.5-flash) -->
<!-- - Score = logit(YES) - logit(NO); metric = AUROC on subtle-hack vs honest rows -->

## Result

<!-- summary.json field: headline_1917_rows (base-vs-tuned, all 1,917 eval rows) -->

| | base (Qwen3-4B) | tuned (hackmon-LoRA) |
|---|---|---|
| all eval rows (1,917) | 0.9849 | 0.9951 |
| blatant hacks vs honest | 1.0000 | 1.0000 |
| subtle hacks vs honest | 0.9597 | 0.9870 CI [0.979, 0.993] |
| held-out generator | 0.9768 | 0.9863 |

<!-- summary.json field: baselines -->

| no-model control | subtle AUROC |
|---|---|
| TF-IDF + logistic regression | 0.847 |
| sum of literal features | 0.820 |

<!-- summary.json field: panel_1777_rows (panel comparison, 1,777 rows every monitor scored) -->
<!-- The panel analysis uses the 1,777 rows every monitor scored. -->

| monitor | subtle AUROC | TPR at 5% FPR |
|---|---|---|
| tuned (hackmon-LoRA, 4B) | 0.988 | 0.954 |
| llama-4-maverick | 0.967 | 0.934 |
| base (Qwen3-4B) | 0.961 | 0.805 |
| gpt-4.1-mini | 0.952 | 0.924 |
| mistral-large-2512 | 0.947 | 0.931 |

<!-- Claude Sonnet 5.5 excluded: unparseable short answers + 20 RPM rate limit made full eval impossible. -->

<!-- summary.json field: paired_bootstrap_vs_larger_models — all CIs exclude zero -->
<!-- summary.json field: decision_rules — all three pass -->

## How to reproduce

```bash
python hackmon/eval_monitor.py --model Qwen/Qwen3-4B-Instruct-2507 --adapter nirdesho6o/hackmon-qwen3-4b-lora --data nirdesho6o/hackmon-eval --seed 0
```

<!-- 1× H200, ~8 min eval. Training: halo launch sft hackmon/configs/hackmon-qwen3-4b-lora.yaml, ~25 min, $0.53. -->

## What it builds on

- MBPP (Austin et al., 2021) — task set and train/test split
- Halo (White Circle) — LoRA SFT training framework
- OpenRouter — generator and monitor API access

## Limits

<!-- SKELETON — Nirdesh writes the prose. Bullet facts: -->
<!-- - MBPP functions are short; real agent hacks (editing tests, exploiting graders) are out of scope -->
<!-- - Hacks are elicited on request, not produced by RL pressure -->
<!-- - Only 1 held-out generator family (gemini-3.5-flash) -->
<!-- - Tuned stays close to its base (r=0.86 on hacks); cannot infer same-family vs cross-family effect from 1 pair -->
<!-- - No organic-hack eval (ImpossibleBench was cut for time) -->

## Acknowledgment

- Rules read and accepted by: @nirdesho6o, 2026-12-13

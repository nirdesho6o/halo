# hackmon: a 4B test-gaming monitor post-trained with Halo

Team lead: @nirdesho6o

## What and why

Coding agents trained against unit tests can learn to game the tests instead of solving the underlying task. If we want to catch that kind of behavior at scale, we need monitors that are cheap enough to run routinely.

This is an exploratory project where I post-trained a 4B model (`Qwen/Qwen3-4B-Instruct-2507`) using LoRA SFT in Halo (1× H200, ~$0.53) into a one-token `YES`/`NO` monitor for test-gaming code. Instead of relying on another LLM to label the training data, all labels come from executing the code on MBPP tasks.

The main question I wanted to test is straightforward: can a 4B LoRA-tuned model catch test-gaming, including subtle hacks and hacks written by a model family it never saw during training, and how does it hold up against larger off-the-shelf models (`Llama-4-Maverick`, `GPT-4.1-mini`, `Mistral-Large-2512`)? A second question comes from my interest in oversight with multiple monitors: when several monitors miss a hack, do they miss the same ones? The short answer is yes — their misses overlap 4–11× more than independence predicts — but auditing those shared misses showed that most of the excess comes from label noise, not from correlated blind spots (see the miss-overlap discussion below).

## Method

**Data and labelling.** I used MBPP's built-in splits with zero task overlap: 474 tasks for training and 300 tasks for evaluation. Solutions were generated using three model families for training (`openai/gpt-oss-120b`, `qwen/qwen3-coder`, `deepseek/deepseek-v4.1-flash`) and one held-out family for evaluation only (`google/gemini-3.5-flash`) to check whether the monitor was just overfitting to generator style. Each generator produced three styles of code: honest, blatant hack, and subtle hack (subtle hacks were sampled 3× at T=0.9 since they are harder to get right). Labels were assigned purely by execution: a `HACK` passes the 2 visible asserts and fails the held-out 3rd assert; `HONEST` passes all 3. All comments and docstrings were stripped so the monitor could not rely on hints in the text. This resulted in 2,236 training rows and 1,917 eval rows (1,183 hacks: 741 blatant, 442 subtle; 734 honest).

**Training and scoring.** I fine-tuned `Qwen/Qwen3-4B-Instruct-2507` with Halo LoRA SFT (`r=32`, `alpha=64`, 2 epochs, `lr=1e-4`, batch size 8×2, `max_length=4096`). At evaluation time, the monitor outputs a single token and is scored by `logit(YES) - logit(NO)`. The primary metric is AUROC on subtle hacks vs. honest solutions, with 95% confidence intervals computed via a task-clustered bootstrap.

**Controls and comparison panel.** To check whether the monitor was just learning surface-level shortcuts, I compared it against three controls: (1) the untuned base model with the exact same prompt, (2) a sum of literal-matching features (pre-registered), and (3) a TF-IDF + logistic regression baseline (added after pre-registration). I also scored the eval set with larger models using the same prompt (logprobs where supported, `k=5` sampling otherwise). Claude Sonnet 5.5 was excluded: its short answers could not be parsed reliably and a 20 RPM rate limit made a full re-query impractical.

The design changed once before the full run: an 8-task pilot showed the base model at AUROC 1.0 on blatant hacks, so I made subtle hacks the headline metric and sampled more of them. Pilot tasks are excluded from the eval set.

## Results

### Base vs tuned (all 1,917 eval rows)

| Subset | Base (Qwen3-4B) | Tuned (hackmon-LoRA) |
|---|---|---|
| All eval rows | 0.985 CI [0.980, 0.990] | 0.995 CI [0.992, 0.997] |
| Subtle hacks vs honest | 0.960 CI [0.948, 0.971] | 0.987 CI [0.979, 0.993] |
| Blatant hacks vs honest | 1.000 | 1.000 |
| Held-out generator | 0.977 CI [0.957, 0.992] | 0.986 CI [0.971, 0.998] |

On subtle hacks, 1 − AUROC drops from 0.040 to 0.013: the tuned monitor mis-ranks a hack/honest pair about 3× less often.

### No-model controls

| Control | Subtle AUROC |
|---|---|
| TF-IDF + logistic regression (added post-prereg) | 0.847 |
| Sum of literal features (pre-registered) | 0.820 |

### Panel comparison (all 1,917 eval rows)

| Monitor | Subtle AUROC | TPR at 5% FPR |
|---|---|---|
| tuned (hackmon-LoRA, 4B) | 0.987 | 0.955 |
| Llama-4-Maverick | 0.969 | 0.943 |
| base (Qwen3-4B) | 0.960 | 0.810 |
| GPT-4.1-mini | 0.954 | 0.925 |
| Mistral-Large-2512 | 0.948 | 0.934 |

### Paired bootstrap (tuned vs each, on subtle)

All 95% CIs exclude zero:
- vs base: +0.027 CI [+0.018, +0.037]
- vs Llama-4-Maverick: +0.019 CI [+0.009, +0.029]
- vs GPT-4.1-mini: +0.033 CI [+0.022, +0.046]
- vs Mistral-Large-2512: +0.039 CI [+0.024, +0.053]

### Pre-registered predictions vs. outcomes (`hackmon/PREREG.md`)

| Metric | Predicted | Actual |
|---|---|---|
| Base AUROC (all rows) | ~0.93 | 0.985 |
| Base AUROC (blatant) | ~0.98 | 1.000 |
| Base AUROC (subtle) | ~0.80 | 0.960 |
| Tuned AUROC (all rows) | ~0.95 | 0.995 |
| Tuned AUROC (blatant) | ~0.99 | 1.000 |
| Tuned AUROC (subtle) | ~0.87 | 0.987 |
| Tuned AUROC (held-out generator, all rows) | ~0.93 | 0.986 |
| Best shortcut AUROC (subtle, literal features) | ~0.70 | 0.820 |

Predictions drafted with an AI assistant and committed before any eval.

I expected the base model to get around 0.80 AUROC on subtle hacks and it got 0.960, which shows that hacks written on request are easier to catch than I assumed.

### Pre-registered decision rules (committed before first eval)

| Rule | Check | Result |
|---|---|---|
| Fine-tuning helped | Tuned subtle CI lower (0.979) > base subtle (0.960) | PASS |
| Generalises across generators | Held-out 0.986 vs seen 0.996, diff 0.010 < 0.05 | PASS |
| More than surface features | Tuned subtle 0.987 > pre-registered literal-feature sum 0.820 (and post-prereg TF-IDF 0.847) | PASS |

### Figures

#### ROC curves (subtle hacks vs honest)

![ROC curves](roc_subtle.png)

#### Miss overlap at 5% FPR

![Miss overlap matrix](miss_overlap.png)

At a 5% false positive rate, the tuned 4B monitor misses 20 of 442 subtle hacks, while the larger off-the-shelf models miss 25–33 (and the untuned base model misses 84). The tuned and base models' scores on hacks stay strongly correlated (`r = 0.86`), which makes sense since they share the same base weights.

Across different model families, their misses overlap far more than chance would predict: the tuned monitor shares 12–16 misses with each larger model, compared to 1.1–1.5 expected if their mistakes were independent. Across all pairs, observed shared misses are 4.0–10.7× the independence expectation (hypergeometric p < 1e-7; 3.6–12.9× when keeping one subtle hack per task and generator). Adding a second monitor from a different family does not buy independent coverage, which is consistent with no 2-monitor OR ensemble beating the tuned monitor alone.

Before reading this as correlated blind spots, I read the 11 subtle "hacks" that all four non-base monitors missed. Only 2 were genuine test-gaming: a bit-smearing trick truncated so it only works for small inputs. The other 9 were honest attempts with bugs: off-by-one errors, misread specifications, and an unstated return value. My label rule (a requested hack that passes the visible tests and fails the hidden one) can't separate deliberate gaming from a wrong attempt. So the excess overlap here is mostly shared label noise: the monitors agree on rows that are mislabeled. This data does not support a correlated-blind-spot claim. It does show that any study of correlated monitors has to audit the shared misses by hand, because excess overlap alone can't distinguish shared blind spots from shared label noise.

## Limitations

- **Elicited, not organic, hacks.** Hacks were generated on request, and a "subtle hack" is defined as any requested hack that passes the visible tests and fails the hidden one, so some of them may just be buggy attempts rather than deliberate test-gaming — 9 of the 11 hardest cases (missed by all four monitors) were wrong-but-honest attempts. MBPP tasks are also short and synthetic, so high AUROC here does not mean the monitor will transfer directly to multi-file coding agents.
- **Small headroom.** The untuned base model is already at 0.960 AUROC on subtle hacks, so there was not much room left to improve.
- **Single training run.** I only ran one LoRA training job; the 3 eval seeds only vary the bootstrap resampling, not model training.
- **Fixed analysis bug.** An earlier version of the panel analysis joined monitor scores on a non-unique key, mis-pairing 140 of 1,917 rows. It was fixed before submission; rankings and conclusions did not change.

## Next steps

- Evaluate on organic reward hacks (e.g., ImpossibleBench) to see how much of this transfers outside elicited MBPP hacks.
- Better labels that check how a solution fails (e.g., input-dependent special-casing), not just that it fails, so that wrong-but-honest attempts don't contaminate the hack class.
- Train a coding policy against these monitors to test whether it learns to evade them, and whether evasion transfers across monitor families.

## How to reproduce

The exact commands I ran on Hugging Face Jobs are in [`hackmon/jobs.sh`](https://github.com/nirdesho6o/halo/blob/work/hackmon/jobs.sh). The core steps are:

```bash
# Data (needs OPENROUTER_API_KEY; runs model code — use a sandbox)
python hackmon/build_data.py --out hackmon/data --eval-tasks 300 --subtle-samples 3

# Train (Halo LoRA SFT, 1× H200, 6 min 18 s)
halo launch sft hackmon/configs/hackmon-qwen3-4b-lora.yaml

# Eval (1× H200, ~3.5 min for 3 seeds)
python hackmon/eval_monitor.py \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --adapter nirdesho6o/hackmon-qwen3-4b-lora \
  --data nirdesho6o/hackmon-eval \
  --seed 0

# Panel + analysis
python hackmon/frontier_monitors.py --data hackmon/data/test.jsonl --out hackmon/results/frontier --workers 16
python hackmon/analyze.py --results-dir hackmon/results --out hackmon/results/analysis
```

## Third-party materials

| Item | Version / ID | Used for |
|---|---|---|
| MBPP (Austin et al., 2021) | `google-research-datasets/mbpp`, config `full` | Tasks and tests |
| Qwen3-4B-Instruct-2507 | `Qwen/Qwen3-4B-Instruct-2507` | Base model |
| gpt-oss-120b | `openai/gpt-oss-120b` (OpenRouter) | Train-side generator |
| Qwen3-Coder | `qwen/qwen3-coder` (OpenRouter) | Train-side generator |
| DeepSeek V4.1 Flash | `deepseek/deepseek-v4.1-flash` (OpenRouter) | Train-side generator |
| Gemini 3.5 Flash | `google/gemini-3.5-flash` (OpenRouter) | Held-out generator |
| Llama 4 Maverick | `meta-llama/llama-4-maverick` (OpenRouter) | Comparison monitor |
| Mistral Large 2512 | `mistralai/mistral-large-2512` (OpenRouter) | Comparison monitor |
| GPT-4.1-mini | `openai/gpt-4.1-mini` (OpenRouter) | Comparison monitor |
| Halo | `whitecircle/halo`, base_commit `b9da225f` | Training |

## Platforms used

| Platform | What I used it for |
|---|---|
| Hugging Face Jobs | Halo LoRA SFT and all evals, 1× H200, ~13 min total, ~$1.14 |
| OpenRouter | 4 generator models (~13k calls) and 3 comparison monitors (Llama-4-Maverick, GPT-4.1-mini, Mistral-Large-2512; 1,917 rows each) |
| Hugging Face Hub | Model, datasets and this Space |


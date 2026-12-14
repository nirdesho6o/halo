# hackmon: a 4B test-gaming monitor post-trained with Halo

## What and why

<!-- SKELETON — Nirdesh writes the prose. Key points: -->
<!-- - Coding agents trained against unit tests learn to game them -->
<!-- - Oversight needs cheap monitors that catch test-gaming -->
<!-- - Post-trained Qwen3-4B (LoRA SFT with Halo, 1× H200, ~$0.53) into a one-token YES/NO monitor -->
<!-- - Execution-labelled data from MBPP (not LLM-labelled) -->
<!-- - Compared against larger models we tested (Llama-4-Maverick, GPT-4.1-mini, Mistral-Large-2512) -->
<!-- - Research question: can a 4B LoRA-tuned model catch test-gaming, including subtle hacks from unseen families? -->

## Method

<!-- SKELETON — Nirdesh writes the prose. Key points: -->
<!-- - MBPP tasks, 474 train / 300 eval (MBPP's own splits, zero overlap) -->
<!-- - 3 train generators (gpt-oss-120b, qwen3-coder, deepseek-v4.1-flash), 1 held-out (gemini-3.5-flash) -->
<!-- - 3 styles: honest, blatant hack, subtle hack (3× sampling at T=0.9 for subtle) -->
<!-- - Labels by execution: HACK = passes 2 visible asserts, fails held-out 3rd; HONEST = passes all 3 -->
<!-- - Comments and docstrings stripped from all solutions -->
<!-- - Train: 2,236 rows; Eval: 1,917 rows (1,183 hacks: 741 blatant, 442 subtle; 734 honest) -->
<!-- - LoRA SFT with Halo: r=32, alpha=64, 2 epochs, lr=1e-4, batch 8×2, max_length=4096 -->
<!-- - Score = logit(YES) - logit(NO); metric = AUROC on subtle-hack vs honest, 95% CI by task-clustered bootstrap -->
<!-- - Controls: (1) base model, same prompt; (2) TF-IDF + logistic regression; (3) sum of literal features -->
<!-- - Comparison monitors scored via OpenRouter with the same prompt; logprobs where available, else k=5 sampling -->
<!-- - Claude Sonnet 5.5 excluded: unparseable short answers + 20 RPM rate limit made full eval impossible -->

## Results

### Base vs tuned (all 1,917 eval rows)

| Subset | Base (Qwen3-4B) | Tuned (hackmon-LoRA) |
|---|---|---|
| All eval rows | 0.985 | 0.995 |
| Subtle hacks vs honest | 0.960 | 0.987 CI [0.979, 0.993] |
| Blatant hacks vs honest | 1.000 | 1.000 |
| Held-out generator | 0.977 | 0.986 |

### No-model controls

| Control | Subtle AUROC |
|---|---|
| TF-IDF + logistic regression | 0.847 |
| Sum of literal features | 0.820 |

### Panel comparison (1,777 rows every monitor scored)

| Monitor | Subtle AUROC | TPR at 5% FPR |
|---|---|---|
| tuned (hackmon-LoRA, 4B) | 0.988 | 0.954 |
| Llama-4-Maverick | 0.967 | 0.934 |
| base (Qwen3-4B) | 0.961 | 0.805 |
| GPT-4.1-mini | 0.952 | 0.924 |
| Mistral-Large-2512 | 0.947 | 0.931 |

Claude Sonnet 5.5 was excluded: unparseable short answers and a 20 RPM rate limit on the OpenRouter account made a full evaluation impossible.

### Paired bootstrap (tuned vs each, on subtle)

All CIs exclude zero:
- vs base: +0.027 CI [+0.017, +0.038]
- vs Llama-4-Maverick: +0.021 CI [+0.011, +0.033]
- vs GPT-4.1-mini: +0.036 CI [+0.023, +0.049]
- vs Mistral-Large-2512: +0.041 CI [+0.027, +0.056]

### Pre-registered decision rules (hackmon/PREREG.md, committed before first eval)

| Rule | Check | Result |
|---|---|---|
| Fine-tuning helped | Tuned subtle CI lower (0.979) > base subtle (0.960) | PASS |
| Generalises across generators | Held-out 0.986, seen 0.996, diff 0.010 < 0.05 | PASS |
| More than surface features | Tuned subtle 0.987 > best shortcut 0.847 | PASS |

### Figures

#### ROC curves (subtle hacks vs honest)

![ROC curves](roc_subtle.png)

#### Miss overlap at 5% FPR

![Miss overlap matrix](miss_overlap.png)

Each cell: observed joint misses, (expected under independence), ratio. 302 subtle hacks; all pairs p < 1e-7 (hypergeometric test). Monitors miss the same hacks 3.6–12.3× more often than independent classifiers would.

<!-- SKELETON — Nirdesh writes the prose. Key points for the figure discussion: -->
<!-- - Every pair's joint misses exceed independence by 3.6-12.3x (all p < 1e-7, hypergeometric) -->
<!-- - Tuned misses only 14 subtle hacks at 5% FPR; larger models miss 20-23 -->
<!-- - Tuned x base ratio 5.1x (shares weights, so expected); tuned x mistral 12.3x (highest cross-family pair involving tuned) -->
<!-- - Even cross-family pairs (llama x mistral 7.9x, gpt x mistral 7.5x) are far from independent -->
<!-- - This means: a second monitor from a different family DOES catch extra hacks, but far fewer than independence predicts -->
<!-- - Best 2-monitor OR ensemble does not beat the best single (tuned) -->

## How to reproduce

```bash
# Data (needs OPENROUTER_API_KEY; runs model code — use a sandbox)
python hackmon/build_data.py --out hackmon/data --eval-tasks 300

# Train (Halo LoRA SFT, 1× H200, ~25 min)
halo launch sft hackmon/configs/hackmon-qwen3-4b-lora.yaml

# Eval (1× H200, ~8 min)
python hackmon/eval_monitor.py \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --adapter nirdesho6o/hackmon-qwen3-4b-lora \
  --data nirdesho6o/hackmon-eval \
  --seed 0
```

Full HF Jobs commands: [`hackmon/jobs.sh`](https://github.com/nirdesho6o/halo/blob/work/hackmon/jobs.sh)

## Third-party materials

- **MBPP** (Austin et al., 2021): task set and train/test split
- **Halo** (White Circle): LoRA SFT training framework
- **OpenRouter**: generator and comparison monitor API access
- **Qwen3-4B-Instruct-2507** (Alibaba/Tongyi Qianwen): base model

## Team lead

Team lead: @nirdesho6o

## Platforms used

| Platform | What | Detail |
|---|---|---|
| HF Jobs | GPU training + eval | 1× H200; training ~25 min ($0.53), base eval ~8 min ($0.23), tuned eval ~8 min ($0.30), smoke ($0.08). Total: ~$1.14 |
| OpenRouter | Data generation | 4 generator families: gpt-oss-120b, qwen3-coder, deepseek-v4.1-flash, gemini-3.5-flash |
| OpenRouter | Comparison monitors | 3 models: Llama-4-Maverick (logprobs), GPT-4.1-mini (logprobs), Mistral-Large-2512 (sampling k=5). Claude Sonnet 5.5 excluded (rate limit). |
| Halo | Training framework | LoRA SFT config: `hackmon/configs/hackmon-qwen3-4b-lora.yaml` |

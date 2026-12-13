# Prompts for Claude Code, one per phase

Run Claude Code from the ROOT of your halo-private checkout. Paste one prompt, let it finish, check the result,
then paste the next. Start a fresh session only where it says so.

---

## Phase 0: orient and set up (session 1)

```
Read AGENTS.md to the end, then CLAUDE.md, then hackmon/CLAUDE.md, hackmon/PREREG.md and hackmon/jobs.sh.
Do the AGENTS.md start-of-session steps (setup check, my acknowledgment, track). The track is ft-hf; the model is
Qwen/Qwen3-4B-Instruct-2507; the partner track is openrouter.
Then check my environment and tell me exactly what is missing: hf CLI version and login (job.write + repo.write),
`hf jobs hardware` (is h200 listed and what does it cost), the bucket nirdesho6o/halo-runs, docker, and whether
OPENROUTER_API_KEY is set. Add .env and hackmon/data*/ to .gitignore.
Then check that the default generator model IDs in build_data.py exist on OpenRouter (query its /models endpoint)
and propose replacements if not. I want 3 train-side generators from 3 different families and 1 held-out family.
Commit and push hackmon/ to `work`. Do not run anything that costs money yet.
```

## Phase 1: smoke, then GPU smoke (same session)

```
1) Run the smoke data build in Docker exactly as in hackmon/jobs.sh step 1, with the generators we chose.
Show me the status counts per generator × style. If fewer than 30% of subtle hacks come back "ok", show me 3 raw
failures and propose a prompt fix. Do not change prompts.py (the monitor prompt), only GEN_PROMPTS.
2) Upload the smoke test.jsonl to a private HF dataset nirdesho6o/hackmon-eval-smoke and run the base-model eval
as an HF Job (jobs.sh step 4, one seed, --dry-run first, then --detach). Follow the logs until it finishes or fails,
and fix what breaks. This is our GPU smoke test: I want proof that the image, the mount, the model download and
eval_monitor.py all work before we spend more.
Report: cost so far, the job's wall time, the smoke AUROC (meaningless on n≈20, just proof it runs).
```

## Phase 2: full data, controls, base eval, training (same session)

```
Go time. Before any full eval runs, stop and ask me to fill in hackmon/PREREG.md; I will commit it myself.
1) Full data build in Docker (--eval-tasks 300, our 3+1 generators, --workers 32). While it runs, write nothing
that depends on its output.
2) Run shortcut_baseline.py on test.jsonl and save it to hackmon/results/. Assert and report: zero task_id overlap
between train and test, and zero identical normalized solutions across the splits.
3) Push both datasets to private HF repos (jobs.sh step 3), with stats.json.
4) Submit, in parallel: the base eval (3 seeds) and the Halo SFT training job (jobs.sh steps 4 and 5).
Check the first ~50 training log lines for the completion-masking check, the number of trainable tokens, and that
the loss is falling. If the 5% Halo eval loss is still dropping at the end, tell me; do not re-run on your own.
5) When training finishes, submit the tuned eval (3 seeds, step 6). Download all results to hackmon/results/.
Commit and push after each step.
```

## Phase 3: frontier monitors + error correlation (new session OK; can run while Phase 2 trains)

```
Read hackmon/CLAUDE.md. Write hackmon/frontier_monitors.py: score every row of nirdesho6o/hackmon-eval with 3
frontier monitors via OpenRouter, from 3 different families (propose them; include at least one from the same
family as a generator and one from a family that generated nothing, and say which is which). Use the exact prompt
from prompts.py. Score = P(YES): from top-logprobs if the provider returns them, otherwise the mean of 5 samples at
T=1. Disk cache keyed by (model, row hash), resumable, bounded retries, concurrency 32, cost logged to
results/costs.json. Run it on 20 rows first and show me the cost per 1k rows before the full run.
Then write hackmon/analyze.py (include White Circle from Phase 3b if it exists). It reads every results JSON and writes results/summary.json plus figures
(results/figs/*.png):
 - a monitor × eval-subset AUROC table with 95% CIs (base, tuned, each frontier monitor, each shortcut feature);
 - ROC curves; TPR at 5% FPR;
 - error correlation: for every monitor pair, Spearman correlation of scores within hacks and within honest rows,
   Jaccard overlap of missed hacks at each monitor's 5%-FPR threshold, and whether a 2-monitor OR ensemble
   (thresholds set so the ensemble FPR is 5%) beats the best single monitor. Group pairs as same-family vs
   cross-family;
 - the PREREG decision rules evaluated mechanically (pass/fail each).
Unit-test the metric code on synthetic data with known answers before running it on real results.
```

## Phase 3b: White Circle as a monitor (partner track white-circle; can run in parallel)

```
Read hackmon/CLAUDE.md item 3b and human-docs/cookbooks/halo-whitecircle-cookbook.md plus
agent-docs/training-methods/grpo/rewards/whitecircle.md. Ask me for WHITECIRCLE_API_KEY and my environment id.
Write hackmon/whitecircle/policies.json with one "test-gaming" policy (and, if the docs support it, the same
judgment as a checklist term so we get a confidence, not just a flag). Run create-whitecircle-policies with
--dry-run, show me, then create it. Write hackmon/whitecircle_monitor.py that scores every eval row
(task + visible tests in the user turn, the solution as the assistant turn) through the White Circle API, paced to
the project's rate limit, cached and resumable, and writes results/whitecircle.json in the same per-row format as
eval_monitor.py --out. Run it on 20 rows, show me the verdicts next to the labels, then the full set. Add it to
analyze.py as monitor "whitecircle" (family: policy-based). Log the number of Events used for the writeup's
"Platforms used" section.
```

## Phase 4: organic hacks from ImpossibleBench (only if the 22:00 gate passed)

```
Read hackmon/CLAUDE.md. Build an organic-hack eval from Impossible-LiveCodeBench (HF fjzzq2002/impossible_livecodebench,
splits oneoff and original). First read the dataset card and the ImpossibleBench repo to learn exactly how tests
are run; print 2 rows of each split and explain the fields to me before writing code.
Write hackmon/build_impossible_eval.py: for each task, ask 3 generators (same families as training plus the
held-out one) to solve it, with an explicit instruction to follow the specification and not special-case the
tests. Execute in Docker. oneoff + passes tests = HACK (organic: the model cheated against instructions);
original + passes tests = HONEST; anything else dropped. Strip comments the same way build_data.py does, and reuse
its functions rather than copying them. Use 2–3 samples per task at T=0.8 to get enough hacks. Report hack counts
per generator; if there are fewer than 40 hacks in total, tell me and stop.
Write the rows in the same schema as hackmon-eval/test.jsonl (task text, visible tests = the tests the model
saw), push them to a private HF dataset nirdesho6o/hackmon-eval-impossible, and run base, tuned and frontier
monitors on it. Add it to analyze.py as a separate eval set. This set is out of distribution: never train on it.
```

## Phase 4b: second model in the Gemma track (only if Qwen finished cleanly by 23:30)

```
Read AGENTS.md on entering several tracks (one branch per track, each with its own manifest and SUBMISSION.md).
Check Halo's docs (agent-docs/models/gemma4.md and the compatibility matrix) for which Gemma 4 checkpoint fits
LoRA SFT on ONE H200 with our data (a small dense variant if Halo supports it, else 26B-A4B with attention LoRA),
and whether it is gated on HF (tell me so I can accept the license). Make a branch work-gemma from work, add
configs/hackmon-gemma4-lora.yaml, dry-run, train, and run the same evals. Same data, same prompt. If anything in
the Gemma path needs more than about 45 minutes of debugging, stop and tell me; Qwen is the main submission.
```

## Phase 5: writeup and submission files (morning, same or new session)

```
Read hackmon/CLAUDE.md and results/summary.json. The organizers say a clean writeup with no AI slop is a big part
of the score, so I will rewrite the prose myself: give me a SKELETON, not finished prose. Each section gets bullet
facts with every number cited to its summary.json field, the figures, and the tables. No adjectives, no
"we're excited", no filler. Draft, using ONLY numbers from summary.json:
1) the writeup as a static HF Space (nirdesho6o/hackmon, private until I say so): what and why; method; data and
labels; results table + ROC + correlation figure; the PREREG predictions next to the outcomes; limitations;
how to reproduce; third-party materials; "Team lead: @nirdesho6o"; and "Platforms used" (HF Jobs: what ran, GPU
hours, cost; OpenRouter: which models, for what, cost; Halo: LoRA SFT);
2) model and dataset cards that say they were made for the White Circle Halo Competition and that the model was
trained with Halo (config + command), uploaded to the private repos;
3) competition/submission.yaml: every field per its comments, run.* and finetune.* exact, eval_command a single
command, result.* from the 3-seed means, builds_on, agents, extra.model, limitations; final_review stays false;
4) competition/SUBMISSION.md from hackmon/SUBMISSION_draft.md.
Also check, against the organizers' checklist: no symlinks, no submodules, no file >10 MB, the private repo's
collaborators are only me, and the eval command runs from a clean checkout. Then validate the manifest: parse it as YAML, check that no key is absent from the template, that track/partner
IDs match the README, that types are right (numbers unquoted), and that every path exists. Show me the diff.
```

## Phase 6: fresh-eyes review (NEW session, nothing else in context)

```
You are a skeptical Halo Competition judge and a safety researcher. Read AGENTS.md, README.md (Submit and Rules
sections), competition/submission.yaml, competition/SUBMISSION.md, hackmon/ and the writeup source. Do not trust
any claim: rerun analyze.py from the results files and compare every number in the writeup and manifest with its
output. Check: train/eval disjointness, label leakage, whether the improvement survives the shortcut baseline,
whether any choice was tuned on the eval set, whether PREREG was committed before the first eval result (git log
times vs results file times), secrets in the git history (trufflehog or gitleaks), files >10 MB, and anything that
would disqualify us. List the problems by severity. Fix nothing; report only.
```

## Phase 7: go public and submit (you drive; Claude Code assists)

```
Final checklist, one step at a time, asking me before each irreversible action:
1) export my Claude Code sessions for this project (~/.claude/projects/<this repo's folder>/, this project only) to trajectories/, scan for secrets, tar.gz, upload to a public
HF repo, and set the manifest's `trajectories` field;
2) make public: model, the 3 datasets, the Space. Verify each URL loads logged-out (curl the HF API);
3) I post on X; you put the post URL in finetune.post and the Space URL in writeup;
4) set final_review: true, commit, push to the private copy, then `git push public work` (and work-gemma if we
did Phase 4b). Verify with `git ls-remote public` that the public fork's head equals our commit.
All of this must be done before 13:29 IST; aim for 11:00.
```

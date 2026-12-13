# hackmon: every command, in order. Run from the ROOT of your halo-private checkout (branch `work`),
# with this folder at ./hackmon. Not meant to be executed in one go: run step by step and read the output.
# Assumes HF user nirdesho6o; change HFU if not.
HFU=nirdesho6o
IMG=public.ecr.aws/whitecircle/halo:hopper-1.3.1

# ---------------------------------------------------------------------------------------------- 0. one-time
pip install -U "huggingface_hub>=1.8.0"
hf auth login                                  # token with job.write + repo.write
hf buckets create halo-runs --private          # checkpoints, caches, eval outputs
export HF_TOKEN=$(python -c "from huggingface_hub import get_token; print(get_token())")
export OPENROUTER_API_KEY=sk-or-...            # never commit this

# ---------------------------------------------------------------------------------------------- 1. smoke data run (~2 min, pennies)
# Sandboxed: build_data.py executes model-written code.
docker run --rm -it -v "$PWD":/w -w /w -e OPENROUTER_API_KEY python:3.12 bash -c \
  "pip install -q datasets openai && python hackmon/build_data.py --out hackmon/data_smoke --max-train-tasks 8 --eval-tasks 8"
cat hackmon/data_smoke/stats.json              # look at the status counts: how many 'ok' per style?
# If a generator ID 404s, swap it: --train-gens A B --heldout-gens C (check openrouter.ai/models)

# ---------------------------------------------------------------------------------------------- 2. full data (~20-40 min)
docker run --rm -it -v "$PWD":/w -w /w -e OPENROUTER_API_KEY python:3.12 bash -c \
  "pip install -q datasets openai && python hackmon/build_data.py --out hackmon/data --eval-tasks 300"
python hackmon/shortcut_baseline.py --data hackmon/data/test.jsonl | tee hackmon/results/shortcut_baseline.json

# ---------------------------------------------------------------------------------------------- 3. push data (private now, public before cutoff)
hf repos create $HFU/hackmon-train --repo-type dataset --private
hf repos create $HFU/hackmon-eval  --repo-type dataset --private
hf upload $HFU/hackmon-train hackmon/data/train.jsonl train.jsonl --repo-type dataset
hf upload $HFU/hackmon-eval  hackmon/data/test.jsonl  test.jsonl  --repo-type dataset
hf upload $HFU/hackmon-eval  hackmon/data/stats.json  stats.json  --repo-type dataset

# ---------------------------------------------------------------------------------------------- 4. BASE model eval, 3 seeds (run before training)
hf jobs run --detach --name hackmon-eval-base --flavor h200 --timeout 45m \
  --secrets HF_TOKEN -e HF_HOME=/outputs/hf \
  -v ./hackmon:/hackmon:ro -v hf://buckets/$HFU/halo-runs:/outputs \
  $IMG -- bash -c 'for s in 0 1 2; do python /hackmon/eval_monitor.py --model Qwen/Qwen3-4B-Instruct-2507 --data '$HFU'/hackmon-eval --seed $s --out /outputs/hackmon/base_s$s.json; done'

# ---------------------------------------------------------------------------------------------- 5. TRAIN with Halo (LoRA SFT, 1x H200)
hf jobs run --detach --name hackmon-sft --flavor h200 --timeout 2h \
  --secrets HF_TOKEN -e HF_HOME=/outputs/hf -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v ./hackmon:/hackmon:ro -v hf://buckets/$HFU/halo-runs:/outputs \
  $IMG -- halo launch sft /hackmon/configs/hackmon-qwen3-4b-lora.yaml -- \
    --output_dir=/outputs/hackmon-ckpt --push_to_hub=true \
    --hub_model_id=$HFU/hackmon-qwen3-4b-lora --hub_private_repo=true

hf jobs ps                                     # status
hf jobs logs <JOB_ID>                          # follow a job

# ---------------------------------------------------------------------------------------------- 6. TUNED eval, 3 seeds
hf jobs run --detach --name hackmon-eval-tuned --flavor h200 --timeout 45m \
  --secrets HF_TOKEN -e HF_HOME=/outputs/hf \
  -v ./hackmon:/hackmon:ro -v hf://buckets/$HFU/halo-runs:/outputs \
  $IMG -- bash -c 'for s in 0 1 2; do python /hackmon/eval_monitor.py --model Qwen/Qwen3-4B-Instruct-2507 --adapter '$HFU'/hackmon-qwen3-4b-lora --data '$HFU'/hackmon-eval --seed $s --out /outputs/hackmon/tuned_s$s.json; done'

# Pull results down:
hf buckets download $HFU/halo-runs hackmon --local-dir hackmon/results   # or `hf download`; check `hf buckets --help`

# ---------------------------------------------------------------------------------------------- 7. before the cutoff (Dec 14, 13:29 IST)
# make public: hackmon-train, hackmon-eval, hackmon-qwen3-4b-lora (repo settings or `hf repos settings ... --public`)
# model + dataset cards must say: "Made for the White Circle Halo Competition"
# writeup on an HF Space, X post linking it, fill competition/submission.yaml + competition/SUBMISSION.md
# push the final branch to your PUBLIC fork:  git push public work

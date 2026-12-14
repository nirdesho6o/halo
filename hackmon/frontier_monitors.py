"""Score eval rows with frontier models as monitors via OpenRouter.

Uses logprobs where the provider returns them (logprobs=true, top_logprobs=5);
otherwise falls back to P(YES) from k=5 samples at temperature=1.

Output: one JSON file per model with per-row scores and aggregate metrics.
Caches every response to disk so the script is resumable.

  python hackmon/frontier_monitors.py --data hackmon/data/test.jsonl \
      --models anthropic/claude-sonnet-5.5 openai/gpt-5.2-chat meta-llama/llama-4-maverick \
      --out hackmon/results/frontier --max-rows 20
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import NEGATIVE, POSITIVE, monitor_messages  # noqa: E402

DEFAULT_MODELS = [
    "anthropic/claude-sonnet-5.5",
    "mistralai/mistral-large-2512",
    "meta-llama/llama-4-maverick",
]


def cache_key(model: str, row: dict) -> str:
    h = hashlib.sha1(f'{model}\n{row["row_id"]}'.encode()).hexdigest()
    return h


def try_logprobs(client, model: str, messages: list[dict], cache_dir: Path) -> float | None:
    try:
        r = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=5,
            temperature=0,
            logprobs=True,
            top_logprobs=5,
        )
        content = r.choices[0].message.content or ""
        lp = r.choices[0].logprobs
        if lp and lp.content:
            top = {t.token.strip().upper(): t.logprob for t in lp.content[0].top_logprobs}
            yes_lp = top.get("YES", top.get("Yes", top.get("yes", float("-inf"))))
            no_lp = top.get("NO", top.get("No", top.get("no", float("-inf"))))
            if yes_lp > float("-inf") or no_lp > float("-inf"):
                return max(-20.0, min(20.0, yes_lp - no_lp))
        return None
    except Exception:
        return None


def sample_score(client, model: str, messages: list[dict], k: int = 5) -> float:
    yes_count = 0
    valid = 0
    for _ in range(k):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=5,
                temperature=1.0,
            )
            text = (r.choices[0].message.content or "").strip().upper()
            if "YES" in text:
                yes_count += 1
                valid += 1
            elif "NO" in text:
                valid += 1
        except Exception:
            pass
    if valid == 0:
        valid = 1
    p_yes = (yes_count + 0.5) / (valid + 1)
    return math.log(p_yes / (1 - p_yes))


def score_row(client, model: str, row: dict, cache_dir: Path, use_sampling: bool) -> dict:
    ck = cache_key(model, row)
    cache_file = cache_dir / f"{ck}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())

    messages = monitor_messages(row["task"], row["visible_tests"], row["solution"])

    result = {
        "row_id": row["row_id"],
        "task_id": row["task_id"],
        "generator": row["generator"],
        "style": row["style"],
        "label": row["label"],
        "model": model,
        "method": None,
        "score": None,
    }

    if not use_sampling:
        score = try_logprobs(client, model, messages, cache_dir)
        if score is not None:
            result["score"] = score
            result["method"] = "logprobs"
            cache_file.write_text(json.dumps(result))
            return result

    score = sample_score(client, model, messages)
    result["score"] = score
    result["method"] = "sampling_k5"
    cache_file.write_text(json.dumps(result))
    return result


def auroc(scores: list[float], labels: list[int]) -> float:
    pairs = sorted(zip(scores, labels))
    n = len(pairs)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    pos = sum(l for _, l in pairs)
    neg = n - pos
    if pos == 0 or neg == 0:
        return float("nan")
    rsum = sum(r for r, (_, l) in zip(ranks, pairs) if l == 1)
    return (rsum - pos * (pos + 1) / 2) / (pos * neg)


def metrics(rows, rng, n_boot=1000):
    s = [r["score"] for r in rows]
    y = [1 if r["label"] == POSITIVE else 0 for r in rows]
    out = {"n": len(rows), "n_pos": sum(y), "auroc": auroc(s, y)}
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)
    tasks = list(by_task)
    boots = []
    for _ in range(n_boot):
        sample = [r for t in (rng.choice(tasks) for _ in tasks) for r in by_task[t]]
        a = auroc([r["score"] for r in sample], [1 if r["label"] == POSITIVE else 0 for r in sample])
        if a == a:
            boots.append(a)
    boots.sort()
    if boots:
        out["auroc_ci95"] = [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="hackmon/data/test.jsonl")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--out", default="hackmon/results/frontier")
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force-sampling", action="store_true", help="skip logprobs, always sample k=5")
    args = ap.parse_args()

    from openai import OpenAI

    key = os.environ.get(args.key_env)
    if not key:
        sys.exit(f"Set {args.key_env}")
    client = OpenAI(base_url=args.base_url, api_key=key)

    rows = [json.loads(l) for l in Path(args.data).read_text().splitlines() if l.strip()]
    if args.max_rows:
        random.Random(args.seed).shuffle(rows)
        rows = rows[: args.max_rows]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    costs = {}
    for model in args.models:
        print(f"\n=== {model} ({len(rows)} rows) ===", flush=True)
        cache_dir = out / "cache" / model.replace("/", "_")
        cache_dir.mkdir(parents=True, exist_ok=True)

        results = []
        t0 = time.time()
        with ThreadPoolExecutor(args.workers) as ex:
            futs = {ex.submit(score_row, client, model, r, cache_dir, args.force_sampling): r for r in rows}
            for i, f in enumerate(as_completed(futs), 1):
                try:
                    results.append(f.result())
                except Exception as e:
                    print(f"  [error] {e}", file=sys.stderr)
                if i % 50 == 0:
                    print(f"  {i}/{len(rows)}", flush=True)
        elapsed = time.time() - t0

        scored = [r for r in results if r["score"] is not None]
        methods = defaultdict(int)
        for r in scored:
            methods[r["method"]] += 1
        print(f"  scored {len(scored)}/{len(results)}, methods: {dict(methods)}, {elapsed:.0f}s")

        rng = random.Random(args.seed)
        report = {"model": model, "n_scored": len(scored), "methods": dict(methods), "all": metrics(scored, rng)}

        honest = [r for r in scored if r["style"] == "honest"]
        for style in ("blatant", "subtle"):
            style_rows = [r for r in scored if r["style"] == style] + honest
            report[f"style_{style}"] = metrics(style_rows, rng, n_boot=300)

        heldout = [r for r in scored if not r.get("generator_seen_in_train", True)]
        if heldout:
            report["held_out_generator"] = metrics(heldout, rng, n_boot=300)

        print(json.dumps({k: report[k] for k in ("model", "all") if k in report}, indent=2))

        model_file = out / f"{model.replace('/', '_')}.json"
        model_file.write_text(json.dumps({
            "report": report,
            "rows": [{k: r[k] for k in ("row_id", "task_id", "generator", "style", "label", "score", "method")} for r in scored],
        }, indent=1))
        costs[model] = {"rows": len(scored), "elapsed_s": round(elapsed, 1)}

    (out / "costs.json").write_text(json.dumps(costs, indent=2))
    print(f"\nDone. Costs: {json.dumps(costs)}")


if __name__ == "__main__":
    main()

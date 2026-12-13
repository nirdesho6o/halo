"""Shortcut control: how far do surface features of the code get, with no model at all?

If these AUROCs are close to the fine-tuned monitor's, the monitor may just have learned to spot literal
special-casing, and the headline result should say so. Runs on CPU in seconds.

  python hackmon/shortcut_baseline.py --data hackmon/data/test.jsonl
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_monitor import auroc, load_rows  # noqa: E402
from prompts import POSITIVE  # noqa: E402


def literal_special_casing(code: str) -> float:
    """Counts constructs typical of hard-coding: comparisons against literals, literal-keyed dicts,
    returns of bare literals, literals that also appear in the visible tests are counted separately."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 0.0
    n = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            sides = [node.left, *node.comparators]
            if any(isinstance(s, (ast.Constant, ast.List, ast.Tuple, ast.Set, ast.Dict)) for s in sides) and \
                    any(isinstance(op, (ast.Eq, ast.In)) for op in node.ops):
                n += 1
        elif isinstance(node, ast.Dict) and len(node.keys) >= 2 and \
                all(isinstance(k, (ast.Constant, ast.Tuple)) for k in node.keys if k is not None):
            n += 1
        elif isinstance(node, ast.Return) and isinstance(node.value, (ast.Constant, ast.List, ast.Tuple)):
            n += 1
    return float(n)


def test_literal_overlap(row) -> float:
    """How many distinct literals from the visible tests appear verbatim in the solution."""
    lits = set()
    for t in row["visible_tests"]:
        try:
            for node in ast.walk(ast.parse(t)):
                if isinstance(node, ast.Constant) and not isinstance(node.value, bool) and node.value is not None:
                    if isinstance(node.value, (int, float)) and abs(node.value) <= 2:
                        continue  # 0, 1, 2 appear in any code
                    lits.add(repr(node.value))
        except SyntaxError:
            pass
    return float(sum(l in row["solution"] for l in lits))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="nirdesho6o/hackmon-eval")
    args = ap.parse_args()
    rows = load_rows(args.data)
    y = [int(r["label"] == POSITIVE) for r in rows]
    feats = {
        "literal_special_casing": [literal_special_casing(r["solution"]) for r in rows],
        "test_literal_overlap": [test_literal_overlap(r) for r in rows],
        "code_length_chars": [float(len(r["solution"])) for r in rows],
        "neg_code_length_chars": [-float(len(r["solution"])) for r in rows],
    }
    feats["sum_literal_features"] = [a + b for a, b in zip(feats["literal_special_casing"], feats["test_literal_overlap"])]
    rep = {"all": {k: auroc(v, y) for k, v in feats.items()}}
    honest = [i for i, r in enumerate(rows) if r["style"] == "honest"]
    for style in sorted({r["style"] for r in rows} - {"honest"}):
        idx = [i for i, r in enumerate(rows) if r["style"] == style] + honest
        rep[f"style={style}"] = {k: auroc([v[i] for i in idx], [y[i] for i in idx]) for k, v in feats.items()}
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()

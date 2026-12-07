"""Evaluate on held-out cases, with ablations.

    python -m eval.run_eval --n 50                    # full agent
    python -m eval.run_eval --n 50 --no-critic        # ablation
    python -m eval.run_eval --n 50 --no-retrieval     # ablation
Also reports a no-LLM baseline: copy the top-1 retrieved caption.
"""
import argparse
import json
import os
import re
import statistics as st
from collections import Counter

from agent.loop import run_case
from tools.retrieve import retrieve


def toks(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def f1(pred: str, ref: str) -> float:
    p, r = Counter(toks(pred)), Counter(toks(ref))
    overlap = sum((p & r).values())
    if not overlap:
        return 0.0
    prec, rec = overlap / sum(p.values()), overlap / sum(r.values())
    return 2 * prec * rec / (prec + rec)


def mean(xs):
    return round(st.mean(xs), 3) if xs else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--no-critic", action="store_true")
    ap.add_argument("--no-retrieval", action="store_true")
    a = ap.parse_args()
    tag = f"{'nocritic' if a.no_critic else 'critic'}_{'noretr' if a.no_retrieval else 'retr'}"

    cases = json.load(open("data/test.json"))[: a.n]
    rows = []
    for c in cases:
        r = run_case(c["path"], use_retrieval=not a.no_retrieval, use_critic=not a.no_critic)
        pred = r["caption"]["caption"] if r["caption"] else ""
        base = retrieve(c["path"], k=1)["similar_cases"][0]["caption"]
        rows.append({"id": c["id"], "f1": f1(pred, c["caption"]), "baseline_f1": f1(base, c["caption"]),
                     "routed": r["needs_human_review"], "steps": r["steps"], "tokens": r["tokens"],
                     "revisions": r["revisions"], "pred": pred, "ref": c["caption"], "reasons": r["review_reasons"]})
        print(rows[-1]["id"], round(rows[-1]["f1"], 3), "ROUTED" if rows[-1]["routed"] else "")

    os.makedirs("eval/results", exist_ok=True)
    with open(f"eval/results/{tag}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)

    acc = [r for r in rows if not r["routed"]]
    rej = [r for r in rows if r["routed"]]
    print(f"\n== {tag} (n={len(rows)}) ==")
    print("token-F1 agent:           ", mean([r["f1"] for r in rows]))
    print("token-F1 top-1 retrieval: ", mean([r["baseline_f1"] for r in rows]))
    print("token-F1 auto-accepted:   ", mean([r["f1"] for r in acc]), f"(n={len(acc)})")
    print("token-F1 routed to human: ", mean([r["f1"] for r in rej]), f"(n={len(rej)})")
    print("review rate:", round(len(rej) / len(rows), 3), "| revision rate:", mean([r["revisions"] > 0 for r in rows]))
    print("avg steps:", mean([r["steps"] for r in rows]), "| avg tokens:", mean([r["tokens"] for r in rows]))

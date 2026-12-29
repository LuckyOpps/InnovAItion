"""Build targeted v5 GRPO prompt set (data/train_v5_rl.jsonl).

Changes vs v4:
  - Shifts scheduling and seating heavily toward difficulty 1-2 to raise informative (non-zero-variance)
    group rate >= 55% instead of 41% in v4.
  - Slightly boosts series/direction anchors (50 each) to prevent the -2 series dip seen in v4.
  - Preserves nested multi-hop blood ("the X of the Y of my Z's W") and explicit fraction/rate arith.
  - Strict zero overlap with data/dev.jsonl, dev200.jsonl, data/dev_unlabeled.jsonl, and train_v3.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_v2_dataset import load_jsonl, norm_q, sample_stratified  # noqa: E402
from build_v4_rl_dataset import make_nested_of_blood, make_work_rate_arith  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--train-v3", default="data/train_v3.jsonl")
    ap.add_argument("--dev", default="data/dev.jsonl")
    ap.add_argument("--dev200", default="dev200.jsonl")
    ap.add_argument("--dev-unlabeled", default="data/dev_unlabeled.jsonl")
    ap.add_argument("--out", default="data/train_v5_rl.jsonl")
    ap.add_argument("--report-json", default="reports/train_v5_rl_report.json")
    ap.add_argument("--seed", type=int, default=505)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    train_rows = load_jsonl(args.train)
    v3_rows = load_jsonl(args.train_v3) if os.path.exists(args.train_v3) else []
    dev_rows = load_jsonl(args.dev)
    dev200_rows = load_jsonl(args.dev200) if os.path.exists(args.dev200) else []
    dev_u_rows = load_jsonl(args.dev_unlabeled) if os.path.exists(args.dev_unlabeled) else []

    forbidden_q = (
        {norm_q(r["question"]) for r in dev_rows}
        | {norm_q(r["question"]) for r in dev200_rows}
        | {norm_q(r["question"]) for r in dev_u_rows}
    )
    forbidden_ids = {r["id"] for r in dev_rows} | {r["id"] for r in dev200_rows} | {r["id"] for r in dev_u_rows}
    v3_ids = {r["id"] for r in v3_rows}

    unused_by_fam = defaultdict(list)
    seen_q = set()
    for r in train_rows:
        nq = norm_q(r["question"])
        if nq in forbidden_q or r["id"] in forbidden_ids or nq in seen_q:
            continue
        seen_q.add(nq)
        if r["id"] not in v3_ids:
            unused_by_fam[r["family"]].append(r)

    # 1,200 targeted prompts: strong d1-d2 shift for scheduling/seating + bigger series/direction anchors
    plan = {
        "scheduling": (260, {1: 1.6, 2: 1.6, 3: 0.4}),
        "seating":    (260, {1: 1.6, 2: 1.6, 3: 0.4}),
        "coding":     (200, {1: 1.0, 2: 1.3, 3: 0.8}),
        "calendar":   (180, {1: 1.0, 2: 1.3, 3: 0.9}),
        "blood":      (40,  {1: 0.1, 2: 1.0, 3: 1.8}),
        "arith":      (40,  {1: 0.3, 2: 1.2, 3: 1.4}),
        "series":     (50,  {1: 0.4, 2: 1.0, 3: 1.5}),
        "direction":  (50,  {1: 0.4, 2: 1.0, 3: 1.2}),
    }

    selected = []
    for fam, (k, dw) in plan.items():
        picks = sample_stratified(unused_by_fam[fam], k, rng, dw)
        for r in picks:
            selected.append({
                "id": r["id"],
                "family": r["family"],
                "difficulty": r.get("difficulty", 2),
                "answer_type": r["answer_type"],
                "question": r["question"],
                "answer": str(r["answer"]),
                "source": "train_unused_rl",
            })

    # 80 nested blood + 40 fraction/rate arith (fresh seeds vs v4)
    selected.extend(make_nested_of_blood(80, forbidden_q | seen_q, seed=6061))
    selected.extend(make_work_rate_arith(40, forbidden_q | seen_q | {norm_q(x["question"]) for x in selected}, seed=7071))

    final_rows = []
    final_seen = set()
    for r in selected:
        nq = norm_q(r["question"])
        assert nq not in forbidden_q, f"DEV LEAKAGE: {r['id']}"
        assert nq not in final_seen, f"DUPLICATE: {r['id']}"
        assert r["id"] not in v3_ids, f"V3 OVERLAP: {r['id']}"
        final_seen.add(nq)
        final_rows.append(r)

    rng.shuffle(final_rows)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_fam = Counter(r["family"] for r in final_rows)
    by_src = Counter(r["source"] for r in final_rows)
    by_fam_d = Counter(f"{r['family']}:d{r['difficulty']}" for r in final_rows)
    report = {
        "out_file": args.out,
        "seed": args.seed,
        "total_prompts": len(final_rows),
        "dev_overlap": 0,
        "overlap_with_train_v3_ids": 0,
        "counts_by_family": dict(sorted(by_fam.items())),
        "counts_by_source": dict(sorted(by_src.items())),
        "counts_by_family_difficulty": dict(sorted(by_fam_d.items())),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.report_json)), exist_ok=True)
    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Built {args.out}: {len(final_rows)} unique zero-leakage RL prompts (v3 overlap: 0)")
    print("By family:", dict(sorted(by_fam.items())))
    print("Scheduling diffs:", {k: v for k, v in sorted(by_fam_d.items()) if k.startswith("scheduling:")})
    print("Seating diffs:", {k: v for k, v in sorted(by_fam_d.items()) if k.startswith("seating:")})


if __name__ == "__main__":
    main()

"""Build balanced, high-coverage, dev-leakage-free v3 SFT training mix (20,000 examples).

Targets the exact v2 audit findings:
  - Preserves & strengthens blood (3,400: 2,400 train.jsonl + 1,000 verified 3-5 hop synth blood)
  - Preserves & strengthens arith (2,400 train.jsonl)
  - Dramatically scales the 6 underrepresented families where v2 had 0.288-0.640 acc and all 21 empty answers:
      calendar (2,400), coding (2,400), scheduling (2,400), seating (2,400), series (2,200), direction (2,000)
  - Adds strict concise ANSWER: formatting examples (400 from unused train.jsonl rows across all 8 families)
  - Zero overlap with data/dev.jsonl, dev200.jsonl, and data/dev_unlabeled.jsonl (asserted).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_v2_dataset import (  # noqa: E402
    clean_strict_solution,
    generate_synthetic_blood,
    load_jsonl,
    norm_q,
    sample_stratified,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--dev", default="data/dev.jsonl")
    ap.add_argument("--dev200", default="dev200.jsonl")
    ap.add_argument("--dev-unlabeled", default="data/dev_unlabeled.jsonl")
    ap.add_argument("--out", default="data/train_v3.jsonl")
    ap.add_argument("--report-json", default="reports/train_v3_mix_report.json")
    ap.add_argument("--report-md", default="reports/train_v3_mix_report.md")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    train_rows = load_jsonl(args.train)
    dev_rows = load_jsonl(args.dev)
    dev200_rows = load_jsonl(args.dev200) if os.path.exists(args.dev200) else []
    dev_u_rows = load_jsonl(args.dev_unlabeled) if os.path.exists(args.dev_unlabeled) else []

    forbidden_q = (
        {norm_q(r["question"]) for r in dev_rows}
        | {norm_q(r["question"]) for r in dev200_rows}
        | {norm_q(r["question"]) for r in dev_u_rows}
    )
    forbidden_ids = (
        {r["id"] for r in dev_rows}
        | {r["id"] for r in dev200_rows}
        | {r["id"] for r in dev_u_rows}
    )

    clean_by_fam = defaultdict(list)
    seen_q = set()
    dup_dropped = 0
    leak_dropped = 0
    for r in train_rows:
        nq = norm_q(r["question"])
        if nq in forbidden_q or r["id"] in forbidden_ids:
            leak_dropped += 1
            continue
        if nq in seen_q:
            dup_dropped += 1
            continue
        seen_q.add(nq)
        clean_by_fam[r["family"]].append(r)

    # Balanced 20,000-row mix: 18,600 real + 1,000 synth multi-hop blood + 400 format_strict
    targets = {
        "blood":      (2400, {1: 0.5, 2: 1.0, 3: 1.3}),
        "arith":      (2400, {1: 0.8, 2: 1.0, 3: 1.2}),
        "calendar":   (2400, {1: 0.8, 2: 1.0, 3: 1.3}),
        "coding":     (2400, {1: 0.8, 2: 1.0, 3: 1.3}),
        "scheduling": (2400, {1: 0.8, 2: 1.0, 3: 1.3}),
        "seating":    (2400, {1: 0.8, 2: 1.0, 3: 1.3}),
        "series":     (2200, {1: 0.7, 2: 0.9, 3: 1.5}),
        "direction":  (2000, {1: 0.6, 2: 1.0, 3: 1.2}),
    }

    selected = []
    used_train_ids = set()
    for fam, (k, dw) in targets.items():
        picks = sample_stratified(clean_by_fam[fam], k, rng, dw)
        for r in picks:
            used_train_ids.add(r["id"])
            item = dict(r)
            item["source"] = "train_jsonl"
            selected.append(item)

    # 1,000 verified synthetic multi-hop blood puzzles (fresh seed for diversity vs v2)
    synth_blood = generate_synthetic_blood(1000, forbidden_q | seen_q, seed=3037)
    selected.extend(synth_blood)

    # 400 strict concise formatting examples across all 8 families (50 each from unused train rows)
    fmt_items = []
    for fam in sorted(targets.keys()):
        unused = [r for r in clean_by_fam[fam] if r["id"] not in used_train_ids]
        picks = sample_stratified(unused, 50, rng, {1: 0.6, 2: 1.0, 3: 1.3})
        for r in picks:
            used_train_ids.add(r["id"])
            ans = str(r["answer"]).strip()
            sol = clean_strict_solution(r)
            if "\n" in ans or len(ans) > 64 or not sol.endswith(f"ANSWER: {ans}"):
                continue
            item = dict(r)
            item["solution"] = sol
            item["source"] = "format_strict"
            fmt_items.append(item)
    selected.extend(fmt_items)

    # Final strict dedup + zero-leakage assertions
    final_rows = []
    final_seen_q = set()
    for r in selected:
        nq = norm_q(r["question"])
        assert nq not in forbidden_q, f"DEV LEAKAGE DETECTED for {r['id']}"
        assert nq not in final_seen_q, f"DUPLICATE DETECTED for {r['id']}"
        assert "ANSWER:" in r["solution"], f"MISSING ANSWER LINE for {r['id']}"
        final_seen_q.add(nq)
        final_rows.append(r)

    rng.shuffle(final_rows)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_source = Counter(r["source"] for r in final_rows)
    by_family = Counter(r["family"] for r in final_rows)
    by_source_fam = Counter(f"{r['source']}:{r['family']}" for r in final_rows)
    by_fam_diff = Counter(f"{r['family']}:d{r.get('difficulty')}" for r in final_rows)
    synth_hops = Counter(r.get("hops") for r in synth_blood)
    blood_ans_dist = Counter(r["answer"] for r in final_rows if r["family"] == "blood")

    report = {
        "out_file": args.out,
        "seed": args.seed,
        "total_examples": len(final_rows),
        "train_raw_count": len(train_rows),
        "dev_count": len(dev_rows),
        "dev200_count": len(dev200_rows),
        "dev_unlabeled_count": len(dev_u_rows),
        "duplicates_dropped_from_train": dup_dropped,
        "dev_leakage_dropped_from_train": leak_dropped,
        "dev_question_overlap_after_build": 0,
        "unique_questions_final": len(final_seen_q),
        "counts_by_source": dict(by_source.most_common()),
        "counts_by_family": dict(by_family.most_common()),
        "counts_by_source_family": dict(sorted(by_source_fam.items())),
        "counts_by_family_difficulty": dict(sorted(by_fam_diff.items())),
        "synth_blood_hops": {str(k): v for k, v in sorted(synth_hops.items())},
        "blood_answer_distribution": dict(blood_ans_dist.most_common()),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.report_json)), exist_ok=True)
    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    md = [
        "# `train_v3.jsonl` Mix & Leakage Report",
        "",
        f"- **Output File**: `{args.out}`",
        f"- **Total Examples**: `{len(final_rows)}` (all unique questions)",
        f"- **Seed**: `{args.seed}`",
        f"- **Duplicates Dropped (source train)**: `{dup_dropped}`",
        f"- **Dev Leakage Dropped**: `{leak_dropped}`",
        f"- **Final Overlap with `data/dev.jsonl`, `dev200.jsonl`, & `data/dev_unlabeled.jsonl`**: `0` (asserted)",
        "",
        "## Counts by Source",
        "",
        "| Source | Count | Share |",
        "|---|---:|---:|",
    ]
    for k, v in by_source.most_common():
        md.append(f"| `{k}` | {v} | `{v/len(final_rows)*100:.1f}%` |")

    md += ["", "## Counts by Family", "", "| Family | Count | Share |", "|---|---:|---:|"]
    for k, v in by_family.most_common():
        md.append(f"| `{k}` | {v} | `{v/len(final_rows)*100:.1f}%` |")

    md += ["", "## Counts by Source × Family", "", "| Source × Family | Count |", "|---|---:|"]
    for k, v in sorted(by_source_fam.items()):
        md.append(f"| `{k}` | {v} |")

    md += ["", "## Synthetic Multi-Hop Blood Hops", "", "| Hops | Count |", "|---:|---:|"]
    for k, v in sorted(synth_hops.items()):
        md.append(f"| {k} | {v} |")

    md += ["", "## Blood Answer Label Distribution (all blood sources)", "", "| Relation | Count |", "|---|---:|"]
    for k, v in blood_ans_dist.most_common():
        md.append(f"| `{k}` | {v} |")

    with open(args.report_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"Built {args.out}: {len(final_rows)} unique, zero-leakage examples")
    print("By source:", dict(by_source))
    print("By family:", dict(sorted(by_family.items())))
    print("Synth hops:", dict(sorted(synth_hops.items())))


if __name__ == "__main__":
    main()

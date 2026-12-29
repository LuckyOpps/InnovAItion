"""Build targeted, zero-leakage RL/GRPO prompt set (data/train_v4_rl.jsonl).

Strategy:
  - Prefer UNUSED rows from data/train.jsonl (not present in data/train_v3.jsonl) so sft_v3 has
    genuine reward variance (mixed correct/wrong rollouts) instead of memorized 4/4 passes.
  - Heavily weight the 4 weakest families from full data/dev.jsonl:
      scheduling (0.336), coding (0.480), seating (0.512), calendar (0.544)
  - Add harder nested multi-hop blood ("the X of the Y of my Z's W") and explicit fraction/rate
    arith problems (pipes/tanks, work-rate, averages, ratios) plus small direction/series anchors.
  - Strictly assert ZERO overlap with data/dev.jsonl, dev200.jsonl, and data/dev_unlabeled.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_v2_dataset import (  # noqa: E402
    ALLOWED_RELATIONS,
    CONSTRAINTS,
    FamilyGraph,
    load_jsonl,
    norm_q,
    sample_chain,
    sample_stratified,
)


def make_nested_of_blood(n_target: int, forbidden_q: set[str], seed: int = 4049) -> list[dict]:
    """Generate nested 'the X of the Y of my Z's W' pointing puzzles targeting unseen-blood-1 phrasing."""
    rng = random.Random(seed)
    items = []
    seen = set(forbidden_q)
    hard_targets = [
        "mother-in-law", "father-in-law", "son-in-law", "daughter-in-law",
        "brother-in-law", "sister-in-law", "grandfather", "grandmother",
        "grandson", "granddaughter", "uncle", "aunt", "nephew", "niece", "cousin",
    ]
    attempts = 0
    while len(items) < n_target and attempts < n_target * 60:
        attempts += 1
        g = FamilyGraph(rng)
        target = rng.choice(hard_targets)
        min_h, max_h = (3, 4) if rng.random() < 0.8 else (4, 5)
        chain = sample_chain(g, rng, min_h, max_h, target)
        if not chain:
            continue
        start, end, path, rels = chain
        noun = "man" if g.gender[end] == "M" else "woman"
        pron = "He" if g.gender[end] == "M" else "She"
        poss = "his" if g.gender[start] == "M" else "her"
        # Nested "the <r_k> of the <r_{k-1}> of ... my <r_0>'s <r_1>" phrasing!
        if len(rels) == 3:
            phrase = f"the {rels[2]} of the {rels[1]} of my {rels[0]}"
            if rng.random() < 0.5:
                phrase = f"the {rels[2]} of my {rels[0]}'s {rels[1]}"
        elif len(rels) == 4:
            if rng.random() < 0.6:
                phrase = f"the {rels[3]} of the {rels[2]} of my {rels[0]}'s {rels[1]}"
            else:
                phrase = f"the {rels[3]} of the {rels[2]} of the {rels[1]} of my {rels[0]}"
        else:
            phrase = f"the {rels[-1]} of the {rels[-2]} of my " + "'s ".join(rels[:-2])
        scene = rng.choice([
            (f'Pointing to a {noun} at a bookstore, {start} told {poss} friend, "{pron} is {phrase}."', f"the {noun} at the bookstore"),
            (f'Introducing a {noun} at a dinner, {start} said to {poss} colleague, "{pron} is {phrase}."', f"the {noun} at the dinner"),
            (f'Pointing to a {noun} in a photo, {start} remarked, "{pron} is {phrase}."', f"the {noun} in the photo"),
        ])
        intro, ref = scene
        if rng.random() < 0.35:
            inv = g.relation(start, end)
            if not inv:
                continue
            gword = "male" if g.gender[start] == "M" else "female"
            q = (
                f"{intro} {start} is {gword}. {CONSTRAINTS} "
                f'How is {start} related to {ref}? Complete the sentence "{start} is {ref}\'s ____." '
                f"Choose one word from: {ALLOWED_RELATIONS}. Answer with just the word."
            )
            ans = inv
        else:
            q = (
                f"{intro} {CONSTRAINTS} "
                f'How is {ref} related to {start}? Complete the sentence "{ref.capitalize()} is {start}\'s ____." '
                f"Choose one word from: {ALLOWED_RELATIONS}. Answer with just the word."
            )
            ans = target
        nq = norm_q(q)
        if nq in seen:
            continue
        seen.add(nq)
        hid = hashlib.sha1(nq.encode("utf-8")).hexdigest()[:12]
        items.append({
            "id": f"rl_blood_nested-{hid}",
            "family": "blood",
            "difficulty": 3 if len(rels) >= 4 else 2,
            "answer_type": "word",
            "question": q,
            "answer": ans,
            "source": "synth_blood_nested_rl",
        })
    return items


def make_work_rate_arith(n_target: int, forbidden_q: set[str], seed: int = 5051) -> list[dict]:
    """Generate clean exact-integer/decimal pipe, work-rate, and fraction arithmetic RL prompts."""
    rng = random.Random(seed)
    items = []
    seen = set(forbidden_q)
    attempts = 0
    while len(items) < n_target and attempts < n_target * 40:
        attempts += 1
        kind = rng.choice(["pipes_partial", "work_leave", "fraction_rem"])
        if kind == "pipes_partial":
            # Pick clean exact integer total time
            a = rng.choice([6, 8, 9, 10, 12, 15, 16, 18, 20, 24, 30])
            b = rng.choice([12, 15, 18, 20, 24, 30, 36, 40, 45, 48, 60])
            if a == b:
                continue
            t1 = rng.randint(1, min(a, b) - 1)
            # Fraction done in t1 hours = t1*(a+b)/(a*b); remaining = 1 - done; B finishes in rem * b
            rem_num = a * b - t1 * (a + b)
            if rem_num <= 0:
                continue
            # Require rem_num % a == 0 for clean integer answer
            if (rem_num % a) != 0:
                continue
            t2 = rem_num // a
            total = t1 + t2
            q = (
                f"A tank can be filled by Pipe A in {a} hours and by Pipe B in {b} hours. "
                f"Both pipes are opened together for {t1} hours, and then Pipe A is closed. "
                f"How many total hours does it take to fill the entire tank? Answer with just the integer."
            )
            ans = str(total)
            atype = "integer"
        elif kind == "work_leave":
            a = rng.choice([10, 12, 15, 18, 20, 24, 30])
            b = rng.choice([15, 20, 24, 30, 36, 40, 45, 60])
            if a == b:
                continue
            t1 = rng.randint(2, min(a, b) // 2 + 2)
            rem_num = a * b - t1 * (a + b)
            if rem_num <= 0 or (rem_num % b) != 0:
                continue
            t_rem = rem_num // b
            q = (
                f"Arjun can finish a project in {a} days and Meera can finish the same project in {b} days. "
                f"They work together for {t1} days, after which Meera leaves. "
                f"How many more days does Arjun need to finish the remaining work alone? Answer with just the integer."
            )
            ans = str(t_rem)
            atype = "integer"
        else:
            # Exact fraction division word problem
            denom = rng.choice([3, 4, 5, 6, 8])
            rate_denom = denom * rng.choice([2, 3, 4, 5, 6])
            ans_val = rate_denom // denom
            q = (
                f"After completing a fraction of a task, 1/{denom} of the task remains. "
                f"If a machine completes 1/{rate_denom} of the entire task per hour, "
                f"how many hours will it take to finish the remaining 1/{denom}? Answer with just the integer."
            )
            ans = str(ans_val)
            atype = "integer"
        nq = norm_q(q)
        if nq in seen:
            continue
        seen.add(nq)
        hid = hashlib.sha1(nq.encode("utf-8")).hexdigest()[:12]
        items.append({
            "id": f"rl_arith_rate-{hid}",
            "family": "arith",
            "difficulty": 2 if kind == "fraction_rem" else 3,
            "answer_type": atype,
            "question": q,
            "answer": ans,
            "source": "synth_arith_rate_rl",
        })
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--train-v3", default="data/train_v3.jsonl")
    ap.add_argument("--dev", default="data/dev.jsonl")
    ap.add_argument("--dev200", default="dev200.jsonl")
    ap.add_argument("--dev-unlabeled", default="data/dev_unlabeled.jsonl")
    ap.add_argument("--out", default="data/train_v4_rl.jsonl")
    ap.add_argument("--report-json", default="reports/train_v4_rl_report.json")
    ap.add_argument("--seed", type=int, default=404)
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

    # Prefer UNUSED train.jsonl rows for real reward variance!
    unused_by_fam = defaultdict(list)
    seen_q = set()
    for r in train_rows:
        nq = norm_q(r["question"])
        if nq in forbidden_q or r["id"] in forbidden_ids or nq in seen_q:
            continue
        seen_q.add(nq)
        if r["id"] not in v3_ids:
            unused_by_fam[r["family"]].append(r)

    # Mix: 1,200 targeted RL prompts
    plan = {
        "scheduling": (280, {1: 1.0, 2: 1.3, 3: 1.2}),
        "coding":     (220, {1: 0.9, 2: 1.2, 3: 1.2}),
        "seating":    (220, {1: 0.9, 2: 1.2, 3: 1.2}),
        "calendar":   (180, {1: 0.8, 2: 1.2, 3: 1.3}),
        "blood":      (60,  {1: 0.2, 2: 1.0, 3: 1.8}),
        "arith":      (60,  {1: 0.4, 2: 1.2, 3: 1.4}),
        "direction":  (30,  {1: 0.5, 2: 1.0, 3: 1.2}),
        "series":     (30,  {1: 0.4, 2: 0.8, 3: 1.5}),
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

    # Add 80 harder nested multi-hop blood + 40 fraction/rate arith
    selected.extend(make_nested_of_blood(80, forbidden_q | seen_q, seed=4049))
    selected.extend(make_work_rate_arith(40, forbidden_q | seen_q | {norm_q(x["question"]) for x in selected}, seed=5051))

    # Strict dedup + zero-leakage assertion
    final_rows = []
    final_seen = set()
    for r in selected:
        nq = norm_q(r["question"])
        assert nq not in forbidden_q, f"DEV LEAKAGE: {r['id']}"
        assert nq not in final_seen, f"DUPLICATE: {r['id']}"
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
        "overlap_with_train_v3_ids": sum(1 for r in final_rows if r["id"] in v3_ids),
        "counts_by_family": dict(sorted(by_fam.items())),
        "counts_by_source": dict(sorted(by_src.items())),
        "counts_by_family_difficulty": dict(sorted(by_fam_d.items())),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.report_json)), exist_ok=True)
    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Built {args.out}: {len(final_rows)} unique zero-leakage RL prompts (v3 overlap: {report['overlap_with_train_v3_ids']})")
    print("By family:", dict(sorted(by_fam.items())))
    print("By source:", dict(sorted(by_src.items())))


if __name__ == "__main__":
    main()

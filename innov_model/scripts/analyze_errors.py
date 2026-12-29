"""Diagnose empty answers, formatting misses, truncation, and blood-relation error categories."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import normalize_answer, extract_answer, score, load_predictions  # noqa: E402

# Generation offset relative to ego (self = 0, parent = +1, child = -1)
GEN = {
    "grandfather": 2, "grandmother": 2,
    "father": 1, "mother": 1, "uncle": 1, "aunt": 1,
    "father-in-law": 1, "mother-in-law": 1,
    "brother": 0, "sister": 0, "husband": 0, "wife": 0,
    "cousin": 0, "brother-in-law": 0, "sister-in-law": 0,
    "son": -1, "daughter": -1, "nephew": -1, "niece": -1,
    "son-in-law": -1, "daughter-in-law": -1,
    "grandson": -2, "granddaughter": -2,
}

GENDER = {
    "grandfather": "M", "father": "M", "uncle": "M", "father-in-law": "M",
    "brother": "M", "husband": "M", "brother-in-law": "M",
    "son": "M", "nephew": "M", "son-in-law": "M", "grandson": "M",
    "grandmother": "F", "mother": "F", "aunt": "F", "mother-in-law": "F",
    "sister": "F", "wife": "F", "sister-in-law": "F",
    "daughter": "F", "niece": "F", "daughter-in-law": "F", "granddaughter": "F",
    "cousin": "U",
}

INVERSE_PAIRS = {
    frozenset(("father", "son")), frozenset(("father", "daughter")),
    frozenset(("mother", "son")), frozenset(("mother", "daughter")),
    frozenset(("grandfather", "grandson")), frozenset(("grandfather", "granddaughter")),
    frozenset(("grandmother", "grandson")), frozenset(("grandmother", "granddaughter")),
    frozenset(("uncle", "nephew")), frozenset(("uncle", "niece")),
    frozenset(("aunt", "nephew")), frozenset(("aunt", "niece")),
    frozenset(("father-in-law", "son-in-law")), frozenset(("father-in-law", "daughter-in-law")),
    frozenset(("mother-in-law", "son-in-law")), frozenset(("mother-in-law", "daughter-in-law")),
}

IN_LAW = {
    "father-in-law", "mother-in-law", "son-in-law", "daughter-in-law",
    "brother-in-law", "sister-in-law",
}


def detect_side(text: str) -> str:
    t = text.lower()
    has_mat = any(k in t for k in ("maternal", "mother's side", "mother's brother", "mother's sister", "mother's father", "mother's mother", "wife's"))
    has_pat = any(k in t for k in ("paternal", "father's side", "father's brother", "father's sister", "father's father", "father's mother", "husband's"))
    if has_mat and not has_pat:
        return "maternal"
    if has_pat and not has_mat:
        return "paternal"
    if has_mat and has_pat:
        return "both"
    return "unspecified"


def detect_side_swap(solution_gold: str, gen_text: str) -> bool:
    """Detect if gold solution frames the relation via one parental/spousal side while gen uses the opposite."""
    g = solution_gold.lower()
    p = gen_text.lower()
    swaps = [
        ("mother's", "father's"),
        ("father's", "mother's"),
        ("wife's", "husband's"),
        ("husband's", "wife's"),
        ("maternal", "paternal"),
        ("paternal", "maternal"),
    ]
    for a, b in swaps:
        if a in g and b not in g and b in p and a not in p:
            return True
    return False


def categorize_blood_error(gold: str, pred_norm: str, raw_pred: str, n_tokens: int,
                           gen_text: str, gold_solution: str) -> str:
    if n_tokens >= 1024 and not raw_pred.strip():
        return "truncation_empty"
    if not raw_pred.strip():
        if re.search(r"\b" + re.escape(gold) + r"\b", gen_text, re.I):
            return "format_miss_has_gold"
        return "format_miss_no_answer_line"
    if pred_norm == "" or pred_norm not in GEN:
        if raw_pred.strip().lower().startswith(gold):
            return "format_miss_extra_text"
        return "invalid_vocab_or_format"
    if n_tokens >= 1024:
        return "truncation_wrong"
    if detect_side_swap(gold_solution, gen_text):
        return "maternal_paternal_or_spouse_side_swap"
    if frozenset((gold, pred_norm)) in INVERSE_PAIRS:
        return "inverse_direction_swap"
    if GEN[gold] != GEN[pred_norm]:
        return "generation_flip"
    # Same generation below
    if (gold in IN_LAW) != (pred_norm in IN_LAW):
        return "inlaw_vs_blood_swap"
    if GENDER[gold] != "U" and GENDER[pred_norm] != "U" and GENDER[gold] != GENDER[pred_norm]:
        if gold.replace("-in-law", "") != pred_norm.replace("-in-law", ""):
            return "same_gen_gender_and_rel_swap"
        return "gender_flip"
    if {gold, pred_norm} in ({"brother", "sister"}, {"husband", "wife"},
                            {"brother-in-law", "sister-in-law"}):
        return "gender_flip"
    if gold == "cousin" or pred_norm == "cousin":
        return "cousin_vs_sibling_or_inlaw"
    if {gold, pred_norm} in ({"uncle", "aunt"}, {"nephew", "niece"}):
        return "gender_flip"
    if {gold, pred_norm} & {"uncle", "aunt"} and {gold, pred_norm} & {"father", "mother"}:
        return "collateral_vs_direct"
    if {gold, pred_norm} & {"nephew", "niece"} and {gold, pred_norm} & {"son", "daughter"}:
        return "collateral_vs_direct"
    return "same_gen_other_swap"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--gens", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--label", default="run")
    args = ap.parse_args()

    labels = [json.loads(l) for l in open(args.labels, encoding="utf-8") if l.strip()]
    preds = load_predictions(args.preds)
    gens = {r["id"]: r for r in (json.loads(l) for l in open(args.gens, encoding="utf-8") if l.strip())}

    obj, split_acc, per = score(preds, labels)

    # Empty answers across ALL families
    empty_rows = []
    for lab in labels:
        raw = preds.get(lab["id"], "")
        if not raw.strip():
            g = gens.get(lab["id"], {"n_tokens": -1, "text": ""})
            txt = g["text"]
            n_tok = g["n_tokens"]
            lines = [ln.strip() for ln in txt.splitlines() if len(ln.strip()) >= 20]
            max_rep = max(Counter(lines).values()) if lines else 0
            cause = "truncation_cap_1024" if n_tok >= 1024 else ("loop_stopped" if max_rep >= 4 else "missing_ANSWER_line")
            empty_rows.append({
                "id": lab["id"],
                "family": lab["family"],
                "difficulty": lab.get("difficulty"),
                "gold": lab["answer"],
                "n_tokens": n_tok,
                "max_line_repeat": max_rep,
                "cause": cause,
                "has_answer_keyword": "answer:" in txt.lower(),
                "has_gold_in_text": normalize_answer(lab["answer"], lab["answer_type"]).lower() in txt.lower(),
                "text_tail": txt[-280:],
            })

    # Blood errors
    blood_errors = []
    cat_counts = Counter()
    pair_counts = Counter()
    diff_stats = defaultdict(lambda: [0, 0])
    side_swap_flag_counts = Counter()
    trunc_count = 0
    gen_flip_any = 0

    for lab in labels:
        if lab["family"] != "blood":
            continue
        diff = lab.get("difficulty", -1)
        diff_stats[diff][1] += 1
        raw = preds.get(lab["id"], "")
        p_norm = normalize_answer(raw, lab["answer_type"])
        g_norm = normalize_answer(lab["answer"], lab["answer_type"])
        if p_norm != "" and p_norm == g_norm:
            diff_stats[diff][0] += 1
            continue
        g = gens.get(lab["id"], {"n_tokens": -1, "text": ""})
        cat = categorize_blood_error(g_norm, p_norm, raw, g["n_tokens"], g["text"], lab.get("solution", ""))
        cat_counts[cat] += 1
        pair_counts[f"{g_norm} -> {p_norm or '<EMPTY>'}"] += 1

        side_swap = detect_side_swap(lab.get("solution", ""), g["text"])
        if side_swap:
            side_swap_flag_counts["side_swap_in_reasoning"] += 1
        if g["n_tokens"] >= 1024:
            trunc_count += 1
        if p_norm in GEN and g_norm in GEN and GEN[p_norm] != GEN[g_norm]:
            gen_flip_any += 1

        blood_errors.append({
            "id": lab["id"],
            "difficulty": diff,
            "gold": g_norm,
            "pred_raw": raw,
            "pred_norm": p_norm,
            "n_tokens": g["n_tokens"],
            "category": cat,
            "side_swap_signal": side_swap,
            "gen_delta": (GEN[p_norm] - GEN[g_norm]) if (p_norm in GEN and g_norm in GEN) else None,
            "gold_side": detect_side(lab.get("solution", "")),
            "pred_side": detect_side(g["text"]),
            "has_answer_line": "answer:" in g["text"].lower(),
            "text_tail": g["text"][-220:],
            "question": lab["question"],
        })

    # Arith error summary
    arith_cats = Counter()
    arith_diff = defaultdict(lambda: [0, 0])
    for lab in labels:
        if lab["family"] != "arith":
            continue
        diff = lab.get("difficulty", -1)
        arith_diff[diff][1] += 1
        raw = preds.get(lab["id"], "")
        p_norm = normalize_answer(raw, lab["answer_type"])
        g_norm = normalize_answer(lab["answer"], lab["answer_type"])
        if p_norm != "" and p_norm == g_norm:
            arith_diff[diff][0] += 1
        else:
            g = gens.get(lab["id"], {"n_tokens": -1, "text": ""})
            if not raw.strip():
                arith_cats["empty_answer"] += 1
            elif g["n_tokens"] >= 1024:
                arith_cats["truncated"] += 1
            elif p_norm == "":
                arith_cats["unparseable_format"] += 1
            else:
                arith_cats["wrong_value"] += 1

    # Also summarize all families if present
    family_summary = {}
    for s, fams in per.items():
        for fam, (c, t) in sorted(fams.items()):
            family_summary[f"{s}:{fam}"] = {"correct": c, "total": t, "acc": round(c / t, 4)}

    report = {
        "label": args.label,
        "objective": round(obj, 4),
        "split_acc": {k: round(v, 4) for k, v in split_acc.items()},
        "family_summary": family_summary,
        "n_total": len(labels),
        "n_empty_answers": len(empty_rows),
        "empty_answers": empty_rows,
        "blood_total": sum(t for _, t in diff_stats.values()),
        "blood_correct": sum(c for c, _ in diff_stats.values()),
        "blood_errors_total": len(blood_errors),
        "blood_by_difficulty": {str(k): {"correct": v[0], "total": v[1], "acc": round(v[0] / v[1], 4)} for k, v in sorted(diff_stats.items())},
        "blood_error_categories": dict(cat_counts.most_common()),
        "blood_secondary_signals": {
            "any_generation_delta_nonzero": gen_flip_any,
            "any_maternal_paternal_or_spouse_side_swap": side_swap_flag_counts["side_swap_in_reasoning"],
            "truncated_at_1024": trunc_count,
        },
        "blood_top_confusions": dict(pair_counts.most_common(25)),
        "arith_by_difficulty": {str(k): {"correct": v[0], "total": v[1], "acc": round(v[0] / v[1], 4)} for k, v in sorted(arith_diff.items())},
        "arith_error_summary": dict(arith_cats.most_common()),
        "blood_errors": blood_errors,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # Markdown report
    lines = [
        f"# Error Analysis: `{args.label}`",
        "",
        f"- **Objective**: `{obj:.4f}`",
        f"- **Total Puzzles**: `{len(labels)}`",
        f"- **Empty Answers**: `{len(empty_rows)}`",
        "",
        "## Per-Family Accuracy",
        "",
        "| Family | Correct | Total | Accuracy |",
        "|---|---:|---:|---:|",
    ]
    for k, v in sorted(family_summary.items()):
        lines.append(f"| `{k}` | {v['correct']} | {v['total']} | `{v['acc']:.3f}` |")

    lines += [
        "",
        f"## Empty Answers ({len(empty_rows)})",
        "",
        "| ID | Family | Diff | Gold | Tokens | Max Line Rep | Cause | Gold in Text |",
        "|---|---|---:|---|---:|---:|---|---|",
    ]
    for e in empty_rows:
        lines.append(
            f"| `{e['id']}` | `{e['family']}` | {e['difficulty']} | `{e['gold']}` | {e['n_tokens']} | "
            f"{e['max_line_repeat']} | `{e['cause']}` | {e['has_gold_in_text']} |"
        )
    if empty_rows:
        lines += ["", "### Empty Answer Tails", ""]
        for e in empty_rows:
            tail = e["text_tail"].replace("\n", "\\n")
            lines.append(f"- **`{e['id']}`** ({e['family']}, d={e['difficulty']}, gold=`{e['gold']}`, cause=`{e['cause']}`): `{tail}`")

    lines += [
        "",
        f"## Blood-Relation Errors ({len(blood_errors)} / {report['blood_total']})",
        "",
        "### By Difficulty",
        "",
        "| Difficulty | Correct | Total | Accuracy |",
        "|---:|---:|---:|---:|",
    ]
    for d, st in sorted(report["blood_by_difficulty"].items()):
        lines.append(f"| {d} | {st['correct']} | {st['total']} | `{st['acc']:.3f}` |")

    lines += [
        "",
        "### Primary Error Categories",
        "",
        "| Category | Count | Share of Blood Errors |",
        "|---|---:|---:|",
    ]
    denom = max(1, len(blood_errors))
    for cat, cnt in cat_counts.most_common():
        lines.append(f"| `{cat}` | {cnt} | `{cnt/denom*100:.1f}%` |")

    lines += [
        "",
        "### Overlapping Secondary Signals (all blood errors)",
        "",
        f"- **Any generation delta != 0** (predicted relation at wrong generation): `{gen_flip_any}` / `{len(blood_errors)}`",
        f"- **Maternal/paternal or wife/husband side-swap in reasoning**: `{side_swap_flag_counts['side_swap_in_reasoning']}` / `{len(blood_errors)}`",
        f"- **Truncated at 1,024 tokens**: `{trunc_count}` / `{len(blood_errors)}`",
        "",
        "### Top Confusion Pairs (`gold -> pred`)",
        "",
        "| Confusion Pair | Count |",
        "|---|---:|",
    ]
    for pair, cnt in pair_counts.most_common(20):
        lines.append(f"| `{pair}` | {cnt} |")

    lines += [
        "",
        "### Full Blood-Relation Error List",
        "",
        "| ID | Diff | Gold | Pred | Tokens | Category | Side Swap |",
        "|---|---:|---|---|---:|---|---|",
    ]
    for b in blood_errors:
        lines.append(
            f"| `{b['id']}` | {b['difficulty']} | `{b['gold']}` | `{b['pred_norm'] or b['pred_raw'] or '<EMPTY>'}` | "
            f"{b['n_tokens']} | `{b['category']}` | {b['side_swap_signal']} |"
        )

    lines += [
        "",
        "## Arithmetic Error Summary",
        "",
        "| Difficulty | Correct | Total | Accuracy |",
        "|---:|---:|---:|---:|",
    ]
    for d, st in sorted(report["arith_by_difficulty"].items()):
        lines.append(f"| {d} | {st['correct']} | {st['total']} | `{st['acc']:.3f}` |")
    if arith_cats:
        lines += ["", "| Error Type | Count |", "|---|---:|"]
        for k, v in arith_cats.most_common():
            lines.append(f"| `{k}` | {v} |")

    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Wrote {args.out_json} and {args.out_md}")
    print(f"Objective={obj:.4f} Empty={len(empty_rows)} Blood={report['blood_correct']}/{report['blood_total']}")
    print("Blood categories:", dict(cat_counts.most_common()))
    print("Secondary signals:", report["blood_secondary_signals"])
    print("Empty causes:", Counter(e["cause"] for e in empty_rows))


if __name__ == "__main__":
    main()

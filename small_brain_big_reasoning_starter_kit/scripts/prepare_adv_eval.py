"""Convert data/eval_advanced_puzzles.jsonl (schema: id, family, difficulty, prompt, answer) into:
  - data/eval_advanced_inputs.jsonl  ({"id": ..., "question": <prompt>})
  - data/eval_advanced_labels.jsonl  ({"id", "family", "difficulty", "answer_type", "answer"})
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter

FAMILY_ANSWER_TYPE = {
    "arith_3pipe": "decimal",
    "blood_nested": "word",
    "calendar_century": "day",
    "coding_2step": "sequence",
    "zebra_mini": "name",
}


def infer_answer_type(family: str, answer: str) -> str:
    if family in FAMILY_ANSWER_TYPE:
        return FAMILY_ANSWER_TYPE[family]
    s = str(answer).strip()
    if re.fullmatch(r"[+-]?\d+", s):
        return "integer"
    if re.fullmatch(r"[+-]?\d+\.\d+", s):
        return "decimal"
    if s.lower() in {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}:
        return "day"
    if re.fullmatch(r"\d{1,2}:\d{2}", s):
        return "time"
    return "word"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/eval_advanced_puzzles.jsonl")
    ap.add_argument("--out-inputs", default="data/eval_advanced_inputs.jsonl")
    ap.add_argument("--out-labels", default="data/eval_advanced_labels.jsonl")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.src, encoding="utf-8-sig") if l.strip()]
    os.makedirs(os.path.dirname(os.path.abspath(args.out_inputs)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_labels)), exist_ok=True)

    inputs, labels = [], []
    for r in rows:
        q = str(r.get("question") or r.get("prompt") or "").strip()
        ans = str(r["answer"]).strip()
        fam = str(r["family"])
        atype = r.get("answer_type") or infer_answer_type(fam, ans)
        inputs.append({"id": r["id"], "question": q})
        labels.append({
            "id": r["id"],
            "family": fam,
            "difficulty": r.get("difficulty", 4),
            "answer_type": atype,
            "answer": ans,
        })

    with open(args.out_inputs, "w", encoding="utf-8") as f:
        for row in inputs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(args.out_labels, "w", encoding="utf-8") as f:
        for row in labels:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Prepared {len(rows)} puzzles from {args.src}")
    print("  inputs :", args.out_inputs)
    print("  labels :", args.out_labels)
    print("  fams   :", dict(sorted(Counter(r["family"] for r in labels).items())))
    print("  atypes :", dict(sorted(Counter((r["family"], r["answer_type"]) for r in labels).items())))


if __name__ == "__main__":
    main()

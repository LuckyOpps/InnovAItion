"""Build a side-by-side ablation table across inference output directories."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import load_predictions, score  # noqa: E402


def summarize_run(out_dir: str, labels_path: str, label_name: str) -> dict | None:
    pred_path = os.path.join(out_dir, "predictions.csv")
    info_path = os.path.join(out_dir, "run_info.json")
    if not (os.path.exists(pred_path) and os.path.exists(info_path)):
        return None
    labels = [json.loads(l) for l in open(labels_path, encoding="utf-8-sig") if l.strip()]
    preds = load_predictions(pred_path)
    info = json.load(open(info_path, encoding="utf-8"))
    obj, split_acc, per = score(preds, labels)
    empty = sum(1 for lab in labels if not (preds.get(lab["id"], "") or "").strip())

    fams = {}
    for s, fam_map in per.items():
        for fam, (c, t) in sorted(fam_map.items()):
            fams[fam] = {"correct": c, "total": t, "acc": round(c / t, 4)}

    n_puz = max(1, int(info.get("n_puzzles", len(labels))))
    wall_s = float(info.get("wall_seconds", 0.0))
    proj_1000_min = (wall_s / n_puz) * 1000.0 / 60.0

    return {
        "name": label_name,
        "out_dir": out_dir,
        "labels": labels_path,
        "adapter": info.get("adapter"),
        "n_params": info.get("n_params"),
        "n_puzzles": n_puz,
        "objective": round(obj, 4),
        "families": fams,
        "empty_answers": empty,
        "mean_generated_tokens": round(float(info.get("mean_generated_tokens", 0.0)), 2),
        "wall_seconds": round(wall_s, 1),
        "projected_1000_minutes": round(proj_1000_min, 1),
        "gpu": (info.get("gpus") or ["unknown"])[0],
        "torch": info.get("torch"),
        "transformers": info.get("transformers"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="Specs of the form name:out_dir:labels_jsonl")
    ap.add_argument("--out-json", default="reports/ablation_table.json")
    ap.add_argument("--out-md", default="reports/ablation_table.md")
    args = ap.parse_args()

    rows = []
    for spec in args.runs:
        name, out_dir, labels_path = spec.split(":", 2)
        res = summarize_run(out_dir, labels_path, name)
        if res is not None:
            rows.append(res)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"runs": rows}, f, indent=2)

    all_fams = sorted({fam for r in rows for fam in r["families"]})
    # Separate dev200 vs full dev tables nicely
    md = [
        "# Side-by-Side Ablation Table",
        "",
        "## Summary Metrics",
        "",
        "| Run | Eval Set | Adapter | Params | Objective | `arith` | `blood` | Empty | Mean Tok | Wall (s) | Proj 1,000 (min) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        ad = f"`{r['adapter']}`" if r["adapter"] else "`None` (zero-shot)"
        ar = r["families"].get("arith")
        bl = r["families"].get("blood")
        ar_s = f"{ar['correct']}/{ar['total']} (`{ar['acc']:.3f}`)" if ar else "-"
        bl_s = f"{bl['correct']}/{bl['total']} (`{bl['acc']:.3f}`)" if bl else "-"
        md.append(
            f"| `{r['name']}` | `{r['labels']}` | {ad} | {r['n_params']:,} | **`{r['objective']:.4f}`** | "
            f"{ar_s} | {bl_s} | {r['empty_answers']} | {r['mean_generated_tokens']:.1f} | "
            f"{r['wall_seconds']:.1f} | `{r['projected_1000_minutes']:.1f}` |"
        )

    # Full per-family breakdown if any full dev run exists
    full_rows = [r for r in rows if len(r["families"]) > 2]
    if full_rows:
        md += [
            "",
            "## Full 8-Family Breakdown (`data/dev.jsonl`)",
            "",
            "| Family | " + " | ".join(f"`{r['name']}`" for r in full_rows) + " |",
            "|---|" + "|".join("---:" for _ in full_rows) + "|",
        ]
        for fam in all_fams:
            cells = []
            for r in full_rows:
                st = r["families"].get(fam)
                cells.append(f"{st['correct']}/{st['total']} (`{st['acc']:.3f}`)" if st else "-")
            md.append(f"| `{fam}` | " + " | ".join(cells) + " |")
        md.append(
            "| **Macro Objective** | "
            + " | ".join(f"**`{r['objective']:.4f}`**" for r in full_rows)
            + " |"
        )

    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"Wrote {args.out_json} and {args.out_md} ({len(rows)} runs)")


if __name__ == "__main__":
    main()

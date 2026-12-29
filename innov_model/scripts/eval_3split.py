"""Run leakage-free local 3-split benchmark: S = seen^0.3 * harder^0.3 * unseen^0.4.

Reuses:
  - seen   (0.3): out_sft_v3_dev/ (0.6480) and out_grpo_v5_dev/ (0.6550) on data/dev.jsonl
Evaluates via solve.py --adapter-dir + validate.py + evaluate.py (never touches weights/adapter/):
  - harder (0.3): data/eval_harder_local.jsonl (240 d4-d5 puzzles, 30/family x 8 families)
  - unseen (0.4): data/eval_unseen_local.jsonl (~240 ZebraLogicBench + BBH / offline fallback)

Outputs:
  - reports/eval_3split_comparison.md
  - reports/eval_3split_comparison.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import load_predictions, normalize_answer, score  # noqa: E402

FLOOR = 0.01
WEIGHTS = {"seen": 0.3, "harder": 0.3, "unseen": 0.4}


def run_cmd(cmd: list[str], env: dict[str, str]):
    print(">>", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, env=env, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")


def eval_dir(out_dir: str, labels_path: str) -> dict:
    preds = load_predictions(os.path.join(out_dir, "predictions.csv"))
    info = json.load(open(os.path.join(out_dir, "run_info.json"), encoding="utf-8"))
    labels = [json.loads(l) for l in open(labels_path, encoding="utf-8-sig") if l.strip()]
    obj, split_acc, per = score(preds, labels)
    # Macro average over families present in labels
    fams = {}
    for _sp, fm in per.items():
        for fam, (c, t) in sorted(fm.items()):
            fams[fam] = {"correct": c, "total": t, "acc": round(c / t, 4)}
    macro = sum(v["acc"] for v in fams.values()) / max(1, len(fams))
    empty = sum(1 for lab in labels if not (preds.get(lab["id"], "") or "").strip())
    return {
        "out_dir": out_dir,
        "labels": labels_path,
        "n_puzzles": len(labels),
        "macro_acc": round(macro, 4),
        "objective_fn": round(obj, 4),
        "families": fams,
        "empty_answers": empty,
        "mean_tokens": round(float(info.get("mean_generated_tokens", 0.0)), 2),
        "wall_seconds": round(float(info.get("wall_seconds", 0.0)), 1),
        "n_params": info.get("n_params"),
        "adapter": info.get("adapter"),
    }


def combined_S(seen_acc: float, harder_acc: float, unseen_acc: float) -> float:
    return math.exp(
        WEIGHTS["seen"] * math.log(max(seen_acc, FLOOR))
        + WEIGHTS["harder"] * math.log(max(harder_acc, FLOOR))
        + WEIGHTS["unseen"] * math.log(max(unseen_acc, FLOOR))
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-solve", action="store_true", help="only score existing output dirs")
    ap.add_argument("--out-md", default="reports/eval_3split_comparison.md")
    ap.add_argument("--out-json", default="reports/eval_3split_comparison.json")
    args = ap.parse_args()

    py = sys.executable
    env = os.environ.copy()
    env.update({
        "USE_HUB_KERNELS": "0",
        "DISABLE_KERNEL_MAPPING": "1",
        "PYTHONUTF8": "1",
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    })

    models = [
        ("sft_v3", "runs/adapter_backups/sft_v3_adapter", "out_sft_v3_dev",
         "out_sft_v3_harder", "out_sft_v3_unseen"),
        ("grpo_v5", "runs/grpo_v5/adapter", "out_grpo_v5_dev",
         "out_grpo_v5_harder", "out_grpo_v5_unseen"),
    ]

    if not args.skip_solve:
        for name, adapter_dir, _seen_dir, harder_dir, unseen_dir in models:
            for inp, out_d in [
                ("data/eval_harder_local_inputs.jsonl", harder_dir),
                ("data/eval_unseen_local_inputs.jsonl", unseen_dir),
            ]:
                run_cmd([py, "-u", "solve.py", "--input", inp, "--output-dir", out_d,
                         "--weights-dir", "weights", "--adapter-dir", adapter_dir], env)
                run_cmd([py, "validate.py", os.path.join(out_d, "predictions.csv"),
                         inp, os.path.join(out_d, "generations.jsonl")], env)

    results = {}
    for name, adapter_dir, seen_dir, harder_dir, unseen_dir in models:
        r_seen = eval_dir(seen_dir, "data/dev.jsonl")
        r_harder = eval_dir(harder_dir, "data/eval_harder_local.jsonl")
        r_unseen = eval_dir(unseen_dir, "data/eval_unseen_local.jsonl")
        s_val = combined_S(r_seen["macro_acc"], r_harder["macro_acc"], r_unseen["macro_acc"])
        # Top failure families across harder + unseen
        all_fams = []
        for sp_name, r in [("seen", r_seen), ("harder", r_harder), ("unseen", r_unseen)]:
            for fam, st in r["families"].items():
                all_fams.append((sp_name, fam, st["correct"], st["total"], st["acc"]))
        worst = sorted(all_fams, key=lambda x: x[4])[:8]
        results[name] = {
            "adapter_dir": adapter_dir,
            "seen": r_seen,
            "harder": r_harder,
            "unseen": r_unseen,
            "combined_S": round(s_val, 4),
            "total_empty": r_seen["empty_answers"] + r_harder["empty_answers"] + r_unseen["empty_answers"],
            "total_wall_s": round(r_seen["wall_seconds"] + r_harder["wall_seconds"] + r_unseen["wall_seconds"], 1),
            "worst_families": [
                {"split": sp, "family": fm, "correct": c, "total": t, "acc": a}
                for sp, fm, c, t, a in worst
            ],
        }

    # Save JSON
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"weights": WEIGHTS, "floor": FLOOR, "models": results}, f, indent=2)

    # Save Markdown
    v3, v5 = results["sft_v3"], results["grpo_v5"]
    winner = "grpo_v5" if v5["combined_S"] > v3["combined_S"] else ("sft_v3" if v3["combined_S"] > v5["combined_S"] else "TIE")
    unseen_sources = Counter(
        json.loads(l).get("source", "unknown")
        for l in open("data/eval_unseen_local.jsonl", encoding="utf-8-sig") if l.strip()
    )

    md = [
        "# Local 3-Split Generalization Benchmark (`S = seen^0.3 × harder^0.3 × unseen^0.4`)",
        "",
        f"- **Metric:** `S = seen^0.3 × harder^0.3 × unseen^0.4` (floor `{FLOOR}`; macro-averaged over families per split)",
        f"- **Splits:** `seen` = `data/dev.jsonl` (1,000, reused), `harder` = `data/eval_harder_local.jsonl` ({v3['harder']['n_puzzles']}, d4–d5), `unseen` = `data/eval_unseen_local.jsonl` ({v3['unseen']['n_puzzles']}, sources: `{dict(sorted(unseen_sources.items()))}`)",
        f"- **Winner on `S`:** **`{winner}`** (`sft_v3`: `{v3['combined_S']:.4f}` vs `grpo_v5`: `{v5['combined_S']:.4f}`, delta: `{v5['combined_S'] - v3['combined_S']:+.4f}`)",
        "- **Active `weights/adapter/` untouched:** evaluated via `solve.py --adapter-dir`",
        "",
        "## Headline Comparison",
        "",
        "| Model | `seen` (0.3) | `harder` (0.3) | `unseen` (0.4) | **Combined `S`** | Empty (`s/h/u`) | Mean Tok (`s/h/u`) | Wall s (`s/h/u`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("sft_v3", "grpo_v5"):
        m = results[name]
        md.append(
            f"| `{name}` | `{m['seen']['macro_acc']:.4f}` | `{m['harder']['macro_acc']:.4f}` | `{m['unseen']['macro_acc']:.4f}` | "
            f"**`{m['combined_S']:.4f}`** | {m['seen']['empty_answers']}/{m['harder']['empty_answers']}/{m['unseen']['empty_answers']} | "
            f"{m['seen']['mean_tokens']:.0f}/{m['harder']['mean_tokens']:.0f}/{m['unseen']['mean_tokens']:.0f} | "
            f"{m['seen']['wall_seconds']:.0f}/{m['harder']['wall_seconds']:.0f}/{m['unseen']['wall_seconds']:.0f} |"
        )

    for sp_name in ("harder", "unseen"):
        fams = sorted(set(v3[sp_name]["families"]) | set(v5[sp_name]["families"]))
        md += [
            "",
            f"## Per-Family Breakdown — `{sp_name}`",
            "",
            "| Family | `sft_v3` | `grpo_v5` | Delta |",
            "|---|---:|---:|---:|",
        ]
        for fm in fams:
            a3 = v3[sp_name]["families"].get(fm, {"correct": 0, "total": 0, "acc": 0.0})
            a5 = v5[sp_name]["families"].get(fm, {"correct": 0, "total": 0, "acc": 0.0})
            md.append(
                f"| `{fm}` | {a3['correct']}/{a3['total']} (`{a3['acc']:.3f}`) | "
                f"{a5['correct']}/{a5['total']} (`{a5['acc']:.3f}`) | `{a5['acc'] - a3['acc']:+.3f}` |"
            )

    md += [
        "",
        "## Top Failure Families (Lowest Accuracy)",
        "",
        "### `sft_v3`",
        "| Split | Family | Correct | Total | Acc |",
        "|---|---|---:|---:|---:|",
    ]
    for w in v3["worst_families"]:
        md.append(f"| `{w['split']}` | `{w['family']}` | {w['correct']} | {w['total']} | `{w['acc']:.3f}` |")

    md += [
        "",
        "### `grpo_v5`",
        "| Split | Family | Correct | Total | Acc |",
        "|---|---|---:|---:|---:|",
    ]
    for w in v5["worst_families"]:
        md.append(f"| `{w['split']}` | `{w['family']}` | {w['correct']} | {w['total']} | `{w['acc']:.3f}` |")

    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print("\n".join(md))


if __name__ == "__main__":
    main()

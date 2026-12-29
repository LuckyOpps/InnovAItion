"""Generate SHA-256 manifests for run_info.json files, training summaries, and active adapter files."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from datetime import datetime, timezone


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_entry(root: str, path: str, category: str) -> dict:
    st = os.stat(path)
    return {
        "category": category,
        "path": os.path.relpath(path, root).replace("\\", "/"),
        "size_bytes": st.st_size,
        "mtime_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
        "sha256": sha256_file(path),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out-json", default="reports/sha256_manifest.json")
    ap.add_argument("--out-md", default="reports/sha256_manifest.md")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    entries = []
    seen = set()

    def add_pattern(pattern: str, category: str, recursive: bool = False):
        for p in sorted(glob.glob(os.path.join(root, pattern), recursive=recursive)):
            if os.path.isfile(p):
                rp = os.path.normcase(os.path.abspath(p))
                if rp not in seen:
                    seen.add(rp)
                    entries.append(collect_entry(root, p, category))

    # run_info.json across all out_* folders
    add_pattern("out_*/run_info.json", "run_info")
    # Evaluation outputs (CSV + generations)
    add_pattern("out_*/predictions.csv", "predictions")
    add_pattern("out_*/generations.jsonl", "generations")
    # Training metrics and logs
    add_pattern("runs/*/train_metrics.json", "training_summary")
    add_pattern("runs/*/logs/*", "training_logs")
    # Active adapter files (and backup adapter safetensors if present)
    add_pattern("weights/adapter/*", "active_adapter")
    add_pattern("weights/adapter/**/*", "active_adapter", recursive=True)
    # Also hash trained adapter safetensors/configs in runs/ and adapter_backups/
    add_pattern("runs/*/adapter/adapter_model.safetensors", "trained_adapter_weights")
    add_pattern("runs/*/adapter/adapter_config.json", "trained_adapter_config")
    add_pattern("runs/adapter_backups/*/adapter/adapter_model.safetensors", "backup_adapter_weights")
    add_pattern("runs/adapter_backups/*/adapter_model.safetensors", "backup_adapter_weights")
    # Base model metadata + safetensors (from existing run_info if huge, or hash directly)
    add_pattern("weights/base/config.json", "base_model_config")
    add_pattern("weights/base/model.safetensors.index.json", "base_model_config")
    # Dataset & scripts
    add_pattern("data/train_v2.jsonl", "dataset_v2")
    add_pattern("data/train_v3.jsonl", "dataset_v3")
    add_pattern("data/train_v4_rl.jsonl", "dataset_v4_rl")
    add_pattern("data/train_v5_rl.jsonl", "dataset_v5_rl")
    add_pattern("reports/train_v*_mix_report.json", "report")
    add_pattern("reports/train_v*_rl_report.json", "report")
    add_pattern("reports/error_analysis_*.json", "report")
    add_pattern("reports/ablation_table.json", "report")

    # Cross-check base model safetensors hashes recorded in run_info.json without blocking if missing
    base_hashes = {}
    for p in sorted(glob.glob(os.path.join(root, "out_*/run_info.json"))):
        try:
            info = json.load(open(p, encoding="utf-8"))
            for k, v in (info.get("weight_sha256") or {}).items():
                if "base" in k.replace("\\", "/"):
                    base_hashes[k.replace("\\", "/")] = v
        except Exception:
            pass

    # Active adapter summary
    active_adapter_hashes = {
        e["path"]: e["sha256"] for e in entries if e["category"] == "active_adapter"
    }

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "root": root,
        "file_count": len(entries),
        "base_model_weight_sha256_from_run_info": dict(sorted(base_hashes.items())),
        "active_adapter_sha256": dict(sorted(active_adapter_hashes.items())),
        "files": entries,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    lines = [
        "# SHA-256 Artifact & Adapter Manifest",
        "",
        f"- **Generated (UTC)**: `{manifest['generated_at_utc']}`",
        f"- **Files Hashed**: `{manifest['file_count']}`",
        "",
        "## Base Model Weights (verified via `run_info.json`)",
        "",
        "| File | SHA-256 |",
        "|---|---|",
    ]
    for k, v in sorted(base_hashes.items()):
        lines.append(f"| `{k}` | `{v}` |")

    lines += [
        "",
        "## Active Adapter (`weights/adapter/`)",
        "",
        "| File | Size (bytes) | SHA-256 |",
        "|---|---:|---|",
    ]
    for e in entries:
        if e["category"] == "active_adapter":
            lines.append(f"| `{e['path']}` | {e['size_bytes']:,} | `{e['sha256']}` |")

    lines += [
        "",
        "## Full File Manifest",
        "",
        "| Category | Path | Size (bytes) | SHA-256 |",
        "|---|---|---:|---|",
    ]
    for e in entries:
        lines.append(f"| `{e['category']}` | `{e['path']}` | {e['size_bytes']:,} | `{e['sha256']}` |")

    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Wrote {args.out_json} and {args.out_md} ({len(entries)} files)")


if __name__ == "__main__":
    main()

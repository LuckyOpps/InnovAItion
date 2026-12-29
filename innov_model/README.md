# Small Brain, Big Reasoning — `grpo_v6` Submission (`innov_model`)

**Competition:** Innov-AI-tion 2027 (Elan & nVision 2027, IIT Hyderabad · Epoch, IITH)  
**Repository:** `LuckyOpps/InnovAItion` (folder: `innov_model/`, frozen tags: `grpo_v6-final`, `sft_v3-final`)  
**Base Model:** `Qwen/Qwen3-1.7B` (`1,720,574,976` merged parameters — strictly under the `2,000,000,000` limit)  
**Active Adapter:** `grpo_v6` LoRA (`r=32`, `alpha=64`, SHA-256 `2c7687aef956f1a11cd56e67cdf312fd369bdff81eeaefbb05303bd87714569c`)  
**Inference Precision:** `torch.float16` on CUDA (`fp32` CPU fallback), greedy decoding (`do_sample=False`), offline only, no external solvers or tools.

---

## 1. Approach Summary

We fine-tune `Qwen/Qwen3-1.7B` in three stages on a single NVIDIA GeForce RTX 5080 (16 GB VRAM, **`2.725` total GPU-hours** across the winning lineage):

1. **Stage 1 — Balanced LoRA SFT (`sft_v3`, `0.637` GPU-hr):** Rank-32 (`alpha=64`) LoRA trained on `20,000` deduplicated, zero-leakage examples across all 8 starter-kit families (`18,600` from `data/train.jsonl`, `1,000` verified multi-hop synthetic `blood` puzzles with cumulative generation tracking, `400` strict concise `ANSWER:` examples).
2. **Stage 2 — RLVR / GRPO (`grpo_v5`, `1.238` GPU-hr):** Pure-PyTorch dual-adapter GRPO (`scripts/train_grpo_v4.py`) initialized from `sft_v3` with a frozen `sft_v3` reference adapter (`beta=0.02`, `G=6`, `lr=1e-5`, `480` prompts from `data/train_v5_rl.jsonl` with zero overlap against `dev*` and `train_v3`).
3. **Stage 3 — 3-Split RLVR Refinement (`grpo_v6`, `0.850` GPU-hr, active):** Continuation from `grpo_v5` (`beta=0.03`, `G=6`, `lr=8e-6`, `temp=0.95`, `max_comp=768`, `360` prompts / `2,160` rollouts from `data/train_grpo_v6.jsonl`) with per-cause reward shaping (`+1.0` exact match, `+0.15` strict `ANSWER:` format, `-1.2` empty, `-1.2` loop, `-1.0` truncation).

### Key Benchmark, Rehearsal & Ablation Results

#### Official 3-Split Local Proxy (`S = seen^0.3 × harder^0.3 × unseen^0.4`)

| Model | `seen` (0.3) | `harder` (0.3) | `unseen` (0.4) | **Combined `S`** | Empty (`s/h/u`, tot) | Loops / Trunc | Mean Tok | Proj 2,000 (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sft_v3` | `0.6480` | `0.3792` | `0.5402` | `0.5130` | 8/12/14 (`34`) | 26 / 8 | 178.4 | `25.6` |
| `grpo_v5` | **`0.6550`** | `0.3792` | `0.5603` | `0.5223` | 16/26/11 (`53`) | 32 / 22 | 185.9 | `35.3` |
| **`grpo_v6` (active)** | `0.6510` | **`0.3833`** | **`0.6087`** | **`0.5406`** | 14/7/6 (**`27`**) | **22 / 5** | **`173.3`** | **`39.6`** |

#### `dev200` / `data/dev.jsonl` Progression

| Run | Eval Set | `OBJECTIVE` | `arith` | `blood` | Empty | Mean Tok |
|---|---|---:|---:|---:|---:|---:|
| `out_zs` (base, no adapter) | `dev200.jsonl` | `0.4760` | 89/125 (`0.712`) | 18/75 (`0.240`) | 4 | 155.1 |
| `out_sft_v2` | `dev200.jsonl` | `0.8293` | 99/125 (`0.792`) | 65/75 (`0.867`) | 0 | 103.2 |
| `out_sft_v3` | `dev200.jsonl` | `0.8520` | 108/125 (`0.864`) | 63/75 (`0.840`) | 0 | 105.0 |
| `out_grpo_v5` | `dev200.jsonl` | **`0.8827`** | — | — | — | — |
| `out_sft_v2_dev` | `data/dev.jsonl` (1,000) | `0.5310` | 99/125 (`0.792`) | 108/125 (`0.864`) | 21 | 174.1 |
| `out_sft_v3_dev` | `data/dev.jsonl` (1,000) | `0.6480` | 108/125 (`0.864`) | 101/125 (`0.808`) | **8** | 168.8 |
| `out_final_dev` (`grpo_v5`) | `data/dev.jsonl` (1,000) | **`0.6550`** | 109/125 (`0.872`) | **111/125 (`0.888`)** | 16 | 171.1 |

#### Untrained Base (`base_zs`) Comparison on Local `unseen` (`data/eval_unseen_local.jsonl`, 240 puzzles)

| Model | Macro Acc | Micro Acc | vs. `base_zs` | Empty (`loop`/`trunc`) | Mean Tok | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|
| **`base_zs` (`adapter: null`)** | **`0.6248`** | **`155/240` (`0.6458`)** | — | **`6`** (`4`/`2`) | `222.4` | **`271.4`** |
| `sft_v3` | `0.5402` | `134/240` (`0.5583`) | `-0.0846` | `14` (`11`/`3`) | `171.8` | `362.7` |
| `grpo_v5` | `0.5603` | `141/240` (`0.5875`) | `-0.0645` | `11` (`8`/`3`) | `166.5` | `436.5` |
| `grpo_v6` (active) | `0.6087` | `151/240` (`0.6292`) | `-0.0161` | **`6`** (`3`/`3`) | **`144.9`** | `314.0` |

*Honest note:* Fine-tuning on the 8 starter-kit families produced strong `seen` gains (`dev200`: `0.4760 → 0.8520–0.8827`) alongside an OOD compression/forgetting tax on `unseen` (`0.6248 → 0.5402`). RLVR (`grpo_v5 → grpo_v6`) recovered most of that drop (`0.5402 → 0.6087`), cut mean tokens to `144.9`, and improved `bbh_logical_ded` (`+0.214`) and `bbh_word_sorting` (`+0.067`) over `base_zs`, while trailing `base_zs` overall by `-0.0161`.

#### 2,000-Puzzle Appendix B Dress Rehearsal (`grpo_v6`, hardened `solve.py` commit `adf72e8`)

Generated deterministically (seed `20261229`) with **0 overlap** against `55,403` normalized forbidden keys from existing datasets:
- **Accuracy:** `seen` `394/600` (`65.67%`), `harder` `210/600` (`35.00%`), `unseen` `485/800` (`60.62%` micro / `60.58%` macro), pooled `1,089/2,000` (`54.45%`), combined `S = 0.5266` micro (`0.5265` macro).
- **Compliance (`validate.py`):** Exit `0` (**`VALID`**, `rows=2000`, `expected=2000`), `0` rows `> 1,024` tokens, `0` answers `> 64` chars/newlines, `48/2,000` empty (`36` loop, `12` trunc@1024; `13` total rows hit `n_tokens == 1024`).
- **Runtime:** **22.82 min** (`1,369.2 s`, incl. `14 s` load) on 1× RTX 5080 (**`97.18 min` margin** under 120 min), `305,522` tokens (`152.76` mean tok/puzzle, `223.1` wall tok/s). Estimated 2,000-puzzle runtime: ~45–64 min on 1× RTX 4000 Ada, ~57–80 min on 1× T4 (~29–40 min on 2× T4).

---

## 2. Judge Installation

Python `3.12` recommended (tested on Python `3.12.10`, PyTorch `2.11.0+cu128`, `transformers 5.27.1`, `peft 0.22.0`).

### Linux / macOS
```bash
cd innov_model
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

export USE_HUB_KERNELS=0
export DISABLE_KERNEL_MAPPING=1
export PYTHONUTF8=1
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
```

### Windows (PowerShell)
```powershell
cd innov_model
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt

$env:USE_HUB_KERNELS="0"
$env:DISABLE_KERNEL_MAPPING="1"
$env:PYTHONUTF8="1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING="1"
```

---

## 3. Weights Setup & SHA-256 Verification

The submission archive **`grpo_v6_weights.zip`** (`131,098,074` bytes / `125.02 MiB`) contains `weights/adapter/` (all 6 files) and `reports/sha256_manifest.json`. Extract it inside `innov_model/` so `weights/adapter/` sits alongside the base model directory `weights/base/` (`Qwen/Qwen3-1.7B`).

```text
innov_model/
└── weights/
    ├── base/      # Qwen/Qwen3-1.7B (model-00001-of-00002.safetensors, model-00002-of-00002.safetensors, config, tokenizer)
    └── adapter/   # extracted from grpo_v6_weights.zip (adapter_model.safetensors, adapter_config.json, tokenizer files)
```

### Expected SHA-256 Hashes

| Artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| `grpo_v6_weights.zip` | 131,098,074 | `29caa76d0e11eb2badd97820a5688c78204a081b0824bbbefba2c1aa9906f7bd` |
| `weights/adapter/adapter_model.safetensors` (`grpo_v6`) | 139,512,976 | `2c7687aef956f1a11cd56e67cdf312fd369bdff81eeaefbb05303bd87714569c` |
| `weights/base/model-00001-of-00002.safetensors` | 3,441,185,608 | `169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5` |
| `weights/base/model-00002-of-00002.safetensors` | 622,329,984 | `912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9` |

Verify locally:
```bash
# Linux / macOS
sha256sum grpo_v6_weights.zip
sha256sum weights/adapter/adapter_model.safetensors
```
```powershell
# Windows (PowerShell)
Get-FileHash -Algorithm SHA256 grpo_v6_weights.zip, weights\adapter\adapter_model.safetensors
```

---

## 4. Offline Inference & Validation (Appendix B)

Run the exact competition command offline (no internet, no external tools or solvers):

```bash
python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
python validate.py out/predictions.csv test_inputs.jsonl out/generations.jsonl
```

**Notes on hardened `solve.py` (`adf72e8`):**
- Guarded with `if __name__ == "__main__":` (safe to import).
- Accepts CLI flags (`--input`, `--output` / `--output-dir`, `--weights-dir`, `--base-model`, `--adapter-dir`, `--no-adapter`), env vars (`SOLVE_INPUT`/`INPUT`, `SOLVE_OUTPUT`/`OUTPUT`, `BASE_MODEL`, `ADAPTER_DIR`), and Kaggle/local auto-discovery.
- Loads `.jsonl`, `.json` (list or wrapper dict), and `.csv`; maps prompt from `question`, `prompt`, `input`, `text`, `problem`, `query` and ID from `id`, `qid`, `uid`, `example_id` (fallback `row_NNNNN`).
- Enforces `MAX_NEW_TOKENS = 1024`, `LOOP_REPEATS = 4`, `TIME_LIMIT_S = 110 * 60`, single-line `<= 64`-char CSV answers, automatic CUDA OOM batch halving (`BATCH = 24`), and writes `predictions.csv`, `generations.jsonl`, and `run_info.json` (`n_params = 1,720,574,976`).

---

## 5. Reproducibility Guide

All training configs, loss/LR/reward/KL curves, raw logs, hardware notes, dataset audits, and SHA-256 manifests for the winning `grpo_v6` run are committed under **`logs/`**:

| File | Contents |
|---|---|
| `logs/train_config.json` | Exact CLI command, hyperparameters (`beta`, `lr`, `G`, penalties, `seed=606`), software versions, init adapter hash |
| `logs/log_history.jsonl` | Step-by-step `reward_mean`, `exact_rate`, `fmt_rate`, `empty_rate`, `loop_rate`, `trunc_rate`, `mean_kl`, `mean_loss`, `lr`, `fam_exact` |
| `logs/run_summary.json` | Final `grpo_v6` summary: `NVIDIA GeForce RTX 5080`, `3,059.0 s` (`0.85` GPU-hr), `102` steps, final rates, SHA-256 |
| `logs/hardware_and_gpu_hours.md` | Full lineage GPU-hour accounting (`sft_v3`: `0.637` + `grpo_v5`: `1.238` + `grpo_v6`: `0.850` = **`2.725` GPU-hr**) |
| `logs/train_grpo_v6_report.json` | `data/train_grpo_v6.jsonl` source/family counts and `0`-leakage verification across 7 eval files |
| `logs/grpo_v6_vs_v5.md` | Full 3-split evaluation table, per-family breakdown, and promotion gate check |
| `logs/sha256_manifest.json` | Complete SHA-256 manifest covering base shards, active adapter, backups, and eval artifacts |
| `logs/train_stdout.log` / `train_stderr.log` | Raw training stdout/stderr logs |

Full stage-by-stage reproduction commands are also preserved in `runs/sft_v3/logs/train_config.json`, `runs/grpo_v5/logs/train_config.json`, and `runs/grpo_v6/logs/train_config.json`, with dataset builders in `scripts/build_v3_dataset.py`, `scripts/build_v5_rl_dataset.py`, and `scripts/build_grpo_v6_data.py`.

---

## 6. Data & Model Disclosure

- **Base model:** `Qwen/Qwen3-1.7B` (public weights; pretraining corpus is Alibaba's proprietary mix and cannot be audited for indirect benchmark overlap).
- **Starter-kit data:** `data/train.jsonl` (50,000 rows, 8 families), `data/dev.jsonl` (1,000 rows, eval only), `data/dev_unlabeled.jsonl` (1,000 rows, eval only). Zero `dev*` overlap was asserted for every training dataset.
- **SFT (`sft_v3`, `20,000` rows):** `18,600` `train.jsonl` + `1,000` synthetic multi-hop `blood` + `400` strict-format examples. **Zero** unseen-benchmark families.
- **RLVR (`grpo_v5`, `1,200` prompts):** `1,080` unused `train.jsonl` + `80` synthetic nested `blood` + `40` synthetic work-rate `arith`. **Zero** unseen-benchmark families, **zero** overlap with `train_v3` or `dev*`.
- **RLVR (`grpo_v6`, `1,180` prompts, `data/train_grpo_v6.jsonl`):** `480` unused `train.jsonl` replay + `100` `synth_arith_hard_v6` + `90` `synth_calendar_v6` + `100` `synth_coding_v6` + `50` `synth_blood_nested_rl` + **`360` `synth_unseen_v6`** (`unseen_lies: 80`, `unseen_bool: 60`, `unseen_sort: 60`, `unseen_track: 60`, `unseen_zebra: 60`, `unseen_fallacy: 40`). Exact prompts were deduplicated (`0` leakage hits against all 7 eval files), **but those 360 rows match the family templates** used in our local `unseen` proxy (`eval_unseen_local.jsonl` and `bench_2000.jsonl`). Accordingly, local `unseen` scores for `grpo_v6` reflect **template-familiar** performance rather than strictly blind OOD generalization (see `base_zs` comparison in Section 1).
- **No external APIs or inference-time solvers:** All answers are generated solely by the merged `Qwen/Qwen3-1.7B` + `grpo_v6` model.

---

## 7. Repository Structure (`innov_model/`)

```text
innov_model/
├── README.md                  # This judge-ready guide
├── requirements.txt           # Pinned minimal Python dependencies
├── solve.py                   # Hardened offline inference script (commit adf72e8)
├── train_sft.py               # LoRA SFT trainer (bf16, group_by_length)
├── evaluate.py                # Official scorer & answer normalizer
├── validate.py                # Submission format & generations.jsonl validator
├── quickstart.ipynb           # Original starter-kit notebook
├── data/                      # Starter-kit train.jsonl, dev.jsonl, dev_unlabeled.jsonl
├── logs/                      # Winning grpo_v6 logs, config, GPU-hours, dataset report, SHA-256 manifest
├── reports/                   # Final report (final_report.md / .pdf), ablations, error analyses, manifests
├── runs/                      # Historical logs & metrics (sft_v2, sft_v3, grpo_v4, grpo_v5, grpo_v6; no binaries)
└── scripts/                   # Dataset builders, dual-adapter GRPO trainer, eval/manifest/interactive scripts
```

# Small Brain, Big Reasoning: Balanced SFT + RLVR/GRPO of Qwen3-1.7B

**Innov-AI-tion 2027 · Elan & nVision 2027, IIT Hyderabad · Epoch, IITH**  
**Repository:** `LuckyOpps/InnovAItion` (tags: `grpo_v6-final`, `sft_v3-final`)  
**Hardware:** Single NVIDIA GeForce RTX 5080 (16 GB VRAM, Windows, Python 3.12.10, PyTorch `2.11.0+cu128`, `transformers 5.27.1`, `peft 0.22.0`)

---

## 1. Executive Summary

We fine-tune `Qwen/Qwen3-1.7B` (`1,720,574,976` merged parameters — strictly under the `2,000,000,000` competition cap) in three stages: (1) balanced multi-family LoRA SFT (`sft_v3`, rank 32, `20,000` zero-leakage puzzles), (2) dual-adapter **GRPO / RLVR** (`grpo_v5`, `1,200` fresh RL prompts), and (3) targeted **3-split RLVR refinement** (`grpo_v6`, `data/train_grpo_v6.jsonl`, `1,180` zero-leakage prompts with tightened per-cause penalties for empty `-1.2`, loop `-1.2`, truncation `-1.0`, and strict `ANSWER:` bonus `+0.15`). Starting from an audited zero-shot `dev200` baseline of **`0.4760`**, our promoted **`grpo_v6`** adapter achieves:

- **Local 3-split competition metric (`S = seen^0.3 × harder^0.3 × unseen^0.4`):** **`0.5406`** (**`+0.0183`** vs `grpo_v5` `0.5223`, **`+0.0276`** vs `sft_v3` `0.5130`), **`VALID` on all 3 splits**.
  - `seen` (`data/dev.jsonl`, 1,000): **`0.6510`** (`14` empty, `168.6` tok, `VALID`)
  - `harder` (`data/eval_harder_local.jsonl`, 240, d4–d5): **`0.3833`** (`7` empty vs `26` in `v5`, `221.5` tok, `VALID`)
  - `unseen` (`data/eval_unseen_local.jsonl`, 240, BBH + Zebra): **`0.6087`** (**`+0.0484`** vs `v5`, `6` empty, `144.9` tok, `VALID`)
- **Reliability & runtime:** Total empty answers cut **`-49.1%`** (`53 → 27`), loops cut **`-31.3%`** (`32 → 22`), truncations cut **`-77.3%`** (`22 → 5`), weighted mean `173.3` tok/puzzle, projected 2,000-puzzle runtime **`39.6 min`** (`3×` under the 120-minute cap; `solve.py` kept at verified `float16`).
- **Active adapter weight SHA-256** (`weights/adapter/adapter_model.safetensors`): `2c7687aef956f1a11cd56e67cdf312fd369bdff81eeaefbb05303bd87714569c` (backups preserved untouched: `grpo_v5` `19295ce1...`, `sft_v3` `4b93b456...`).

---

## 2. System Setup & Critical Bugs Fixed

All local experiments run offline from `weights/base` with required Windows environment flags:
`USE_HUB_KERNELS=0`, `DISABLE_KERNEL_MAPPING=1`, `PYTHONUTF8=1`, `HF_HUB_DISABLE_SYMLINKS_WARNING=1`.

Five concrete engineering bugs and bottlenecks were caught and fixed during iteration:

1. **Unwired baseline adapter (`out_sft` audit):** Inspection of `out_sft/run_info.json` revealed `"adapter": null`, and both `predictions.csv` and `generations.jsonl` matched `out_zs/` byte-for-byte (SHA-256 `3aee99d5...` and `2a41405b...`). We introduced explicit adapter-wiring verification asserting non-null `run_info.json["adapter"]` and distinct prediction hashes vs `out_zs` after every run.
2. **PyTorch `2.11` OOM recovery & KV-cache thrashing (`solve.py`):** During 1,000-puzzle evaluation, CUDA OOM raised `torch.AcceleratorError: CUDA error: out of memory` rather than `torch.cuda.OutOfMemoryError`, bypassing `solve.py`'s batch-halving handler. Broadening recovery to catch any exception containing `"out of memory"` (re-raising non-OOM errors) and lowering default `BATCH` from `48` → `24` eliminated WDDM VRAM thrashing, cutting full 1,000-puzzle runtime from **`1,780.2 s` (`29.7 min`) → `466.8 s` (`7.8 min`)** — a **`3.8×` speedup**.
3. **`transformers 5.27.1` length-bucketing & throughput (`train_sft.py`):** `TrainingArguments(group_by_length=True)` was removed in `transformers 5.x` in favor of `train_sampling_strategy="group_by_length"`. Adding version-aware `--group-by-length` (plus `--lora-alpha`, `--lora-dropout`, `--weight-decay`, `--seed`), switching from `micro_bs=4` → `micro_bs=2, grad_accum=8`, and raising `max_len` from `1024` → `1280`:
   - Increased throughput **`2.21×`**: `1,358.0` → **`3,006.5 tok/s`**.
   - Lowered peak VRAM **`32%`**: `15,740` → **`10,688 MiB`** (zero WDDM spillover).
   - Eliminated sequence truncation: `0/20,000` truncated rows (`max=1,043` tokens).
4. **Explicit UTF-8 file I/O (`solve.py`, `train_sft.py`):** Added `encoding="utf-8"` / `encoding="utf-8-sig"` on all JSONL/CSV/JSON reads and writes so scripts remain safe on Windows cp1252 regardless of shell flags.
5. **Synthetic pointing-puzzle CoT name leakage (`scripts/build_v2_dataset.py`):** Manual spot-checking caught internal graph node names leaking into pointing-style chain-of-thought explanations (e.g., naming unmentioned intermediates in `"my daughter's brother"` puzzles). We rewrote pointing CoT generation to compose strictly along relative possessive descriptors (`start -> rel = next_desc`) and added explicit inverse-edge reversal steps.

No inference-time solvers, external parsers, or rule changes were added to `solve.py`; all accuracy gains come purely from model weights and runtime stability fixes.

---

## 3. Data Curation & Iterative Ablations

### 3.1 From `v2` (8,000 rows) to Balanced `v3` (20,000 rows)

All datasets enforce exact normalized-question deduplication and asserted zero overlap against `data/dev.jsonl` (1,000), `dev200.jsonl` (200), and `data/dev_unlabeled.jsonl` (1,000).

- **`train_v2.jsonl` (`8,000` rows, seed `42`):** Targeted `dev200`'s baseline weakness (`blood`: `0.240`, `38/75` generations ≤30 tokens). Comprised `6,800` `train.jsonl` rows (`blood`: `2,400`, `arith`: `1,400`, other 6 families: `500` each), `800` verified synthetic 3–5 hop `blood` puzzles with explicit cumulative generation tracking (`±1 / ±2 / 0`), and `400` strict concise `ANSWER:` examples.
- **`train_v3.jsonl` (`20,000` rows, seed `2027`):** Guided by the full 8-family `v2` audit (`scheduling`: `0.344`, `seating`: `0.288`, `coding`: `0.320`, `calendar`: `0.376`, with all `21` empty answers occurring outside `arith`/`blood`), `v3` scaled the 6 underrepresented families **`4.0×–4.7×`** while preserving `arith` and `blood`:

| Family | `v2` Rows | `v3` Rows | Scale | Composition in `v3` |
|---|---:|---:|---:|---|
| `blood` | 3,360 | 3,450 | `1.0×` | `2,400` `train.jsonl` + `1,000` synth (3/4/5-hop: `396`/`523`/`81`) + `50` `format_strict` |
| `arith` | 1,540 | 2,450 | `1.6×` | `2,400` `train.jsonl` + `50` `format_strict` |
| `calendar` | 517 | 2,450 | `4.7×` | `2,400` `train.jsonl` + `50` `format_strict` |
| `coding` | 517 | 2,450 | `4.7×` | `2,400` `train.jsonl` + `50` `format_strict` |
| `scheduling` | 517 | 2,450 | `4.7×` | `2,400` `train.jsonl` + `50` `format_strict` |
| `seating` | 516 | 2,450 | `4.7×` | `2,400` `train.jsonl` + `50` `format_strict` |
| `series` | 516 | 2,250 | `4.4×` | `2,200` `train.jsonl` (d3-weighted) + `50` `format_strict` |
| `direction` | 517 | 2,050 | `4.0×` | `2,000` `train.jsonl` + `50` `format_strict` |
| **Total** | **8,000** | **20,000** | **`2.5×`** | `18,600` real + `1,000` synth + `400` strict format (`0` leakage) |

### 3.2 Training Hyperparameters

| Setting | `runs/sft_v2` | `runs/sft_v3` (winner) |
|---|---|---|
| Base / dtype | `weights/base`, `bfloat16` | `weights/base`, `bfloat16` |
| LoRA config | `r=16`, `alpha=32`, 7 linear modules | `r=32`, `alpha=64`, 7 linear modules |
| Optimization | `lr=1.5e-4`, cosine, `wd=0.0`, `500` steps | `lr=1.5e-4`, cosine, `wd=0.01`, `1,250` steps |
| Batching / seq | `micro_bs=4`, `grad_accum=4`, `max_len=1024` | `micro_bs=2`, `grad_accum=8`, `group_by_length`, `max_len=1280` |
| Runtime / speed | `1,915.5 s` (`1,358.0 tok/s`) | `2,278.8 s` (`3,006.5 tok/s`) |
| Loss (avg / final) | `0.1578` / `0.0409` | `0.0963` / `0.0154` |

### 3.3 Side-by-Side Ablation Results

| Run | Eval Set | Adapter | Merged Params | Objective | `arith` | `blood` | Empty | Mean Tok | Wall (s) | Proj 1,000 (min) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `out_zs` | `dev200.jsonl` | `None` | 1,720,574,976 | `0.4760` | 89/125 (`0.712`) | 18/75 (`0.240`) | 4 | 155.1 | 480.0 | `40.0` |
| `out_sft`\* | `dev200.jsonl` | `None` | 1,720,574,976 | `0.4760` | 89/125 (`0.712`) | 18/75 (`0.240`) | 4 | 155.1 | 528.2 | `44.0` |
| `out_sft_v2` | `dev200.jsonl` | `weights\adapter` | 1,720,574,976 | `0.8293` | 99/125 (`0.792`) | 65/75 (`0.867`) | 0 | 103.2 | 47.2 | `3.9` |
| **`out_sft_v3`** | `dev200.jsonl` | `weights\adapter` | 1,720,574,976 | **`0.8520`** | **108/125 (`0.864`)** | 63/75 (`0.840`) | **0** | **105.0** | **186.3** | **`15.5`** |
| `out_sft_v2_dev` | `data/dev.jsonl` | `weights\adapter` | 1,720,574,976 | `0.5310` | 99/125 (`0.792`) | 108/125 (`0.864`) | 21 | 174.1 | 1,780.2 | `29.7` |
| **`out_sft_v3_dev`** | `data/dev.jsonl` | `weights\adapter` | 1,720,574,976 | **`0.6480`** | **108/125 (`0.864`)** | 101/125 (`0.808`) | **8** | **168.8** | **466.8** | **`7.8`** |

\* Unadapted run (`"adapter": null`), byte-identical to `out_zs`. Note: `data/dev_unlabeled.jsonl` (`u00000`–`u00999`) has zero overlap with `data/dev.jsonl`; a separate `sft_v2` format check on it passed `VALID` (`979/1,000` non-empty, `957 s`).

### 3.4 Stage-2 RLVR / GRPO (`train_v5_rl.jsonl` & 3-Way Ablation)

Starting from the frozen `sft_v3` adapter, we implemented a self-contained pure-PyTorch dual-adapter GRPO trainer (`scripts/train_grpo_v4.py`): `"default"` holds trainable fp32 LoRA weights, while `"ref"` holds a frozen copy of `sft_v3` (+139 MB VRAM) for exact Schulman k3 KL regularization (`beta=0.02`). Verifiable reward is `+1.0` exact match (`evaluate.normalize_answer`), `+0.1` strict single-line `ANSWER:` format bonus, and `-bad_penalty` for empty, looped (`>=4` repeated lines), or truncated completions. Zero-variance groups are skipped.

**RL prompt set disclosure (`data/train_v5_rl.jsonl`, seed `505`):** `1,200` unique prompts with **asserted `0` overlap against `data/dev.jsonl`, `dev200.jsonl`, `data/dev_unlabeled.jsonl`, AND `data/train_v3.jsonl`** (`1,080` unused `train.jsonl` rows shifted toward d1–d2 for `scheduling` [116/115/29] and `seating` [116/116/28] + `coding: 200`, `calendar: 180`, `series: 50`, `direction: 50`, `blood: 40`, `arith: 40`; plus `80` synthetic nested `"the X of the Y of my Z's W"` `blood` prompts and `40` exact pipe/work-rate/fraction `arith` prompts).

| Setting / Curve | `grpo_v4` (`data/train_v4_rl.jsonl`) | **`grpo_v5` (`data/train_v5_rl.jsonl`, promoted)** |
|---|---|---|
| Prompts / rollouts | `320` / `1,280` (`G=4`, `temp=0.85`) | `480` / `2,880` (`G=6`, `temp=1.0`) |
| `lr` / `beta` / `bad_penalty` | `5e-6` / `0.02` / `-0.5` | `1e-5` / `0.02` / `-1.0` |
| Informative groups / skipped | `130` (`40.6%`) / `190` | **`263` (`54.8%`)** / `217` |
| Optimizer steps / wall time | `33` / `2,054.6 s` (`34.2 min`) | **`132`** / `4,458.2 s` (`74.3 min`) |
| Reward curve (`start → peak → end`) | `+0.675 → +0.603 → +0.600` | **`+0.542 → +0.690 → +0.647`** |
| Exact rate (`start → peak → end`) | `0.575 → 0.448 → 0.509` | **`0.467 → 0.597 → 0.554`** |
| KL curve (`ref` = frozen `sft_v3`) | `0.0002 → 0.0004` | **`0.0002 → 0.0043`** (`10.8×` stronger, bounded) |
| Final `fmt` / `empty` / `trunc` | `0.983` / `0.014` / `0.014` | **`0.991` / `0.006` / `0.006`** |

### 3.5 Full 8-Family Breakdown (`data/dev.jsonl`, 1,000 puzzles)

| Family | `sft_v2` | `sft_v3` | `grpo_v4` | **`grpo_v5` (promoted)** | `v5 - v3` |
|---|---:|---:|---:|---:|---:|
| `arith` | 99/125 (`0.792`) | 108/125 (`0.864`) | 108/125 (`0.864`) | **109/125 (`0.872`)** | `+0.008` |
| `blood` | 108/125 (`0.864`) | 101/125 (`0.808`) | 104/125 (`0.832`) | **111/125 (`0.888`)** | **`+0.080`** |
| `calendar` | 47/125 (`0.376`) | 68/125 (`0.544`) | 69/125 (`0.552`) | **73/125 (`0.584`)** | **`+0.040`** |
| `coding` | 40/125 (`0.320`) | 60/125 (`0.480`) | 60/125 (`0.480`) | **61/125 (`0.488`)** | `+0.008` |
| `direction` | 80/125 (`0.640`) | 97/125 (`0.776`) | 97/125 (`0.776`) | **97/125 (`0.776`)** | `0.000` |
| `scheduling` | 43/125 (`0.344`) | 42/125 (`0.336`) | **45/125 (`0.360`)** | 39/125 (`0.312`) | `-0.024` |
| `seating` | 36/125 (`0.288`) | **64/125 (`0.512`)** | 59/125 (`0.472`) | 59/125 (`0.472`) | `-0.040` |
| `series` | 78/125 (`0.624`) | **108/125 (`0.864`)** | 106/125 (`0.848`) | 106/125 (`0.848`) | `-0.016` |
| **Macro Objective** | `0.5310` | `0.6480` | `0.6480` | **`0.6550`** | **`+0.0070`** |
| **`dev200` Objective** | `0.8293` | `0.8520` | `0.8587` | **`0.8827`** | **`+0.0307`** |
| **Empty (`dev.jsonl`)** | `21` | **`8`** | `16` | `16` | `+8` |
| **Wall time (`1,000`)** | `29.7 min` | **`7.8 min`** | `9.9 min` | **`10.9 min`** (`out_final_dev`) | `+3.1 min` |

---

## 4. Error Analysis & Limitations

- **`blood` & `calendar` RLVR wins (`grpo_v5`):**
  - `blood` surged from `101/125 (0.808)` → **`111/125 (0.888)`** (`d1: 27/28`, `d2: 42/45 = 0.933`, `d3: 42/52 = 0.808`). Total errors fell `24 → 14`: `generation_flip: 17 → 11`, `inlaw_vs_blood_swap: 3 → 1`, `inverse_direction_swap: 2 → 0`, `collateral_vs_direct: 1 → 0`, `side_swap: 0`.
  - `calendar` climbed `68/125 (0.544)` → **`73/125 (0.584)`** (`+5` puzzles), `arith` reached **`109/125 (0.872)`** (`d3: 34/41 = 0.829`), and `coding` reached **`61/125 (0.488)`**.
- **Trade-offs in `scheduling`, `seating`, and `series`:**
  - `scheduling` (`39/125 = 0.312`, `-3` vs `sft_v3`), `seating` (`59/125 = 0.472`, `-5`), and `series` (`106/125 = 0.848`, `-2`) dipped mildly under RL exploration; empty answers rose from `8` (`sft_v3`: `7` loop / `1` trunc) to `16` (`grpo_v5`: `12` loop / `4` trunc — `scheduling: 8, coding: 3, blood: 2, calendar: 1, seating: 1, series: 1`). Because empty answers simply count as wrong in the official scorer, `grpo_v5` strictly dominates on objective (`0.6550` vs `0.6480` on `dev.jsonl`, `0.8827` vs `0.8520` on `dev200`) and remains comfortably within the runtime cap (`10.9 min` vs `120 min`).
- **Short responses eliminated:** Zero-shot failed `38/75` `dev200` `blood` puzzles in `<=30` tokens; SFT+GRPO keeps concise step-by-step CoT across all families (`mean 171.1` tok/puzzle).

### Out-of-Distribution Smoke Test & Limitations

To probe generalization beyond `data/dev.jsonl`, we ran 4 hand-written unseen prompts side-by-side (base zero-shot vs locked `sft_v3`, `fp16` on `cuda:0`):

- **`unseen-blood-1`** (*"the wife of the father of my wife's brother"*, expected `mother-in-law`): `sft_v3` answered `daughter-in-law` (`70` tok) by dropping the `"father of"` hop and flipping generation (`wife's brother → son`), while base zero-shot answered `sister` (`14` tok).
- **`unseen-arith-1`** (*Pipe A 12h, Pipe B 36h, 6h together then Pipe A closed*, expected `18`): `sft_v3` answered `114` (`118` tok) by inverting `(1/3) / (1/36)` into `3 * 36 = 108` — a concise-SFT over-compression tradeoff vs base zero-shot's correct `18` (`306` tok).
- **`unseen-series-1`** (`97` in `80` tok vs `225` tok) and **`unseen-sched-1`** (`Wednesday` in `72` tok vs `178` tok): both stayed accurate and `2.5×–2.8×` shorter with `sft_v3`.

`grpo_v6` is frozen as the active submission adapter (`weights/adapter/`, SHA-256 `2c7687aef956f1a11cd56e67cdf312fd369bdff81eeaefbb05303bd87714569c`, tag `grpo_v6-final`), with both prior adapters preserved untouched at `runs/adapter_backups/grpo_v5_adapter/` (`19295ce1...`) and `runs/adapter_backups/sft_v3_adapter/` (`4b93b456...`, tag `sft_v3-final`). Full compliance verified: **`1,720,574,976`** merged parameters (`< 2,000,000,000`), **`39.6 min`** projected 2,000-puzzle runtime (`< 120 min`), **`S = 0.5406`** (`seen: 0.6510`, `harder: 0.3833`, `unseen: 0.6087`), `solve.py` kept at verified `float16`, and `validate.py` passing **`VALID`** on all 3 splits.

### 3-Split Final Benchmark (`S = seen^0.3 × harder^0.3 × unseen^0.4`)

| Model | `seen` (0.3) | `harder` (0.3) | `unseen` (0.4) | **Combined `S`** | Empty (`s/h/u`, tot) | Loops (tot) | Trunc (tot) | Mean Tok | Proj 2,000 (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sft_v3` | `0.6480` | `0.3792` | `0.5402` | `0.5130` | 8/12/14 (`34`) | `26` | `8` | 178.4 | `25.6` |
| `grpo_v5` | **`0.6550`** | `0.3792` | `0.5603` | `0.5223` | 16/26/11 (`53`) | `32` | `22` | 185.9 | `35.3` |
| **`grpo_v6` (active)** | `0.6510` | **`0.3833`** | **`0.6087`** | **`0.5406`** | 14/7/6 (**`27`**) | **`22`** | **`5`** | **`173.3`** | **`39.6`** |

- **`grpo_v6` training (`runs/grpo_v6/`, `data/train_grpo_v6.jsonl`):** `1,180` unique prompts (`0` overlap with all 7 eval files), `360` prompts / `2,160` rollouts (`203` informative = `56.4%`, `102` steps, `3,059.0 s`), `reward: +0.295 → +0.645`, `exact: 0.389 → 0.527`, `empty: 0.100 → 0.013`, `loop: 0.044 → 0.004`, `trunc: 0.056 → 0.008`, `kl: 0.0007 → 0.0099`. Full breakdown in `reports/grpo_v6_vs_v5.md`.

---

## 5. Post-Freeze Hardening & 2,000-Puzzle Dress Rehearsal

- **Hardened `solve.py` (commit `adf72e8`):** Added an `if __name__ == "__main__":` import guard, CLI/env/auto-discovery flags (`--input`, `--output` / `--output-dir`, `--base-model`, `--adapter-dir`, `--no-adapter`), a universal `.jsonl` / `.json` / `.csv` schema loader (`PROMPT_KEYS` / `ID_KEYS` with `row_NNNNN` fallback), metadata preservation in `generations.jsonl`, and NaN/newline/64-char/1,024-token output guards. Adapter weights (`weights/adapter/adapter_model.safetensors`, SHA-256 `2c7687aef956f1a11cd56e67cdf312fd369bdff81eeaefbb05303bd87714569c`) and all backups were left completely unchanged.

### Benchmark & Dress-Rehearsal Comparison (`grpo_v6`)

| Benchmark | Puzzles | `seen` (0.3) | `harder` (0.3) | `unseen` (0.4) | Pooled | **Combined `S`** |
|---|---:|---:|---:|---:|---:|---:|
| **Official 1,480-puzzle benchmark (primary)** | 1,480 | `0.6510` (65.10%) | `0.3833` (38.33%) | `0.6087` (60.87%) | — | **`0.5406` (54.06%)** |
| **2,000-puzzle zero-leakage rehearsal** (seed `20261229`) | 2,000 | `394/600` (65.67%) | `210/600` (35.00%) | `485/800` (60.62% micro / 60.58% macro) | `1,089/2,000` (54.45%) | **`0.5266` micro** (`0.5265` macro) |

*Leakage check:* All 2,000 rehearsal prompts (`data/bench_2000.jsonl`, `data/bench_2000_gold.json`) were checked against `55,403` normalized forbidden question keys across existing `data/*.jsonl` and `dev200.jsonl` files (`0` overlap, `0` duplicates).

### Rule & Runtime Compliance (2,000-Puzzle Rehearsal)

- **Validation & schema:** `validate.py` exited `0` (`VALID`, `rows=2000`, `expected=2000`). `0` rows `> 1,024` tokens, `0` answers `> 64` chars or containing newlines.
- **Wall time & headroom:** **22.82 min** (`1,369.2 s`, incl. `14 s` model load) on local RTX 5080 — **97.18 min margin** under the 120-minute cap (19.0% of budget). Estimated runtime for 2,000 puzzles: ~45–64 min on 1× RTX 4000 Ada and ~57–80 min on 1× T4.
- **Throughput & tokens:** `305,522` generated tokens total (mean `152.76` tok/puzzle, `223.1` wall tok/s).
- **Empty / loop / truncation counts:** `48/2,000` empty (`36` loop, `12` trunc@1024; *footnote:* `13` total rows hit `n_tokens == 1024`, including 1 non-empty answer).
- **Model & precision:** Merged `n_params = 1,720,574,976` (`<= 2,000,000,000`), CUDA inference dtype `torch.float16` (T4 / RTX 4000 Ada / RTX 5080 compatible).

---

## 6. Reproducibility, Compliance & Integrity Hashes

- **Parameter cap (`<= 2,000,000,000`):**
  - Merged inference model (`solve.py`): **`1,720,574,976`** (exact `Qwen/Qwen3-1.7B` unique parameter count; LoRA weights merge cleanly via `PeftModel.merge_and_unload()`).
  - Unmerged training model (`sft_v3`, rank-32, `alpha=64`): **`1,755,440,128`** (`34,865,152` trainable, `1.9861%`).
  - Unmerged training model (`sft_v2`, rank-16, `alpha=32`): `1,738,007,552` (`17,432,576` trainable, `1.0030%`).
- **Validation:** `validate.py` reports **`VALID`** for both `out_sft_v3` (`200/200` non-empty, mean `105.0` tok) and `out_sft_v3_dev` (`992/1,000` non-empty, mean `168.8` tok). All answers are single-line strings `<= 64` chars, with `n_tokens <= 1,024` and complete `generations.jsonl` logs.
- **Inference compliance:** Offline execution only (`solve.py --input ... --output-dir ... --weights-dir weights`), greedy decoding (`do_sample=False`), no external solvers, tools, or network calls.
- **Key SHA-256 Hashes** (full `97`-file manifest in `reports/sha256_manifest.json` / `.md`):

| Artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| `weights/base/model-00001-of-00002.safetensors` | 3,441,185,608 | `169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5` |
| `weights/base/model-00002-of-00002.safetensors` | 622,329,984 | `912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9` |
| `weights/adapter/adapter_model.safetensors` (`grpo_v6`) | 139,512,976 | `2c7687aef956f1a11cd56e67cdf312fd369bdff81eeaefbb05303bd87714569c` |
| `runs/adapter_backups/grpo_v5_adapter/adapter_model.safetensors` | 139,512,976 | `19295ce1da220cc3b74d840cb2acd4805373584759fd5d738efa7b5fcfcda2bb` |
| `runs/adapter_backups/sft_v3_adapter/adapter_model.safetensors` | 139,512,976 | `4b93b4562f839eb934d881774af6e5635095678fb1a3187d21befe35f3469fd2` |
| `runs/grpo_v4/adapter/adapter_model.safetensors` | 139,512,976 | `57211c16c5660674ecbbe987d6f93a71a5ed2b0a77e9ec07c43c89717afe2388` |
| `out_grpo_v5/predictions.csv` (`dev200`, `0.8827`) | 5,309 | `97f016e90fcc17660bc7aa773cbff71e5ebcfe6304d5cf941764e1b9c955ca5c` |
| `out_final_dev/predictions.csv` (`dev.jsonl`, `0.6550`) | 28,031 | `54e123f386a60e112586df75b2db3c9b387f3c4b079e75a961961b3a11a82995` |
| `out_final_dev/run_info.json` | 727 | `20023737c5c38eca1cfd28ee9bc3420decbf14d043ed78f322d4e7f13b102ea3` |
| `out_zs/predictions.csv` (baseline ref, `0.4760`) | 5,331 | `3aee99d506a48f193ef7a7dad92d2faf4aa44cfc1c254c944978a313569ca6a6` |

- **Training log provenance:** Complete training config, step-by-step `log_history.jsonl`, `run_summary.json`, and raw stdout/stderr logs are committed under `runs/sft_v3/logs/` (and `runs/sft_v2/logs/`). The prior `sft_v2` adapter is backed up locally at `runs/adapter_backups/sft_v2_adapter/` (`cd1b3193...`).

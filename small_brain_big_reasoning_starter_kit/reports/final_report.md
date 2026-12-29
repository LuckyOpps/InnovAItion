# Small Brain, Big Reasoning: Balanced Multi-Family LoRA SFT of Qwen3-1.7B

**Innov-AI-tion 2027 · Elan & nVision 2027, IIT Hyderabad · Epoch, IITH**  
**Repository:** `LuckyOpps/InnovAItion` (code/logs commit `0ee9a35`)  
**Hardware:** Single NVIDIA GeForce RTX 5080 (16 GB VRAM, Windows, Python 3.12.10, PyTorch `2.11.0+cu128`, `transformers 5.27.1`, `peft 0.22.0`)

---

## 1. Executive Summary

We fine-tune `Qwen/Qwen3-1.7B` (`1,720,574,976` merged parameters — strictly under the `2,000,000,000` competition cap) using LoRA supervised fine-tuning (`bfloat16`, rank 32, `lora_alpha=64`) on a curated, deduplicated, zero-dev-leakage mix of `20,000` step-by-step reasoning puzzles (`data/train_v3.jsonl`). Starting from an audited zero-shot baseline of **`0.4760`** on `dev200` (`4` empty answers, `blood` = `0.240`, `arith` = `0.712`), our winning **`sft_v3`** adapter achieves:

- **`dev200` macro objective:** **`0.8520`** (`+0.3760` vs zero-shot, `+0.0227` vs `sft_v2`), `arith`: `108/125` (`0.864`), `blood`: `63/75` (`0.840`), **`0/200` empty answers**, mean `105.0` tokens/puzzle, `validate.py`: **`VALID`**.
- **Full `data/dev.jsonl` (1,000 puzzles, 8 families):** **`0.6480`** macro objective (**`+0.1170`** over `sft_v2`'s `0.5310`; `+117` puzzles solved), **`8/1,000` empty answers** (down from `21`), mean `168.8` tokens/puzzle, `validate.py`: **`VALID`**.
- **Actual 1,000-puzzle inference runtime:** **`466.8 s` (`7.8 min`)** on a single RTX 5080 — **`15×` under the 120-minute competition limit** (down from `29.7 min` after fixing batching/OOM behavior in `solve.py`).
- **Active adapter weight SHA-256** (`weights/adapter/adapter_model.safetensors`): `4b93b4562f839eb934d881774af6e5635095678fb1a3187d21befe35f3469fd2`.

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

### 3.4 Full 8-Family Breakdown (`data/dev.jsonl`, 1,000 puzzles)

| Family | `out_sft_v2_dev` | `out_sft_v3_dev` | Delta | Notes |
|---|---:|---:|---:|---|
| `arith` | 99/125 (`0.792`) | **108/125 (`0.864`)** | `+0.072` | d1: `39/43`, d2: `36/41`, d3: `33/41`, `0` empty |
| `series` | 78/125 (`0.624`) | **108/125 (`0.864`)** | `+0.240` | Largest gain (`+30` puzzles solved), `0` empty |
| `blood` | **108/125 (`0.864`)** | 101/125 (`0.808`) | `-0.056` | d1: `27/28`, d2: `37/45`, d3: `37/52`, `0` empty |
| `direction` | 80/125 (`0.640`) | **97/125 (`0.776`)** | `+0.136` | `+17` puzzles solved, `0` empty |
| `calendar` | 47/125 (`0.376`) | **68/125 (`0.544`)** | `+0.168` | All `4` v2 truncation empties eliminated |
| `seating` | 36/125 (`0.288`) | **64/125 (`0.512`)** | `+0.224` | `+28` puzzles solved; `1` empty remaining |
| `coding` | 40/125 (`0.320`) | **60/125 (`0.480`)** | `+0.160` | `+20` puzzles solved; `1` empty remaining |
| `scheduling` | **43/125 (`0.344`)** | 42/125 (`0.336`) | `-0.008` | Constraint backtracking bottleneck (`6` empty) |
| **Macro Objective** | `0.5310` | **`0.6480`** | **`+0.1170`** | **`+117` puzzles solved overall** |

---

## 4. Error Analysis & Limitations

Across the full progression, short-circuiting and truncation errors collapsed:

- **Short responses eliminated (`<=30` tokens):** Zero-shot failed `38/75` `dev200` `blood` puzzles in `<=30` tokens (e.g., outputting a naked guess with no reasoning chain). Both `sft_v2` and `sft_v3` achieved **`0/1,000`** responses `<=30` tokens across all 8 families.
- **Truncation & empty answers:** On `dev200`, empty answers dropped `4 → 0` (`100%` eliminated). On full `data/dev.jsonl`, `truncation_cap_1024` dropped **`8 → 1`** (`87.5%` reduction), and total empty answers dropped **`21 → 8`** (`62%` reduction).
- **Remaining `8` empty answers (`out_sft_v3_dev`):** `6` in `scheduling` (`loop_stopped` cycling over partial day assignments, 4 of which actually contain the gold answer inside the reasoning trace), `1` in `seating` (`loop_stopped` on a seat contradiction), and `1` in `coding` (`truncation_cap_1024` repeating `"26-3=23? No,"`). Zero empty answers occur in `arith`, `blood`, `calendar`, `direction`, or `series`.
- **Two primary remaining limitations:**
  1. **`scheduling` plateau (`0.336`):** 5-entity, 3-attribute constraint-satisfaction puzzles require backtracking when forward clue propagation stalls. A 1.7B greedy decoder rarely recovers from an early wrong branch and triggers `LoopStop` after 4 repeated lines. Larger multi-clue scratchpads or rejection-sampled search traces would be the main lever for future work.
  2. **Mild `blood` trade-off (`0.864 → 0.808`):** Relative share of `blood` dropped from `42.0%` (`v2`) to `17.2%` (`v3`) to fund the 6 weaker families. The `24` remaining errors are concentrated in difficulty 3 (`15/24`), led by `generation_flip` (`17`), `inlaw_vs_blood_swap` (`3`), `inverse_direction_swap` (`2`), `collateral_vs_direct` (`1`), and `invalid_vocab_or_format` (`1`, predicting `"sibling"`). Maternal/paternal side swaps and truncations are both **`0/125`**.
  3. **Unseen-family generalization:** The hidden-test objective weights `seen^0.3 × harder^0.3 × unseen^0.4`. Balancing all 8 families with weight decay (`0.01`) mitigates single-family collapse, though zero-shot fallback / broader instruction diversity remains untested on true unseen families.

### Out-of-Distribution Smoke Test & Limitations

To probe generalization beyond `data/dev.jsonl`, we ran 4 hand-written unseen prompts side-by-side (base zero-shot vs locked `sft_v3`, `fp16` on `cuda:0`):

- **`unseen-blood-1`** (*"the wife of the father of my wife's brother"*, expected `mother-in-law`): `sft_v3` answered `daughter-in-law` (`70` tok) by dropping the `"father of"` hop and flipping generation (`wife's brother → son`), while base zero-shot answered `sister` (`14` tok).
- **`unseen-arith-1`** (*Pipe A 12h, Pipe B 36h, 6h together then Pipe A closed*, expected `18`): `sft_v3` answered `114` (`118` tok) by inverting `(1/3) / (1/36)` into `3 * 36 = 108` — a concise-SFT over-compression tradeoff vs base zero-shot's correct `18` (`306` tok).
- **`unseen-series-1`** (`97` in `80` tok vs `225` tok) and **`unseen-sched-1`** (`Wednesday` in `72` tok vs `178` tok): both stayed accurate and `2.5×–2.8×` shorter with `sft_v3`.

`sft_v3` remains locked as the promoted submission adapter (`weights/adapter/`, SHA-256 `4b93b4562f839eb934d881774af6e5635095678fb1a3187d21befe35f3469fd2`) with full compliance verified: **`1,720,574,976`** merged parameters (`< 2,000,000,000`), **`7.8 min`** actual 1,000-puzzle runtime (`< 120 min`), **`0.6480`** on full `data/dev.jsonl`, and `validate.py` passing **`VALID`**.

---

## 5. Reproducibility, Compliance & Integrity Hashes

- **Parameter cap (`<= 2,000,000,000`):**
  - Merged inference model (`solve.py`): **`1,720,574,976`** (exact `Qwen/Qwen3-1.7B` unique parameter count; LoRA weights merge cleanly via `PeftModel.merge_and_unload()`).
  - Unmerged training model (`sft_v3`, rank-32, `alpha=64`): **`1,755,440,128`** (`34,865,152` trainable, `1.9861%`).
  - Unmerged training model (`sft_v2`, rank-16, `alpha=32`): `1,738,007,552` (`17,432,576` trainable, `1.0030%`).
- **Validation:** `validate.py` reports **`VALID`** for both `out_sft_v3` (`200/200` non-empty, mean `105.0` tok) and `out_sft_v3_dev` (`992/1,000` non-empty, mean `168.8` tok). All answers are single-line strings `<= 64` chars, with `n_tokens <= 1,024` and complete `generations.jsonl` logs.
- **Inference compliance:** Offline execution only (`solve.py --input ... --output-dir ... --weights-dir weights`), greedy decoding (`do_sample=False`), no external solvers, tools, or network calls.
- **Key SHA-256 Hashes** (full 58-file manifest in `reports/sha256_manifest.json` / `.md`):

| Artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| `weights/base/model-00001-of-00002.safetensors` | 3,441,185,608 | `169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5` |
| `weights/base/model-00002-of-00002.safetensors` | 622,329,984 | `912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9` |
| `weights/adapter/adapter_model.safetensors` (`sft_v3`) | 139,512,976 | `4b93b4562f839eb934d881774af6e5635095678fb1a3187d21befe35f3469fd2` |
| `weights/adapter/adapter_config.json` | 1,242 | `c04a0252c1fd7ff907b98dd1b35501751fb94568f2d2d2ac60ac4955e2ece0e3` |
| `out_sft_v3/predictions.csv` (`dev200`) | 5,280 | `5bbebecaa3e870447435a8ad6680aef3624fd2c834f3cd9ad7a6588d333d26b4` |
| `out_sft_v3_dev/predictions.csv` (`dev.jsonl`) | 28,013 | `2319daedee3aa95d006a442a3b1c55f660ebf786eda4c0ad82248399fd233c9b` |
| `out_sft_v3_dev/generations.jsonl` | 579,139 | `83f5a2cf4f2a93d76660c1a9d096b218710dddf0823d200d9e99b0c1c3e2162e` |
| `out_sft_v3_dev/run_info.json` | 727 | `0867b5389e29fae3cc44f6b6bf2c722499843236d947400c8bf9319d4a571cd6` |
| `out_zs/predictions.csv` (baseline ref) | 5,331 | `3aee99d506a48f193ef7a7dad92d2faf4aa44cfc1c254c944978a313569ca6a6` |
| `runs/sft_v3/logs/run_summary.json` | 290 | `f52f8a42712186da8c1ba5b447b56e03b4057a0a767ba5397ac7f07ef60f410e` |

- **Training log provenance:** Complete training config, step-by-step `log_history.jsonl`, `run_summary.json`, and raw stdout/stderr logs are committed under `runs/sft_v3/logs/` (and `runs/sft_v2/logs/`). The prior `sft_v2` adapter is backed up locally at `runs/adapter_backups/sft_v2_adapter/` (`cd1b3193...`).

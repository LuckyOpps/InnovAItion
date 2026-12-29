# Small Brain, Big Reasoning: starter kit

Innov-AI-tion 2027 · Elan & nVision 2027, IIT Hyderabad · Epoch, IITH. The problem statement (PS) is binding.

## Files

| File | Purpose |
|---|---|
| `data/train.jsonl` | 50,000 puzzles with answers and step-by-step solutions |
| `data/dev.jsonl` | 1,000 labelled puzzles for local evaluation |
| `data/dev_unlabeled.jsonl` | 1,000 puzzles in the hidden-test format (`id`, `question`) |
| `solve.py` | Inference script in the required submission format |
| `train_sft.py` | Baseline LoRA fine-tuning; also writes the required `logs/` folder |
| `evaluate.py` | Official scorer |
| `validate.py` | Checks your output files before submission |
| `quickstart.ipynb` | End-to-end baseline on Kaggle, about 30 minutes |

Each puzzle has these fields: `id`, `family`, `difficulty` (1-3), `answer_type`, `question`, `answer` and `solution`.

## Quickstart (Kaggle)
1. Upload this zip as a private Kaggle dataset.
2. Create a notebook with a GPU accelerator.
3. Attach your kit dataset and the model **Qwen 3 → transformers → 1.7b**.
4. Import and run `quickstart.ipynb`.

## Commands
```bash
python train_sft.py --model Qwen/Qwen3-1.7B --train data/train.jsonl --out runs/sft --n 8000
python solve.py --input data/dev_unlabeled.jsonl --output-dir out/ --weights-dir weights/   # weights/base, weights/adapter
python evaluate.py out/predictions.csv data/dev.jsonl --details      # score on labelled puzzles
python validate.py out/predictions.csv data/dev_unlabeled.jsonl out/generations.jsonl
```

## Notes
- **Answer extraction:** the answer is read from the last `ANSWER:` line of the model output. Put only the answer on that line.
- **Score:** seen^0.3 × harder^0.3 × unseen^0.4, with accuracy averaged over puzzle families within each split.
- **Baseline objective** (Qwen3-1.7B, on a set built like the hidden test):

  | | Objective |
  |---|---|
  | Zero-shot | 0.245 |
  | LoRA SFT | 0.213 |

  Fine-tuning on this data alone hurts unseen puzzle types.

## Local Experiments & Ablations (`Qwen/Qwen3-1.7B`, RTX 5080)

### Environment Setup (Windows PowerShell)
```powershell
$env:USE_HUB_KERNELS="0"
$env:DISABLE_KERNEL_MAPPING="1"
$env:PYTHONUTF8="1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING="1"
```
Both `solve.py` and `train_sft.py` now explicitly use UTF-8 file I/O. Merged parameter count at inference is **`1,720,574,976`** (strictly under the `2,000,000,000` cap; unmerged LoRA training counts: `sft_v2` rank-16 = `1,738,007,552`, `sft_v3` rank-32 = `1,755,440,128`).

### Winning Adapter: `grpo_v6` (`weights/adapter/`, tag `grpo_v6-final`)
- **Local 3-split competition metric (`S = seen^0.3 × harder^0.3 × unseen^0.4`):** **`0.5406`** (**`+0.0183`** vs `grpo_v5` `0.5223`, **`+0.0276`** vs `sft_v3` `0.5130`)
  - `seen` (`data/dev.jsonl`, 1,000): **`0.6510`** (`14` empty, `168.6` tok, `VALID`)
  - `harder` (`data/eval_harder_local.jsonl`, 240, d4–d5): **`0.3833`** (`7` empty vs `26` in `v5`, `221.5` tok, `VALID`)
  - `unseen` (`data/eval_unseen_local.jsonl`, 240, BBH + Zebra): **`0.6087`** (`+0.0484` vs `v5`, `6` empty, `144.9` tok, `VALID`)
- **Reliability & runtime:** Total empty answers cut **`-49.1%`** (`53 → 27`), loops cut **`-31.3%`** (`32 → 22`), truncations cut **`-77.3%`** (`22 → 5`), weighted mean `173.3` tok/puzzle, projected 2,000-puzzle runtime **`39.6 min`** (`3×` under 120-min limit).
- **Active adapter SHA-256** (`weights/adapter/adapter_model.safetensors`): `2c7687aef956f1a11cd56e67cdf312fd369bdff81eeaefbb05303bd87714569c`
- **Backups preserved untouched:**
  - `runs/adapter_backups/grpo_v5_adapter/` (`19295ce1da220cc3b74d840cb2acd4805373584759fd5d738efa7b5fcfcda2bb`)
  - `runs/adapter_backups/sft_v3_adapter/` (`4b93b4562f839eb934d881774af6e5635095678fb1a3187d21befe35f3469fd2`, Git tag `sft_v3-final`)

### 3-Split Headline Comparison (`S = seen^0.3 × harder^0.3 × unseen^0.4`)

| Model | `seen` (0.3) | `harder` (0.3) | `unseen` (0.4) | **Combined `S`** | Empty (`s/h/u`, tot) | Mean Tok | Wall s (1,480) | Proj 2,000 (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sft_v3` | `0.6480` | `0.3792` | `0.5402` | `0.5130` | 8/12/14 (`34`) | 178.4 | 1,137 | `25.6` |
| `grpo_v5` | **`0.6550`** | `0.3792` | `0.5603` | `0.5223` | 16/26/11 (`53`) | 185.9 | 1,569 | `35.3` |
| **`grpo_v6`** | `0.6510` | **`0.3833`** | **`0.6087`** | **`0.5406`** | 14/7/6 (**`27`**) | **`173.3`** | 1,757 | **`39.6`** |

### Side-by-Side Ablation Results

| Run | Eval Set | Adapter | Params | Objective | `arith` | `blood` | Empty | Mean Tok | Wall (s) | Proj 1,000 (min) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `out_zs` | `dev200.jsonl` | `None` (zero-shot) | 1,720,574,976 | `0.4760` | 89/125 (`0.712`) | 18/75 (`0.240`) | 4 | 155.1 | 480.0 | `40.0` |
| `out_sft`\* | `dev200.jsonl` | `None` (zero-shot) | 1,720,574,976 | `0.4760` | 89/125 (`0.712`) | 18/75 (`0.240`) | 4 | 155.1 | 528.2 | `44.0` |
| `out_sft_v2` | `dev200.jsonl` | `weights\adapter` (`sft_v2`) | 1,720,574,976 | `0.8293` | 99/125 (`0.792`) | 65/75 (`0.867`) | 0 | 103.2 | 47.2 | `3.9` |
| `out_sft_v3` | `dev200.jsonl` | `weights\adapter` (`sft_v3`) | 1,720,574,976 | `0.8520` | 108/125 (`0.864`) | 63/75 (`0.840`) | 0 | 105.0 | 186.3 | `15.5` |
| `out_grpo_v4` | `dev200.jsonl` | `runs/grpo_v4/adapter` | 1,720,574,976 | `0.8587` | 108/125 (`0.864`) | 64/75 (`0.853`) | 0 | 105.3 | 74.0 | `6.2` |
| **`out_grpo_v5`** | `dev200.jsonl` | `weights\adapter` (`grpo_v5`) | 1,720,574,976 | **`0.8827`** | **109/125 (`0.872`)** | **67/75 (`0.893`)** | 1 | 105.8 | 74.0 | **`6.2`** |
| `out_sft_v2_dev` | `data/dev.jsonl` | `weights\adapter` (`sft_v2`) | 1,720,574,976 | `0.5310` | 99/125 (`0.792`) | 108/125 (`0.864`) | 21 | 174.1 | 1,780.2 | `29.7` |
| `out_sft_v3_dev` | `data/dev.jsonl` | `weights\adapter` (`sft_v3`) | 1,720,574,976 | `0.6480` | 108/125 (`0.864`) | 101/125 (`0.808`) | **8** | **168.8** | **466.8** | **`7.8`** |
| `out_grpo_v4_dev` | `data/dev.jsonl` | `runs/grpo_v4/adapter` | 1,720,574,976 | `0.6480` | 108/125 (`0.864`) | 104/125 (`0.832`) | 16 | 168.9 | 592.0 | `9.9` |
| **`out_final_dev`** | `data/dev.jsonl` | `weights\adapter` (`grpo_v5`) | 1,720,574,976 | **`0.6550`** | **109/125 (`0.872`)** | **111/125 (`0.888`)** | 16 | 171.1 | 652.4 | **`10.9`** |

\* Audit finding: `out_sft/run_info.json` recorded `"adapter": null` and matched `out_zs/` byte-for-byte (SHA-256 identical); `weights/adapter/` was not yet wired when `out_sft` was executed.

### Full 8-Family Breakdown (`data/dev.jsonl`, 1,000 puzzles)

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

- **Separate unlabeled format/runtime check (`sft_v2` on `data/dev_unlabeled.jsonl`, `u00000`–`u00999`, 0 overlap with `data/dev.jsonl`)**: `979/1,000` non-empty, `VALID`, `957s` (`16.0 min`), mean `173.5 tok/puzzle`.

### Bugs Fixed
1. **Unwired baseline adapter**: `out_sft` ran with `adapter: null` (matching `out_zs`); wired adapters explicitly and verified non-null `run_info.json` + distinct `predictions.csv` SHA-256 hashes.
2. **UTF-8 safety (`solve.py`, `train_sft.py`)**: added explicit `encoding="utf-8"`/`utf-8-sig` on all file reads/writes.
3. **PyTorch `2.11` OOM recovery (`solve.py`)**: CUDA OOM raised `torch.AcceleratorError`, bypassing `except torch.cuda.OutOfMemoryError:`. Lowered default `BATCH` `48 → 24` (eliminated KV-cache VRAM thrashing, cutting 1,000-puzzle inference from `29.7 min` to **`7.8 min`**) and broadened OOM handling to catch any exception containing `"out of memory"`.
4. **Training throughput & `transformers 5.27.1` compatibility (`train_sft.py`)**: added `--group-by-length` using `train_sampling_strategy="group_by_length"` for `transformers >= 5.0` (and `group_by_length=True` for `< 5.0`), `--lora-alpha`, `--weight-decay`, `--seed`, and bumped `max_len` to `1280` (`0` truncated sequences across 20k rows; speed jumped `1,358 → 3,006 tok/s`, peak VRAM dropped `15.7 → 10.7 GiB`).
5. **Synthetic pointing-puzzle name leakage (`scripts/build_v2_dataset.py`)**: removed leaked internal graph node names from pointing-style CoT solutions and added explicit inverse relation steps.

### Error Analysis Summary (`dev200` & `data/dev.jsonl`)
- Baseline `out_sft` (`dev200`) had `4` empty answers (`2` `loop_stopped` arith, `1` `truncation_cap_1024` arith, `1` `truncation_cap_1024` blood) and `57/75` `blood` errors (`43` `generation_flip` = `75.4%`, `38/75` responses ≤30 tokens).
- `out_sft_v2` eliminated all `4` `dev200` empty answers (`0/200`) and all `<=30`-token outputs (`0/1,000`), reaching `blood` `65/75` (`0.867`) on `dev200` and `108/125` (`0.864`) on `dev.jsonl` (`21` empty answers across other families).
- `out_sft_v3` kept `0/200` empty answers on `dev200` (`generation_flip`: `43 → 7`, `side_swap`: `0`, `truncated`: `0`), cut full `dev.jsonl` empty answers from `21 → 8` (`truncation_cap_1024`: `8 → 1`, `loop_stopped`: `13 → 7`), and boosted full `dev.jsonl` macro objective from `0.5310 → 0.6480` (`+117` puzzles solved).

### Training Runs & Artifacts
- **`v2` mix (`scripts/build_v2_dataset.py`)**: `8,000` unique zero-leakage rows (`6,800` `train.jsonl`, `800` synthetic 3–5 hop `blood`, `400` strict concise `ANSWER:`). `runs/sft_v2/`: `rank=16`, `lr=1.5e-4`, `bf16`, `max_len=1024`, `500` steps, `1,915.5s`, loss `1.472 → 0.04089` (avg `0.1578`). Backup saved in `runs/adapter_backups/sft_v2_adapter/` (SHA-256 `cd1b31933c1f13f193792b87c652cb8322e6ab1942efd6730d95ddaacbbb8803`).
- **`v3` mix (`scripts/build_v3_dataset.py`)**: `20,000` unique zero-leakage rows (`18,600` balanced `train.jsonl` across all 8 families, `1,000` synthetic 3–5 hop `blood`, `400` strict concise `ANSWER:`). `runs/sft_v3/`: `rank=32`, `alpha=64`, `lr=1.5e-4`, `weight_decay=0.01`, `bf16`, `max_len=1280`, `group_by_length`, `micro_bs=2`, `grad_accum=8`, `1,250` steps, `2,278.8s` (`3,006.5 tok/s`), loss `1.385 → 0.01539` (avg `0.09632`).
- **GRPO/RLVR stage (`scripts/train_grpo_v4.py`)**: Pure-PyTorch dual-adapter trainer (`"default"` trainable + `"ref"` frozen `sft_v3` KL anchor, `+1.0` exact match, `+0.1` strict `ANSWER:` bonus, `-bad_penalty` for empty/loop/truncation, `beta=0.02`, `max_comp=640`, `LoopStop`).
  - `grpo_v4` (`data/train_v4_rl.jsonl`, `0` dev & `0` `v3` overlap): `320` prompts (`G=4`, `temp=0.85`, `lr=5e-6`, `bad_penalty=0.5`), `130` informative (`40.6%`), `33` steps, `2,054.6s`, `reward_mean=+0.5995`, `exact_rate=0.5086`, `kl=0.0004`, adapter SHA-256 `57211c16c5660674ecbbe987d6f93a71a5ed2b0a77e9ec07c43c89717afe2388`.
  - **`grpo_v5` (promoted)** (`data/train_v5_rl.jsonl`, `1,200` prompts, `0` dev & `0` `v3` overlap, d1–d2 shifted `scheduling`/`seating` + `80` nested `blood` + `40` work-rate/fraction `arith`): `480` prompts (`G=6`, `temp=1.0`, `lr=1e-5`, `bad_penalty=1.0`, `grad_accum_prompts=2`), **`263` informative (`54.8%`)**, **`132` steps**, `4,458.2s`, **`reward_mean=+0.6467`**, **`exact_rate=0.5538`**, `fmt_rate=0.9913`, `empty_rate=0.0063`, `kl=0.0043`.
- Reports & manifests:
  - [`reports/final_report.md`](reports/final_report.md)
  - [`reports/demo_script_3min.md`](reports/demo_script_3min.md)
  - [`reports/submission_packaging.md`](reports/submission_packaging.md)
  - [`reports/error_analysis_out_sft_v3_dev1000.md`](reports/error_analysis_out_sft_v3_dev1000.md)
  - [`reports/error_analysis_out_grpo_v4_dev1000.md`](reports/error_analysis_out_grpo_v4_dev1000.md)
  - [`reports/error_analysis_out_grpo_v5_dev1000.md`](reports/error_analysis_out_grpo_v5_dev1000.md)
  - [`reports/ablation_table.md`](reports/ablation_table.md)
  - [`reports/sha256_manifest.md`](reports/sha256_manifest.md) (`.json`, `97` files hashed)

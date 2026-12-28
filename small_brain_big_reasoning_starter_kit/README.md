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
Both `solve.py` and `train_sft.py` now explicitly use UTF-8 file I/O. Merged parameter count at inference is **`1,720,574,976`** (strictly under the `2,000,000,000` cap; unmerged LoRA rank-16 training count is `1,738,007,552`).

### Side-by-Side Ablation Results

| Run | Eval Set | Adapter | Params | Objective | `arith` | `blood` | Empty | Mean Tok | Wall (s) | Proj 1,000 (min) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `out_zs` | `dev200.jsonl` | `None` (zero-shot) | 1,720,574,976 | **`0.4760`** | 89/125 (`0.712`) | 18/75 (`0.240`) | 4 | 155.1 | 480.0 | `40.0` |
| `out_sft`\* | `dev200.jsonl` | `None` (zero-shot) | 1,720,574,976 | **`0.4760`** | 89/125 (`0.712`) | 18/75 (`0.240`) | 4 | 155.1 | 528.2 | `44.0` |
| `out_sft_v2` | `dev200.jsonl` | `weights\adapter` (`sft_v2`) | 1,720,574,976 | **`0.8293`** | 99/125 (`0.792`) | 65/75 (`0.867`) | 0 | 103.2 | 47.2 | `3.9` |
| `out_sft_v2_dev` | `data/dev.jsonl` | `weights\adapter` (`sft_v2`) | 1,720,574,976 | **`0.5310`** | 99/125 (`0.792`) | 108/125 (`0.864`) | 21 | 174.1 | 1,780.2 | `29.7` |

\* Audit finding: `out_sft/run_info.json` recorded `"adapter": null` and matched `out_zs/` byte-for-byte (SHA-256 identical); `weights/adapter/` was not yet wired when `out_sft` was executed.

- **Full 8-family breakdown (`out_sft_v2_dev`, `data/dev.jsonl`, 1,000 puzzles, `VALID`)**:
  - `blood`: `108/125 = 0.864` (d1: `28/28`, d2: `41/45`, d3: `39/52`)
  - `arith`: `99/125 = 0.792`
  - `direction`: `80/125 = 0.640`
  - `series`: `78/125 = 0.624`
  - `calendar`: `47/125 = 0.376`
  - `scheduling`: `43/125 = 0.344`
  - `coding`: `40/125 = 0.320`
  - `seating`: `36/125 = 0.288`
- **Separate unlabeled format/runtime check (`data/dev_unlabeled.jsonl`, `u00000`–`u00999`, 0 overlap with `data/dev.jsonl`)**: `979/1,000` non-empty, `VALID`, `957s` (`16.0 min`), mean `173.5 tok/puzzle`.

### Error Analysis Summary (`dev200`)
- Baseline `out_sft` had `4` empty answers (`2` `loop_stopped` arith, `1` `truncation_cap_1024` arith, `1` `truncation_cap_1024` blood) and `57/75` `blood` errors (`43` `generation_flip` = `75.4%`, `5` `inlaw_vs_blood_swap`, `3` `collateral_vs_direct`, `2` `inverse_direction_swap`, `1` `truncation_empty`, `3` other). `38/75` baseline `blood` generations were ≤30 tokens (skipping multi-hop reasoning).
- `out_sft_v2` eliminated all `4` empty answers (`0/200`) and reduced `blood` errors from `57` → `10` (`82.5%` reduction; `generation_flip`: `43` → `8`, `inlaw_vs_blood_swap`: `5` → `1`, `collateral_vs_direct`: `3` → `0`, `inverse_direction_swap`: `2` → `0`, `truncation_empty`: `1` → `0`).

### `v2` Training Mix & Artifacts
- Mix script: [`scripts/build_v2_dataset.py`](scripts/build_v2_dataset.py) → `data/train_v2.jsonl` (`8,000` unique, zero-dev-leakage examples: `6,800` stratified `train.jsonl` across all 8 families, `800` verified synthetic 3–5 hop `blood` puzzles with explicit generation tracking, `400` strict concise `ANSWER:` formatting examples).
- Training run: `train_sft.py --bf16 --n 8000 --epochs 1 --lr 1.5e-4 --rank 16 --max-len 1024 --micro-bs 4 --grad-accum 4` → `runs/sft_v2/` (`500` steps, `1,915.5s`, train loss `1.472` → `0.04089`, avg `0.1578`, logs under `runs/sft_v2/logs/`).
- Active adapter SHA-256 (`weights/adapter/adapter_model.safetensors`): `cd1b31933c1f13f193792b87c652cb8322e6ab1942efd6730d95ddaacbbb8803`.
- Reports & manifests:
  - [`reports/error_analysis_out_sft_dev200.md`](reports/error_analysis_out_sft_dev200.md)
  - [`reports/error_analysis_out_sft_v2_dev200.md`](reports/error_analysis_out_sft_v2_dev200.md)
  - [`reports/error_analysis_out_sft_v2_dev1000.md`](reports/error_analysis_out_sft_v2_dev1000.md)
  - [`reports/train_v2_mix_report.md`](reports/train_v2_mix_report.md)
  - [`reports/ablation_table.md`](reports/ablation_table.md)
  - [`reports/sha256_manifest.md`](reports/sha256_manifest.md) (`.json`)

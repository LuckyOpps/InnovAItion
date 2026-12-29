# Manual Advanced Puzzle Benchmark Comparison (`data/eval_advanced_puzzles.jsonl`)

- **Puzzles:** `200` (`40` per family across 5 advanced families)
- **Inputs / Labels:** `data/eval_advanced_inputs.jsonl` & `data/eval_advanced_labels.jsonl` (via `scripts/prepare_adv_eval.py`)
- **Validation:** Both `out_grpo_v5_adv` and `out_sft_v3_adv` passed `validate.py` (`VALID`) at `1,720,574,976` merged parameters
- **Safety check:** `weights/adapter/` (`grpo_v5`, `19295ce1...`) and `runs/adapter_backups/sft_v3_adapter/` (`sft_v3`, `4b93b456...`) verified untouched

## Overall Summary

| Model | Overall Acc | Correct / Total | Empty | Loop (`>=4` rep) | Trunc (`>=1024`) | Mean Tok | Wall (s) | `validate.py` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `grpo_v5` | **`0.3250`** | 65/200 | 14 | 8 | 6 | 161.1 | 911.8 | `VALID` |
| `sft_v3` | **`0.3150`** | 63/200 | 4 | 2 | 2 | 134.9 | 640.0 | `VALID` |

## Per-Family Accuracy

| Family | `answer_type` | `grpo_v5` | `sft_v3` | Delta (`v5 - v3`) |
|---|---|---:|---:|---:|
| `coding_2step` | `sequence` | 1/40 (`0.025`) | 0/40 (`0.000`) | `+0.025` |
| `calendar_century` | `day` | 17/40 (`0.425`) | 15/40 (`0.375`) | `+0.050` |
| `arith_3pipe` | `decimal` | 2/40 (`0.050`) | 2/40 (`0.050`) | `+0.000` |
| `blood_nested` | `word` | 23/40 (`0.575`) | 21/40 (`0.525`) | `+0.050` |
| `zebra_mini` | `name` | 22/40 (`0.550`) | 25/40 (`0.625`) | `-0.075` |

## Empty Answer Breakdown by Family

- **`grpo_v5` (14 empty):** `{'calendar_century': 7, 'zebra_mini': 7}`
- **`sft_v3` (4 empty):** `{'calendar_century': 2, 'zebra_mini': 2}`

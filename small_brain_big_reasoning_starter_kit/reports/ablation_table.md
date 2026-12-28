# Side-by-Side Ablation Table

## Summary Metrics

| Run | Eval Set | Adapter | Params | Objective | `arith` | `blood` | Empty | Mean Tok | Wall (s) | Proj 1,000 (min) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `out_zs` | `dev200.jsonl` | `None` (zero-shot) | 1,720,574,976 | **`0.4760`** | 89/125 (`0.712`) | 18/75 (`0.240`) | 4 | 155.1 | 480.0 | `40.0` |
| `out_sft` | `dev200.jsonl` | `None` (zero-shot) | 1,720,574,976 | **`0.4760`** | 89/125 (`0.712`) | 18/75 (`0.240`) | 4 | 155.1 | 528.2 | `44.0` |
| `out_sft_v2` | `dev200.jsonl` | `weights\adapter` | 1,720,574,976 | **`0.8293`** | 99/125 (`0.792`) | 65/75 (`0.867`) | 0 | 103.2 | 47.2 | `3.9` |
| `out_sft_v2_dev1000` | `data/dev.jsonl` | `weights\adapter` | 1,720,574,976 | **`0.5310`** | 99/125 (`0.792`) | 108/125 (`0.864`) | 21 | 174.1 | 1780.2 | `29.7` |

## Full 8-Family Breakdown (`data/dev.jsonl`)

| Family | `out_sft_v2_dev1000` |
|---|---:|
| `arith` | 99/125 (`0.792`) |
| `blood` | 108/125 (`0.864`) |
| `calendar` | 47/125 (`0.376`) |
| `coding` | 40/125 (`0.320`) |
| `direction` | 80/125 (`0.640`) |
| `scheduling` | 43/125 (`0.344`) |
| `seating` | 36/125 (`0.288`) |
| `series` | 78/125 (`0.624`) |
| **Macro Objective** | **`0.5310`** |

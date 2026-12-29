# Local 3-Split Generalization Benchmark (`S = seen^0.3 × harder^0.3 × unseen^0.4`)

- **Metric:** `S = seen^0.3 × harder^0.3 × unseen^0.4` (floor `0.01`; macro-averaged over families per split)
- **Splits:** `seen` = `data/dev.jsonl` (1,000, reused), `harder` = `data/eval_harder_local.jsonl` (240, d4–d5), `unseen` = `data/eval_unseen_local.jsonl` (240, sources: `{'hf_lukaemon_bbh': 162, 'offline_fallback': 78}`)
- **Winner on `S`:** **`grpo_v5`** (`sft_v3`: `0.5130` vs `grpo_v5`: `0.5223`, delta: `+0.0093`)
- **Active `weights/adapter/` untouched:** evaluated via `solve.py --adapter-dir`

## Headline Comparison

| Model | `seen` (0.3) | `harder` (0.3) | `unseen` (0.4) | **Combined `S`** | Empty (`s/h/u`) | Mean Tok (`s/h/u`) | Wall s (`s/h/u`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sft_v3` | `0.6480` | `0.3792` | `0.5402` | **`0.5130`** | 8/12/14 | 169/225/172 | 467/308/363 |
| `grpo_v5` | `0.6550` | `0.3792` | `0.5603` | **`0.5223`** | 16/26/11 | 171/267/167 | 623/509/436 |

## Per-Family Breakdown — `harder`

| Family | `sft_v3` | `grpo_v5` | Delta |
|---|---:|---:|---:|
| `arith` | 6/30 (`0.200`) | 5/30 (`0.167`) | `-0.033` |
| `blood` | 17/30 (`0.567`) | 20/30 (`0.667`) | `+0.100` |
| `calendar` | 1/30 (`0.033`) | 2/30 (`0.067`) | `+0.033` |
| `coding` | 0/30 (`0.000`) | 0/30 (`0.000`) | `+0.000` |
| `direction` | 18/30 (`0.600`) | 18/30 (`0.600`) | `+0.000` |
| `scheduling` | 19/30 (`0.633`) | 16/30 (`0.533`) | `-0.100` |
| `seating` | 20/30 (`0.667`) | 19/30 (`0.633`) | `-0.033` |
| `series` | 10/30 (`0.333`) | 11/30 (`0.367`) | `+0.033` |

## Per-Family Breakdown — `unseen`

| Family | `sft_v3` | `grpo_v5` | Delta |
|---|---:|---:|---:|
| `bbh_boolean` | 24/30 (`0.800`) | 24/30 (`0.800`) | `+0.000` |
| `bbh_fallacies` | 14/31 (`0.452`) | 16/31 (`0.516`) | `+0.065` |
| `bbh_logical_ded` | 10/28 (`0.357`) | 13/28 (`0.464`) | `+0.107` |
| `bbh_tracking` | 10/29 (`0.345`) | 13/29 (`0.448`) | `+0.103` |
| `bbh_web_of_lies` | 24/34 (`0.706`) | 17/34 (`0.500`) | `-0.206` |
| `bbh_word_sorting` | 14/30 (`0.467`) | 12/30 (`0.400`) | `-0.067` |
| `zebra_logic` | 38/58 (`0.655`) | 46/58 (`0.793`) | `+0.138` |

## Top Failure Families (Lowest Accuracy)

### `sft_v3`
| Split | Family | Correct | Total | Acc |
|---|---|---:|---:|---:|
| `harder` | `coding` | 0 | 30 | `0.000` |
| `harder` | `calendar` | 1 | 30 | `0.033` |
| `harder` | `arith` | 6 | 30 | `0.200` |
| `harder` | `series` | 10 | 30 | `0.333` |
| `seen` | `scheduling` | 42 | 125 | `0.336` |
| `unseen` | `bbh_tracking` | 10 | 29 | `0.345` |
| `unseen` | `bbh_logical_ded` | 10 | 28 | `0.357` |
| `unseen` | `bbh_fallacies` | 14 | 31 | `0.452` |

### `grpo_v5`
| Split | Family | Correct | Total | Acc |
|---|---|---:|---:|---:|
| `harder` | `coding` | 0 | 30 | `0.000` |
| `harder` | `calendar` | 2 | 30 | `0.067` |
| `harder` | `arith` | 5 | 30 | `0.167` |
| `seen` | `scheduling` | 39 | 125 | `0.312` |
| `harder` | `series` | 11 | 30 | `0.367` |
| `unseen` | `bbh_word_sorting` | 12 | 30 | `0.400` |
| `unseen` | `bbh_tracking` | 13 | 29 | `0.448` |
| `unseen` | `bbh_logical_ded` | 13 | 28 | `0.464` |

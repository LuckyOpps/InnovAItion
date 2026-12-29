# Go / No-Go Comparison: `grpo_v6` vs `grpo_v5` (and `sft_v3`)

- **Recommendation:** **PROMOTE `grpo_v6`** *(awaiting user confirmation — `weights/adapter/` has NOT been modified)*
- **Combined Metric (`S = seen^0.3 × harder^0.3 × unseen^0.4`):** `grpo_v5`: **`0.5223`** → `grpo_v6`: **`0.5406`** (**`+0.0183`** vs `v5`, **`+0.0276`** vs `sft_v3`)
- **Validation (`validate.py`):** `VALID` on all 3 splits (`seen`, `harder`, `unseen`)
- **Merged Parameter Count:** **`1,720,574,976`** (strictly under `2,000,000,000` cap)
- **`grpo_v6` Adapter SHA-256 (`runs/grpo_v6/adapter/adapter_model.safetensors`):** `2c7687aef956f1a11cd56e67cdf312fd369bdff81eeaefbb05303bd87714569c`
- **Safety Verification:** `weights/adapter/` untouched (`grpo_v5`, `19295ce1da220cc3b74d840cb2acd4805373584759fd5d738efa7b5fcfcda2bb`) · `sft_v3` backup untouched (`4b93b4562f839eb934d881774af6e5635095678fb1a3187d21befe35f3469fd2`)

## Headline 3-Split Table

| Model | `seen` (0.3) | `harder` (0.3) | `unseen` (0.4) | **Combined `S`** | Empty (`s/h/u`, tot) | Loops (`s/h/u`, tot) | Trunc (`s/h/u`, tot) | Mean Tok | Wall s (1,480) | Proj 2,000 (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sft_v3` | `0.6480` | `0.3792` | `0.5402` | **`0.5130`** | 8/12/14 (**34**) | 7/8/11 (26) | 1/4/3 (8) | 178.4 | 1137 | **`25.6`** |
| `grpo_v5` | `0.6550` | `0.3792` | `0.5603` | **`0.5223`** | 16/26/11 (**53**) | 13/11/8 (32) | 4/15/3 (22) | 185.9 | 1569 | **`35.3`** |
| `grpo_v6` | `0.6510` | `0.3833` | `0.6087` | **`0.5406`** | 14/7/6 (**27**) | 13/6/3 (22) | 1/1/3 (5) | 173.3 | 1757 | **`39.6`** |

## Per-Family Breakdown — `seen` (`data/dev.jsonl`, 1,000)

| Family | `sft_v3` | `grpo_v5` | **`grpo_v6`** | `v6 - v5` |
|---|---:|---:|---:|---:|
| `arith` | 108/125 (`0.864`) | 109/125 (`0.872`) | **108/125 (`0.864`)** | `-0.008` |
| `blood` | 101/125 (`0.808`) | 111/125 (`0.888`) | **107/125 (`0.856`)** | `-0.032` |
| `calendar` | 68/125 (`0.544`) | 73/125 (`0.584`) | **73/125 (`0.584`)** | `+0.000` |
| `coding` | 60/125 (`0.480`) | 61/125 (`0.488`) | **60/125 (`0.480`)** | `-0.008` |
| `direction` | 97/125 (`0.776`) | 97/125 (`0.776`) | **99/125 (`0.792`)** | `+0.016` |
| `scheduling` | 42/125 (`0.336`) | 39/125 (`0.312`) | **40/125 (`0.320`)** | `+0.008` |
| `seating` | 64/125 (`0.512`) | 59/125 (`0.472`) | **55/125 (`0.440`)** | `-0.032` |
| `series` | 108/125 (`0.864`) | 106/125 (`0.848`) | **109/125 (`0.872`)** | `+0.024` |

## Per-Family Breakdown — `harder` (`data/eval_harder_local.jsonl`, 240)

| Family | `sft_v3` | `grpo_v5` | **`grpo_v6`** | `v6 - v5` |
|---|---:|---:|---:|---:|
| `arith` | 6/30 (`0.200`) | 5/30 (`0.167`) | **5/30 (`0.167`)** | `+0.000` |
| `blood` | 17/30 (`0.567`) | 20/30 (`0.667`) | **21/30 (`0.700`)** | `+0.033` |
| `calendar` | 1/30 (`0.033`) | 2/30 (`0.067`) | **0/30 (`0.000`)** | `-0.067` |
| `coding` | 0/30 (`0.000`) | 0/30 (`0.000`) | **0/30 (`0.000`)** | `+0.000` |
| `direction` | 18/30 (`0.600`) | 18/30 (`0.600`) | **18/30 (`0.600`)** | `+0.000` |
| `scheduling` | 19/30 (`0.633`) | 16/30 (`0.533`) | **15/30 (`0.500`)** | `-0.033` |
| `seating` | 20/30 (`0.667`) | 19/30 (`0.633`) | **19/30 (`0.633`)** | `+0.000` |
| `series` | 10/30 (`0.333`) | 11/30 (`0.367`) | **14/30 (`0.467`)** | `+0.100` |

## Per-Family Breakdown — `unseen` (`data/eval_unseen_local.jsonl`, 240)

| Family | `sft_v3` | `grpo_v5` | **`grpo_v6`** | `v6 - v5` |
|---|---:|---:|---:|---:|
| `bbh_boolean` | 24/30 (`0.800`) | 24/30 (`0.800`) | **24/30 (`0.800`)** | `+0.000` |
| `bbh_fallacies` | 14/31 (`0.452`) | 16/31 (`0.516`) | **13/31 (`0.419`)** | `-0.097` |
| `bbh_logical_ded` | 10/28 (`0.357`) | 13/28 (`0.464`) | **16/28 (`0.571`)** | `+0.107` |
| `bbh_tracking` | 10/29 (`0.345`) | 13/29 (`0.448`) | **12/29 (`0.414`)** | `-0.034` |
| `bbh_web_of_lies` | 24/34 (`0.706`) | 17/34 (`0.500`) | **26/34 (`0.765`)** | `+0.265` |
| `bbh_word_sorting` | 14/30 (`0.467`) | 12/30 (`0.400`) | **16/30 (`0.533`)** | `+0.133` |
| `zebra_logic` | 38/58 (`0.655`) | 46/58 (`0.793`) | **44/58 (`0.759`)** | `-0.034` |

## Gate Check Summary

- `S > 0.5223`: **PASS** (`0.5406` vs `0.5223`, **`+0.0183`**)
- `validate.py == VALID` on all 3 splits: **PASS** (`seen`, `harder`, `unseen`)
- Projected 2,000-puzzle runtime `< 120 min`: **PASS** (`39.6 min`)
- Merged params `<= 2,000,000,000`: **PASS** (`1,720,574,976`)
- Empty answers cut **`-49.1%`** (`53 → 27`), loops cut **`-31.3%`** (`32 → 22`), truncations cut **`-77.3%`** (`22 → 5`), mean tokens down **`185.9 → 173.3`**.

## Training Summary (`runs/grpo_v6/`)

- **Dataset:** `data/train_grpo_v6.jsonl` (`1,180` unique prompts, **`0` overlap** with all 7 eval files)
- **Init / KL anchor:** `runs/grpo_v5/adapter` (`beta=0.03`, `lr=8e-6`, `G=6`, `temp=0.95`, `max_comp=768`, `fmt_bonus=+0.15`, `empty_pen=-1.2`, `loop_pen=-1.2`, `trunc_pen=-1.0`)
- **Run:** `360` prompts (`2,160` rollouts), `203` informative (`56.4%`), `102` optimizer steps, `3,059.0 s` (`51.0 min`)
- **Curves:** `reward: +0.295 → +0.645`, `exact: 0.389 → 0.527`, `empty: 0.100 → 0.013`, `loop: 0.044 → 0.004`, `trunc: 0.056 → 0.008`, `kl: 0.0007 → 0.0099`

> **Note:** `weights/adapter/` remains `grpo_v5` until you explicitly confirm promotion of `grpo_v6`.

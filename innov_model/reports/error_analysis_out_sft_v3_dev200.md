# Error Analysis: `out_sft_v3_dev200`

- **Objective**: `0.8520`
- **Total Puzzles**: `200`
- **Empty Answers**: `0`

## Per-Family Accuracy

| Family | Correct | Total | Accuracy |
|---|---:|---:|---:|
| `all:arith` | 108 | 125 | `0.864` |
| `all:blood` | 63 | 75 | `0.840` |

## Empty Answers (0)

| ID | Family | Diff | Gold | Tokens | Max Line Rep | Cause | Gold in Text |
|---|---|---:|---|---:|---:|---|---|

## Blood-Relation Errors (12 / 75)

### By Difficulty

| Difficulty | Correct | Total | Accuracy |
|---:|---:|---:|---:|
| 1 | 15 | 16 | `0.938` |
| 2 | 23 | 28 | `0.821` |
| 3 | 25 | 31 | `0.806` |

### Primary Error Categories

| Category | Count | Share of Blood Errors |
|---|---:|---:|
| `generation_flip` | 7 | `58.3%` |
| `inverse_direction_swap` | 2 | `16.7%` |
| `inlaw_vs_blood_swap` | 2 | `16.7%` |
| `collateral_vs_direct` | 1 | `8.3%` |

### Overlapping Secondary Signals (all blood errors)

- **Any generation delta != 0** (predicted relation at wrong generation): `9` / `12`
- **Maternal/paternal or wife/husband side-swap in reasoning**: `0` / `12`
- **Truncated at 1,024 tokens**: `0` / `12`

### Top Confusion Pairs (`gold -> pred`)

| Confusion Pair | Count |
|---|---:|
| `sister-in-law -> daughter` | 2 |
| `grandson -> son` | 2 |
| `aunt -> niece` | 1 |
| `father-in-law -> father` | 1 |
| `niece -> aunt` | 1 |
| `father -> father-in-law` | 1 |
| `brother-in-law -> grandfather` | 1 |
| `brother -> nephew` | 1 |
| `niece -> cousin` | 1 |
| `aunt -> mother` | 1 |

### Full Blood-Relation Error List

| ID | Diff | Gold | Pred | Tokens | Category | Side Swap |
|---|---:|---|---|---:|---|---|
| `blood-77b7d97221a4` | 3 | `aunt` | `niece` | 298 | `inverse_direction_swap` | False |
| `blood-909a4c954ba9` | 2 | `father-in-law` | `father` | 89 | `inlaw_vs_blood_swap` | False |
| `blood-2626f5614b82` | 3 | `sister-in-law` | `daughter` | 108 | `generation_flip` | False |
| `blood-07cb0add66aa` | 2 | `niece` | `aunt` | 105 | `inverse_direction_swap` | False |
| `blood-78f88e47eb68` | 1 | `father` | `father-in-law` | 72 | `inlaw_vs_blood_swap` | False |
| `blood-44534b2260b7` | 3 | `brother-in-law` | `grandfather` | 163 | `generation_flip` | False |
| `blood-1ac512404997` | 2 | `grandson` | `son` | 80 | `generation_flip` | False |
| `blood-eeef120e0e8d` | 3 | `brother` | `nephew` | 142 | `generation_flip` | False |
| `blood-61d8b6e5b4ef` | 3 | `niece` | `cousin` | 158 | `generation_flip` | False |
| `blood-8559cc006baa` | 2 | `grandson` | `son` | 95 | `generation_flip` | False |
| `blood-df9178790685` | 2 | `aunt` | `mother` | 91 | `collateral_vs_direct` | False |
| `blood-aef37863cd8b` | 3 | `sister-in-law` | `daughter` | 116 | `generation_flip` | False |

## Arithmetic Error Summary

| Difficulty | Correct | Total | Accuracy |
|---:|---:|---:|---:|
| 1 | 39 | 43 | `0.907` |
| 2 | 36 | 41 | `0.878` |
| 3 | 33 | 41 | `0.805` |

| Error Type | Count |
|---|---:|
| `wrong_value` | 17 |

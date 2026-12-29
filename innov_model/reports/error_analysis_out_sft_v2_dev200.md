# Error Analysis: `out_sft_v2_dev200`

- **Objective**: `0.8293`
- **Total Puzzles**: `200`
- **Empty Answers**: `0`

## Per-Family Accuracy

| Family | Correct | Total | Accuracy |
|---|---:|---:|---:|
| `all:arith` | 99 | 125 | `0.792` |
| `all:blood` | 65 | 75 | `0.867` |

## Empty Answers (0)

| ID | Family | Diff | Gold | Tokens | Max Line Rep | Cause | Gold in Text |
|---|---|---:|---|---:|---:|---|---|

## Blood-Relation Errors (10 / 75)

### By Difficulty

| Difficulty | Correct | Total | Accuracy |
|---:|---:|---:|---:|
| 1 | 16 | 16 | `1.000` |
| 2 | 25 | 28 | `0.893` |
| 3 | 24 | 31 | `0.774` |

### Primary Error Categories

| Category | Count | Share of Blood Errors |
|---|---:|---:|
| `generation_flip` | 8 | `80.0%` |
| `inlaw_vs_blood_swap` | 1 | `10.0%` |
| `maternal_paternal_or_spouse_side_swap` | 1 | `10.0%` |

### Overlapping Secondary Signals (all blood errors)

- **Any generation delta != 0** (predicted relation at wrong generation): `8` / `10`
- **Maternal/paternal or wife/husband side-swap in reasoning**: `1` / `10`
- **Truncated at 1,024 tokens**: `0` / `10`

### Top Confusion Pairs (`gold -> pred`)

| Confusion Pair | Count |
|---|---:|
| `aunt -> sister` | 1 |
| `son-in-law -> brother-in-law` | 1 |
| `father-in-law -> father` | 1 |
| `daughter-in-law -> wife` | 1 |
| `sister -> niece` | 1 |
| `brother-in-law -> uncle` | 1 |
| `grandson -> son` | 1 |
| `aunt -> mother-in-law` | 1 |
| `cousin -> nephew` | 1 |
| `nephew -> brother` | 1 |

### Full Blood-Relation Error List

| ID | Diff | Gold | Pred | Tokens | Category | Side Swap |
|---|---:|---|---|---:|---|---|
| `blood-77b7d97221a4` | 3 | `aunt` | `sister` | 148 | `generation_flip` | False |
| `blood-6e73dd2391cf` | 3 | `son-in-law` | `brother-in-law` | 124 | `generation_flip` | False |
| `blood-c3fc6f3fb4ea` | 3 | `father-in-law` | `father` | 84 | `inlaw_vs_blood_swap` | False |
| `blood-a4bf51b83a42` | 3 | `daughter-in-law` | `wife` | 85 | `generation_flip` | False |
| `blood-fe7ccee05c72` | 2 | `sister` | `niece` | 104 | `generation_flip` | False |
| `blood-44534b2260b7` | 3 | `brother-in-law` | `uncle` | 152 | `generation_flip` | False |
| `blood-8559cc006baa` | 2 | `grandson` | `son` | 95 | `generation_flip` | False |
| `blood-df9178790685` | 2 | `aunt` | `mother-in-law` | 108 | `maternal_paternal_or_spouse_side_swap` | True |
| `blood-9afdbb045023` | 3 | `cousin` | `nephew` | 129 | `generation_flip` | False |
| `blood-27cba5d27f6f` | 3 | `nephew` | `brother` | 159 | `generation_flip` | False |

## Arithmetic Error Summary

| Difficulty | Correct | Total | Accuracy |
|---:|---:|---:|---:|
| 1 | 38 | 43 | `0.884` |
| 2 | 31 | 41 | `0.756` |
| 3 | 30 | 41 | `0.732` |

| Error Type | Count |
|---|---:|
| `wrong_value` | 25 |
| `unparseable_format` | 1 |

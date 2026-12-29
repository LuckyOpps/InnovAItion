# `train_v2.jsonl` Mix & Leakage Report

- **Output File**: `data/train_v2.jsonl`
- **Total Examples**: `8000` (all unique questions)
- **Seed**: `42`
- **Duplicates Dropped (source train)**: `0`
- **Dev Leakage Dropped**: `0`
- **Final Overlap with `data/dev.jsonl` & `dev200.jsonl`**: `0` (asserted)

## Counts by Source

| Source | Count | Share |
|---|---:|---:|
| `train_jsonl` | 6800 | `85.0%` |
| `synth_blood_multihop` | 800 | `10.0%` |
| `format_strict` | 400 | `5.0%` |

## Counts by Family

| Family | Count | Share |
|---|---:|---:|
| `blood` | 3360 | `42.0%` |
| `arith` | 1540 | `19.2%` |
| `scheduling` | 517 | `6.5%` |
| `calendar` | 517 | `6.5%` |
| `coding` | 517 | `6.5%` |
| `direction` | 517 | `6.5%` |
| `seating` | 516 | `6.5%` |
| `series` | 516 | `6.5%` |

## Counts by Source × Family

| Source × Family | Count |
|---|---:|
| `format_strict:arith` | 140 |
| `format_strict:blood` | 160 |
| `format_strict:calendar` | 17 |
| `format_strict:coding` | 17 |
| `format_strict:direction` | 17 |
| `format_strict:scheduling` | 17 |
| `format_strict:seating` | 16 |
| `format_strict:series` | 16 |
| `synth_blood_multihop:blood` | 800 |
| `train_jsonl:arith` | 1400 |
| `train_jsonl:blood` | 2400 |
| `train_jsonl:calendar` | 500 |
| `train_jsonl:coding` | 500 |
| `train_jsonl:direction` | 500 |
| `train_jsonl:scheduling` | 500 |
| `train_jsonl:seating` | 500 |
| `train_jsonl:series` | 500 |

## Synthetic Multi-Hop Blood Hops

| Hops | Count |
|---:|---:|
| 3 | 306 |
| 4 | 427 |
| 5 | 67 |

## Blood Answer Label Distribution (all blood sources)

| Relation | Count |
|---|---:|
| `grandfather` | 183 |
| `mother-in-law` | 176 |
| `father-in-law` | 172 |
| `niece` | 172 |
| `grandson` | 170 |
| `uncle` | 170 |
| `son-in-law` | 168 |
| `granddaughter` | 160 |
| `brother-in-law` | 159 |
| `grandmother` | 154 |
| `nephew` | 152 |
| `daughter-in-law` | 148 |
| `aunt` | 148 |
| `cousin` | 141 |
| `mother` | 135 |
| `sister-in-law` | 133 |
| `daughter` | 132 |
| `son` | 131 |
| `father` | 128 |
| `sister` | 115 |
| `wife` | 112 |
| `husband` | 102 |
| `brother` | 99 |

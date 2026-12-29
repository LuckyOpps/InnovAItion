# `train_v3.jsonl` Mix & Leakage Report

- **Output File**: `data/train_v3.jsonl`
- **Total Examples**: `20000` (all unique questions)
- **Seed**: `2027`
- **Duplicates Dropped (source train)**: `0`
- **Dev Leakage Dropped**: `0`
- **Final Overlap with `data/dev.jsonl`, `dev200.jsonl`, & `data/dev_unlabeled.jsonl`**: `0` (asserted)

## Counts by Source

| Source | Count | Share |
|---|---:|---:|
| `train_jsonl` | 18600 | `93.0%` |
| `synth_blood_multihop` | 1000 | `5.0%` |
| `format_strict` | 400 | `2.0%` |

## Counts by Family

| Family | Count | Share |
|---|---:|---:|
| `blood` | 3450 | `17.2%` |
| `coding` | 2450 | `12.2%` |
| `arith` | 2450 | `12.2%` |
| `seating` | 2450 | `12.2%` |
| `calendar` | 2450 | `12.2%` |
| `scheduling` | 2450 | `12.2%` |
| `series` | 2250 | `11.2%` |
| `direction` | 2050 | `10.2%` |

## Counts by Source × Family

| Source × Family | Count |
|---|---:|
| `format_strict:arith` | 50 |
| `format_strict:blood` | 50 |
| `format_strict:calendar` | 50 |
| `format_strict:coding` | 50 |
| `format_strict:direction` | 50 |
| `format_strict:scheduling` | 50 |
| `format_strict:seating` | 50 |
| `format_strict:series` | 50 |
| `synth_blood_multihop:blood` | 1000 |
| `train_jsonl:arith` | 2400 |
| `train_jsonl:blood` | 2400 |
| `train_jsonl:calendar` | 2400 |
| `train_jsonl:coding` | 2400 |
| `train_jsonl:direction` | 2000 |
| `train_jsonl:scheduling` | 2400 |
| `train_jsonl:seating` | 2400 |
| `train_jsonl:series` | 2200 |

## Synthetic Multi-Hop Blood Hops

| Hops | Count |
|---:|---:|
| 3 | 396 |
| 4 | 523 |
| 5 | 81 |

## Blood Answer Label Distribution (all blood sources)

| Relation | Count |
|---|---:|
| `father-in-law` | 211 |
| `grandfather` | 183 |
| `grandson` | 180 |
| `granddaughter` | 180 |
| `nephew` | 171 |
| `uncle` | 171 |
| `mother-in-law` | 168 |
| `grandmother` | 164 |
| `brother-in-law` | 160 |
| `sister-in-law` | 159 |
| `son-in-law` | 157 |
| `niece` | 156 |
| `mother` | 155 |
| `daughter` | 142 |
| `daughter-in-law` | 141 |
| `cousin` | 133 |
| `aunt` | 132 |
| `son` | 128 |
| `sister` | 126 |
| `brother` | 112 |
| `father` | 110 |
| `husband` | 109 |
| `wife` | 102 |

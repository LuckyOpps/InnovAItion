# Error Analysis: `out_sft_dev200`

- **Objective**: `0.4760`
- **Total Puzzles**: `200`
- **Empty Answers**: `4`

## Per-Family Accuracy

| Family | Correct | Total | Accuracy |
|---|---:|---:|---:|
| `all:arith` | 89 | 125 | `0.712` |
| `all:blood` | 18 | 75 | `0.240` |

## Empty Answers (4)

| ID | Family | Diff | Gold | Tokens | Max Line Rep | Cause | Gold in Text |
|---|---|---:|---|---:|---:|---|---|
| `arith-7d4dccdfc027` | `arith` | 3 | `45` | 640 | 4 | `loop_stopped` | False |
| `arith-a6aff5b3f3ba` | `arith` | 2 | `-1830` | 448 | 4 | `loop_stopped` | False |
| `arith-ba8a297ac526` | `arith` | 3 | `5875.2` | 1024 | 1 | `truncation_cap_1024` | False |
| `blood-a60555fbacef` | `blood` | 2 | `daughter` | 1024 | 2 | `truncation_cap_1024` | False |

### Empty Answer Tails

- **`arith-7d4dccdfc027`** (arith, d=3, gold=`45`, cause=`loop_stopped`): ` average is:\n$$\n\frac{21x}{22} = x + 2\n$$\n\nSolve for $ x $:\n$$\n21x = 22x + 44 \\\n- x = 44 \\\nx = -44\n$$\n\nThis is not possible, so we must have made a mistake in the setup.\n\nLet’s try a different approach.\n\nLet the batting average before the 21st innings be $ x $.  \nPooja scored 8`
- **`arith-a6aff5b3f3ba`** (arith, d=2, gold=`-1830`, cause=`loop_stopped`): `ikram's net balance:  \n$ 457.5 - \text{Vikram's share} $\n\nBut since we don't know Vikram's share, we calculate the total amount each person paid and subtract from the total.\n\nTotal amount paid by all: ₹1,830  \nEach person's share: ₹457.5  \nVikram's net balance:  \n$ 457.5 - \text{`
- **`arith-ba8a297ac526`** (arith, d=3, gold=`5875.2`, cause=`truncation_cap_1024`): `816 = 78,  6,  8,  72000 \times 1.0816 = 78,  6,  8,  72000 \times 1.0816 = 78,  6,  8,  72000 \times 1.0816 = 78,  6,  8,  72000 \times 1.0816 = 78,  6,  8,  72000 \times 1.0816 = 78,  6,  8,  72000 \times 1.0816 = 78,  6,  8,  72000 \times 1.0816 = 78,  6,  8,  72000 \times 1.0`
- **`blood-a60555fbacef`** (blood, d=2, gold=`daughter`, cause=`truncation_cap_1024`): `is the sister of Imran, and Imran is the son of Arjun, who is married to Pooja. Therefore, Riya is the sister of Imran, and Imran is the son of Arjun, who is married to Pooja. So, Riya is the sister of Imran, and Imran is the son of Arjun, who is married to Pooja. Therefore, Riya`

## Blood-Relation Errors (57 / 75)

### By Difficulty

| Difficulty | Correct | Total | Accuracy |
|---:|---:|---:|---:|
| 1 | 6 | 16 | `0.375` |
| 2 | 6 | 28 | `0.214` |
| 3 | 6 | 31 | `0.194` |

### Primary Error Categories

| Category | Count | Share of Blood Errors |
|---|---:|---:|
| `generation_flip` | 43 | `75.4%` |
| `inlaw_vs_blood_swap` | 5 | `8.8%` |
| `collateral_vs_direct` | 3 | `5.3%` |
| `inverse_direction_swap` | 2 | `3.5%` |
| `same_gen_other_swap` | 1 | `1.8%` |
| `same_gen_gender_and_rel_swap` | 1 | `1.8%` |
| `cousin_vs_sibling_or_inlaw` | 1 | `1.8%` |
| `truncation_empty` | 1 | `1.8%` |

### Overlapping Secondary Signals (all blood errors)

- **Any generation delta != 0** (predicted relation at wrong generation): `45` / `57`
- **Maternal/paternal or wife/husband side-swap in reasoning**: `0` / `57`
- **Truncated at 1,024 tokens**: `1` / `57`

### Top Confusion Pairs (`gold -> pred`)

| Confusion Pair | Count |
|---|---:|
| `sister -> daughter` | 4 |
| `grandmother -> mother` | 3 |
| `granddaughter -> daughter` | 3 |
| `grandson -> son` | 3 |
| `daughter-in-law -> mother` | 2 |
| `nephew -> brother` | 2 |
| `grandfather -> father` | 2 |
| `niece -> sister` | 2 |
| `aunt -> mother` | 1 |
| `wife -> sister` | 1 |
| `father-in-law -> son` | 1 |
| `father-in-law -> brother-in-law` | 1 |
| `brother-in-law -> husband` | 1 |
| `son -> nephew` | 1 |
| `sister -> brother` | 1 |
| `sister-in-law -> granddaughter` | 1 |
| `son-in-law -> father` | 1 |
| `son-in-law -> grandfather` | 1 |
| `cousin -> daughter` | 1 |
| `cousin -> sister` | 1 |

### Full Blood-Relation Error List

| ID | Diff | Gold | Pred | Tokens | Category | Side Swap |
|---|---:|---|---|---:|---|---|
| `blood-77b7d97221a4` | 3 | `aunt` | `mother` | 214 | `collateral_vs_direct` | False |
| `blood-89aae0fca589` | 2 | `wife` | `sister` | 20 | `same_gen_other_swap` | False |
| `blood-eb5cb844a721` | 3 | `father-in-law` | `son` | 249 | `generation_flip` | False |
| `blood-c3fc6f3fb4ea` | 3 | `father-in-law` | `brother-in-law` | 155 | `generation_flip` | False |
| `blood-cb7313f716a7` | 1 | `sister` | `daughter` | 26 | `generation_flip` | False |
| `blood-e1b3a7063d1e` | 2 | `grandmother` | `mother` | 20 | `generation_flip` | False |
| `blood-a4bf51b83a42` | 3 | `daughter-in-law` | `mother` | 203 | `generation_flip` | False |
| `blood-287f81adb886` | 3 | `brother-in-law` | `husband` | 202 | `inlaw_vs_blood_swap` | False |
| `blood-ed3e6b7f5148` | 2 | `son` | `nephew` | 185 | `collateral_vs_direct` | False |
| `blood-40b93925f9d1` | 3 | `sister` | `brother` | 5 | `same_gen_gender_and_rel_swap` | False |
| `blood-a9d5bbc344fa` | 1 | `granddaughter` | `daughter` | 15 | `generation_flip` | False |
| `blood-ed9dc1994a10` | 2 | `nephew` | `brother` | 43 | `generation_flip` | False |
| `blood-c7f049297f5c` | 1 | `sister` | `daughter` | 14 | `generation_flip` | False |
| `blood-35b67187f116` | 2 | `grandfather` | `father` | 14 | `generation_flip` | False |
| `blood-2626f5614b82` | 3 | `sister-in-law` | `granddaughter` | 169 | `generation_flip` | False |
| `blood-cbbf5fb334ff` | 1 | `son-in-law` | `father` | 16 | `generation_flip` | False |
| `blood-07cb0add66aa` | 2 | `niece` | `sister` | 129 | `generation_flip` | False |
| `blood-7678eaeea733` | 3 | `nephew` | `brother` | 308 | `generation_flip` | False |
| `blood-ba7a68650181` | 3 | `son-in-law` | `grandfather` | 585 | `generation_flip` | False |
| `blood-be69c1f23a26` | 2 | `cousin` | `daughter` | 18 | `generation_flip` | False |
| `blood-d8cf6f51a510` | 2 | `cousin` | `sister` | 18 | `cousin_vs_sibling_or_inlaw` | False |
| `blood-44534b2260b7` | 3 | `brother-in-law` | `grandfather` | 228 | `generation_flip` | False |
| `blood-1ac512404997` | 2 | `grandson` | `son` | 157 | `generation_flip` | False |
| `blood-2bab9c3a867e` | 3 | `mother-in-law` | `grandfather` | 19 | `generation_flip` | False |
| `blood-420bd4fd190c` | 1 | `uncle` | `brother` | 14 | `generation_flip` | False |
| `blood-cc17fa991983` | 2 | `father-in-law` | `grandfather` | 15 | `generation_flip` | False |
| `blood-eeef120e0e8d` | 3 | `brother` | `nephew` | 448 | `generation_flip` | False |
| `blood-0b8f6c1f115a` | 2 | `granddaughter` | `daughter` | 14 | `generation_flip` | False |
| `blood-98ee970411e9` | 3 | `father` | `uncle` | 18 | `collateral_vs_direct` | False |
| `blood-2406303e28ad` | 2 | `sister` | `daughter` | 14 | `generation_flip` | False |
| `blood-61d8b6e5b4ef` | 3 | `niece` | `sister` | 400 | `generation_flip` | False |
| `blood-8559cc006baa` | 2 | `grandson` | `son` | 15 | `generation_flip` | False |
| `blood-775c6569f3f4` | 1 | `mother-in-law` | `wife` | 19 | `generation_flip` | False |
| `blood-a60555fbacef` | 2 | `daughter` | `<EMPTY>` | 1024 | `truncation_empty` | False |
| `blood-07772ca2b9a7` | 3 | `uncle` | `nephew` | 287 | `inverse_direction_swap` | False |
| `blood-19151854196c` | 2 | `father-in-law` | `father` | 14 | `inlaw_vs_blood_swap` | False |
| `blood-b2f76523d6e3` | 3 | `grandmother` | `mother` | 17 | `generation_flip` | False |
| `blood-fc316b3330c1` | 3 | `grandfather` | `father` | 283 | `generation_flip` | False |
| `blood-df9178790685` | 2 | `aunt` | `mother-in-law` | 126 | `inlaw_vs_blood_swap` | False |
| `blood-53c3e2fc9980` | 3 | `son-in-law` | `son` | 255 | `inlaw_vs_blood_swap` | False |
| `blood-cbbc66591632` | 1 | `wife` | `mother` | 16 | `generation_flip` | False |
| `blood-26f794f8677d` | 2 | `granddaughter` | `mother` | 20 | `generation_flip` | False |
| `blood-6a611ff720f1` | 3 | `wife` | `daughter` | 195 | `generation_flip` | False |
| `blood-c1094be56969` | 1 | `mother` | `sister` | 17 | `generation_flip` | False |
| `blood-e434d99c4d2d` | 2 | `grandmother` | `granddaughter` | 43 | `inverse_direction_swap` | False |
| `blood-2f515ff013c1` | 3 | `grandson` | `son` | 159 | `generation_flip` | False |
| `blood-900c672ff995` | 2 | `son` | `brother` | 56 | `generation_flip` | False |
| `blood-9afdbb045023` | 3 | `cousin` | `grandson` | 184 | `generation_flip` | False |
| `blood-8441837501c1` | 2 | `daughter-in-law` | `mother` | 18 | `generation_flip` | False |
| `blood-ba3537de83b2` | 3 | `grandson` | `brother-in-law` | 29 | `generation_flip` | False |
| `blood-df0caddb7c40` | 3 | `sister` | `daughter` | 326 | `generation_flip` | False |
| `blood-5fc9bd79d14c` | 1 | `granddaughter` | `daughter` | 14 | `generation_flip` | False |
| `blood-e3aa2f92bac4` | 2 | `grandfather` | `daughter` | 18 | `generation_flip` | False |
| `blood-aef37863cd8b` | 3 | `sister-in-law` | `daughter` | 180 | `generation_flip` | False |
| `blood-0bed4b595026` | 1 | `mother-in-law` | `mother` | 14 | `inlaw_vs_blood_swap` | False |
| `blood-9bde50071960` | 2 | `grandfather` | `brother` | 16 | `generation_flip` | False |
| `blood-0bf6842d4f0f` | 3 | `grandmother` | `mother` | 230 | `generation_flip` | False |

## Arithmetic Error Summary

| Difficulty | Correct | Total | Accuracy |
|---:|---:|---:|---:|
| 1 | 31 | 43 | `0.721` |
| 2 | 28 | 41 | `0.683` |
| 3 | 30 | 41 | `0.732` |

| Error Type | Count |
|---|---:|
| `wrong_value` | 31 |
| `empty_answer` | 3 |
| `unparseable_format` | 2 |

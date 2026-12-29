# Error Analysis: `out_sft_v3_dev1000`

- **Objective**: `0.6480`
- **Total Puzzles**: `1000`
- **Empty Answers**: `8`

## Per-Family Accuracy

| Family | Correct | Total | Accuracy |
|---|---:|---:|---:|
| `all:arith` | 108 | 125 | `0.864` |
| `all:blood` | 101 | 125 | `0.808` |
| `all:calendar` | 68 | 125 | `0.544` |
| `all:coding` | 60 | 125 | `0.480` |
| `all:direction` | 97 | 125 | `0.776` |
| `all:scheduling` | 42 | 125 | `0.336` |
| `all:seating` | 64 | 125 | `0.512` |
| `all:series` | 108 | 125 | `0.864` |

## Empty Answers (8)

| ID | Family | Diff | Gold | Tokens | Max Line Rep | Cause | Gold in Text |
|---|---|---:|---|---:|---:|---|---|
| `coding-bba307fe83a9` | `coding` | 2 | `20-13-14-23-3` | 1024 | 1 | `truncation_cap_1024` | False |
| `scheduling-6395cacf258c` | `scheduling` | 2 | `Hindi` | 384 | 4 | `loop_stopped` | False |
| `scheduling-b444964ce9a8` | `scheduling` | 3 | `Tuesday` | 928 | 4 | `loop_stopped` | True |
| `scheduling-22031b2da3a1` | `scheduling` | 3 | `Tuesday` | 608 | 4 | `loop_stopped` | True |
| `scheduling-028c13731368` | `scheduling` | 3 | `Nagpur` | 576 | 4 | `loop_stopped` | True |
| `scheduling-c54d83ed1417` | `scheduling` | 2 | `Diya` | 576 | 4 | `loop_stopped` | False |
| `scheduling-6df05364c090` | `scheduling` | 3 | `Wednesday` | 448 | 4 | `loop_stopped` | True |
| `seating-40397ac10159` | `seating` | 2 | `Zoya` | 384 | 4 | `loop_stopped` | False |

### Empty Answer Tails

- **`coding-bba307fe83a9`** (coding, d=2, gold=`20-13-14-23-3`, cause=`truncation_cap_1024`): `No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-`
- **`scheduling-6395cacf258c`** (scheduling, d=2, gold=`Hindi`, cause=`loop_stopped`): `nly day left for the Chemistry exam is Wednesday.\n- The only day left for the History exam is Thursday.\n- The only day left for the Geography exam is Thursday.\n- The only day left for the History exam is Thursday.\n- The only day left for the Geography exam is Thursday.\n- The only`
- **`scheduling-b444964ce9a8`** (scheduling, d=3, gold=`Tuesday`, cause=`loop_stopped`): `ay or Thursday.\n- The exam in Chennai can only be on Monday or Tuesday and the exam in Lucknow can only be on Wednesday or Thursday, so by clue 1, the exam in Chennai must be on Monday or Tuesday.\n- The exam in Nagpur can only be on Wednesday, Thursday or Friday and the Geography`
- **`scheduling-22031b2da3a1`** (scheduling, d=3, gold=`Tuesday`, cause=`loop_stopped`): `dnesday or Thursday and the interview in Bhopal can only be on Monday, Wednesday or Thursday, so by clue 1, the interview in Bhopal must be on Monday, Wednesday or Thursday.\n- The Designer interview can only be on Monday, Wednesday or Thursday and the interview in Bhopal can only`
- **`scheduling-028c13731368`** (scheduling, d=3, gold=`Nagpur`, cause=`loop_stopped`): `eft for the exam in Kochi is Monday.\n- The only day left for the exam in Pune is Wednesday.\n- The only day left for the exam in Nagpur is Thursday.\n- The only day left for the exam in Delhi is Wednesday.\n- The only day left for the exam in Kochi is Monday.\n- The only day left for`
- **`scheduling-c54d83ed1417`** (scheduling, d=2, gold=`Diya`, cause=`loop_stopped`): `ay left for the Mumbai meeting is Tuesday.\n- The only day left for the Kolkata meeting is Friday.\n- The only day left for the Chennai meeting is Thursday.\n- The only day left for the Jaipur meeting is Thursday.\n- The only day left for the Mumbai meeting is Tuesday.\n- The only day`
- **`scheduling-6df05364c090`** (scheduling, d=3, gold=`Wednesday`, cause=`loop_stopped`): `- The only day left for the Audit meeting is Thursday.\n- The only day left for the Budget meeting is Friday.\n- The only day left for the Security meeting is Wednesday.\n- The only day left for the Marketing meeting is Friday.\n- The only day left for the Budget meeting is Friday.\n-`
- **`seating-40397ac10159`** (seating, d=2, gold=`Zoya`, cause=`loop_stopped`): `seat 6 is already taken. This is impossible, so we check the steps again.\nClue 3: since Bhavna is in seat 3, Riya must be in seat 6, but seat 6 is already taken. This is impossible, so we check the steps again.\nClue 3: since Bhavna is in seat 3, Riya must be in seat 6, but seat 6`

## Blood-Relation Errors (24 / 125)

### By Difficulty

| Difficulty | Correct | Total | Accuracy |
|---:|---:|---:|---:|
| 1 | 27 | 28 | `0.964` |
| 2 | 37 | 45 | `0.822` |
| 3 | 37 | 52 | `0.712` |

### Primary Error Categories

| Category | Count | Share of Blood Errors |
|---|---:|---:|
| `generation_flip` | 17 | `70.8%` |
| `inlaw_vs_blood_swap` | 3 | `12.5%` |
| `inverse_direction_swap` | 2 | `8.3%` |
| `collateral_vs_direct` | 1 | `4.2%` |
| `invalid_vocab_or_format` | 1 | `4.2%` |

### Overlapping Secondary Signals (all blood errors)

- **Any generation delta != 0** (predicted relation at wrong generation): `19` / `24`
- **Maternal/paternal or wife/husband side-swap in reasoning**: `0` / `24`
- **Truncated at 1,024 tokens**: `0` / `24`

### Top Confusion Pairs (`gold -> pred`)

| Confusion Pair | Count |
|---|---:|
| `sister-in-law -> daughter` | 2 |
| `father -> father-in-law` | 2 |
| `grandson -> son` | 2 |
| `son-in-law -> husband` | 2 |
| `grandmother -> mother` | 2 |
| `aunt -> niece` | 1 |
| `father-in-law -> father` | 1 |
| `niece -> aunt` | 1 |
| `brother-in-law -> grandfather` | 1 |
| `brother -> nephew` | 1 |
| `niece -> cousin` | 1 |
| `aunt -> mother` | 1 |
| `daughter-in-law -> wife` | 1 |
| `uncle -> sibling` | 1 |
| `sister-in-law -> mother` | 1 |
| `nephew -> brother-in-law` | 1 |
| `uncle -> brother` | 1 |
| `daughter-in-law -> husband` | 1 |
| `sister-in-law -> mother-in-law` | 1 |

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
| `blood-53c3e2fc9980` | 3 | `son-in-law` | `husband` | 113 | `generation_flip` | False |
| `blood-aef37863cd8b` | 3 | `sister-in-law` | `daughter` | 116 | `generation_flip` | False |
| `blood-37e9bbb79990` | 3 | `daughter-in-law` | `wife` | 125 | `generation_flip` | False |
| `blood-456a127a58f7` | 3 | `uncle` | `sibling` | 235 | `invalid_vocab_or_format` | False |
| `blood-38160c54bef3` | 2 | `son-in-law` | `husband` | 92 | `generation_flip` | False |
| `blood-b9dd8b7eb754` | 3 | `sister-in-law` | `mother` | 123 | `generation_flip` | False |
| `blood-2289927153c8` | 3 | `father` | `father-in-law` | 195 | `inlaw_vs_blood_swap` | False |
| `blood-f01d15ee0d93` | 2 | `nephew` | `brother-in-law` | 110 | `generation_flip` | False |
| `blood-27cbe1f12410` | 2 | `uncle` | `brother` | 96 | `generation_flip` | False |
| `blood-5a4ed98d015a` | 3 | `grandmother` | `mother` | 141 | `generation_flip` | False |
| `blood-1cebb88098fb` | 3 | `daughter-in-law` | `husband` | 143 | `generation_flip` | False |
| `blood-9ed9ce44584f` | 3 | `grandmother` | `mother` | 70 | `generation_flip` | False |
| `blood-61a7d8522dd3` | 3 | `sister-in-law` | `mother-in-law` | 111 | `generation_flip` | False |

## Arithmetic Error Summary

| Difficulty | Correct | Total | Accuracy |
|---:|---:|---:|---:|
| 1 | 39 | 43 | `0.907` |
| 2 | 36 | 41 | `0.878` |
| 3 | 33 | 41 | `0.805` |

| Error Type | Count |
|---|---:|
| `wrong_value` | 17 |

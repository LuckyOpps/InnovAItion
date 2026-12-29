# Error Analysis: `out_grpo_v4_dev1000`

- **Objective**: `0.6480`
- **Total Puzzles**: `1000`
- **Empty Answers**: `16`

## Per-Family Accuracy

| Family | Correct | Total | Accuracy |
|---|---:|---:|---:|
| `all:arith` | 108 | 125 | `0.864` |
| `all:blood` | 104 | 125 | `0.832` |
| `all:calendar` | 69 | 125 | `0.552` |
| `all:coding` | 60 | 125 | `0.480` |
| `all:direction` | 97 | 125 | `0.776` |
| `all:scheduling` | 45 | 125 | `0.360` |
| `all:seating` | 59 | 125 | `0.472` |
| `all:series` | 106 | 125 | `0.848` |

## Empty Answers (16)

| ID | Family | Diff | Gold | Tokens | Max Line Rep | Cause | Gold in Text |
|---|---|---:|---|---:|---:|---|---|
| `blood-456a127a58f7` | `blood` | 3 | `uncle` | 288 | 4 | `loop_stopped` | False |
| `coding-a12a53ab896a` | `coding` | 2 | `5-19-18-15-8` | 960 | 4 | `loop_stopped` | False |
| `coding-bba307fe83a9` | `coding` | 2 | `20-13-14-23-3` | 1024 | 1 | `truncation_cap_1024` | False |
| `coding-617c4da1daa7` | `coding` | 2 | `PARROT` | 1024 | 3 | `truncation_cap_1024` | False |
| `scheduling-1b3d74e5d222` | `scheduling` | 3 | `Ishaan` | 672 | 4 | `loop_stopped` | True |
| `scheduling-05cf84fccfc9` | `scheduling` | 3 | `Sneha` | 512 | 4 | `loop_stopped` | True |
| `scheduling-f94e7b07234e` | `scheduling` | 3 | `Monday` | 448 | 4 | `loop_stopped` | True |
| `scheduling-945e0c4d38a9` | `scheduling` | 3 | `Dev` | 480 | 4 | `loop_stopped` | True |
| `scheduling-8e41cbaf94b4` | `scheduling` | 3 | `Manav` | 384 | 4 | `loop_stopped` | True |
| `scheduling-22031b2da3a1` | `scheduling` | 3 | `Tuesday` | 608 | 4 | `loop_stopped` | True |
| `scheduling-f546d4ce3882` | `scheduling` | 3 | `Yash` | 992 | 4 | `loop_stopped` | True |
| `scheduling-4814bef4f74b` | `scheduling` | 2 | `Rahul` | 448 | 4 | `loop_stopped` | True |
| `scheduling-801dda8b4911` | `scheduling` | 1 | `Priya` | 352 | 5 | `loop_stopped` | True |
| `scheduling-1ed01d17a6a6` | `scheduling` | 2 | `Monday` | 448 | 4 | `loop_stopped` | True |
| `scheduling-6df05364c090` | `scheduling` | 3 | `Wednesday` | 512 | 4 | `loop_stopped` | True |
| `seating-40397ac10159` | `seating` | 2 | `Zoya` | 384 | 4 | `loop_stopped` | False |

### Empty Answer Tails

- **`blood-456a127a58f7`** (blood, d=3, gold=`uncle`, cause=`loop_stopped`): `er.\nIshaan is Nisha's father and Nisha is Pranav's sibling, so Ishaan is Pranav's father.\nIshaan is Pranav's father and Pranav is Nisha's sibling, so Ishaan is Nisha's father.\nIshaan is Nisha's father and Nisha is Pranav's sibling, so Ishaan is Pranav's father.\nIshaan is Pranav's`
- **`coding-a12a53ab896a`** (coding, d=2, gold=`5-19-18-15-8`, cause=`loop_stopped`): `rong.\nTry the other way: take the value of the letter (A=1, ..., Z=26), multiply by 2, then subtract 1, then write the result.\nT: 2x2+1=5, U: 2x6+1=13, R: 2x18+1=37, T: 2x2+1=5, L: 2x12+1=25, E: 2x5+1=11.\nBut the given code is 5-12-20-18-21-20.\nThe numbers do not match the steps,`
- **`coding-bba307fe83a9`** (coding, d=2, gold=`20-13-14-23-3`, cause=`truncation_cap_1024`): `No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-3=23? No, 26-`
- **`coding-617c4da1daa7`** (coding, d=2, gold=`PARROT`, cause=`truncation_cap_1024`): `1, written as a number.\nK: 2x11-1=21, O: 2x15-1=29, L: 2x12-1=23, K: 2x11-1=21, A: 2x1-1=1, T: 2x20-1=39, A: 2x1-1=1.\nThe numbers 21, 29, 23, 21, 1, 39, 1 do not follow a simple pattern.\nTry 2 x (value of letter) + 1, written as a number.\nK: 2x11+1=23, O: 2x15+1=31, L: 2x12+1=25,`
- **`scheduling-1b3d74e5d222`** (scheduling, d=3, gold=`Ishaan`, cause=`loop_stopped`): `m in Bhopal is on Tuesday, so by clue 6, the Biology exam is on Thursday.\n- The Civics exam is on Wednesday and the exam in Delhi is on Wednesday, so by clue 11, the exam in Delhi is on Wednesday.\n- The Civics exam is on Wednesday and the exam in Bhopal is on Tuesday, so by clue `
- **`scheduling-05cf84fccfc9`** (scheduling, d=3, gold=`Sneha`, cause=`loop_stopped`): `nesday.\n- The only day left for the interview in Pune is Monday.\n- The only day left for the interview in Chennai is Tuesday.\n- The only day left for the interview in Mumbai is Wednesday.\n- The only day left for the interview in Hyderabad is Wednesday.\n- The only day left for the`
- **`scheduling-f94e7b07234e`** (scheduling, d=3, gold=`Monday`, cause=`loop_stopped`): `Sales meeting is Tuesday.\n- The only day left for the Marketing meeting is Monday.\n- The only day left for the Budget meeting is Thursday.\n- The only day left for the Logistics meeting is Wednesday.\n- The only day left for the Sales meeting is Tuesday.\n- The only day left for the`
- **`scheduling-945e0c4d38a9`** (scheduling, d=3, gold=`Dev`, cause=`loop_stopped`): `itya's interview is Thursday.\n- The only day left for Siddharth's interview is Wednesday.\n- The only day left for Varun's interview is Friday.\n- The only day left for Meera's interview is Monday.\n- The only day left for Dev's interview is Tuesday.\n- The only day left for Aditya's`
- **`scheduling-8e41cbaf94b4`** (scheduling, d=3, gold=`Manav`, cause=`loop_stopped`): `y day left for Manav's meeting is Tuesday.\n- The only day left for Fatima's meeting is Wednesday.\n- The only day left for Pooja's meeting is Friday.\n- The only day left for Pranav's meeting is Monday.\n- The only day left for Manav's meeting is Tuesday.\n- The only day left for Fat`
- **`scheduling-22031b2da3a1`** (scheduling, d=3, gold=`Tuesday`, cause=`loop_stopped`): `dnesday or Thursday and the interview in Bhopal can only be on Monday, Wednesday or Thursday, so by clue 1, the interview in Bhopal must be on Monday, Wednesday or Thursday.\n- The Designer interview can only be on Monday, Wednesday or Thursday and the interview in Bhopal can only`
- **`scheduling-f546d4ce3882`** (scheduling, d=3, gold=`Yash`, cause=`loop_stopped`): `di exam is Monday.\n- The only day left for the English exam is Tuesday.\n- The only day left for the Chemistry exam is Thursday.\n- The only day left for the English exam is Tuesday.\n- The only day left for the Civics exam is Friday.\n- The only day left for the Hindi exam is Monday`
- **`scheduling-4814bef4f74b`** (scheduling, d=2, gold=`Rahul`, cause=`loop_stopped`): `y.\n- The only day left for the Lucknow meeting is Friday.\n- The only day left for the Kochi meeting is Tuesday.\n- The only day left for the Pune meeting is Monday.\n- The only day left for the Kochi meeting is Tuesday.\n- The only day left for the Pune meeting is Monday.\n- The only`
- **`scheduling-801dda8b4911`** (scheduling, d=1, gold=`Priya`, cause=`loop_stopped`): `eting is Thursday.\n- The only day left for Arjun's meeting is Thursday.\n- The only day left for Dev's meeting is Thursday.\n- The only day left for Arjun's meeting is Thursday.\n- The only day left for Dev's meeting is Thursday.\n- The only day left for Arjun's meeting is Thursday.\n`
- **`scheduling-1ed01d17a6a6`** (scheduling, d=2, gold=`Monday`, cause=`loop_stopped`): `ft for the Writer interview is Monday.\n- The only day left for the Architect interview is Tuesday.\n- The only day left for the Designer interview is Friday.\n- The only day left for the Manager interview is Friday.\n- The only day left for the Writer interview is Monday.\n- The only`
- **`scheduling-6df05364c090`** (scheduling, d=3, gold=`Wednesday`, cause=`loop_stopped`): `ay left for the Marketing meeting is Wednesday.\n- The only day left for the Security meeting is Wednesday.\n- The only day left for the Budget meeting is Monday.\n- The only day left for the Audit meeting is Thursday.\n- The only day left for the Security meeting is Wednesday.\n- The`
- **`seating-40397ac10159`** (seating, d=2, gold=`Zoya`, cause=`loop_stopped`): `seat 6 is already taken. This is impossible, so we check the steps again.\nClue 3: since Bhavna is in seat 3, Riya must be in seat 6, but seat 6 is already taken. This is impossible, so we check the steps again.\nClue 3: since Bhavna is in seat 3, Riya must be in seat 6, but seat 6`

## Blood-Relation Errors (21 / 125)

### By Difficulty

| Difficulty | Correct | Total | Accuracy |
|---:|---:|---:|---:|
| 1 | 27 | 28 | `0.964` |
| 2 | 38 | 45 | `0.844` |
| 3 | 39 | 52 | `0.750` |

### Primary Error Categories

| Category | Count | Share of Blood Errors |
|---|---:|---:|
| `generation_flip` | 15 | `71.4%` |
| `inlaw_vs_blood_swap` | 3 | `14.3%` |
| `inverse_direction_swap` | 2 | `9.5%` |
| `format_miss_no_answer_line` | 1 | `4.8%` |

### Overlapping Secondary Signals (all blood errors)

- **Any generation delta != 0** (predicted relation at wrong generation): `17` / `21`
- **Maternal/paternal or wife/husband side-swap in reasoning**: `0` / `21`
- **Truncated at 1,024 tokens**: `0` / `21`

### Top Confusion Pairs (`gold -> pred`)

| Confusion Pair | Count |
|---|---:|
| `father -> father-in-law` | 2 |
| `grandson -> son` | 2 |
| `grandmother -> mother` | 2 |
| `aunt -> niece` | 1 |
| `son-in-law -> brother-in-law` | 1 |
| `father-in-law -> father` | 1 |
| `sister-in-law -> granddaughter` | 1 |
| `niece -> aunt` | 1 |
| `brother-in-law -> grandfather` | 1 |
| `brother -> nephew` | 1 |
| `niece -> cousin` | 1 |
| `uncle -> <EMPTY>` | 1 |
| `son-in-law -> husband` | 1 |
| `sister-in-law -> mother` | 1 |
| `nephew -> brother-in-law` | 1 |
| `uncle -> brother` | 1 |
| `daughter-in-law -> husband` | 1 |
| `sister-in-law -> mother-in-law` | 1 |

### Full Blood-Relation Error List

| ID | Diff | Gold | Pred | Tokens | Category | Side Swap |
|---|---:|---|---|---:|---|---|
| `blood-77b7d97221a4` | 3 | `aunt` | `niece` | 311 | `inverse_direction_swap` | False |
| `blood-6e73dd2391cf` | 3 | `son-in-law` | `brother-in-law` | 124 | `generation_flip` | False |
| `blood-909a4c954ba9` | 2 | `father-in-law` | `father` | 89 | `inlaw_vs_blood_swap` | False |
| `blood-2626f5614b82` | 3 | `sister-in-law` | `granddaughter` | 126 | `generation_flip` | False |
| `blood-07cb0add66aa` | 2 | `niece` | `aunt` | 105 | `inverse_direction_swap` | False |
| `blood-78f88e47eb68` | 1 | `father` | `father-in-law` | 72 | `inlaw_vs_blood_swap` | False |
| `blood-44534b2260b7` | 3 | `brother-in-law` | `grandfather` | 139 | `generation_flip` | False |
| `blood-1ac512404997` | 2 | `grandson` | `son` | 80 | `generation_flip` | False |
| `blood-eeef120e0e8d` | 3 | `brother` | `nephew` | 142 | `generation_flip` | False |
| `blood-61d8b6e5b4ef` | 3 | `niece` | `cousin` | 158 | `generation_flip` | False |
| `blood-8559cc006baa` | 2 | `grandson` | `son` | 95 | `generation_flip` | False |
| `blood-456a127a58f7` | 3 | `uncle` | `<EMPTY>` | 288 | `format_miss_no_answer_line` | False |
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

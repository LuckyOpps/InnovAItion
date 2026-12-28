# Error Analysis: `out_sft_v2_dev1000`

- **Objective**: `0.5310`
- **Total Puzzles**: `1000`
- **Empty Answers**: `21`

## Per-Family Accuracy

| Family | Correct | Total | Accuracy |
|---|---:|---:|---:|
| `all:arith` | 99 | 125 | `0.792` |
| `all:blood` | 108 | 125 | `0.864` |
| `all:calendar` | 47 | 125 | `0.376` |
| `all:coding` | 40 | 125 | `0.320` |
| `all:direction` | 80 | 125 | `0.640` |
| `all:scheduling` | 43 | 125 | `0.344` |
| `all:seating` | 36 | 125 | `0.288` |
| `all:series` | 78 | 125 | `0.624` |

## Empty Answers (21)

| ID | Family | Diff | Gold | Tokens | Max Line Rep | Cause | Gold in Text |
|---|---|---:|---|---:|---:|---|---|
| `calendar-52a259cb6433` | `calendar` | 3 | `2062` | 1024 | 1 | `truncation_cap_1024` | True |
| `calendar-8e1d0a8ac510` | `calendar` | 3 | `1989` | 1024 | 1 | `truncation_cap_1024` | True |
| `calendar-c0bfd7e989a5` | `calendar` | 3 | `2007` | 1024 | 1 | `truncation_cap_1024` | True |
| `calendar-44e1103ce140` | `calendar` | 3 | `2016` | 1024 | 1 | `truncation_cap_1024` | True |
| `coding-6186139ee449` | `coding` | 3 | `3-39-31-27-3-39` | 128 | 4 | `loop_stopped` | False |
| `coding-60f8964ed054` | `coding` | 3 | `SINGER` | 1024 | 4 | `truncation_cap_1024` | False |
| `coding-4e91a9de8f4d` | `coding` | 3 | `92` | 224 | 5 | `loop_stopped` | False |
| `scheduling-fc5c688a51ea` | `scheduling` | 3 | `Monday` | 1024 | 3 | `truncation_cap_1024` | True |
| `scheduling-9f08be316f61` | `scheduling` | 3 | `Suresh` | 576 | 5 | `loop_stopped` | True |
| `scheduling-a2da2aa628c3` | `scheduling` | 3 | `Bhavna` | 352 | 4 | `loop_stopped` | False |
| `scheduling-fbbcd9438605` | `scheduling` | 3 | `Ishaan` | 608 | 4 | `loop_stopped` | True |
| `scheduling-05cf84fccfc9` | `scheduling` | 3 | `Sneha` | 736 | 4 | `loop_stopped` | True |
| `scheduling-f3cce2bc19a0` | `scheduling` | 2 | `Nisha` | 416 | 4 | `loop_stopped` | False |
| `scheduling-c92a45209451` | `scheduling` | 3 | `Hiring` | 576 | 4 | `loop_stopped` | True |
| `scheduling-075e639c752c` | `scheduling` | 3 | `Farhan` | 1024 | 4 | `truncation_cap_1024` | False |
| `scheduling-021e1bf8a3fd` | `scheduling` | 1 | `Economics` | 320 | 4 | `loop_stopped` | True |
| `scheduling-5e069791a62c` | `scheduling` | 3 | `Engineer` | 704 | 4 | `loop_stopped` | True |
| `seating-538d6a40cc63` | `seating` | 3 | `Suresh` | 480 | 4 | `loop_stopped` | True |
| `seating-2f62a6a65928` | `seating` | 3 | `Isha` | 1024 | 3 | `truncation_cap_1024` | True |
| `series-4b50219ee048` | `series` | 3 | `10` | 480 | 4 | `loop_stopped` | False |
| `series-96404da829a3` | `series` | 3 | `23` | 320 | 4 | `loop_stopped` | True |

### Empty Answer Tails

- **`calendar-52a259cb6433`** (calendar, d=3, gold=`2062`, cause=`truncation_cap_1024`): `8), 2110:2 (total 90), 2111:1 (total 91), 2112:2 (total 93), 2113:1 (total 94), 2114:2 (total 96), 2115:1 (total 97), 2116:2 (total 99), 2117:1 (total 100), 2118:2 (total 102), 2119:1 (total 103), 2120:2 (total 105), 2121:1 (total 106), 2122:2 (total 108), 2123:1 (total 109), 212`
- **`calendar-8e1d0a8ac510`** (calendar, d=3, gold=`1989`, cause=`truncation_cap_1024`): `37:1 (total 75), 2038:1 (total 76), 2039:1 (total 77), 2040:2 (total 79), 2041:1 (total 80), 2042:1 (total 81), 2043:1 (total 82), 2044:2 (total 84), 2045:1 (total 85), 2046:1 (total 86), 2047:1 (total 87), 2048:2 (total 89), 2049:1 (total 90), 2050:1 (total 91), 2051:1 (total 92`
- **`calendar-c0bfd7e989a5`** (calendar, d=3, gold=`2007`, cause=`truncation_cap_1024`): `tal 15), 2057:1 (total 16), 2058:1 (total 17), 2059:1 (total 18), 2060:2 (total 20), 2061:1 (total 21), 2062:1 (total 22), 2063:1 (total 23), 2064:2 (total 25), 2065:1 (total 26).\n2065 is an ordinary year and the total is 26 = 7 x 3 + 5, so 5 days before Sunday (the start of 2066`
- **`calendar-44e1103ce140`** (calendar, d=3, gold=`2016`, cause=`truncation_cap_1024`): `:1 (total 74), 2048:2 (total 76), 2049:1 (total 77), 2050:1 (total 78), 2051:1 (total 79), 2052:2 (total 81), 2053:1 (total 82), 2054:1 (total 83), 2055:1 (total 84), 2056:2 (total 86), 2057:1 (total 87), 2058:1 (total 88), 2059:1 (total 89), 2060:2 (total 91), 2061:1 (total 92),`
- **`coding-6186139ee449`** (coding, d=3, gold=`3-39-31-27-3-39`, cause=`loop_stopped`): `w the letters of SAMOSA from last to first.\nThe numbers follow the letters of SAMOSA from last to first.\nThe numbers follow the letters of SAMOSA from last to first.\nThe numbers follow the letters of SAMOSA from last to first.\nThe numbers follow the letters of SAMOSA from last to`
- **`coding-60f8964ed054`** (coding, d=3, gold=`SINGER`, cause=`truncation_cap_1024`): `e steps on 58-28-43-22-16-55: 58-28-43-22-16-55.\n28: 2 x 28 + 14 = 70; 43: 2 x 43 + 14 = 100; 22: 2 x 22 + 14 = 60; 16: 2 x 16 + 14 = 46; 55: 2 x 55 + 14 = 124.\nThe numbers 70, 100, 60, 46, 124 do not follow the rule.\nTry the same steps on 58-28-43-22-16-55: 58-28-43-22-16-55.\n28`
- **`coding-4e91a9de8f4d`** (coding, d=3, gold=`92`, cause=`loop_stopped`): `ters): sum 60, code 105.\ncode - sum = 66, 68, 65: differences 66, 68, 65.\ncode - sum = 66, 68, 65: differences 66, 68, 65.\ncode - sum = 66, 68, 65: differences 66, 68, 65.\ncode - sum = 66, 68, 65: differences 66, 68, 65.\ncode - sum = 66, 68, 65: differences 66, 68, 65.\ncode - sum`
- **`scheduling-fc5c688a51ea`** (scheduling, d=3, gold=`Monday`, cause=`truncation_cap_1024`): `n only be on Monday or Thursday and the exam in Kochi can only be on Monday or Thursday, so by clue 2, the exam in Kochi must be on Monday or Thursday.\n- The Chemistry exam can only be on Monday or Thursday and Nisha's exam can only be on Monday or Thursday, so by clue 3, Nisha's`
- **`scheduling-9f08be316f61`** (scheduling, d=3, gold=`Suresh`, cause=`loop_stopped`): `y left for Neha's exam is Monday.\n- The only day left for Harsh's exam is Thursday.\n- The only day left for Asha's exam is Tuesday.\n- The only day left for Harsh's exam is Thursday.\n- The only day left for Harsh's exam is Thursday.\n- The only day left for Harsh's exam is Thursday`
- **`scheduling-a2da2aa628c3`** (scheduling, d=3, gold=`Bhavna`, cause=`loop_stopped`): `dnesday.\n- The only day left for the Logistics meeting is Wednesday.\n- The only day left for the Sales meeting is Thursday.\n- The only day left for the Training meeting is Tuesday.\n- The only day left for the Budget meeting is Monday.\n- The only day left for the Budget meeting is`
- **`scheduling-fbbcd9438605`** (scheduling, d=3, gold=`Ishaan`, cause=`loop_stopped`): `s not on Monday, so by clue 4, the Analyst interview must be on Tuesday or Wednesday.\n- The Accountant interview can only be on Tuesday or Wednesday and the interview in Bhopal is not on Monday, so by clue 4, the Analyst interview must be on Tuesday or Wednesday.\n- The Accountant`
- **`scheduling-05cf84fccfc9`** (scheduling, d=3, gold=`Sneha`, cause=`loop_stopped`): `eft for the interview in Mumbai is Monday.\n- The only day left for the interview in Hyderabad is Wednesday.\n- The only day left for the interview in Bhopal is Thursday.\n- The only day left for the interview in Chennai is Tuesday.\n- The only day left for the interview in Mumbai is`
- **`scheduling-f3cce2bc19a0`** (scheduling, d=2, gold=`Nisha`, cause=`loop_stopped`): `The only day left for the Chennai meeting is Monday.\n- The only day left for the Nagpur meeting is Friday.\n- The only day left for the Kochi meeting is Tuesday.\n- The only day left for the Jaipur meeting is Thursday.\n- The only day left for the Lucknow meeting is Wednesday.\n- The`
- **`scheduling-c92a45209451`** (scheduling, d=3, gold=`Hiring`, cause=`loop_stopped`): `\n- The only day left for the Design meeting is Monday.\n- The only day left for the Research meeting is Thursday.\n- The only day left for the Design meeting is Monday.\n- The only day left for the Research meeting is Thursday.\n- The only day left for the Design meeting is Monday.\n-`
- **`scheduling-075e639c752c`** (scheduling, d=3, gold=`Farhan`, cause=`truncation_cap_1024`): `g can only be on Monday or Tuesday and the Lucknow meeting can only be on Tuesday or Wednesday, so by clue 1, the Lucknow meeting must be on Tuesday or Wednesday.\n- The Lucknow meeting can only be on Tuesday or Wednesday and the Chennai meeting can only be on Monday or Friday, so`
- **`scheduling-021e1bf8a3fd`** (scheduling, d=1, gold=`Economics`, cause=`loop_stopped`): `for the Economics exam is Tuesday.\n- The only day left for the English exam is Monday.\n- The only day left for the History exam is Thursday.\n- The only day left for the Chemistry exam is Wednesday.\n- The only day left for the Economics exam is Tuesday.\n- The only day left for the`
- **`scheduling-5e069791a62c`** (scheduling, d=3, gold=`Engineer`, cause=`loop_stopped`): `igner interview is Friday.\n- The only day left for the Writer interview is Thursday.\n- The only day left for the Manager interview is Monday.\n- The only day left for the Engineer interview is Tuesday.\n- The only day left for Yash's interview is Friday.\n- The only day left for Har`
- **`seating-538d6a40cc63`** (seating, d=3, gold=`Suresh`, cause=`loop_stopped`): ` 6, Vikram must be in seat 7.\nClue 4: since Vikram is in seat 7, Aditi must be in seat 10, but seat 10 is already taken, so this is impossible. This contradicts clue 4, so assume the previous step is wrong.\nClue 2: since Arjun is in seat 4, Suresh must be in seat 6.\nClue 5: since`
- **`seating-2f62a6a65928`** (seating, d=3, gold=`Isha`, cause=`truncation_cap_1024`): `seat 1, Shreya must be in seat 2 (seat 3 is already taken).\nClue 4: since Tarun is in seat 1, Gauri must be in seat 3 (seat 2 is already taken).\nClue 5: since Isha is in seat 2, Omkar must be in seat 1 (seat 2 is already taken).\nClue 6 puts Tarun in seat 3, which is already taken`
- **`series-4b50219ee048`** (series, d=3, gold=`10`, cause=`loop_stopped`): `ons alternate: - 27, then x 2, then - 27, then x 2, ....\nTerm by term: 7 - 27 = -20; -20 x 2 = -40; 40 - 27 = 13; 13 x 2 = 26; 26 + 2 = 28, but the series shows 42.\nThis breaks the rule.\nTry another rule: two operations alternate: - 27, then x 2, then - 27, then x 2, ....\nTerm by`
- **`series-96404da829a3`** (series, d=3, gold=`23`, cause=`loop_stopped`): ` 3 = 29; 29 - 6 = 23 (should be 29, wrong).\nRule: two operations alternate: - 6, then - 3, then - 6, then - 3, ....\nCheck: 38 - 6 = 32; 32 - 3 = 29; 29 - 6 = 23 (should be 29, wrong).\nRule: two operations alternate: - 6, then - 3, then - 6, then - 3, ....\nCheck: 38 - 6 = 32; 32 -`

## Blood-Relation Errors (17 / 125)

### By Difficulty

| Difficulty | Correct | Total | Accuracy |
|---:|---:|---:|---:|
| 1 | 28 | 28 | `1.000` |
| 2 | 41 | 45 | `0.911` |
| 3 | 39 | 52 | `0.750` |

### Primary Error Categories

| Category | Count | Share of Blood Errors |
|---|---:|---:|
| `generation_flip` | 14 | `82.4%` |
| `maternal_paternal_or_spouse_side_swap` | 2 | `11.8%` |
| `inlaw_vs_blood_swap` | 1 | `5.9%` |

### Overlapping Secondary Signals (all blood errors)

- **Any generation delta != 0** (predicted relation at wrong generation): `15` / `17`
- **Maternal/paternal or wife/husband side-swap in reasoning**: `2` / `17`
- **Truncated at 1,024 tokens**: `0` / `17`

### Top Confusion Pairs (`gold -> pred`)

| Confusion Pair | Count |
|---|---:|
| `sister-in-law -> mother` | 2 |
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
| `uncle -> nephew` | 1 |
| `aunt -> cousin` | 1 |
| `nephew -> brother-in-law` | 1 |
| `granddaughter -> daughter` | 1 |
| `grandmother -> mother` | 1 |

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
| `blood-456a127a58f7` | 3 | `uncle` | `nephew` | 134 | `maternal_paternal_or_spouse_side_swap` | True |
| `blood-b9dd8b7eb754` | 3 | `sister-in-law` | `mother` | 313 | `generation_flip` | False |
| `blood-bcd6f76cf26c` | 3 | `aunt` | `cousin` | 165 | `generation_flip` | False |
| `blood-f01d15ee0d93` | 2 | `nephew` | `brother-in-law` | 110 | `generation_flip` | False |
| `blood-f7b950a3a83d` | 3 | `granddaughter` | `daughter` | 141 | `generation_flip` | False |
| `blood-5a4ed98d015a` | 3 | `grandmother` | `mother` | 114 | `generation_flip` | False |
| `blood-61a7d8522dd3` | 3 | `sister-in-law` | `mother` | 125 | `generation_flip` | False |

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

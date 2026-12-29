# Error Analysis: `out_grpo_v5_dev1000`

- **Objective**: `0.6550`
- **Total Puzzles**: `1000`
- **Empty Answers**: `16`

## Per-Family Accuracy

| Family | Correct | Total | Accuracy |
|---|---:|---:|---:|
| `all:arith` | 109 | 125 | `0.872` |
| `all:blood` | 111 | 125 | `0.888` |
| `all:calendar` | 73 | 125 | `0.584` |
| `all:coding` | 61 | 125 | `0.488` |
| `all:direction` | 97 | 125 | `0.776` |
| `all:scheduling` | 39 | 125 | `0.312` |
| `all:seating` | 59 | 125 | `0.472` |
| `all:series` | 106 | 125 | `0.848` |

## Empty Answers (16)

| ID | Family | Diff | Gold | Tokens | Max Line Rep | Cause | Gold in Text |
|---|---|---:|---|---:|---:|---|---|
| `blood-77b7d97221a4` | `blood` | 3 | `aunt` | 384 | 4 | `loop_stopped` | False |
| `blood-456a127a58f7` | `blood` | 3 | `uncle` | 352 | 4 | `loop_stopped` | False |
| `calendar-44e1103ce140` | `calendar` | 3 | `2016` | 1024 | 1 | `truncation_cap_1024` | True |
| `coding-60f8964ed054` | `coding` | 3 | `SINGER` | 1024 | 4 | `truncation_cap_1024` | False |
| `coding-3c7f6c710c26` | `coding` | 1 | `13-16-21-22-20` | 992 | 4 | `loop_stopped` | False |
| `coding-76d1b51cd843` | `coding` | 3 | `DOOR` | 1024 | 1 | `truncation_cap_1024` | False |
| `scheduling-1b3d74e5d222` | `scheduling` | 3 | `Ishaan` | 512 | 4 | `loop_stopped` | False |
| `scheduling-fbbcd9438605` | `scheduling` | 3 | `Ishaan` | 1024 | 2 | `truncation_cap_1024` | True |
| `scheduling-4ad8ea39e053` | `scheduling` | 3 | `Fatima` | 512 | 4 | `loop_stopped` | True |
| `scheduling-a20fded39eb1` | `scheduling` | 2 | `Friday` | 672 | 4 | `loop_stopped` | True |
| `scheduling-945e0c4d38a9` | `scheduling` | 3 | `Dev` | 416 | 4 | `loop_stopped` | True |
| `scheduling-f0fda34a613e` | `scheduling` | 3 | `Pooja` | 704 | 4 | `loop_stopped` | False |
| `scheduling-4814bef4f74b` | `scheduling` | 2 | `Rahul` | 480 | 4 | `loop_stopped` | True |
| `scheduling-79fe5514a8de` | `scheduling` | 2 | `Isha` | 448 | 4 | `loop_stopped` | True |
| `seating-35dca016616e` | `seating` | 1 | `Varun` | 448 | 4 | `loop_stopped` | True |
| `series-0db95a6eac14` | `series` | 3 | `64` | 608 | 4 | `loop_stopped` | False |

### Empty Answer Tails

- **`blood-77b7d97221a4`** (blood, d=3, gold=`aunt`, cause=`loop_stopped`): `arsh's wife, so Zoya is Harsh's wife's granddaughter, i.e. Harsh's daughter.\nZoya is Harsh's daughter and Harsh is Dev's son, so Zoya is Dev's son's daughter, i.e. Dev's granddaughter.\nZoya is Dev's granddaughter and Dev is Harsh's wife, so Zoya is Harsh's wife's granddaughter, i`
- **`blood-456a127a58f7`** (blood, d=3, gold=`uncle`, cause=`loop_stopped`): `v's father.\nIshaan is Pranav's father and Pranav is Lakshmi's sibling, so Ishaan is Lakshmi's father.\nIshaan is Lakshmi's father and Lakshmi is Pranav's sibling, so Ishaan is Pranav's father.\nIshaan is Pranav's father and Pranav is Lakshmi's sibling, so Ishaan is Lakshmi's father`
- **`calendar-44e1103ce140`** (calendar, d=3, gold=`2016`, cause=`truncation_cap_1024`): ` ordinary year, so 1 odd day -> total 21.\n2044 is a leap year, so 2 odd days -> total 23.\n2045 is an ordinary year, so 1 odd day -> total 24.\n2046 is an ordinary year, so 1 odd day -> total 25.\n2047 is an ordinary year, so 1 odd day -> total 26.\n2048 is a leap year, so 2 odd days`
- **`coding-60f8964ed054`** (coding, d=3, gold=`SINGER`, cause=`truncation_cap_1024`): `.\n28, 2, 22, 22, 21.\n28+26=54, 2+26=28, 22+26=48, 22+26=48, 21+26=47.\n54, 28, 48, 48, 47.\n54-26=28, 28-26=2, 48-26=22, 48-26=22, 47-26=21.\n28, 2, 22, 22, 21.\n28+26=54, 2+26=28, 22+26=48, 22+26=48, 21+26=47.\n54, 28, 48, 48, 47.\n54-26=28, 28-26=2, 48-26=22, 48-26=22, 47-26=21.\n28, `
- **`coding-3c7f6c710c26`** (coding, d=1, gold=`13-16-21-22-20`, cause=`loop_stopped`): `ct 1, then write the result (1-26 as alphabet).\nT: 11, U: 21, R: 18, T: 11, L: 12, E: 5.\nThis gives 11-21-18-11-12-5, which does not match the given code.\nTry the other way: take the value of the letter (A=1, ..., Z=26), subtract 1, then write the result (1-26 as alphabet).\nT: 11`
- **`coding-76d1b51cd843`** (coding, d=3, gold=`DOOR`, cause=`truncation_cap_1024`): `2-20-19-19 = 22-20-19-19 = 22-20-19-19 = 22-20-19-19 = 22-20-19-19 = 22-20-19-19 = 22-20-19-19 = 22-20-19-19 = 22-20-19-19 = 22-20-19-19 = 22-20-19-19 = 22-20-19-19 = 22-20-19-19 = 22-20-19-19 = 22-20-19-19 = 22-20-19-19 = 22-20-19-19 = 22-20-19-19 = 22-20-19-19 = 22-20-19-19 = 2`
- **`scheduling-1b3d74e5d222`** (scheduling, d=3, gold=`Ishaan`, cause=`loop_stopped`): `hi is on Wednesday, so by clue 11, the exam in Delhi is on Wednesday.\n- The Civics exam is on Wednesday and the exam in Delhi is on Wednesday, so by clue 11, the exam in Delhi is on Wednesday.\n- The Civics exam is on Wednesday and the exam in Delhi is on Wednesday, so by clue 11,`
- **`scheduling-fbbcd9438605`** (scheduling, d=3, gold=`Ishaan`, cause=`truncation_cap_1024`): `ust be on Wednesday or Thursday.\n- The Analyst interview can only be on Wednesday or Thursday and the interview in Hyderabad can only be on Thursday or Friday, so by clue 7, the interview in Hyderabad must be on Friday or Thursday.\n- The Analyst interview can only be on Wednesday`
- **`scheduling-4ad8ea39e053`** (scheduling, d=3, gold=`Fatima`, cause=`loop_stopped`): `w is Wednesday.\n- The only day left for the exam in Kochi is Tuesday.\n- The only day left for the exam in Nagpur is Thursday.\n- The only day left for the exam in Pune is Monday.\n- The only day left for the exam in Lucknow is Wednesday.\n- The only day left for the exam in Kochi is`
- **`scheduling-a20fded39eb1`** (scheduling, d=2, gold=`Friday`, cause=`loop_stopped`): ` must be on Wednesday or Thursday.\n- The Swimming class can only be on Wednesday or Thursday and Leela's class can only be on Wednesday or Thursday, so by clue 2, Leela's class must be on Wednesday or Thursday.\n- The Swimming class can only be on Wednesday or Thursday and Leela's`
- **`scheduling-945e0c4d38a9`** (scheduling, d=3, gold=`Dev`, cause=`loop_stopped`): `only day left for Varun's interview is Monday.\n- The only day left for Meera's interview is Tuesday.\n- The only day left for Dev's interview is Friday.\n- The only day left for Siddharth's interview is Wednesday.\n- The only day left for Meera's interview is Tuesday.\n- The only day`
- **`scheduling-f0fda34a613e`** (scheduling, d=3, gold=`Pooja`, cause=`loop_stopped`): `r the exam in Mumbai is Thursday.\n- The only day left for the exam in Kolkata is Friday.\n- The only day left for the exam in Bhopal is Monday.\n- The only day left for the exam in Chennai is Wednesday.\n- The only day left for the exam in Mumbai is Thursday.\n- The only day left for`
- **`scheduling-4814bef4f74b`** (scheduling, d=2, gold=`Rahul`, cause=`loop_stopped`): `left for the Indore meeting is Monday.\n- The only day left for the Lucknow meeting is Friday.\n- The only day left for the Pune meeting is Wednesday.\n- The only day left for the Kochi meeting is Tuesday.\n- The only day left for the Indore meeting is Monday.\n- The only day left for`
- **`scheduling-79fe5514a8de`** (scheduling, d=2, gold=`Isha`, cause=`loop_stopped`): `Harsh's exam is Friday.\n- The only day left for Isha's exam is Wednesday.\n- The only day left for Riya's exam is Thursday.\n- The only day left for Gauri's exam is Monday.\n- The only day left for Isha's exam is Wednesday.\n- The only day left for Riya's exam is Thursday.\n- The only`
- **`seating-35dca016616e`** (seating, d=1, gold=`Varun`, cause=`loop_stopped`): `must be in seat 4.\nClue 1: since Sneha is in seat 3, Ishaan must be in seat 6, but seat 6 is already full.\nThis is impossible, so something is wrong. Check your logic.\nClue 3 puts Harsh in seat 1.\nSneha could only use the free seats 2, 3, 4 and 5; seats 2 and 4 would break clue 1`
- **`series-0db95a6eac14`** (series, d=3, gold=`64`, cause=`loop_stopped`): `which does not match 140.\nRule does not hold.\nTry a different rule: x 2, then + 9, then x 2, then + 9, ....\nCheck on the known terms: 7 x 2 = 14, but the series shows 13; 13 + 9 = 22, 22 x 2 = 44; 26 + 9 = 35, 35 x 2 = 70.\nMissing (5th) term: 32 + 9 = 41.\nCheck the following term`

## Blood-Relation Errors (14 / 125)

### By Difficulty

| Difficulty | Correct | Total | Accuracy |
|---:|---:|---:|---:|
| 1 | 27 | 28 | `0.964` |
| 2 | 42 | 45 | `0.933` |
| 3 | 42 | 52 | `0.808` |

### Primary Error Categories

| Category | Count | Share of Blood Errors |
|---|---:|---:|
| `generation_flip` | 11 | `78.6%` |
| `format_miss_no_answer_line` | 2 | `14.3%` |
| `inlaw_vs_blood_swap` | 1 | `7.1%` |

### Overlapping Secondary Signals (all blood errors)

- **Any generation delta != 0** (predicted relation at wrong generation): `11` / `14`
- **Maternal/paternal or wife/husband side-swap in reasoning**: `0` / `14`
- **Truncated at 1,024 tokens**: `0` / `14`

### Top Confusion Pairs (`gold -> pred`)

| Confusion Pair | Count |
|---|---:|
| `aunt -> <EMPTY>` | 1 |
| `son-in-law -> brother-in-law` | 1 |
| `sister-in-law -> daughter-in-law` | 1 |
| `niece -> sister-in-law` | 1 |
| `father -> father-in-law` | 1 |
| `brother-in-law -> grandfather` | 1 |
| `grandson -> son` | 1 |
| `brother -> nephew` | 1 |
| `uncle -> <EMPTY>` | 1 |
| `son-in-law -> husband` | 1 |
| `sister-in-law -> mother` | 1 |
| `cousin -> niece` | 1 |
| `grandmother -> mother` | 1 |
| `daughter-in-law -> husband` | 1 |

### Full Blood-Relation Error List

| ID | Diff | Gold | Pred | Tokens | Category | Side Swap |
|---|---:|---|---|---:|---|---|
| `blood-77b7d97221a4` | 3 | `aunt` | `<EMPTY>` | 384 | `format_miss_no_answer_line` | False |
| `blood-6e73dd2391cf` | 3 | `son-in-law` | `brother-in-law` | 124 | `generation_flip` | False |
| `blood-2626f5614b82` | 3 | `sister-in-law` | `daughter-in-law` | 144 | `generation_flip` | False |
| `blood-07cb0add66aa` | 2 | `niece` | `sister-in-law` | 111 | `generation_flip` | False |
| `blood-78f88e47eb68` | 1 | `father` | `father-in-law` | 72 | `inlaw_vs_blood_swap` | False |
| `blood-44534b2260b7` | 3 | `brother-in-law` | `grandfather` | 163 | `generation_flip` | False |
| `blood-1ac512404997` | 2 | `grandson` | `son` | 80 | `generation_flip` | False |
| `blood-eeef120e0e8d` | 3 | `brother` | `nephew` | 142 | `generation_flip` | False |
| `blood-456a127a58f7` | 3 | `uncle` | `<EMPTY>` | 352 | `format_miss_no_answer_line` | False |
| `blood-38160c54bef3` | 2 | `son-in-law` | `husband` | 92 | `generation_flip` | False |
| `blood-b9dd8b7eb754` | 3 | `sister-in-law` | `mother` | 123 | `generation_flip` | False |
| `blood-d88fe8fd8e8f` | 3 | `cousin` | `niece` | 136 | `generation_flip` | False |
| `blood-5a4ed98d015a` | 3 | `grandmother` | `mother` | 141 | `generation_flip` | False |
| `blood-1cebb88098fb` | 3 | `daughter-in-law` | `husband` | 143 | `generation_flip` | False |

## Arithmetic Error Summary

| Difficulty | Correct | Total | Accuracy |
|---:|---:|---:|---:|
| 1 | 39 | 43 | `0.907` |
| 2 | 36 | 41 | `0.878` |
| 3 | 34 | 41 | `0.829` |

| Error Type | Count |
|---|---:|
| `wrong_value` | 16 |

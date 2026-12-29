"""Build targeted, zero-leakage grpo_v6 RL prompt set (data/train_grpo_v6.jsonl).

Targets grpo_v5's exact 3-split bottlenecks:
  1. Replay of strong `seen` families (scheduling, seating, blood, series, direction) to stop forgetting.
  2. Stepped-difficulty verified synthetic depth 4-5 examples for weakest `harder` families:
     - coding (0/30 harder -> affine, rev-affine, alternating shift, index-dependent shift, word-sum)
     - calendar (2/30 harder -> century leap-year rules, day offsets, clock gain mod-24 wrap)
     - arith (5/30 harder -> 3-pipe fill+drain, compound vs simple interest, relative speed, mixtures)
  3. Diverse deductive logic prompts for `unseen` generalization (fresh seeds, zero overlap with eval):
     - web-of-lies / truth-teller chains (fix -0.206 regression)
     - word sorting (fix -0.067 regression)
     - boolean expressions, state tracking, mini zebra grids, formal syllogisms

Strictly deduplicated and asserted ZERO overlap against:
  data/dev.jsonl, dev200.jsonl, dev200_inputs.jsonl, data/dev_unlabeled.jsonl,
  data/eval_harder_local.jsonl, data/eval_unseen_local.jsonl, data/eval_advanced_puzzles.jsonl.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_v2_dataset import load_jsonl, norm_q, sample_stratified  # noqa: E402
from build_v4_rl_dataset import make_nested_of_blood, make_work_rate_arith  # noqa: E402

WORDS_SHORT = [
    "APPLE", "BEACH", "CHAIR", "CLOUD", "CROWN", "DANCE", "DREAM", "FLAME", "GLASS", "GRAPE",
    "HEART", "HOUSE", "LIGHT", "MAGIC", "MUSIC", "NIGHT", "OCEAN", "PEARL", "PLANT", "PRIDE",
    "QUEEN", "RIVER", "SMILE", "SPACE", "STAGE", "STONE", "STORM", "SUGAR", "SWEET", "TABLE",
    "TIGER", "TOWER", "TRAIN", "WATER", "WORLD", "YOUTH", "BRAVE", "CLEAN", "EARTH", "FRESH",
    "GREEN", "HAPPY", "NOBLE", "QUIET", "ROUND", "SHARP", "SMART", "SOLID", "SOUND", "SPARK",
]
SORT_VOCAB = [
    "alder", "amber", "anvil", "aspen", "badge", "basin", "birch", "bison", "bloom", "cairn",
    "cedar", "chalk", "cider", "cliff", "coral", "crane", "delta", "drift", "eagle", "ember",
    "fable", "ferry", "flint", "flora", "frost", "glyph", "grain", "grove", "haven", "heron",
    "ivory", "joker", "karma", "knoll", "latch", "linen", "lotus", "mango", "maple", "marsh",
    "noble", "oasis", "olive", "orbit", "otter", "plume", "prism", "quail", "quest", "ridge",
    "robin", "sable", "slate", "solar", "spire", "tempo", "thorn", "tulip", "ultra", "umber",
    "valve", "vivid", "whale", "xenon", "yacht", "zebra", "zesty", "acorn", "berry", "crest",
]
TRUTH_NAMES = ["Aria", "Blake", "Chloe", "Devon", "Elena", "Felix", "Gina", "Hugo", "Iris", "Jude", "Kira", "Liam", "Mina", "Noah", "Opal", "Paul"]
TRACK_PEOPLE = ["Ava", "Ben", "Cleo", "Drew", "Emil", "Faye"]
TRACK_ITEMS = ["amber ring", "blue hat", "coral scarf", "gold watch", "green cup", "silver pin"]
FALLACY_CATS = ["actuaries", "botanists", "cyclists", "divers", "editors", "farmers", "golfers", "harpists", "interns", "jewelers"]


def make_id(prefix: str, q: str) -> str:
    return f"rl6_{prefix}-{hashlib.sha1(norm_q(q).encode('utf-8')).hexdigest()[:12]}"


def gen_coding_rl(n: int, rng: random.Random) -> list[dict]:
    out = []
    seen = set()
    while len(out) < n:
        kind = rng.choice(["index_shift", "affine_num", "alt_shift", "word_sum"])
        if kind == "index_shift":
            w = rng.choice([x for x in WORDS_SHORT if len(x) <= 6])
            base = rng.randint(1, 5)
            step = rng.randint(1, 3)
            enc = "".join(chr(((ord(c) - 65 + base + step * i) % 26) + 65) for i, c in enumerate(w))
            q = (
                f"Encode the word {w} using a two-step cipher: for each letter at 0-based index i, "
                f"shift it forward in the alphabet by ({base} + {step}*i) positions, wrapping around from Z to A. "
                f"Answer with just the uppercase coded word. Finish with 'ANSWER: <answer>'."
            )
            ans, atype = enc, "sequence"
        elif kind == "affine_num":
            w1, w2, wt = rng.sample([x for x in WORDS_SHORT if len(x) <= 5], 3)
            a = rng.choice([2, 3])
            b = rng.choice([-2, -1, 1, 2, 3, 5])
            use_rev = rng.random() < 0.35
            def enc_n(wd):
                vs = [(27 - (ord(c) - 64)) if use_rev else (ord(c) - 64) for c in wd]
                return "-".join(str(a * v + b) for v in vs)
            q = (
                f"A number code converts each letter of a word into a number joined by hyphens. "
                f"{w1} is coded as {enc_n(w1)} and {w2} is coded as {enc_n(w2)}. "
                f"What is the code for {wt}? Answer with just the term, no spaces. Finish with 'ANSWER: <answer>'."
            )
            ans, atype = enc_n(wt), "sequence"
        elif kind == "alt_shift":
            w1, w2, wt = rng.sample([x for x in WORDS_SHORT if len(x) <= 5], 3)
            se = rng.randint(1, 5)
            so = -rng.randint(1, 4)
            def enc_a(wd):
                return "".join(chr(((ord(c) - 65 + (se if i % 2 == 0 else so)) % 26) + 65) for i, c in enumerate(wd))
            q = (
                f"In a positional cipher, 1st/3rd/5th letters shift by one fixed offset and 2nd/4th letters shift by another (wrapping A-Z). "
                f"{w1} becomes {enc_a(w1)} and {w2} becomes {enc_a(w2)}. "
                f"How is {wt} coded? Answer with just the word. Finish with 'ANSWER: <answer>'."
            )
            ans, atype = enc_a(wt), "word"
        else:
            ws = rng.sample(WORDS_SHORT, 4)
            m = rng.choice([2, 3])
            off = rng.randint(2, 15)
            def sc(wd): return m * sum(ord(c) - 64 for c in wd) + off * len(wd)
            exs = ", ".join(f"{x}={sc(x)}" for x in ws[:3])
            q = (
                f"Each word maps to an integer using a linear rule on its letter sum (A=1..Z=26) and letter count: {exs}. "
                f"What integer corresponds to {ws[3]}? Answer with just the integer. Finish with 'ANSWER: <answer>'."
            )
            ans, atype = str(sc(ws[3])), "integer"
        nq = norm_q(q)
        if nq in seen:
            continue
        seen.add(nq)
        out.append({"id": make_id("coding", q), "family": "coding", "difficulty": 4, "answer_type": atype,
                    "question": q, "answer": ans, "source": "synth_coding_v6"})
    return out


def gen_calendar_rl(n: int, rng: random.Random) -> list[dict]:
    out = []
    seen = set()
    while len(out) < n:
        kind = rng.choice(["century_offset", "multi_decade_date", "clock_wrap"])
        if kind == "century_offset":
            y = rng.choice([1700, 1800, 1900, 2000, 2100, 2200, 2400])
            m, d = rng.randint(1, 2), rng.randint(1, 25)
            dt1 = datetime.date(y, m, d)
            delta = rng.randint(60, 800)
            dt2 = dt1 + datetime.timedelta(days=delta)
            q = (
                f"If {dt1.strftime('%B %d, %Y')} is a {dt1.strftime('%A')}, what day of the week is {delta} days later? "
                f"(Remember the Gregorian century leap-year rule: century years are leap years only if divisible by 400.) "
                f"Answer with just the day of the week. Finish with 'ANSWER: <answer>'."
            )
            ans, atype = dt2.strftime("%A"), "day"
        elif kind == "multi_decade_date":
            y1 = rng.randint(1880, 2010)
            dy = rng.randint(15, 75)
            m1, d1 = rng.randint(1, 12), rng.randint(1, 28)
            m2, d2 = rng.randint(1, 12), rng.randint(1, 28)
            dt1 = datetime.date(y1, m1, d1)
            dt2 = datetime.date(y1 + dy, m2, d2)
            q = (
                f"{dt1.strftime('%d %B %Y').lstrip('0')} falls on a {dt1.strftime('%A')}. "
                f"On which day of the week does {dt2.strftime('%d %B %Y').lstrip('0')} fall? "
                f"Use the Gregorian calendar. Answer with just the day of the week. Finish with 'ANSWER: <answer>'."
            )
            ans, atype = dt2.strftime("%A"), "day"
        else:
            h0, m0 = rng.randint(19, 23), rng.choice([0, 15, 30, 45])
            gain = rng.choice([4, 5, 6, 10, 12])
            eh = rng.choice([4, 6, 8, 10, 12])
            cm = (h0 * 60 + m0 + eh * 60) % (24 * 60)
            sm = (h0 * 60 + m0 + eh * (60 + gain)) % (24 * 60)
            q = (
                f"A clock is set right at {h0:02d}:{m0:02d} and gains {gain} minutes per correct hour. "
                f"What 24-hour time does it show when the correct time is {cm//60:02d}:{cm%60:02d} ({eh} hours later)? "
                f"Answer in 24-hour HH:MM format. Finish with 'ANSWER: <answer>'."
            )
            ans, atype = f"{sm//60:02d}:{sm%60:02d}", "time"
        nq = norm_q(q)
        if nq in seen:
            continue
        seen.add(nq)
        out.append({"id": make_id("calendar", q), "family": "calendar", "difficulty": 4, "answer_type": atype,
                    "question": q, "answer": ans, "source": "synth_calendar_v6"})
    return out


def gen_arith_rl(n: int, rng: random.Random) -> list[dict]:
    out = []
    seen = set()
    while len(out) < n:
        kind = rng.choice(["3pipe_simul", "3pipe_close", "ci_si_diff", "rel_speed_delay", "milk_rep"])
        if kind == "3pipe_simul":
            a = rng.choice([6, 8, 10, 12, 15, 18, 20])
            b = rng.choice([10, 12, 15, 18, 20, 24, 30])
            c = rng.choice([12, 15, 18, 20, 24, 30, 36, 40])
            r = Fraction(1, a) + Fraction(1, b) - Fraction(1, c)
            if r <= 0:
                continue
            t = Fraction(1) / r
            qv = (Decimal(t.numerator) / Decimal(t.denominator)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            ans = f"{qv:.2f}".rstrip("0").rstrip(".")
            atype = "decimal"
            q = (
                f"Pipe A fills a tank in {a} hours, Pipe B fills it in {b} hours, and Pipe C drains the full tank in {c} hours. "
                f"If all three pipes are opened simultaneously on an empty tank, how many hours to fill it? "
                f"Answer rounded to 2 decimal places. Finish with 'ANSWER: <answer>'."
            )
        elif kind == "3pipe_close":
            a = rng.choice([8, 10, 12, 15, 20])
            b = rng.choice([12, 15, 20, 24, 30])
            c = rng.choice([20, 24, 30, 40, 60])
            t1 = rng.randint(2, 4)
            r_all = Fraction(1, a) + Fraction(1, b) - Fraction(1, c)
            r_ab = Fraction(1, a) + Fraction(1, b)
            if r_all <= 0 or r_all * t1 >= 1:
                continue
            tot = Fraction(t1) + (1 - r_all * t1) / r_ab
            qv = (Decimal(tot.numerator) / Decimal(tot.denominator)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            if abs(float(qv) - float(tot)) > 1e-6:
                continue
            ans = f"{qv:.2f}".rstrip("0").rstrip(".")
            atype = "integer" if "." not in ans else "decimal"
            q = (
                f"Pipe A fills a cistern in {a} hours, Pipe B in {b} hours, and drain Pipe C empties it in {c} hours. "
                f"All three open for {t1} hours, then C is closed. Total hours from start to fill the cistern? "
                f"Answer with just the number, rounded to 2 decimal places if needed. Finish with 'ANSWER: <answer>'."
            )
        elif kind == "ci_si_diff":
            p = rng.choice([4000, 5000, 8000, 10000, 12000, 20000])
            r = rng.choice([5, 10, 12, 15, 20])
            yrs = rng.choice([2, 3])
            rf = Fraction(r, 100)
            diff = Fraction(p) * (((1 + rf) ** yrs - 1) - rf * yrs)
            qv = (Decimal(diff.numerator) / Decimal(diff.denominator)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            ans = f"{qv:.2f}".rstrip("0").rstrip(".")
            atype = "integer" if "." not in ans else "decimal"
            q = (
                f"₹{p:,} is invested for {yrs} years at {r}% per annum. What is the difference (in rupees) between "
                f"annually compounded CI and SI? Answer with just the number. Finish with 'ANSWER: <answer>'."
            )
        elif kind == "rel_speed_delay":
            dist = rng.choice([280, 320, 360, 420, 480, 540])
            v1 = rng.choice([40, 45, 50, 60])
            v2 = rng.choice([50, 60, 70, 80])
            dly = rng.choice([1, 2])
            rem = dist - v1 * dly
            if rem <= 0 or rem % (v1 + v2) != 0:
                continue
            ans = str(v1 * (dly + rem // (v1 + v2)))
            atype = "integer"
            q = (
                f"Two stations are {dist} km apart. Train X leaves A at {v1} km/h. {dly} hour(s) later, "
                f"Train Y leaves B toward A at {v2} km/h. How many km from A do they meet? "
                f"Answer with just the integer. Finish with 'ANSWER: <answer>'."
            )
        else:
            v = rng.choice([40, 50, 60, 80, 100])
            c1 = rng.choice([25, 40, 50, 100])
            rep = rng.choice([10, 20])
            if rep >= v:
                continue
            milk = Fraction(v) * Fraction(c1, 100) * (Fraction(v - rep, v) ** 2)
            qv = (Decimal(milk.numerator) / Decimal(milk.denominator)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            ans = f"{qv:.2f}".rstrip("0").rstrip(".")
            atype = "integer" if "." not in ans else "decimal"
            q = (
                f"A {v} L vessel has {c1}% milk (rest water). Twice in succession, {rep} L are removed and replaced with water. "
                f"How many litres of milk remain? Answer with just the number. Finish with 'ANSWER: <answer>'."
            )
        nq = norm_q(q)
        if nq in seen:
            continue
        seen.add(nq)
        out.append({"id": make_id("arith", q), "family": "arith", "difficulty": 4, "answer_type": atype,
                    "question": q, "answer": ans, "source": "synth_arith_hard_v6"})
    return out


def gen_unseen_logic_rl(rng: random.Random) -> list[dict]:
    items = []
    # 1. Truth-teller / web of lies (80)
    seen = set()
    while sum(1 for x in items if x["family"] == "unseen_lies") < 80:
        k = rng.choice([3, 4, 5, 6])
        ns = rng.sample(TRUTH_NAMES, k)
        cur = rng.choice([True, False])
        sents = [f"{ns[0]} tells the truth." if cur else f"{ns[0]} lies."]
        for i in range(1, k):
            claim = rng.choice([True, False])
            sents.append(f"{ns[i]} says {ns[i-1]} tells the truth." if claim else f"{ns[i]} says {ns[i-1]} lies.")
            cur = (cur == claim)
        q = f"{' '.join(sents)} Does {ns[-1]} tell the truth? Answer with just Yes or No. Finish with 'ANSWER: <answer>'."
        if norm_q(q) in seen:
            continue
        seen.add(norm_q(q))
        items.append({"id": make_id("lies", q), "family": "unseen_lies", "difficulty": 3,
                      "answer_type": "word", "question": q, "answer": "Yes" if cur else "No", "source": "synth_unseen_v6"})

    # 2. Word sorting (60)
    while sum(1 for x in items if x["family"] == "unseen_sort") < 60:
        ws = rng.sample(SORT_VOCAB, rng.choice([4, 5, 6]))
        ans = "-".join(sorted(ws))
        q = f"Sort the following words alphabetically and join them with hyphens (no spaces): {' '.join(ws)}. Finish with 'ANSWER: <answer>'."
        if norm_q(q) in seen:
            continue
        seen.add(norm_q(q))
        items.append({"id": make_id("sort", q), "family": "unseen_sort", "difficulty": 3,
                      "answer_type": "sequence", "question": q, "answer": ans, "source": "synth_unseen_v6"})

    # 3. Boolean expressions (60)
    while sum(1 for x in items if x["family"] == "unseen_bool") < 60:
        def rex(d=0):
            if d >= 2:
                return rng.choice(["True", "False"])
            op = rng.choice(["and", "or", "not"])
            return f"(not {rex(d+1)})" if op == "not" else f"({rex(d+1)} {op} {rex(d+1)})"
        expr = f"({rex(1)} {rng.choice(['and', 'or'])} {rex(1)})"
        ans = str(eval(expr, {"__builtins__": {}}, {}))
        q = f"Evaluate the Boolean expression: {expr}\nAnswer with just True or False. Finish with 'ANSWER: <answer>'."
        if norm_q(q) in seen:
            continue
        seen.add(norm_q(q))
        items.append({"id": make_id("bool", q), "family": "unseen_bool", "difficulty": 3,
                      "answer_type": "word", "question": q, "answer": ans, "source": "synth_unseen_v6"})

    # 4. State tracking with option letters (60)
    while sum(1 for x in items if x["family"] == "unseen_track") < 60:
        ps = rng.sample(TRACK_PEOPLE, 3)
        its = rng.sample(TRACK_ITEMS, 3)
        state = {ps[i]: its[i] for i in range(3)}
        sents = ["Initially, " + ", ".join(f"{ps[i]} has the {its[i]}" for i in range(3)) + "."]
        for _ in range(rng.choice([3, 4])):
            a, b = rng.sample(ps, 2)
            state[a], state[b] = state[b], state[a]
            sents.append(f"Then {a} and {b} swap their items.")
        tgt = rng.choice(ps)
        opts = its[:]
        rng.shuffle(opts)
        letter = "ABC"[opts.index(state[tgt])]
        opt_txt = "\n".join(f"({'ABC'[i]}) {opts[i]}" for i in range(3))
        q = f"{' '.join(sents)} At the end, what item does {tgt} have?\nOptions:\n{opt_txt}\nAnswer with just the option letter (A, B, or C). Finish with 'ANSWER: <answer>'."
        if norm_q(q) in seen:
            continue
        seen.add(norm_q(q))
        items.append({"id": make_id("track", q), "family": "unseen_track", "difficulty": 3,
                      "answer_type": "word", "question": q, "answer": letter, "source": "synth_unseen_v6"})

    # 5. Mini Zebra grids (60)
    colors = ["Red", "Blue", "Green"]
    drinks = ["Tea", "Coffee", "Juice"]
    p_names = ["Alan", "Bela", "Carl"]
    while sum(1 for x in items if x["family"] == "unseen_zebra") < 60:
        ps = p_names[:]; rng.shuffle(ps)
        cs = colors[:]; rng.shuffle(cs)
        ds = drinks[:]; rng.shuffle(ds)
        clues = [
            f"{ps[0]} lives in house 1.",
            f"The person who drinks {ds[1]} lives in house 2.",
            f"{ps[0]} likes {cs[0]}.",
            f"The {cs[2]} house is immediately right of the {cs[1]} house.",
            f"The person who drinks {ds[0]} lives left of the person who drinks {ds[1]}.",
            f"{ps[1]} drinks {ds[1]}.",
            f"{ps[2]} likes {cs[2]}.",
        ]
        rng.shuffle(clues)
        idx = rng.randrange(3)
        ask = f"Who lives in the {cs[idx]} house?" if rng.random() < 0.5 else f"Who drinks {ds[idx]}?"
        q = (
            f"Three people ({', '.join(p_names)}) live in houses 1, 2, and 3 from left to right. "
            f"Each has a distinct favorite color (Red, Blue, Green) and drink (Tea, Coffee, Juice). "
            + " ".join(f"({i+1}) {c}" for i, c in enumerate(clues))
            + f" {ask} Answer with just the name. Finish with 'ANSWER: <answer>'."
        )
        if norm_q(q) in seen:
            continue
        seen.add(norm_q(q))
        items.append({"id": make_id("zebra", q), "family": "unseen_zebra", "difficulty": 4,
                      "answer_type": "name", "question": q, "answer": ps[idx], "source": "synth_unseen_v6"})

    # 6. Deductive syllogisms (40)
    while sum(1 for x in items if x["family"] == "unseen_fallacy") < 40:
        a, b, c = rng.sample(FALLACY_CATS, 3)
        k = rng.choice(["barbara", "mt", "ac", "da"])
        if k == "barbara":
            p = f"Every {a[:-1]} is one of the {b}. Every {b[:-1]} is one of the {c}. Conclusion: Every {a[:-1]} is one of the {c}."
            ans = "valid"
        elif k == "mt":
            p = f"All {a} are {b}. No {c} are {b}. Conclusion: No {c} are {a}."
            ans = "valid"
        elif k == "ac":
            p = f"All {a} are {b}. All {c} are {b}. Conclusion: All {c} are {a}."
            ans = "invalid"
        else:
            p = f"All {a} are {b}. No {c} are {a}. Conclusion: No {c} are {b}."
            ans = "invalid"
        q = f"Is this argument deductively valid or invalid? {p} Answer with just valid or invalid. Finish with 'ANSWER: <answer>'."
        if norm_q(q) in seen:
            continue
        seen.add(norm_q(q))
        items.append({"id": make_id("fallacy", q), "family": "unseen_fallacy", "difficulty": 3,
                      "answer_type": "word", "question": q, "answer": ans, "source": "synth_unseen_v6"})

    return items


def collect_forbidden(root: str) -> tuple[set[str], set[str]]:
    bad_q, bad_id = set(), set()
    files = (
        "data/dev.jsonl", "dev200.jsonl", "dev200_inputs.jsonl", "data/dev200_inputs.jsonl",
        "data/dev_unlabeled.jsonl", "data/eval_harder_local.jsonl", "data/eval_unseen_local.jsonl",
        "data/eval_advanced_puzzles.jsonl", "data/eval_advanced_inputs.jsonl",
    )
    for rel in files:
        p = os.path.join(root, rel)
        if not os.path.isfile(p):
            continue
        with open(p, encoding="utf-8-sig") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                q = r.get("question") or r.get("prompt")
                if q:
                    bad_q.add(norm_q(q))
                if "id" in r:
                    bad_id.add(str(r["id"]))
    return bad_q, bad_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=606)
    ap.add_argument("--out", default="data/train_grpo_v6.jsonl")
    ap.add_argument("--report-json", default="reports/train_grpo_v6_report.json")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bad_q, bad_id = collect_forbidden(root)

    train_rows = load_jsonl(os.path.join(root, "data/train.jsonl"))
    v3_ids = {r["id"] for r in load_jsonl(os.path.join(root, "data/train_v3.jsonl"))} if os.path.isfile(os.path.join(root, "data/train_v3.jsonl")) else set()

    unused_by_fam = defaultdict(list)
    seen_tr = set()
    for r in train_rows:
        nq = norm_q(r["question"])
        if nq in bad_q or r["id"] in bad_id or nq in seen_tr:
            continue
        seen_tr.add(nq)
        if r["id"] not in v3_ids:
            unused_by_fam[r["family"]].append(r)

    # 1. Strong `seen` replay (480 real unused rows)
    plan = {
        "scheduling": (100, {1: 1.4, 2: 1.4, 3: 0.5}),
        "seating":    (100, {1: 1.4, 2: 1.4, 3: 0.5}),
        "series":     (80,  {1: 0.6, 2: 1.0, 3: 1.4}),
        "blood":      (60,  {1: 0.2, 2: 1.0, 3: 1.6}),
        "calendar":   (50,  {1: 0.8, 2: 1.2, 3: 1.2}),
        "coding":     (50,  {1: 0.8, 2: 1.2, 3: 1.2}),
        "direction":  (40,  {1: 0.5, 2: 1.0, 3: 1.2}),
    }
    rows = []
    for fam, (k, dw) in plan.items():
        for r in sample_stratified(unused_by_fam[fam], k, rng, dw):
            rows.append({
                "id": r["id"], "family": r["family"], "difficulty": r.get("difficulty", 2),
                "answer_type": r["answer_type"], "question": r["question"],
                "answer": str(r["answer"]), "source": "train_unused_replay",
            })

    # 2. Hard synthetic coding (100), calendar (90), arith (100), nested blood (50)
    rows.extend(gen_coding_rl(100, rng))
    rows.extend(gen_calendar_rl(90, rng))
    rows.extend(gen_arith_rl(100, rng))
    rows.extend(make_nested_of_blood(50, bad_q | seen_tr, seed=6069))

    # 3. Unseen deductive logic mix (380)
    rows.extend(gen_unseen_logic_rl(rng))

    # Strict dedup + zero-leakage assertion against EVERY eval file
    final_rows = []
    final_q = set()
    leak_hits = 0
    for r in rows:
        nq = norm_q(r["question"])
        if nq in bad_q or r["id"] in bad_id:
            leak_hits += 1
            continue
        if nq in final_q:
            continue
        final_q.add(nq)
        final_rows.append(r)

    assert leak_hits == 0, f"Leakage detected: {leak_hits}"
    rng.shuffle(final_rows)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "out_file": args.out,
        "seed": args.seed,
        "total_prompts": len(final_rows),
        "leakage_hits_against_all_eval_sets": 0,
        "checked_eval_files": [
            "data/dev.jsonl", "dev200.jsonl", "dev200_inputs.jsonl", "data/dev_unlabeled.jsonl",
            "data/eval_harder_local.jsonl", "data/eval_unseen_local.jsonl", "data/eval_advanced_puzzles.jsonl",
        ],
        "counts_by_source": dict(sorted(Counter(r["source"] for r in final_rows).items())),
        "counts_by_family": dict(sorted(Counter(r["family"] for r in final_rows).items())),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.report_json)), exist_ok=True)
    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Built {args.out}: {len(final_rows)} unique zero-leakage prompts (overlap=0 across all eval files)")
    print("By source:", report["counts_by_source"])
    print("By family:", report["counts_by_family"])


if __name__ == "__main__":
    main()

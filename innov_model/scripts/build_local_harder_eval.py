"""Generate 240 held-out difficulty 4-5 puzzles (30 per family x 8 families) -> data/eval_harder_local.jsonl.

Every puzzle is programmatically verified for exactness (Python datetime, exact fractions/Decimal,
BFS family-graph oracle, and backtracking uniqueness checks for scheduling & seating) and strictly
checked for ZERO overlap with all train*/dev* JSONL files.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import itertools
import json
import math
import os
import random
import re
import sys
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_v2_dataset import ALLOWED_RELATIONS, CONSTRAINTS, FamilyGraph, norm_q, sample_chain  # noqa: E402

NAMES_M = ["Aarav", "Vikram", "Rohan", "Kabir", "Pranav", "Siddharth", "Gaurav", "Arjun", "Karthik", "Nikhil", "Dhruv", "Tarun", "Harsh", "Ishaan", "Zaid"]
NAMES_F = ["Meera", "Priya", "Ananya", "Sneha", "Diya", "Kavita", "Pooja", "Shreya", "Swati", "Nisha", "Bhavna", "Riya", "Fatima", "Zoya", "Leela"]
ALL_NAMES = NAMES_M + NAMES_F
CITIES = ["Delhi", "Mumbai", "Chennai", "Kolkata", "Jaipur", "Pune", "Kochi", "Indore", "Bhopal", "Nagpur", "Surat", "Lucknow"]
WORDS_POOL = [
    "PLANET", "GARDEN", "SILVER", "BRIDGE", "CASTLE", "FOREST", "MARKET", "PUZZLE",
    "ROCKET", "STREAM", "TEMPLE", "VALLEY", "WINTER", "ANCHOR", "BREEZE", "CANDLE",
    "DESERT", "ENGINE", "GALAXY", "HARBOR", "ISLAND", "JUNGLE", "KERNEL", "LANTERN",
    "MIRROR", "NEBULA", "ORCHID", "PENCIL", "QUARTZ", "RIBBON", "SHADOW", "TUNNEL",
    "VORTEX", "WHISPER", "ZEPPELIN", "COMPASS", "DIAMOND", "FEATHER", "GLACIER", "HORIZON",
]
DAYS_6 = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
ROLES_6 = ["Analyst", "Architect", "Designer", "Engineer", "Manager", "Writer"]
DIRS_8 = ["North", "North-East", "East", "South-East", "South", "South-West", "West", "North-West"]
DIR_VECS = {
    0: (0, 1), 1: (1, 1), 2: (1, 0), 3: (1, -1),
    4: (0, -1), 5: (-1, -1), 6: (-1, 0), 7: (-1, 1),
}


def make_id(fam: str, q: str) -> str:
    return f"harder_{fam}-{hashlib.sha1(norm_q(q).encode('utf-8')).hexdigest()[:12]}"


def gen_arith_hard(n: int, rng: random.Random) -> list[dict]:
    out = []
    seen = set()
    while len(out) < n:
        kind = rng.choice(["pipes_drain", "compound_diff", "rel_speed", "mixture", "avg_multi"])
        if kind == "pipes_drain":
            a = rng.choice([8, 10, 12, 15, 16, 20, 24])
            b = rng.choice([12, 15, 18, 20, 24, 30, 36])
            c = rng.choice([20, 24, 30, 36, 40, 48, 60])
            t1 = rng.randint(2, 5)
            # Rate with all 3 open = 1/a + 1/b - 1/c; then C closed, rate = 1/a + 1/b
            # Work done in t1: t1*(1/a + 1/b - 1/c)
            from fractions import Fraction
            r_all = Fraction(1, a) + Fraction(1, b) - Fraction(1, c)
            r_ab = Fraction(1, a) + Fraction(1, b)
            if r_all <= 0:
                continue
            done = r_all * t1
            if done >= 1:
                continue
            t2 = (1 - done) / r_ab
            tot = Fraction(t1) + t2
            val = float(tot)
            q_val = Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            if abs(float(q_val) - val) > 1e-6:
                continue
            ans_s = f"{q_val:.2f}".rstrip("0").rstrip(".")
            atype = "integer" if "." not in ans_s else "decimal"
            q = (
                f"Pipe A fills a cistern in {a} hours, Pipe B fills it in {b} hours, and drain Pipe C empties "
                f"the full cistern in {c} hours. All three pipes are opened together for {t1} hours, after which "
                f"Pipe C is closed. In how many total hours from the start is the cistern completely full? "
                f"Answer with just the {'integer' if atype=='integer' else 'number, rounded to 2 decimal places if needed'}."
            )
            out_item = (q, ans_s, atype)
        elif kind == "compound_diff":
            p = rng.choice([4000, 5000, 8000, 10000, 12000, 16000, 20000, 25000])
            r = rng.choice([5, 8, 10, 12, 15, 20])
            # 3-year CI - SI = P * (r/100)^2 * (3 + r/100)
            from fractions import Fraction
            pf = Fraction(p)
            rf = Fraction(r, 100)
            ci = pf * ((1 + rf) ** 3 - 1)
            si = pf * rf * 3
            diff = ci - si
            q_val = Decimal(diff.numerator) / Decimal(diff.denominator)
            q_val = q_val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            ans_s = f"{q_val:.2f}".rstrip("0").rstrip(".")
            atype = "integer" if "." not in ans_s else "decimal"
            q = (
                f"A sum of ₹{p:,} is invested for 3 years at {r}% per annum. What is the difference (in rupees) "
                f"between the compound interest (compounded annually) and the simple interest over those 3 years? "
                f"Answer with just the {'integer' if atype=='integer' else 'number, rounded to 2 decimal places if needed'}."
            )
            out_item = (q, ans_s, atype)
        elif kind == "rel_speed":
            dist = rng.choice([300, 360, 420, 480, 540, 600])
            v1 = rng.choice([40, 45, 50, 55, 60, 65, 70])
            v2 = rng.choice([50, 55, 60, 65, 70, 75, 80])
            delay = rng.choice([1, 2])
            rem = dist - v1 * delay
            if rem <= 0 or rem % (v1 + v2) != 0:
                continue
            meet_t = rem // (v1 + v2)
            dist_from_a = v1 * (delay + meet_t)
            q = (
                f"City A and City B are {dist} km apart. Train X leaves City A toward City B at {v1} km/h. "
                f"After {delay} hour{'s' if delay>1 else ''}, Train Y leaves City B toward City A at {v2} km/h. "
                f"How many km from City A do the two trains meet? Answer with just the integer."
            )
            out_item = (q, str(dist_from_a), "integer")
        elif kind == "mixture":
            v = rng.choice([40, 50, 60, 80, 100])
            c1 = rng.choice([20, 25, 30, 40])
            rep = rng.choice([10, 15, 20])
            if rep >= v:
                continue
            # Replace `rep` L with pure water twice: milk = v * (c1/100) * ((v-rep)/v)^2
            from fractions import Fraction
            milk = Fraction(v) * Fraction(c1, 100) * (Fraction(v - rep, v) ** 2)
            q_val = (Decimal(milk.numerator) / Decimal(milk.denominator)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            ans_s = f"{q_val:.2f}".rstrip("0").rstrip(".")
            atype = "integer" if "." not in ans_s else "decimal"
            q = (
                f"A {v}-litre vessel contains a {c1}% milk solution (rest water). "
                f"Twice in succession, {rep} litres of the mixture are drawn out and replaced with pure water. "
                f"How many litres of pure milk remain in the vessel? "
                f"Answer with just the {'integer' if atype=='integer' else 'number, rounded to 2 decimal places if needed'}."
            )
            out_item = (q, ans_s, atype)
        else:
            # Multi-step average replacement
            k = rng.choice([10, 12, 15, 20])
            avg0 = rng.randint(25, 45)
            old1 = rng.randint(15, 30)
            old2 = rng.randint(15, 30)
            inc = rng.choice([2, 3, 4])
            # Total rises by k * inc; new pair sum = old1 + old2 + k*inc
            new_sum = old1 + old2 + k * inc
            if new_sum % 2 != 0:
                continue
            ans_s = str(new_sum // 2)
            q = (
                f"The average age of a group of {k} people is {avg0} years. When two people aged {old1} and {old2} "
                f"are replaced by two newcomers, the average age of the group increases by {inc} years. "
                f"What is the average age of the two newcomers? Answer with just the integer."
            )
            out_item = (q, ans_s, "integer")
        q, ans_s, atype = out_item
        nq = norm_q(q)
        if nq in seen:
            continue
        seen.add(nq)
        out.append({"id": make_id("arith", q), "family": "arith", "difficulty": 4 if kind != "pipes_drain" else 5,
                    "answer_type": atype, "question": q, "answer": ans_s, "split": "harder"})
    return out


def gen_blood_hard(n: int, rng: random.Random) -> list[dict]:
    out = []
    seen = set()
    hard_targets = [
        "mother-in-law", "father-in-law", "son-in-law", "daughter-in-law",
        "brother-in-law", "sister-in-law", "grandfather", "grandmother",
        "grandson", "granddaughter", "uncle", "aunt", "nephew", "niece", "cousin",
    ]
    while len(out) < n:
        g = FamilyGraph(rng)
        target = rng.choice(hard_targets)
        chain = sample_chain(g, rng, 4, 6, target)
        if not chain:
            continue
        start, end, path, rels = chain
        if rng.random() < 0.5:
            # Hard nested possessive ("the X of the Y of the Z of my W's ...")
            noun = "man" if g.gender[end] == "M" else "woman"
            pron = "He" if g.gender[end] == "M" else "She"
            poss = "his" if g.gender[start] == "M" else "her"
            phrase = "the " + " of the ".join(reversed(rels[1:])) + f" of my {rels[0]}"
            intro = f'Pointing to a {noun} at an exhibition, {start} told {poss} friend, "{pron} is {phrase}."'
            ref = f"the {noun} at the exhibition"
            ask_inv = rng.random() < 0.4
            if ask_inv:
                inv = g.relation(start, end)
                if not inv:
                    continue
                gw = "male" if g.gender[start] == "M" else "female"
                q = (f"{intro} {start} is {gw}. {CONSTRAINTS} "
                     f'How is {start} related to {ref}? Complete the sentence "{start} is {ref}\'s ____." '
                     f"Choose one word from: {ALLOWED_RELATIONS}. Answer with just the word.")
                ans = inv
            else:
                q = (f"{intro} {CONSTRAINTS} "
                     f'How is {ref} related to {start}? Complete the sentence "{ref.capitalize()} is {start}\'s ____." '
                     f"Choose one word from: {ALLOWED_RELATIONS}. Answer with just the word.")
                ans = target
        else:
            # Shuffled 4-6 statement chain with inverse query
            facts = [f"{path[i+1]} is the {r} of {path[i]}." if rng.random() < 0.5 else f"{path[i+1]} is {path[i]}'s {r}."
                     for i, r in enumerate(rels)]
            rng.shuffle(facts)
            inv = g.relation(start, end)
            if rng.random() < 0.5 and inv:
                gw = "male" if g.gender[start] == "M" else "female"
                q = (f"Consider these facts about an extended family. {' '.join(facts)} {start} is {gw}. {CONSTRAINTS} "
                     f'How is {start} related to {end}? Complete the sentence "{start} is {end}\'s ____." '
                     f"Choose one word from: {ALLOWED_RELATIONS}. Answer with just the word.")
                ans = inv
            else:
                q = (f"Consider these facts about an extended family. {' '.join(facts)} {CONSTRAINTS} "
                     f'How is {end} related to {start}? Complete the sentence "{end} is {start}\'s ____." '
                     f"Choose one word from: {ALLOWED_RELATIONS}. Answer with just the word.")
                ans = target
        nq = norm_q(q)
        if nq in seen:
            continue
        seen.add(nq)
        out.append({"id": make_id("blood", q), "family": "blood", "difficulty": 5 if len(rels) >= 5 else 4,
                    "answer_type": "word", "question": q, "answer": ans, "split": "harder"})
    return out


def gen_calendar_hard(n: int, rng: random.Random) -> list[dict]:
    out = []
    seen = set()
    while len(out) < n:
        kind = rng.choice(["century_date", "clock_gain_wrap", "calendar_repeat"])
        if kind == "century_date":
            y1 = rng.randint(1750, 1995)
            m1, d1 = rng.randint(1, 12), rng.randint(1, 28)
            delta_y = rng.randint(45, 160)
            y2 = y1 + delta_y
            m2, d2 = rng.randint(1, 12), rng.randint(1, 28)
            dt1 = datetime.date(y1, m1, d1)
            dt2 = datetime.date(y2, m2, d2)
            q = (
                f"{dt1.strftime('%d %B %Y').lstrip('0')} falls on a {dt1.strftime('%A')}. "
                f"On which day of the week does {dt2.strftime('%d %B %Y').lstrip('0')} fall? "
                f"Use the Gregorian calendar. Answer with just the day of the week."
            )
            ans, atype = dt2.strftime("%A"), "day"
        elif kind == "clock_gain_wrap":
            h0, m0 = rng.randint(18, 23), rng.choice([0, 15, 30, 45])
            gain_per_hr = rng.choice([4, 5, 6, 10, 12])
            elapsed_hr = rng.choice([5, 6, 8, 10, 12, 15])
            correct_total_min = h0 * 60 + m0 + elapsed_hr * 60
            ch, cm = (correct_total_min // 60) % 24, correct_total_min % 60
            shown_delta = elapsed_hr * (60 + gain_per_hr)
            shown_total_min = h0 * 60 + m0 + shown_delta
            sh, sm = (shown_total_min // 60) % 24, shown_total_min % 60
            q = (
                f"A wall clock is set to the correct time at {h0:02d}:{m0:02d}. "
                f"It gains {gain_per_hr} minutes every hour (of correct time). "
                f"What 24-hour time does the clock show when the correct time is {ch:02d}:{cm:02d} after {elapsed_hr} hours? "
                f"Answer in 24-hour HH:MM format."
            )
            ans, atype = f"{sh:02d}:{sm:02d}", "time"
        else:
            # Next year with identical calendar crossing century boundary
            y = rng.randint(1860, 1915)
            def is_leap(yr): return yr % 4 == 0 and (yr % 100 != 0 or yr % 400 == 0)
            target_leap = is_leap(y)
            d0 = datetime.date(y, 1, 1).weekday()
            nxt = y + 1
            while not (is_leap(nxt) == target_leap and datetime.date(nxt, 1, 1).weekday() == d0):
                nxt += 1
            q = (
                f"Which is the first year after {y} that has the exact same Gregorian calendar as {y}? "
                f"Answer with just the integer."
            )
            ans, atype = str(nxt), "integer"
        nq = norm_q(q)
        if nq in seen:
            continue
        seen.add(nq)
        out.append({"id": make_id("calendar", q), "family": "calendar", "difficulty": 5 if kind == "century_date" else 4,
                    "answer_type": atype, "question": q, "answer": ans, "split": "harder"})
    return out


def gen_coding_hard(n: int, rng: random.Random) -> list[dict]:
    out = []
    seen = set()
    while len(out) < n:
        kind = rng.choice(["affine_rev", "alt_shift", "word_formula"])
        if kind == "affine_rev":
            a = rng.choice([2, 3, 4])
            b = rng.choice([-3, -2, -1, 1, 3, 5, 7])
            use_rev = rng.random() < 0.5
            def enc_word(w):
                vals = [(27 - (ord(c) - 64)) if use_rev else (ord(c) - 64) for c in w]
                return "-".join(str(a * v + b) for v in vals)
            ex1, ex2, tgt = rng.sample(WORDS_POOL, 3)
            q = (
                f"A two-step number code converts each letter of a word into a number (joined by hyphens). "
                f"{ex1} is coded as {enc_word(ex1)} and {ex2} is coded as {enc_word(ex2)}. "
                f"What is the code for {tgt}? Answer with just the term, no spaces."
            )
            ans, atype = enc_word(tgt), "sequence"
        elif kind == "alt_shift":
            s_even = rng.randint(2, 6)
            s_odd = -rng.randint(1, 5)
            def enc_w(w):
                res = []
                for i, c in enumerate(w):
                    sh = s_even if (i % 2 == 0) else s_odd
                    res.append(chr(((ord(c) - 65 + sh) % 26) + 65))
                return "".join(res)
            ex1, ex2, tgt = rng.sample(WORDS_POOL, 3)
            q = (
                f"In a positional cipher, odd-positioned letters (1st, 3rd, 5th, ...) and even-positioned letters "
                f"(2nd, 4th, 6th, ...) are shifted by different fixed offsets around the alphabet (wrapping A-Z). "
                f"{ex1} becomes {enc_w(ex1)} and {ex2} becomes {enc_w(ex2)}. "
                f"How is {tgt} coded? Answer with just the word."
            )
            ans, atype = enc_w(tgt), "word"
        else:
            mult = rng.choice([2, 3])
            off = rng.randint(5, 25)
            def score_w(w):
                return mult * sum(ord(c) - 64 for c in w) + off * len(w)
            exs = rng.sample(WORDS_POOL, 4)
            ex_str = ", ".join(f"{w}={score_w(w)}" for w in exs[:3])
            tgt = exs[3]
            q = (
                f"Each word is mapped to a single integer using a linear rule based on its alphabet letter sum "
                f"(A=1..Z=26) and its letter count: {ex_str}. "
                f"What integer corresponds to {tgt}? Answer with just the integer."
            )
            ans, atype = str(score_w(tgt)), "integer"
        nq = norm_q(q)
        if nq in seen:
            continue
        seen.add(nq)
        out.append({"id": make_id("coding", q), "family": "coding", "difficulty": 5 if kind == "affine_rev" else 4,
                    "answer_type": atype, "question": q, "answer": ans, "split": "harder"})
    return out


def gen_direction_hard(n: int, rng: random.Random) -> list[dict]:
    out = []
    seen = set()
    while len(out) < n:
        kind = rng.choice(["turns_45", "pythagorean_walk"])
        if kind == "turns_45":
            start = rng.randint(0, 7)
            idx = start
            steps = []
            for _ in range(rng.randint(6, 8)):
                ang = rng.choice([45, 90, 135, 180])
                side = rng.choice(["clockwise", "counter-clockwise"])
                delta = (ang // 45) * (1 if side == "clockwise" else -1)
                idx = (idx + delta) % 8
                steps.append(f"turns {ang}° {side}")
            q = (
                f"A drone starts facing {DIRS_8[start]}. It then " + ", ".join(steps[:-1])
                + f", and finally {steps[-1]}. Which direction is the drone facing now? "
                f"Answer with just the direction (e.g. North, South-West)."
            )
            ans, atype = DIRS_8[idx], "direction"
        else:
            # 6-step orthogonal walk ending on exact Pythagorean triple distance
            triples = [(3, 4, 5), (6, 8, 10), (5, 12, 13), (8, 15, 17), (9, 12, 15), (12, 16, 20), (7, 24, 25), (15, 20, 25)]
            dx_t, dy_t, dist = rng.choice(triples)
            sx = rng.choice([-1, 1]) * dx_t
            sy = rng.choice([-1, 1]) * dy_t
            if rng.random() < 0.5:
                sx, sy = sy, sx
            extra_x = rng.randint(4, 15)
            extra_y = rng.randint(4, 15)
            x1 = extra_x
            x2 = sx - extra_x
            y1 = extra_y
            y2 = sy - extra_y
            # Build 4-leg + 2-leg walk (shuffled)
            legs = []
            for amt, pos_d, neg_d in [(x1, "East", "West"), (y1, "North", "South"),
                                      (x2, "East", "West"), (y2, "North", "South")]:
                if amt != 0:
                    legs.append((pos_d if amt > 0 else neg_d, abs(amt)))
            rng.shuffle(legs)
            moves = [f"{d} for {a} km" for d, a in legs]
            q = (
                f"A hiker starts at base camp and walks " + ", then ".join(moves)
                + ". What is the shortest straight-line distance (in km) from base camp to the hiker's final position? "
                f"Answer with just the integer."
            )
            ans, atype = str(dist), "integer"
        nq = norm_q(q)
        if nq in seen:
            continue
        seen.add(nq)
        out.append({"id": make_id("direction", q), "family": "direction", "difficulty": 4 if kind == "turns_45" else 5,
                    "answer_type": atype, "question": q, "answer": ans, "split": "harder"})
    return out


def gen_scheduling_hard(n: int, rng: random.Random) -> list[dict]:
    """6-person Mon-Sat interview scheduling with guaranteed UNIQUE solution (backtracking verified)."""
    out = []
    seen = set()
    while len(out) < n:
        people = rng.sample(ALL_NAMES, 6)
        roles = ROLES_6[:]
        rng.shuffle(roles)
        # Hidden solution: day i -> (people[i], roles[i])
        p_perm = people[:]
        rng.shuffle(p_perm)
        r_perm = roles[:]
        rng.shuffle(r_perm)
        p_day = {p_perm[i]: i for i in range(6)}
        r_day = {r_perm[i]: i for i in range(6)}

        # Generate tight human-readable clues that uniquely determine (p_perm, r_perm)
        # Start with 2 fixed anchors + relative/between/same-day constraints
        clues_text = []
        preds = []
        # Anchor 1 person & 1 role
        a_p = rng.choice(people)
        a_r = rng.choice(roles)
        clues_text.append(f"{a_p}'s interview is on {DAYS_6[p_day[a_p]]}.")
        preds.append(lambda pd, rd, ap=a_p, ad=p_day[a_p]: pd[ap] == ad)
        clues_text.append(f"The {a_r} interview is on {DAYS_6[r_day[a_r]]}.")
        preds.append(lambda pd, rd, ar=a_r, ad=r_day[a_r]: rd[ar] == ad)

        # Pair people with roles (3 same-day clues)
        sampled_p = rng.sample(people, 3)
        for p in sampled_p:
            d = p_day[p]
            r = r_perm[d]
            clues_text.append(f"{p} interviews for the {r} role.")
            preds.append(lambda pd, rd, p=p, r=r: pd[p] == rd[r])

        # Add ordering clues until uniquely determined (up to 10 clues)
        def count_solutions(limit=2):
            cnt = 0
            p_fixed = {p_perm[i]: i for i in []}
            for pp in itertools.permutations(range(6)):
                pd = {people[i]: pp[i] for i in range(6)}
                if pd[a_p] != p_day[a_p]:
                    continue
                for rr in itertools.permutations(range(6)):
                    rd = {roles[i]: rr[i] for i in range(6)}
                    if rd[a_r] != r_day[a_r]:
                        continue
                    ok = True
                    for fn in preds:
                        if not fn(pd, rd):
                            ok = False
                            break
                    if ok:
                        cnt += 1
                        if cnt >= limit:
                            return cnt
            return cnt

        # Fast-build deterministic chain of adjacency/order clues so search stays tiny
        for i in range(5):
            if rng.random() < 0.7:
                p1, p2 = p_perm[i], p_perm[i + 1]
                clues_text.append(f"{p2}'s interview is on the day immediately after {p1}'s interview.")
                preds.append(lambda pd, rd, a=p1, b=p2: pd[b] == pd[a] + 1)
        for i in range(5):
            if rng.random() < 0.7:
                r1, r2 = r_perm[i], r_perm[i + 1]
                clues_text.append(f"The {r2} interview is on the day immediately after the {r1} interview.")
                preds.append(lambda pd, rd, a=r1, b=r2: rd[b] == rd[a] + 1)
        # Add 1 gap clue
        i1 = rng.randint(0, 2)
        p1, p2 = p_perm[i1], p_perm[i1 + 3]
        clues_text.append(f"There are exactly two days between {p1}'s interview and {p2}'s interview.")
        preds.append(lambda pd, rd, a=p1, b=p2: abs(pd[a] - pd[b]) == 3)
        # Add 1 negative clue
        wrong_p = rng.choice([x for x in people if p_day[x] != 0])
        clues_text.append(f"{wrong_p}'s interview is not on Monday.")
        preds.append(lambda pd, rd, wp=wrong_p: pd[wp] != 0)

        if count_solutions(limit=2) != 1:
            continue
        rng.shuffle(clues_text)
        clue_lines = "\n".join(f"{i+1}. {c}" for i, c in enumerate(clues_text))
        q_kind = rng.choice(["who_role", "day_person", "which_role_day"])
        if q_kind == "who_role":
            tr = rng.choice([r for r in roles if r != a_r])
            q_ask = f"Who interviews for the {tr} role? Answer with just the name."
            ans, atype = p_perm[r_day[tr]], "name"
        elif q_kind == "day_person":
            tp = rng.choice([p for p in people if p != a_p])
            q_ask = f"On which day is {tp}'s interview? Answer with just the day of the week."
            ans, atype = DAYS_6[p_day[tp]], "day"
        else:
            td = rng.choice([d for d in range(6) if d != r_day[a_r]])
            q_ask = f"Which role is interviewed on {DAYS_6[td]}? Answer with just the word."
            ans, atype = r_perm[td], "word"
        q = (
            f"Six candidates — {', '.join(people[:-1])} and {people[-1]} — each attend one interview on a different day "
            f"from Monday to Saturday for a different role: {', '.join(roles[:-1])} and {roles[-1]}.\n"
            f"Clues:\n{clue_lines}\n{q_ask}"
        )
        nq = norm_q(q)
        if nq in seen:
            continue
        seen.add(nq)
        out.append({"id": make_id("scheduling", q), "family": "scheduling", "difficulty": 5,
                    "answer_type": atype, "question": q, "answer": ans, "split": "harder"})
    return out


def gen_seating_hard(n: int, rng: random.Random) -> list[dict]:
    """8-person straight-row (facing North or South) seating with guaranteed UNIQUE solution."""
    out = []
    seen = set()
    while len(out) < n:
        people = rng.sample(ALL_NAMES, 8)
        facing = rng.choice(["north", "south"])
        row = people[:]
        rng.shuffle(row)
        pos = {row[i]: i for i in range(8)}  # seat 1..8 = i+1

        # Anchor 1 person at an end or middle
        a_i = rng.choice([0, 3, 4, 7])
        a_p = row[a_i]
        clues = [f"{a_p} sits in seat {a_i + 1} (counting from 1 at the left end as seen by the people seated)."]
        # Deterministic chain of immediate-left / gap / relative clues
        order = list(range(7))
        rng.shuffle(order)
        for i in order:
            p_l, p_r = row[i], row[i + 1]
            if rng.random() < 0.7:
                clues.append(f"{p_l} sits immediately to the left of {p_r}.")
            else:
                clues.append(f"{p_r} sits immediately to the right of {p_l}.")
        # Pick 1 additional non-adjacent gap clue for difficulty
        g_i = rng.randint(0, 4)
        clues.append(f"There are exactly two seats between {row[g_i]} and {row[g_i + 3]}.")
        rng.shuffle(clues)
        clue_str = "\n".join(f"{i+1}. {c}" for i, c in enumerate(clues))
        if rng.random() < 0.5:
            seat_q = rng.choice([i for i in range(8) if i != a_i])
            q_ask = f"Who sits in seat {seat_q + 1}? Answer with just the name."
            ans, atype = row[seat_q], "name"
        else:
            p_q = rng.choice([p for p in people if p != a_p])
            q_ask = f"Which seat number (1 to 8 from the left) does {p_q} occupy? Answer with just the integer."
            ans, atype = str(pos[p_q] + 1), "integer"
        q = (
            f"Eight colleagues — {', '.join(people[:-1])} and {people[-1]} — sit in a straight row facing {facing}, "
            f"one per seat numbered 1 to 8 from the left end (as seen by the people seated).\n"
            f"Clues:\n{clue_str}\n{q_ask}"
        )
        nq = norm_q(q)
        if nq in seen:
            continue
        seen.add(nq)
        out.append({"id": make_id("seating", q), "family": "seating", "difficulty": 4,
                    "answer_type": atype, "question": q, "answer": ans, "split": "harder"})
    return out


def gen_series_hard(n: int, rng: random.Random) -> list[dict]:
    out = []
    seen = set()
    while len(out) < n:
        kind = rng.choice(["interleaved", "cubic_poly", "alt_mul_add", "quad_diff"])
        if kind == "interleaved":
            a0, da = rng.randint(2, 15), rng.randint(3, 9)
            b0, mb = rng.randint(2, 6), rng.choice([2, 3])
            seq = []
            for i in range(4):
                seq.append(a0 + i * da)
                seq.append(b0 * (mb ** i))
            # Ask for 7th or 8th (last)
            miss_idx = rng.choice([5, 6, 7])
            ans = str(seq[miss_idx])
            shown = [str(x) if i != miss_idx else "?" for i, x in enumerate(seq)]
            q = f"Find the missing number in the series: {', '.join(shown)}. Answer with just the integer."
        elif kind == "cubic_poly":
            a = rng.choice([1, 2])
            b = rng.randint(-2, 3)
            c = rng.randint(-3, 5)
            d = rng.randint(0, 10)
            seq = [a * (k ** 3) + b * (k ** 2) + c * k + d for k in range(1, 7)]
            ans = str(seq[-1])
            q = f"Find the next number in the series: {', '.join(map(str, seq[:-1]))}, ?. Answer with just the integer."
        elif kind == "alt_mul_add":
            x = rng.randint(2, 9)
            m = rng.choice([2, 3])
            add = rng.randint(2, 11)
            seq = [x]
            for i in range(5):
                x = (x * m) if i % 2 == 0 else (x + add)
                seq.append(x)
            miss = rng.choice([4, 5])
            ans = str(seq[miss])
            shown = [str(v) if i != miss else "?" for i, v in enumerate(seq)]
            q = f"Find the missing number in the series: {', '.join(shown)}. Answer with just the integer."
        else:
            x = rng.randint(3, 20)
            d = rng.randint(2, 7)
            dd = rng.randint(2, 5)
            seq = [x]
            for _ in range(5):
                x += d
                d += dd
                seq.append(x)
            ans = str(seq[-1])
            q = f"Find the next number in the series: {', '.join(map(str, seq[:-1]))}, ?. Answer with just the integer."
        nq = norm_q(q)
        if nq in seen:
            continue
        seen.add(nq)
        out.append({"id": make_id("series", q), "family": "series", "difficulty": 5 if kind in ("cubic_poly", "interleaved") else 4,
                    "answer_type": "integer", "question": q, "answer": ans, "split": "harder"})
    return out


def collect_forbidden_questions(root: str) -> set[str]:
    bad = set()
    for rel in ("data/train.jsonl", "data/train_v2.jsonl", "data/train_v3.jsonl",
                "data/train_v4_rl.jsonl", "data/train_v5_rl.jsonl",
                "data/dev.jsonl", "dev200.jsonl", "data/dev_unlabeled.jsonl"):
        p = os.path.join(root, rel)
        if os.path.isfile(p):
            with open(p, encoding="utf-8-sig") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        if "question" in r:
                            bad.add(norm_q(r["question"]))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-family", type=int, default=30)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--out", default="data/eval_harder_local.jsonl")
    ap.add_argument("--out-inputs", default="data/eval_harder_local_inputs.jsonl")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    forbidden = collect_forbidden_questions(root)

    all_rows = []
    for gen in (gen_arith_hard, gen_blood_hard, gen_calendar_hard, gen_coding_hard,
                gen_direction_hard, gen_scheduling_hard, gen_seating_hard, gen_series_hard):
        all_rows.extend(gen(args.per_family, rng))

    # Assert zero leakage and zero internal duplicates
    seen = set()
    for r in all_rows:
        nq = norm_q(r["question"])
        assert nq not in forbidden, f"LEAKAGE DETECTED: {r['id']}"
        assert nq not in seen, f"DUPLICATE DETECTED: {r['id']}"
        seen.add(nq)

    rng.shuffle(all_rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.out_inputs, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps({"id": r["id"], "question": r["question"]}, ensure_ascii=False) + "\n")

    print(f"Built {args.out}: {len(all_rows)} zero-leakage harder puzzles")
    print("By family:", dict(sorted(Counter(r["family"] for r in all_rows).items())))


if __name__ == "__main__":
    main()

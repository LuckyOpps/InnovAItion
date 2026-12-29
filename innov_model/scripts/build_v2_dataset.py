"""Build a deduplicated, dev-leakage-free v2 SFT training mix.

Mix (default 8,000 examples):
  - train.jsonl arith (1,400, difficulty-balanced favoring d=2,3)
  - train.jsonl blood (2,400, oversampled favoring d=2,3)
  - train.jsonl other 6 families (500 each = 3,000, stratified by difficulty)
  - synthetic verified multi-hop blood-relation puzzles (800, 3-5 hops with explicit generation tracking)
  - strict concise final-answer formatting examples (400, drawn from unused train.jsonl rows)

Outputs:
  - data/train_v2.jsonl
  - reports/train_v2_mix_report.json
  - reports/train_v2_mix_report.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict

ALLOWED_RELATIONS = (
    "father, mother, son, daughter, brother, sister, grandfather, grandmother, "
    "grandson, granddaughter, uncle, aunt, nephew, niece, husband, wife, cousin, "
    "father-in-law, mother-in-law, son-in-law, daughter-in-law, brother-in-law, sister-in-law"
)

CONSTRAINTS = (
    "Assume every marriage is between a man and a woman, nobody has married more than once, "
    "there are no step- or half-relations, and there are no family links other than those implied by the statements."
)

MALE_NAMES = [
    "Aarav", "Abhinav", "Aditya", "Ajay", "Akhil", "Aman", "Amit", "Anil", "Anirudh", "Arjun",
    "Arnav", "Ashok", "Bharat", "Chetan", "Darshan", "Deepak", "Dev", "Dhruv", "Farhan", "Gaurav",
    "Gopal", "Harsh", "Imran", "Ishaan", "Jatin", "Kabir", "Karan", "Karthik", "Kunal", "Manish",
    "Manoj", "Mohan", "Nikhil", "Nitin", "Omkar", "Pankaj", "Pranav", "Prashant", "Rahul", "Raj",
    "Ramesh", "Rohan", "Rohit", "Sahil", "Sameer", "Sanjay", "Saurabh", "Siddharth", "Suresh", "Tarun",
    "Varun", "Vikram", "Vinay", "Vivek", "Yash", "Zaid",
]

FEMALE_NAMES = [
    "Aarti", "Aditi", "Aishwarya", "Ananya", "Anjali", "Asha", "Bhavna", "Deepa", "Diya", "Divya",
    "Fatima", "Geeta", "Isha", "Ishita", "Jaya", "Jyoti", "Kavita", "Kiran", "Kriti", "Lakshmi",
    "Leela", "Madhu", "Maya", "Meera", "Neha", "Nidhi", "Nisha", "Pallavi", "Pooja", "Preeti",
    "Priya", "Radha", "Rekha", "Rhea", "Riya", "Roshni", "Sakshi", "Seema", "Shalini", "Shreya",
    "Simran", "Sneha", "Sonal", "Sunita", "Swati", "Tanvi", "Tara", "Usha", "Vandana", "Vidya",
    "Zoya",
]

STEP_LABEL = {
    "father": (1, "M", "father"),
    "mother": (1, "F", "mother"),
    "son": (-1, "M", "son"),
    "daughter": (-1, "F", "daughter"),
    "brother": (0, "M", "brother"),
    "sister": (0, "F", "sister"),
    "husband": (0, "M", "husband"),
    "wife": (0, "F", "wife"),
}

TARGET_TYPES = [
    "grandfather", "grandmother", "grandson", "granddaughter",
    "uncle", "aunt", "nephew", "niece", "cousin",
    "father-in-law", "mother-in-law", "son-in-law", "daughter-in-law",
    "brother-in-law", "sister-in-law",
    "brother", "sister", "father", "mother", "son", "daughter", "husband", "wife",
]

# Weights favoring exact error modes seen in dev200 baseline (gen flips, in-laws, collaterals, cousins)
TARGET_WEIGHTS = {
    "grandfather": 4, "grandmother": 4, "grandson": 5, "granddaughter": 5,
    "uncle": 4, "aunt": 4, "nephew": 5, "niece": 5, "cousin": 5,
    "father-in-law": 5, "mother-in-law": 5, "son-in-law": 5, "daughter-in-law": 5,
    "brother-in-law": 4, "sister-in-law": 4,
    "brother": 2, "sister": 3, "father": 2, "mother": 2, "son": 2, "daughter": 3,
    "husband": 1, "wife": 1,
}


def norm_q(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---- Verified Synthetic Family Graph Generator ----
class FamilyGraph:
    """Small guaranteed-consistent 3-generation nuclear+extended family graph."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        used_m = rng.sample(MALE_NAMES, 20)
        used_f = rng.sample(FEMALE_NAMES, 20)
        mi, fi = 0, 0

        def take_m():
            nonlocal mi
            n = used_m[mi]; mi += 1; self.gender[n] = "M"; return n

        def take_f():
            nonlocal fi
            n = used_f[fi]; fi += 1; self.gender[n] = "F"; return n

        self.gender: dict[str, str] = {}
        self.gen: dict[str, int] = {}
        self.spouse: dict[str, str] = {}
        self.father: dict[str, str] = {}
        self.mother: dict[str, str] = {}
        self.children: dict[str, list[str]] = defaultdict(list)

        def marry(m: str, f: str, g: int):
            self.spouse[m] = f
            self.spouse[f] = m
            self.gen[m] = g
            self.gen[f] = g

        def add_child(m: str, f: str, child: str):
            self.father[child] = m
            self.mother[child] = f
            self.children[m].append(child)
            self.children[f].append(child)
            self.gen[child] = self.gen[m] - 1

        # Generation 2: paternal grandparents & maternal grandparents
        pgf, pgm = take_m(), take_f()
        mgf, mgm = take_m(), take_f()
        marry(pgf, pgm, 2)
        marry(mgf, mgm, 2)

        # Generation 1: father, father's brother/sister, mother, mother's brother/sister
        dad = take_m()
        pat_uncle = take_m()
        pat_aunt = take_f()
        add_child(pgf, pgm, dad)
        add_child(pgf, pgm, pat_uncle)
        add_child(pgf, pgm, pat_aunt)

        mom = take_f()
        mat_uncle = take_m()
        mat_aunt = take_f()
        add_child(mgf, mgm, mom)
        add_child(mgf, mgm, mat_uncle)
        add_child(mgf, mgm, mat_aunt)

        marry(dad, mom, 1)

        # Spouses for uncles/aunts (for aunt/uncle by marriage & cousins)
        pat_uncle_w = take_f()
        marry(pat_uncle, pat_uncle_w, 1)
        mat_aunt_h = take_m()
        marry(mat_aunt_h, mat_aunt, 1)

        # Generation 0: ego (male/female), brother, sister + spouses + cousins
        ego = take_m() if rng.random() < 0.5 else take_f()
        bro = take_m()
        sis = take_f()
        for c in (ego, bro, sis):
            add_child(dad, mom, c)

        ego_sp = take_f() if self.gender[ego] == "M" else take_m()
        if self.gender[ego] == "M":
            marry(ego, ego_sp, 0)
        else:
            marry(ego_sp, ego, 0)

        # Ego spouse's parents and sibling (for in-law relations)
        sp_f, sp_m = take_m(), take_f()
        marry(sp_f, sp_m, 1)
        # Reassign spouse's parents cleanly (ego_sp wasn't child of anyone yet)
        self.father[ego_sp] = sp_f
        self.mother[ego_sp] = sp_m
        self.children[sp_f].append(ego_sp)
        self.children[sp_m].append(ego_sp)
        sp_bro = take_m()
        sp_sis = take_f()
        add_child(sp_f, sp_m, sp_bro)
        add_child(sp_f, sp_m, sp_sis)

        # Brother's wife, sister's husband
        bro_w = take_f()
        marry(bro, bro_w, 0)
        sis_h = take_m()
        marry(sis_h, sis, 0)

        # Cousins
        pat_cousin_m = take_m()
        pat_cousin_f = take_f()
        add_child(pat_uncle, pat_uncle_w, pat_cousin_m)
        add_child(pat_uncle, pat_uncle_w, pat_cousin_f)
        mat_cousin_m = take_m()
        mat_cousin_f = take_f()
        add_child(mat_aunt_h, mat_aunt, mat_cousin_m)
        add_child(mat_aunt_h, mat_aunt, mat_cousin_f)

        # Generation -1: ego's son & daughter + spouses, nephew & niece
        son = take_m()
        dau = take_f()
        if self.gender[ego] == "M":
            add_child(ego, ego_sp, son)
            add_child(ego, ego_sp, dau)
        else:
            add_child(ego_sp, ego, son)
            add_child(ego_sp, ego, dau)

        son_w = take_f()
        marry(son, son_w, -1)
        dau_h = take_m()
        marry(dau_h, dau, -1)

        nephew_b = take_m()
        niece_b = take_f()
        add_child(bro, bro_w, nephew_b)
        add_child(bro, bro_w, niece_b)
        nephew_s = take_m()
        niece_s = take_f()
        add_child(sis_h, sis, nephew_s)
        add_child(sis_h, sis, niece_s)

        # Generation -2: grandchildren
        gson = take_m()
        gdau = take_f()
        add_child(son, son_w, gson)
        add_child(dau_h, dau, gdau)

        self.all_people = list(self.gender.keys())

    def parents(self, x: str) -> list[str]:
        res = []
        if x in self.father:
            res.append(self.father[x])
        if x in self.mother:
            res.append(self.mother[x])
        return res

    def siblings(self, x: str) -> list[str]:
        if x not in self.father:
            return []
        return [c for c in self.children[self.father[x]] if c != x]

    def direct_edges(self, u: str) -> list[tuple[str, str]]:
        """Return (v, label) meaning 'v is u's <label>'."""
        out = []
        if u in self.father:
            out.append((self.father[u], "father"))
        if u in self.mother:
            out.append((self.mother[u], "mother"))
        if u in self.spouse:
            out.append((self.spouse[u], "wife" if self.gender[self.spouse[u]] == "F" else "husband"))
        for s in self.siblings(u):
            out.append((s, "brother" if self.gender[s] == "M" else "sister"))
        for c in self.children[u]:
            out.append((c, "son" if self.gender[c] == "M" else "daughter"))
        return out

    def relation(self, a: str, b: str) -> str | None:
        """Exact relation: 'a is b's <rel>' (strictly checked against graph definitions)."""
        if a == b:
            return None
        ga = self.gender[a]
        # Spouse
        if self.spouse.get(b) == a:
            return "husband" if ga == "M" else "wife"
        # Parent
        if a in self.parents(b):
            return "father" if ga == "M" else "mother"
        # Child
        if a in self.children[b]:
            return "son" if ga == "M" else "daughter"
        # Sibling
        if a in self.siblings(b):
            return "brother" if ga == "M" else "sister"
        # Grandparent
        b_par = self.parents(b)
        b_gp = {gp for p in b_par for gp in self.parents(p)}
        if a in b_gp:
            return "grandfather" if ga == "M" else "grandmother"
        # Grandchild
        b_gc = {gc for c in self.children[b] for gc in self.children[c]}
        if a in b_gc:
            return "grandson" if ga == "M" else "granddaughter"
        # Uncle / Aunt (parent's sibling or parent's sibling's spouse)
        b_psib = {s for p in b_par for s in self.siblings(p)}
        b_ua = set(b_psib) | {self.spouse[s] for s in b_psib if s in self.spouse}
        if a in b_ua:
            return "uncle" if ga == "M" else "aunt"
        # Nephew / Niece (sibling's child or spouse's sibling's child)
        b_sib = set(self.siblings(b))
        b_sp_sib = set(self.siblings(self.spouse[b])) if b in self.spouse else set()
        b_nn = {c for s in (b_sib | b_sp_sib) for c in self.children[s]}
        if a in b_nn:
            return "nephew" if ga == "M" else "niece"
        # Cousin (parent's sibling's child)
        b_cous = {c for s in b_psib for c in self.children[s]}
        if a in b_cous:
            return "cousin"
        # Father-in-law / Mother-in-law (spouse's parent)
        if b in self.spouse and a in self.parents(self.spouse[b]):
            return "father-in-law" if ga == "M" else "mother-in-law"
        # Son-in-law / Daughter-in-law (child's spouse)
        if a in {self.spouse[c] for c in self.children[b] if c in self.spouse}:
            return "son-in-law" if ga == "M" else "daughter-in-law"
        # Brother-in-law / Sister-in-law (spouse's sibling, sibling's spouse, spouse's sibling's spouse)
        b_bil = set(b_sp_sib) | {self.spouse[s] for s in b_sib if s in self.spouse}
        if a in b_bil:
            return "brother-in-law" if ga == "M" else "sister-in-law"
        return None


def sample_chain(g: FamilyGraph, rng: random.Random, min_hops: int, max_hops: int, target_rel: str):
    """Find a clean simple path b -> ... -> a of length in [min_hops, max_hops] whose relation(a, b) == target_rel."""
    people = g.all_people[:]
    rng.shuffle(people)
    for _ in range(120):
        start = rng.choice(people)
        path = [start]
        rels = []
        visited = {start}
        length = rng.randint(min_hops, max_hops)
        ok = True
        for _step in range(length):
            cands = [(v, r) for v, r in g.direct_edges(path[-1]) if v not in visited]
            if not cands:
                ok = False
                break
            v, r = rng.choice(cands)
            path.append(v)
            rels.append(r)
            visited.add(v)
        if not ok or len(path) - 1 < min_hops:
            continue
        end = path[-1]
        got = g.relation(end, start)
        if got == target_rel:
            return start, end, path, rels
    return None


def compose_statement_style(g: FamilyGraph, start: str, end: str, path: list[str], rels: list[str],
                            target: str, rng: random.Random) -> tuple[str, str]:
    """Statement-list style (with optional shuffled fact order + explicit generation tracking CoT)."""
    facts = []
    # For each edge path[i] -> path[i+1] with rels[i] ("path[i+1] is path[i]'s rels[i]")
    for i, r in enumerate(rels):
        u, v = path[i], path[i + 1]
        if rng.random() < 0.5:
            facts.append(f"{v} is the {r} of {u}.")
        else:
            facts.append(f"{v} is {u}'s {r}.")

    # Ensure target gender is unambiguous if needed by the statement phrasing
    need_extra_gender = (
        target in ("sister", "brother", "daughter", "son", "granddaughter", "grandson",
                   "niece", "nephew", "aunt", "uncle", "mother", "father", "wife", "husband",
                   "sister-in-law", "brother-in-law", "daughter-in-law", "son-in-law",
                   "mother-in-law", "father-in-law", "grandmother", "grandfather")
    )
    # In our phrasing, `rels[-1]` already reveals gender of `end`!
    # Also shuffle facts ~65% of the time for harder multi-hop ordering
    if rng.random() < 0.65:
        rng.shuffle(facts)

    opener = rng.choice([
        "Read the following facts about a family.",
        "Consider these statements about the members of a joint family.",
        "In a family, the following relationships hold.",
        "Study the family relationships given below.",
    ])
    ask_flip = rng.random() < 0.35
    if ask_flip:
        # Inverse phrasing: ask about start relative to end (verify exact relation!)
        inv_target = g.relation(start, end)
        if inv_target is not None:
            # Make sure start's gender is stated if not revealed by rels[0]
            inv_gender_note = ""
            if inv_target != "cousin":
                gword = "male" if g.gender[start] == "M" else "female"
                inv_gender_note = f" {start} is {gword}."
            q_ask = rng.choice([
                f'How is {start} related to {end}? Complete the sentence "{start} is {end}\'s ____."',
                f'What is {start} to {end}? Complete the sentence "{start} is {end}\'s ____."',
                f'Which relation does {start} bear to {end}? Complete the sentence "{start} is {end}\'s ____."',
            ])
            q = (
                f"{opener} {' '.join(facts)}{inv_gender_note} {CONSTRAINTS} "
                f"{q_ask} Choose one word from: {ALLOWED_RELATIONS}. Answer with just the word."
            )
            # Step-by-step CoT tracking generation relative to end (gen 0)
            steps = [f"Chain of links from {end} to {start}: {' -> '.join(reversed(path))}."]
            gen_val = 0
            for i in range(len(rels) - 1, -1, -1):
                u, v, r = path[i], path[i + 1], rels[i]
                dg, _, _ = STEP_LABEL[r]
                # Going backward v -> u flips generation sign!
                gen_val -= dg
                g_u = "male" if g.gender[u] == "M" else "female"
                if r in ("father", "mother"):
                    inv_step = "son" if g.gender[u] == "M" else "daughter"
                elif r in ("son", "daughter"):
                    inv_step = "father" if g.gender[u] == "M" else "mother"
                elif r in ("brother", "sister"):
                    inv_step = "brother" if g.gender[u] == "M" else "sister"
                else:
                    inv_step = "husband" if g.gender[u] == "M" else "wife"
                steps.append(f"- {v} is {u}'s {r} => {u} is {v}'s {inv_step} (step gen {-dg:+d}, cumulative gen vs {end}: {gen_val:+d}, {u} is {g_u}).")
            steps.append(f"Relative to {end} (gen 0), {start} is at generation {gen_val:+d}.")
            steps.append(f"Therefore {start} is {end}'s {inv_target}.")
            steps.append(f"ANSWER: {inv_target}")
            return q, "\n".join(steps), inv_target

    q_ask = rng.choice([
        f'How is {end} related to {start}? Complete the sentence "{end} is {start}\'s ____."',
        f'What is {end} to {start}? Complete the sentence "{end} is {start}\'s ____."',
        f'Which relation does {end} bear to {start}? Complete the sentence "{end} is {start}\'s ____."',
    ])
    q = (
        f"{opener} {' '.join(facts)} {CONSTRAINTS} "
        f"{q_ask} Choose one word from: {ALLOWED_RELATIONS}. Answer with just the word."
    )
    steps = [f"Chain of links from {start} to {end}: {' -> '.join(path)}."]
    gen_val = 0
    for i, r in enumerate(rels):
        u, v = path[i], path[i + 1]
        dg, _, _ = STEP_LABEL[r]
        gen_val += dg
        g_v = "male" if g.gender[v] == "M" else "female"
        steps.append(f"- {v} is {u}'s {r} (step gen {dg:+d}, cumulative gen vs {start}: {gen_val:+d}, {v} is {g_v}).")
    # Explicit intermediate check
    steps.append(f"Relative to {start} (gen 0), {end} is at generation {gen_val:+d}.")
    # Mention maternal/paternal side when clearly present
    if len(rels) >= 2 and rels[0] in ("mother", "father"):
        side = "maternal" if rels[0] == "mother" else "paternal"
        steps.append(f"This goes through {start}'s {rels[0]} ({side} side).")
    elif len(rels) >= 2 and rels[0] in ("wife", "husband"):
        steps.append(f"This goes through {start}'s spouse ({rels[0]}'s family / in-law branch).")
    if target in ("father-in-law", "mother-in-law", "son-in-law", "daughter-in-law", "brother-in-law", "sister-in-law"):
        steps.append(f"Because the path crosses a marriage link, the relation is an in-law relation: {target}.")
    steps.append(f"Therefore {end} is {start}'s {target}.")
    steps.append(f"ANSWER: {target}")
    return q, "\n".join(steps), target


def compose_pointing_style(g: FamilyGraph, start: str, end: str, path: list[str], rels: list[str],
                           target: str, rng: random.Random) -> tuple[str, str, str]:
    """Pointing/introducing nested possessive chain style (matches hardest dev/train blood puzzles)."""
    gender_start = "male" if g.gender[start] == "M" else "female"
    gender_end_noun = "man" if g.gender[end] == "M" else "woman"
    pron = "He" if g.gender[end] == "M" else "She"
    poss = "his" if g.gender[start] == "M" else "her"
    # Build possessive phrase from start outward: "my <r0>'s <r1>'s ... <r_{k-1}>"
    if len(rels) == 1:
        phrase = f"my {rels[0]}"
    else:
        phrase = "my " + "'s ".join(rels[:-1]) + f"'s {rels[-1]}"

    frame = rng.choice([
        (f'Pointing to a {gender_end_noun} standing near the gate, {start} said to {poss} neighbour, "{pron} is {phrase}."',
         f"the {gender_end_noun} near the gate"),
        (f'Introducing a {gender_end_noun} at a wedding, {start} told a friend, "{pron} is {phrase}."',
         f"the {gender_end_noun} at the wedding"),
        (f'Pointing to a photograph of a {gender_end_noun}, {start} said, "{pron} is {phrase}."',
         f"the {gender_end_noun} in the photograph"),
    ])
    intro, ref_label = frame
    q = (
        f"{intro} {CONSTRAINTS} "
        f'How is {ref_label} related to {start}? Complete the sentence "{ref_label.capitalize()} is {start}\'s ____." '
        f"Choose one word from: {ALLOWED_RELATIONS}. Answer with just the word."
    )
    steps = [f'Here "my" refers to {start} ({gender_start}, gen 0). Build outwards step by step:']
    gen_val = 0
    curr_desc = f"{start}"
    for i, r in enumerate(rels):
        dg, _, _ = STEP_LABEL[r]
        gen_val += dg
        g_step = "male" if r in ("father", "son", "brother", "husband") else "female"
        next_desc = f"{curr_desc}'s {r}" if i < len(rels) - 1 else ref_label
        steps.append(f"- Step {i+1}: {curr_desc} -> {r} = {next_desc} (gen delta {dg:+d}, total gen vs {start}: {gen_val:+d}, {g_step}).")
        curr_desc = f"{curr_desc}'s {r}"
    if rels[0] in ("mother", "father"):
        side = "maternal" if rels[0] == "mother" else "paternal"
        steps.append(f"Side check: path starts on {start}'s {rels[0]}'s ({side}) side.")
    elif rels[0] in ("wife", "husband"):
        steps.append(f"Side check: path starts on {start}'s {rels[0]}'s side (in-law branch).")
    steps.append(f"Final generation vs {start}: {gen_val:+d}. Therefore {ref_label} is {start}'s {target}.")
    steps.append(f"ANSWER: {target}")
    return q, "\n".join(steps), target


def generate_synthetic_blood(n_target: int, forbidden_q: set[str], seed: int = 2027) -> list[dict]:
    rng = random.Random(seed)
    items = []
    seen = set(forbidden_q)
    weighted_targets = []
    for rel, w in TARGET_WEIGHTS.items():
        weighted_targets.extend([rel] * w)

    attempts = 0
    while len(items) < n_target and attempts < n_target * 40:
        attempts += 1
        g = FamilyGraph(rng)
        target = rng.choice(weighted_targets)
        # Harder multi-hop: 3 to 5 hops (mostly 3-4 hops)
        min_h, max_h = (3, 4) if rng.random() < 0.75 else (4, 5)
        chain = sample_chain(g, rng, min_h, max_h, target)
        if not chain:
            continue
        start, end, path, rels = chain
        if rng.random() < 0.55:
            q, sol, ans = compose_statement_style(g, start, end, path, rels, target, rng)
        else:
            q, sol, ans = compose_pointing_style(g, start, end, path, rels, target, rng)
        nq = norm_q(q)
        if nq in seen:
            continue
        # Sanity check solution ends cleanly with ANSWER: <ans>
        if not sol.endswith(f"ANSWER: {ans}"):
            continue
        seen.add(nq)
        hid = hashlib.sha1(nq.encode("utf-8")).hexdigest()[:12]
        items.append({
            "id": f"synth_blood-{hid}",
            "family": "blood",
            "difficulty": 3 if len(rels) >= 4 else 2,
            "answer_type": "word",
            "question": q,
            "answer": ans,
            "solution": sol,
            "source": "synth_blood_multihop",
            "hops": len(rels),
        })
    if len(items) < n_target:
        print(f"WARNING: generated {len(items)}/{n_target} synthetic blood items after {attempts} attempts")
    return items


def clean_strict_solution(row: dict) -> str:
    """Normalize a train.jsonl solution into crisp steps ending strictly with 'ANSWER: <answer>'."""
    sol = row["solution"].strip()
    ans = str(row["answer"]).strip()
    # Remove any trailing ANSWER: line(s) and replace with exact canonical one
    lines = [ln.rstrip() for ln in sol.splitlines() if ln.strip()]
    body = [ln for ln in lines if not re.match(r"^\s*[*_`]*\s*ANSWER\s*[*_`]*\s*[:：]", ln, re.I)]
    if not body:
        body = [f"Final result: {ans}."]
    return "\n".join(body) + f"\nANSWER: {ans}"


def sample_stratified(pool: list[dict], k: int, rng: random.Random, diff_weights: dict[int, float] | None = None) -> list[dict]:
    if k >= len(pool):
        out = pool[:]
        rng.shuffle(out)
        return out
    by_d = defaultdict(list)
    for r in pool:
        by_d[r.get("difficulty", 2)].append(r)
    for lst in by_d.values():
        rng.shuffle(lst)
    if diff_weights is None:
        diff_weights = {1: 1.0, 2: 1.0, 3: 1.0}
    wsum = sum(diff_weights.get(d, 1.0) for d in by_d)
    picked = []
    used_ids = set()
    for d, lst in sorted(by_d.items()):
        take = min(len(lst), round(k * diff_weights.get(d, 1.0) / wsum))
        for r in lst[:take]:
            picked.append(r)
            used_ids.add(r["id"])
    # Top up or trim to exact k
    if len(picked) < k:
        rem = [r for r in pool if r["id"] not in used_ids]
        rng.shuffle(rem)
        picked.extend(rem[: k - len(picked)])
    elif len(picked) > k:
        rng.shuffle(picked)
        picked = picked[:k]
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--dev", default="data/dev.jsonl")
    ap.add_argument("--dev200", default="dev200.jsonl")
    ap.add_argument("--out", default="data/train_v2.jsonl")
    ap.add_argument("--report-json", default="reports/train_v2_mix_report.json")
    ap.add_argument("--report-md", default="reports/train_v2_mix_report.md")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    train_rows = load_jsonl(args.train)
    dev_rows = load_jsonl(args.dev)
    dev200_rows = load_jsonl(args.dev200) if os.path.exists(args.dev200) else []

    forbidden_q = {norm_q(r["question"]) for r in dev_rows} | {norm_q(r["question"]) for r in dev200_rows}
    forbidden_ids = {r["id"] for r in dev_rows} | {r["id"] for r in dev200_rows}

    # Deduplicate train_rows and remove any dev leakage
    clean_by_fam = defaultdict(list)
    seen_q = set()
    dup_dropped = 0
    leak_dropped = 0
    for r in train_rows:
        nq = norm_q(r["question"])
        if nq in forbidden_q or r["id"] in forbidden_ids:
            leak_dropped += 1
            continue
        if nq in seen_q:
            dup_dropped += 1
            continue
        seen_q.add(nq)
        clean_by_fam[r["family"]].append(r)

    # 1. Core real mix (8,000 total with synth + format_strict)
    targets = {
        "blood": (2400, {1: 0.5, 2: 1.0, 3: 1.1}),
        "arith": (1400, {1: 0.8, 2: 1.0, 3: 1.1}),
        "calendar": (500, {1: 1.0, 2: 1.0, 3: 1.0}),
        "coding": (500, {1: 1.0, 2: 1.0, 3: 1.0}),
        "direction": (500, {1: 1.0, 2: 1.0, 3: 1.0}),
        "scheduling": (500, {1: 1.0, 2: 1.0, 3: 1.0}),
        "seating": (500, {1: 1.0, 2: 1.0, 3: 1.0}),
        "series": (500, {1: 1.0, 2: 1.0, 3: 1.0}),
    }

    selected = []
    used_train_ids = set()
    for fam, (k, dw) in targets.items():
        picks = sample_stratified(clean_by_fam[fam], k, rng, dw)
        for r in picks:
            used_train_ids.add(r["id"])
            item = dict(r)
            item["source"] = "train_jsonl"
            selected.append(item)

    # 2. Synthetic harder multi-hop blood (800)
    synth_blood = generate_synthetic_blood(800, forbidden_q | seen_q, seed=2027)
    selected.extend(synth_blood)

    # 3. Strict final-answer formatting examples (400) from unused train_jsonl rows
    format_plan = {"blood": 160, "arith": 140, "calendar": 17, "coding": 17, "direction": 17, "scheduling": 17, "seating": 16, "series": 16}
    fmt_items = []
    for fam, k in format_plan.items():
        unused = [r for r in clean_by_fam[fam] if r["id"] not in used_train_ids]
        picks = sample_stratified(unused, k, rng, {1: 0.7, 2: 1.0, 3: 1.2})
        for r in picks:
            used_train_ids.add(r["id"])
            ans = str(r["answer"]).strip()
            sol = clean_strict_solution(r)
            # Only keep valid single-line <= 64 char answers
            if "\n" in ans or len(ans) > 64 or not sol.endswith(f"ANSWER: {ans}"):
                continue
            item = dict(r)
            item["solution"] = sol
            item["source"] = "format_strict"
            fmt_items.append(item)
    selected.extend(fmt_items)

    # Final global dedup & dev-leakage assertion
    final_rows = []
    final_seen_q = set()
    for r in selected:
        nq = norm_q(r["question"])
        assert nq not in forbidden_q, f"DEV LEAKAGE DETECTED for {r['id']}"
        assert nq not in final_seen_q, f"DUPLICATE DETECTED for {r['id']}"
        assert "ANSWER:" in r["solution"], f"MISSING ANSWER LINE for {r['id']}"
        final_seen_q.add(nq)
        final_rows.append(r)

    rng.shuffle(final_rows)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Compute mix report
    by_source = Counter(r["source"] for r in final_rows)
    by_family = Counter(r["family"] for r in final_rows)
    by_source_fam = Counter(f"{r['source']}:{r['family']}" for r in final_rows)
    by_fam_diff = Counter(f"{r['family']}:d{r.get('difficulty')}" for r in final_rows)
    blood_ans_dist = Counter(r["answer"] for r in final_rows if r["family"] == "blood")
    synth_hops = Counter(r.get("hops") for r in synth_blood)

    report = {
        "out_file": args.out,
        "seed": args.seed,
        "total_examples": len(final_rows),
        "train_raw_count": len(train_rows),
        "dev_count": len(dev_rows),
        "dev200_count": len(dev200_rows),
        "duplicates_dropped_from_train": dup_dropped,
        "dev_leakage_dropped_from_train": leak_dropped,
        "dev_question_overlap_after_build": 0,
        "unique_questions_final": len(final_seen_q),
        "counts_by_source": dict(by_source.most_common()),
        "counts_by_family": dict(by_family.most_common()),
        "counts_by_source_family": dict(sorted(by_source_fam.items())),
        "counts_by_family_difficulty": dict(sorted(by_fam_diff.items())),
        "synth_blood_hops": {str(k): v for k, v in sorted(synth_hops.items())},
        "blood_answer_distribution": dict(blood_ans_dist.most_common()),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.report_json)), exist_ok=True)
    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    md = [
        "# `train_v2.jsonl` Mix & Leakage Report",
        "",
        f"- **Output File**: `{args.out}`",
        f"- **Total Examples**: `{len(final_rows)}` (all unique questions)",
        f"- **Seed**: `{args.seed}`",
        f"- **Duplicates Dropped (source train)**: `{dup_dropped}`",
        f"- **Dev Leakage Dropped**: `{leak_dropped}`",
        f"- **Final Overlap with `data/dev.jsonl` & `dev200.jsonl`**: `0` (asserted)",
        "",
        "## Counts by Source",
        "",
        "| Source | Count | Share |",
        "|---|---:|---:|",
    ]
    for k, v in by_source.most_common():
        md.append(f"| `{k}` | {v} | `{v/len(final_rows)*100:.1f}%` |")

    md += ["", "## Counts by Family", "", "| Family | Count | Share |", "|---|---:|---:|"]
    for k, v in by_family.most_common():
        md.append(f"| `{k}` | {v} | `{v/len(final_rows)*100:.1f}%` |")

    md += ["", "## Counts by Source × Family", "", "| Source × Family | Count |", "|---|---:|"]
    for k, v in sorted(by_source_fam.items()):
        md.append(f"| `{k}` | {v} |")

    md += ["", "## Synthetic Multi-Hop Blood Hops", "", "| Hops | Count |", "|---:|---:|"]
    for k, v in sorted(synth_hops.items()):
        md.append(f"| {k} | {v} |")

    md += ["", "## Blood Answer Label Distribution (all blood sources)", "", "| Relation | Count |", "|---|---:|"]
    for k, v in blood_ans_dist.most_common():
        md.append(f"| `{k}` | {v} |")

    with open(args.report_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"Built {args.out}: {len(final_rows)} unique, zero-leakage examples")
    print("By source:", dict(by_source))
    print("By family:", dict(by_family))
    print("Synth hops:", dict(sorted(synth_hops.items())))


if __name__ == "__main__":
    main()

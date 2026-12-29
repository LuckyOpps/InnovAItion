"""Interactive CLI + unseen smoke-test harness for the promoted sft_v3 adapter.

Usage:
  # Interactive mode (type any puzzle; blank line submits multi-line input; 'quit' exits):
  python scripts/test_interactive.py

  # Verify adapter SHA-256 + merged parameter count and run 4 unseen smoke-test puzzles
  # side-by-side against the unadapted base model (zero-shot):
  python scripts/test_interactive.py --smoke-test
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import time
from collections import Counter

import torch
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

EXPECTED_ADAPTER_SHA256 = "4b93b4562f839eb934d881774af6e5635095678fb1a3187d21befe35f3469fd2"
PARAM_LIMIT = 2_000_000_000
MAX_NEW_TOKENS = 1024
LOOP_REPEATS = 4

# Exact prompt & answer extraction from solve.py / evaluate.py
SYSTEM = (
    "You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
    "concisely. Finish with a final line of the form 'ANSWER: <answer>'."
)
ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)

SMOKE_TEST_PUZZLES = [
    {
        "id": "unseen-blood-1",
        "family": "blood",
        "expected": "mother-in-law",
        "question": (
            'Pointing to a woman at a bookstore, Kabir told his friend, '
            '"She is the wife of the father of my wife\'s brother." '
            "Assume every marriage is between a man and a woman, nobody has married more than once, "
            "there are no step- or half-relations, and there are no family links other than those implied by the statements. "
            'How is the woman at the bookstore related to Kabir? Complete the sentence '
            '"The woman at the bookstore is Kabir\'s ____." '
            "Choose one word from: father, mother, son, daughter, brother, sister, grandfather, grandmother, "
            "grandson, granddaughter, uncle, aunt, nephew, niece, husband, wife, cousin, father-in-law, "
            "mother-in-law, son-in-law, daughter-in-law, brother-in-law, sister-in-law. "
            "Answer with just the word."
        ),
    },
    {
        "id": "unseen-arith-1",
        "family": "arith",
        "expected": "18",
        "question": (
            "A tank can be filled by Pipe A in 12 hours and by Pipe B in 36 hours. "
            "Both pipes are opened together for 6 hours, and then Pipe A is closed. "
            "How many total hours does it take to fill the entire tank? "
            "Answer with just the integer."
        ),
    },
    {
        "id": "unseen-series-1",
        "family": "series",
        "expected": "97",
        "question": (
            "Find the next number in the series: 4, 7, 13, 25, 49, ?. "
            "Answer with just the integer."
        ),
    },
    {
        "id": "unseen-sched-1",
        "family": "scheduling",
        "expected": "Wednesday",
        "question": (
            "Four students — Mira, Dev, Tara, and Nikhil — each give one presentation on a different day "
            "from Monday to Thursday. "
            "Clues: "
            "1. Dev presents on Tuesday. "
            "2. Tara presents on the day immediately after Dev. "
            "3. Mira presents some day before Nikhil. "
            "On which day does Tara present? Answer with just the day of the week."
        ),
    },
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_answer(text: str) -> str:
    m = ANSWER_RE.findall(text or "")
    ans = m[-1].strip().splitlines()[0].strip() if m else ""
    n = NESTED_RE.match(ans)
    while n:
        ans = n.group(1).strip()
        n = NESTED_RE.match(ans)
    return ans[:64]


class LoopStop(StoppingCriteria):
    def __init__(self, tok, prompt_len: int, every: int = 32):
        self.tok, self.prompt_len, self.every = tok, prompt_len, every

    def __call__(self, input_ids, scores, **kwargs):
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        n = input_ids.shape[1] - self.prompt_len
        if n < 128 or n % self.every:
            return done
        for i, t in enumerate(self.tok.batch_decode(input_ids[:, self.prompt_len:], skip_special_tokens=True)):
            lines = [ln.strip() for ln in t.splitlines()[:-1] if len(ln.strip()) >= 20]
            if lines and max(Counter(lines).values()) >= LOOP_REPEATS:
                done[i] = True
        return done


def build_prompt(tok, question: str) -> str:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def verify_adapter(adapter_dir: str) -> str:
    st_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    if not os.path.isfile(st_path):
        raise FileNotFoundError(f"Missing adapter weights: {st_path}")
    actual = sha256_file(st_path)
    match = actual == EXPECTED_ADAPTER_SHA256
    print(f"[verify] adapter file : {st_path} ({os.path.getsize(st_path):,} bytes)")
    print(f"[verify] sha256       : {actual}")
    print(f"[verify] matches v3   : {'YES' if match else 'NO (expected ' + EXPECTED_ADAPTER_SHA256 + ')'}")
    if not match:
        raise RuntimeError("Adapter SHA-256 mismatch!")
    return actual


def load_base(base_dir: str, dtype_name: str):
    tok = AutoTokenizer.from_pretrained(base_dir)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float16
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dtype_kw = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(base_dir, device_map={"": 0}, **{dtype_kw: dtype}).eval()
    print(f"[load]   base model loaded in {time.time() - t0:.1f}s ({dtype_name}, device=cuda:0)")
    return tok, model


def merge_adapter(model, adapter_dir: str):
    t0 = time.time()
    peft_model = PeftModel.from_pretrained(model, adapter_dir)
    n_unmerged = sum(p.numel() for p in peft_model.parameters())
    merged = peft_model.merge_and_unload().eval()
    n_merged = sum(p.numel() for p in merged.parameters())
    print(f"[merge]  adapter merged in {time.time() - t0:.1f}s")
    print(f"[params] unmerged : {n_unmerged:,}")
    print(f"[params] merged   : {n_merged:,} (cap {PARAM_LIMIT:,}) -> {'PASS' if n_merged < PARAM_LIMIT else 'FAIL'}")
    assert n_merged < PARAM_LIMIT, f"Merged parameter count exceeds {PARAM_LIMIT:,}!"
    return merged


@torch.no_grad()
def run_one(tok, model, question: str):
    t0 = time.time()
    enc = tok([build_prompt(tok, question)], return_tensors="pt", padding=True).to(model.device)
    stop = StoppingCriteriaList([LoopStop(tok, enc["input_ids"].shape[1])] if LOOP_REPEATS else [])
    gen = model.generate(
        **enc,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        pad_token_id=tok.pad_token_id,
        stopping_criteria=stop,
    )
    out_ids = gen[0, enc["input_ids"].shape[1]:]
    n_tok = int((out_ids != tok.pad_token_id).sum().item())
    text = tok.decode(out_ids, skip_special_tokens=True).strip()
    dt = time.time() - t0
    return text, extract_answer(text), n_tok, dt


def run_smoke_test(tok, base_model, adapter_dir: str):
    print("\n" + "=" * 78)
    print("RUNNING 4 UNSEEN SMOKE-TEST PUZZLES: BASE (ZERO-SHOT) vs SFT_V3")
    print("=" * 78)

    zs_results = []
    for p in SMOKE_TEST_PUZZLES:
        zs_results.append(run_one(tok, base_model, p["question"]))

    v3_model = merge_adapter(base_model, adapter_dir)

    v3_results = []
    for p in SMOKE_TEST_PUZZLES:
        v3_results.append(run_one(tok, v3_model, p["question"]))

    for p, (zt, za, zn, zd), (vt, va, vn, vd) in zip(SMOKE_TEST_PUZZLES, zs_results, v3_results):
        z_ok = za.strip().lower() == p["expected"].lower()
        v_ok = va.strip().lower() == p["expected"].lower()
        print("\n" + "-" * 78)
        print(f"PUZZLE: {p['id']} | family={p['family']} | expected={p['expected']!r}")
        print(f"Q: {p['question']}")
        print(f"\n[BASE ZERO-SHOT] answer={za!r} ({'CORRECT' if z_ok else 'WRONG'}) | {zn} tok | {zd:.2f}s")
        print(zt)
        print(f"\n[SFT_V3 MERGED]  answer={va!r} ({'CORRECT' if v_ok else 'WRONG'}) | {vn} tok | {vd:.2f}s")
        print(vt)
    print("\n" + "=" * 78)
    zs_score = sum(1 for p, r in zip(SMOKE_TEST_PUZZLES, zs_results) if r[1].strip().lower() == p["expected"].lower())
    v3_score = sum(1 for p, r in zip(SMOKE_TEST_PUZZLES, v3_results) if r[1].strip().lower() == p["expected"].lower())
    print(f"SMOKE-TEST SUMMARY: base zero-shot = {zs_score}/4 | sft_v3 = {v3_score}/4")
    print("=" * 78)
    return v3_model


def interactive_loop(tok, model):
    print("\nInteractive mode ready (sft_v3 merged on cuda:0).")
    print("Paste a puzzle (single line or multi-line; press Enter on a blank line to run). Type 'quit' to exit.\n")
    while True:
        try:
            first = input("Puzzle> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not first:
            continue
        if first.lower() in ("quit", "exit", "q"):
            print("Exiting.")
            break
        lines = [first]
        # Allow multi-line paste: keep reading until blank line if more lines are queued, or user finishes
        print("(press Enter again to submit, or keep typing lines)")
        while True:
            try:
                nxt = input()
            except (EOFError, KeyboardInterrupt):
                break
            if nxt.strip() == "":
                break
            lines.append(nxt)
        q = "\n".join(lines).strip()
        print("\n[generating...]")
        text, ans, n_tok, dt = run_one(tok, model, q)
        print("-" * 70)
        print(text)
        print("-" * 70)
        print(f"ANSWER: {ans!r} | tokens: {n_tok} | time: {dt:.2f}s\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="weights/base")
    ap.add_argument("--adapter", default="weights/adapter")
    ap.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--interactive-after-smoke", action="store_true")
    args = ap.parse_args()

    verify_adapter(args.adapter)
    tok, model = load_base(args.base, args.dtype)

    if args.smoke_test:
        model = run_smoke_test(tok, model, args.adapter)
        if args.interactive_after_smoke:
            interactive_loop(tok, model)
    else:
        model = merge_adapter(model, args.adapter)
        interactive_loop(tok, model)


if __name__ == "__main__":
    main()

# %% [markdown]
# # Small Brain, Big Reasoning — submission template
# Develop and test this on Kaggle. For the final run the organisers execute it as a script,
# **offline**, on their GPU server (1x NVIDIA RTX 4000 Ada, 20 GB):
#
#     python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
#
# `weights/` is your weights download (Kaggle Dataset/Model or Hugging Face repo, as given in the submission
# form). This template expects `weights/base/` (base model) and, optionally, `weights/adapter/` (LoRA).
# The whole run, model loading included, must finish within 120 minutes.
#
# * Total <= 2.0B parameters (base model + any unmerged adapter).
# * Only the first 1,024 generated tokens per puzzle are read; the last `ANSWER: ...` line is used.
# * No solvers, parsers, tools or internet at inference — the model must produce the answer.
# * Answers must be a single line of <= 64 characters (see `validate.py`).

# %%
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import platform
import re
import time

os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.setdefault("DISABLE_KERNEL_MAPPING", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

# Module defaults (resolved dynamically inside main() / solve())
BASE_MODEL = "Qwen/Qwen3-1.7B"
ADAPTER = None
OUTPUT = "outputs/predictions.csv"
MAX_NEW_TOKENS = 1024                            # tokens beyond 1,024 are never read by the scorer
BATCH = 24                                       # halved automatically on CUDA out-of-memory
TIME_LIMIT_S = 110 * 60                          # stop starting new batches after this (limit 120 min); files are still written
REPLICAS = None                                  # None = one model copy per visible GPU
LOOP_REPEATS = 4                                 # stop a sequence once one reasoning line repeats this often (0 = off)
SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")
# Same rule as the official scorer (evaluate.py): the text after the LAST "ANSWER:".
ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)

PROMPT_KEYS = ("question", "prompt", "input", "text", "problem", "query")
ID_KEYS = ("id", "qid", "uid", "example_id")
KAGGLE_INPUT_NAMES = ("test_inputs.jsonl", "dev_unlabeled.jsonl")


def _clean_single_line(val, max_len=None) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    s = str(val).replace("\r", " ").replace("\n", " ").strip()
    return s[:max_len] if max_len is not None else s


def extract_answer(text):
    m = ANSWER_RE.findall(text or "")
    ans = m[-1].strip().splitlines()[0].strip() if m else ""
    n = NESTED_RE.match(ans)
    while n:  # "Final Answer:\nANSWER: X" -> X
        ans = n.group(1).strip()
        n = NESTED_RE.match(ans)
    return _clean_single_line(ans, max_len=64)  # validator rejects >64 chars or newlines


def _is_adapter_dir(path) -> bool:
    return bool(path) and os.path.isdir(path) and os.path.isfile(os.path.join(path, "adapter_config.json"))


def _is_model_dir(path) -> bool:
    return bool(path) and os.path.isdir(path) and os.path.isfile(os.path.join(path, "config.json"))


def _find_kaggle_base_model():
    if not os.path.isdir("/kaggle/input"):
        return None
    hits = sorted(glob.glob("/kaggle/input/**/config.json", recursive=True))
    preferred = [h for h in hits if "qwen" in h.lower() and "1.7" in h.lower()]
    target = preferred[0] if preferred else None
    return os.path.dirname(target) if target else None


def _find_kaggle_adapter():
    if not os.path.isdir("/kaggle/input"):
        return None
    hits = sorted(glob.glob("/kaggle/input/**/adapter_config.json", recursive=True))
    return os.path.dirname(hits[0]) if hits else None


def find_input():
    for name in KAGGLE_INPUT_NAMES:
        hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError(
        "No input dataset specified or auto-discovered. Pass --input <path>, set SOLVE_INPUT/INPUT, "
        "or place test_inputs.jsonl / dev_unlabeled.jsonl under /kaggle/input/."
    )


def resolve_output_csv(raw_output) -> str:
    if not raw_output:
        base = "/kaggle/working" if os.path.isdir("/kaggle/working") else "outputs"
        return os.path.join(base, "predictions.csv")
    raw_output = str(raw_output).strip()
    if raw_output.lower().endswith(".csv"):
        return raw_output
    return os.path.join(raw_output, "predictions.csv")


def resolve_config(args=None):
    """Resolve (base_model, adapter_dir, input_path, output_csv) from CLI -> env -> local -> Kaggle -> defaults."""
    cli_input = getattr(args, "input", None) if args else None
    cli_output = (getattr(args, "output", None) or getattr(args, "output_dir", None)) if args else None
    cli_weights = getattr(args, "weights_dir", None) if args else None
    cli_base = getattr(args, "base_model", None) if args else None
    cli_adapter = getattr(args, "adapter_dir", None) if args else None
    no_adapter = bool(getattr(args, "no_adapter", False)) if args else False

    env_base = os.environ.get("BASE_MODEL") or os.environ.get("SOLVE_BASE_MODEL")
    env_adapter = os.environ.get("ADAPTER_DIR") or os.environ.get("SOLVE_ADAPTER_DIR")
    env_input = os.environ.get("SOLVE_INPUT") or os.environ.get("INPUT")
    env_output = os.environ.get("SOLVE_OUTPUT") or os.environ.get("OUTPUT")

    # BASE_MODEL resolution
    if cli_base:
        base_model = cli_base
    elif cli_weights and _is_model_dir(os.path.join(cli_weights, "base")):
        base_model = os.path.join(cli_weights, "base")
    elif env_base:
        base_model = env_base
    elif _is_model_dir(os.path.join("weights", "base")):
        base_model = os.path.join("weights", "base")
    else:
        base_model = _find_kaggle_base_model() or "Qwen/Qwen3-1.7B"

    # ADAPTER_DIR resolution
    if no_adapter:
        adapter_dir = None
    elif cli_adapter:
        adapter_dir = cli_adapter if _is_adapter_dir(cli_adapter) else None
        if adapter_dir is None:
            raise FileNotFoundError(f"--adapter-dir '{cli_adapter}' does not contain adapter_config.json")
    elif cli_weights and _is_adapter_dir(os.path.join(cli_weights, "adapter")):
        adapter_dir = os.path.join(cli_weights, "adapter")
    elif env_adapter:
        adapter_dir = env_adapter if _is_adapter_dir(env_adapter) else None
    elif _is_adapter_dir(os.path.join("weights", "adapter")):
        adapter_dir = os.path.join("weights", "adapter")
    else:
        adapter_dir = _find_kaggle_adapter()

    # INPUT & OUTPUT resolution
    input_path = cli_input or env_input or find_input()
    output_csv = resolve_output_csv(cli_output or env_output)
    return base_model, adapter_dir, input_path, output_csv


def _normalize_row(raw: dict, idx: int) -> dict:
    # Prompt text from first non-empty key in PROMPT_KEYS
    q_text = ""
    used_prompt_key = None
    for k in PROMPT_KEYS:
        if k in raw and raw[k] is not None and not (isinstance(raw[k], float) and math.isnan(raw[k])):
            val = str(raw[k]).strip()
            if val:
                q_text = val
                used_prompt_key = k
                break
    # ID from first non-empty key in ID_KEYS, else stable fallback row_00000
    row_id = ""
    used_id_key = None
    for k in ID_KEYS:
        if k in raw and raw[k] is not None and not (isinstance(raw[k], float) and math.isnan(raw[k])):
            val = _clean_single_line(raw[k])
            if val:
                row_id = val
                used_id_key = k
                break
    if not row_id:
        row_id = f"row_{idx:05d}"

    skip_keys = {used_prompt_key, used_id_key} - {None}
    meta = {k: v for k, v in raw.items() if k not in skip_keys}
    return {"id": row_id, "question": q_text, "meta": meta}


def load_rows(input_path: str) -> list[dict]:
    """Load and normalize rows from .jsonl, .json (list or wrapper dict), or .csv."""
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")
    ext = os.path.splitext(input_path)[1].lower()
    raw_rows = []
    if ext == ".csv":
        with open(input_path, newline="", encoding="utf-8-sig") as f:
            raw_rows = [dict(r) for r in csv.DictReader(f)]
    elif ext == ".json":
        with open(input_path, encoding="utf-8-sig") as f:
            data = json.load(f)
        if isinstance(data, list):
            raw_rows = data
        elif isinstance(data, dict):
            for key in ("data", "rows", "examples", "items", "puzzles"):
                if isinstance(data.get(key), list):
                    raw_rows = data[key]
                    break
            else:
                raw_rows = [data]
        else:
            raise ValueError(f"Unsupported JSON root type in {input_path}: {type(data).__name__}")
    else:  # default: .jsonl
        with open(input_path, encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    raw_rows.append(json.loads(line))
    return [_normalize_row(r if isinstance(r, dict) else {"text": r}, i) for i, r in enumerate(raw_rows)]


def weight_hashes(base_model=None, adapter_dir=None):
    """SHA-256 of every weight file used (base model + adapter). Must match the hashes in your submission form."""
    b = base_model if base_model is not None else BASE_MODEL
    a = adapter_dir if adapter_dir is not None else ADAPTER
    out = {}
    for root in [b] + ([a] if a else []):
        if not root or not os.path.isdir(root):
            continue
        for p in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
            if p.endswith((".safetensors", ".bin", ".pt", ".gguf")):
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 24), b""):
                        h.update(chunk)
                out[os.path.relpath(p, "/kaggle/input") if p.startswith("/kaggle/input") else p] = h.hexdigest()
    return out


def load_model(device=0, base_model=None, adapter_dir=None):
    b = base_model if base_model is not None else BASE_MODEL
    a = adapter_dir if adapter_dir is not None else ADAPTER
    tok = AutoTokenizer.from_pretrained(b)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # transformers >= 4.56 takes `dtype`; older versions only know `torch_dtype` (and would silently load fp32)
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dtype_kw = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    if torch.cuda.is_available():
        model = AutoModelForCausalLM.from_pretrained(b, device_map={"": device}, **{dtype_kw: torch.float16})
    else:
        model = AutoModelForCausalLM.from_pretrained(b, **{dtype_kw: torch.float32})
    if a:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a).merge_and_unload()
    return tok, model.eval()


def n_params(model):
    """Unique parameters, the count used by the 2.0B rule (tied embeddings count once)."""
    return sum(p.numel() for p in model.parameters())


def prompt(tok, q):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    try:  # Qwen3: non-thinking mode (thinking traces rarely fit in 1,024 tokens)
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


class LoopStop(StoppingCriteria):
    """Ends a sequence that is stuck in a loop (the same line >= LOOP_REPEATS times). Such outputs almost never
    reach an ANSWER line within 1,024 tokens, but they keep the whole batch running to the token cap."""

    def __init__(self, tok, prompt_len, every=32):
        self.tok, self.prompt_len, self.every = tok, prompt_len, every

    def __call__(self, input_ids, scores, **kwargs):
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        n = input_ids.shape[1] - self.prompt_len
        if n < 128 or n % self.every:
            return done
        for i, t in enumerate(self.tok.batch_decode(input_ids[:, self.prompt_len:], skip_special_tokens=True)):
            lines = [l.strip() for l in t.splitlines()[:-1] if len(l.strip()) >= 20]  # complete lines only
            if lines and max(Counter(lines).values()) >= LOOP_REPEATS:
                done[i] = True
        return done


@torch.no_grad()
def generate(tok, model, questions):
    enc = tok([prompt(tok, q) for q in questions], return_tensors="pt", padding=True).to(model.device)
    stop = StoppingCriteriaList([LoopStop(tok, enc["input_ids"].shape[1])] if LOOP_REPEATS else [])
    gen = model.generate(
        **enc,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        pad_token_id=tok.pad_token_id,
        stopping_criteria=stop,
    )
    gen = gen[:, enc["input_ids"].shape[1]:]
    lens = (gen != tok.pad_token_id).sum(dim=1).tolist()  # generated tokens per sequence (finished ones are padded)
    lens = [min(MAX_NEW_TOKENS, max(0, int(x))) for x in lens]
    return [tok.decode(g, skip_special_tokens=True) for g in gen], lens


def run_shard(k, tok, model, rows, order, answers, gens, t0):
    n_tok, bs, b, t_gen = 0, BATCH, 0, time.time()
    while b < len(order):
        if time.time() - t0 > TIME_LIMIT_S:
            print(f"[gpu{k}] TIME LIMIT: {len(order) - b} puzzles left unanswered")
            break
        idx = order[b:b + bs]
        try:
            texts, lens = generate(tok, model, [rows[i]["question"] for i in idx])
        except Exception as exc:
            if not (isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()):
                raise
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            print(f"[gpu{k}] OOM -> batch size {bs}")
            continue
        n_tok += sum(lens)
        for i, t, n in zip(idx, texts, lens):
            rid = rows[i]["id"]
            answers[rid] = extract_answer(t)
            rec = {"id": rid, "sample": 0, "n_tokens": min(MAX_NEW_TOKENS, max(0, int(n))), "text": t}
            if rows[i].get("meta"):
                rec["meta"] = rows[i]["meta"]
            gens[rid] = rec
        b += len(idx)
        dt = max(1e-6, time.time() - t_gen)
        print(f"[gpu{k}] {b}/{len(order)} done, {dt:.0f}s, {n_tok / dt:.0f} tok/s, mean {n_tok / b:.0f} tok/puzzle")
    return n_tok


def solve(input_path, output_path=OUTPUT, base_model=None, adapter_dir=None):
    global BASE_MODEL, ADAPTER, OUTPUT
    if base_model is not None:
        BASE_MODEL = base_model
    if adapter_dir is not None:
        ADAPTER = adapter_dir
    output_csv = resolve_output_csv(output_path)
    OUTPUT = output_csv

    t0 = time.time()
    rows = load_rows(input_path)
    n_gpu = torch.cuda.device_count()
    reps = REPLICAS or max(1, n_gpu)
    models = [load_model(k % n_gpu if n_gpu else 0, base_model=BASE_MODEL, adapter_dir=ADAPTER) for k in range(reps)]
    print(f"{reps} model replica(s) on {n_gpu} GPU(s) loaded in {time.time() - t0:.0f}s; {len(rows)} puzzles")
    print(f"base_model={BASE_MODEL} | adapter_dir={ADAPTER} | input_path={input_path} | output={output_csv}")
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["question"]))
    answers, gens = {}, {}
    if rows:
        with ThreadPoolExecutor(reps) as ex:  # generate() releases the GIL inside CUDA kernels
            futs = [ex.submit(run_shard, k, *models[k], rows, order[k::reps], answers, gens, t0) for k in range(reps)]
            n_tok = sum(f.result() for f in futs)
    else:
        n_tok = 0

    out_dir = os.path.dirname(os.path.abspath(output_csv))
    os.makedirs(out_dir, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for r in rows:
            w.writerow([_clean_single_line(r["id"]), _clean_single_line(answers.get(r["id"], ""), max_len=64)])

    # One line per generation call: {id, sample, n_tokens, text[, meta]}.
    with open(os.path.join(out_dir, "generations.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            if r["id"] in gens:
                f.write(json.dumps(gens[r["id"]], ensure_ascii=False, default=str) + "\n")

    elapsed = round(time.time() - t0, 1)
    info = {
        "n_params": n_params(models[0][1]),
        "base_model": BASE_MODEL,
        "adapter": ADAPTER,
        "adapter_dir": ADAPTER,
        "input_path": input_path,
        "row_count": len(rows),
        "n_puzzles": len(rows),
        "n_answered": len(gens),
        "mean_generated_tokens": n_tok / max(1, len(rows)),
        "weight_sha256": weight_hashes(BASE_MODEL, ADAPTER),
        "replicas": reps,
        "gpus": [torch.cuda.get_device_name(k) for k in range(n_gpu)],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "wall_seconds": elapsed,
        "elapsed_s": elapsed,
    }
    with open(os.path.join(out_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    print(f"parameters: {info['n_params']:,} (limit 2,000,000,000)")
    print(f"wrote {output_csv}: {sum(1 for a in answers.values() if a)}/{len(rows)} non-empty answers, "
          f"mean {n_tok / max(1, len(rows)):.0f} generated tokens/puzzle, total {elapsed:.1f}s")
    return output_csv


def build_arg_parser():
    ap = argparse.ArgumentParser(description="Small Brain, Big Reasoning — offline inference script")
    ap.add_argument("--input", help="Input .jsonl/.json/.csv puzzle file")
    ap.add_argument("--output", help="Output predictions.csv path or directory")
    ap.add_argument("--output-dir", dest="output_dir", help="Alias for output directory")
    ap.add_argument("--weights-dir", help="Weights root containing base/ and optional adapter/")
    ap.add_argument("--base-model", help="Base model directory or Hugging Face repo ID")
    ap.add_argument("--adapter-dir", help="LoRA adapter directory (containing adapter_config.json)")
    ap.add_argument("--no-adapter", action="store_true", help="Run base model only without LoRA adapter")
    return ap


def main(argv=None):
    global BASE_MODEL, ADAPTER, OUTPUT
    ap = build_arg_parser()
    args, _ = ap.parse_known_args(argv)  # parse_known_args: also works inside Jupyter
    BASE_MODEL, ADAPTER, input_path, OUTPUT = resolve_config(args)
    print(solve(input_path, OUTPUT, base_model=BASE_MODEL, adapter_dir=ADAPTER))


if __name__ == "__main__":
    main()

"""Self-contained pure-PyTorch + PEFT GRPO / RLVR trainer starting from sft_v3 LoRA adapter.

Key design choices for RTX 5080 (16 GB VRAM, Windows, transformers 5.27.1, peft 0.22.0):
  - Single frozen base model in bf16 (~3.4 GB VRAM).
  - Dual LoRA adapters on the same base model:
      "default": trainable copy of sft_v3 LoRA (fp32 master weights, ~139 MB in bf16)
      "ref"    : frozen reference copy of sft_v3 LoRA for exact KL penalty (only +139 MB VRAM!)
  - Group-relative verifiable reward:
      +1.0 exact match (official evaluate.normalize_answer)
      +0.1 strict final-line ANSWER: <parseable> bonus (single line, <=64 chars)
      -0.5 empty answer / reasoning loop (>=4 repeated lines) / truncated at max_completion_len
  - Skips zero-variance groups (all rollouts identical reward) so backward compute focuses strictly
    on informative groups.
  - Saves standalone LoRA adapter to <out>/adapter/ (100% compatible with weights/base + solve.py)
    and full training curves/config/summary to <out>/logs/.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import platform
import random
import re
import sys
import time
from collections import Counter

import torch
import torch.nn.functional as F
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import extract_answer, normalize_answer  # noqa: E402

SYSTEM = (
    "You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
    "concisely. Finish with a final line of the form 'ANSWER: <answer>'."
)
STRICT_LAST_RE = re.compile(r"^ANSWER:\s*\S+.*$", re.IGNORECASE)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_prompt(tok, question: str) -> str:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def has_loop(text: str, repeats: int = 4) -> bool:
    lines = [ln.strip() for ln in (text or "").splitlines() if len(ln.strip()) >= 20]
    return bool(lines) and max(Counter(lines).values()) >= repeats


def compute_reward(
    text: str,
    n_tokens: int,
    gold: str,
    answer_type: str,
    max_comp_len: int,
    bad_penalty: float = 0.5,
    fmt_bonus: float = 0.1,
    empty_penalty: float | None = None,
    loop_penalty: float | None = None,
    trunc_penalty: float | None = None,
) -> tuple[float, dict]:
    raw_ans = extract_answer(text)
    pred_norm = normalize_answer(raw_ans, answer_type)
    gold_norm = normalize_answer(gold, answer_type)

    exact = float(pred_norm != "" and pred_norm == gold_norm)
    nonempty_lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    last_is_strict = bool(nonempty_lines) and bool(STRICT_LAST_RE.match(nonempty_lines[-1]))
    fmt_ok = float(
        last_is_strict
        and raw_ans.strip() != ""
        and "\n" not in raw_ans
        and len(raw_ans) <= 64
        and pred_norm != ""
    )
    looped = has_loop(text, repeats=4)
    truncated = n_tokens >= max_comp_len
    empty = raw_ans.strip() == ""

    if empty_penalty is None and loop_penalty is None and trunc_penalty is None:
        penalty = bad_penalty * float(empty or looped or truncated)
    else:
        penalty = (
            (empty_penalty if empty_penalty is not None else bad_penalty) * float(empty)
            + (loop_penalty if loop_penalty is not None else bad_penalty) * float(looped)
            + (trunc_penalty if trunc_penalty is not None else bad_penalty) * float(truncated)
        )

    reward = 1.0 * exact + fmt_bonus * fmt_ok - penalty
    return reward, {
        "exact": exact,
        "fmt": fmt_ok,
        "empty": float(empty),
        "looped": float(looped),
        "truncated": float(truncated),
        "n_tokens": n_tokens,
    }


class LoopStop(StoppingCriteria):
    def __init__(self, tok, prompt_len: int, every: int = 32, repeats: int = 4):
        self.tok, self.prompt_len, self.every, self.repeats = tok, prompt_len, every, repeats

    def __call__(self, input_ids, scores, **kwargs):
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        n = input_ids.shape[1] - self.prompt_len
        if n < 128 or n % self.every:
            return done
        for i, t in enumerate(self.tok.batch_decode(input_ids[:, self.prompt_len:], skip_special_tokens=True)):
            lines = [ln.strip() for ln in t.splitlines()[:-1] if len(ln.strip()) >= 20]
            if lines and max(Counter(lines).values()) >= self.repeats:
                done[i] = True
        return done


def completion_token_logps(model, input_ids: torch.Tensor, attn_mask: torch.Tensor, prompt_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token log-probabilities for completion tokens [prompt_len:] and their valid mask."""
    out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
    # logits[:, t] predicts input_ids[:, t+1]; slice before .float() to minimize VRAM
    shift_logits = out.logits[:, prompt_len - 1 : -1, :].float()
    shift_labels = input_ids[:, prompt_len:]
    shift_mask = attn_mask[:, prompt_len:].float()
    log_probs = F.log_softmax(shift_logits, dim=-1)
    tok_logps = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
    return tok_logps, shift_mask


@torch.no_grad()
def sample_group(tok, model, prompts: list[str], num_gen: int, max_comp_len: int, temperature: float, top_p: float):
    """Generate `num_gen` completions for each prompt in `prompts`."""
    expanded = [p for p in prompts for _ in range(num_gen)]
    enc = tok(expanded, return_tensors="pt", padding=True).to(model.device)
    prompt_len = enc["input_ids"].shape[1]
    stop = StoppingCriteriaList([LoopStop(tok, prompt_len, every=32, repeats=4)])
    gen = model.generate(
        **enc,
        max_new_tokens=max_comp_len,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        stopping_criteria=stop,
    )
    comp_ids = gen[:, prompt_len:]
    # Build accurate completion mask: keep tokens up to and including FIRST eos_token_id
    B, T = comp_ids.shape
    comp_mask = torch.ones((B, T), dtype=torch.long, device=gen.device)
    lengths = []
    texts = []
    for i in range(B):
        eos_pos = (comp_ids[i] == tok.eos_token_id).nonzero(as_tuple=True)[0]
        if len(eos_pos) > 0:
            first_end = int(eos_pos[0].item()) + 1  # include EOS token in policy gradient!
            if first_end < T:
                comp_mask[i, first_end:] = 0
            lengths.append(first_end)
            texts.append(tok.decode(comp_ids[i, :first_end], skip_special_tokens=True))
        else:
            pad_pos = (comp_ids[i] == tok.pad_token_id).nonzero(as_tuple=True)[0]
            # Handle case where eos == pad carefully (already handled above)
            valid = T if tok.pad_token_id == tok.eos_token_id or len(pad_pos) == 0 else int(pad_pos[0].item())
            if valid < T:
                comp_mask[i, valid:] = 0
            lengths.append(valid)
            texts.append(tok.decode(comp_ids[i, :valid], skip_special_tokens=True))
    full_mask = torch.cat([enc["attention_mask"], comp_mask], dim=1)
    return gen, full_mask, prompt_len, texts, lengths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="weights/base")
    ap.add_argument("--init-adapter", default="runs/adapter_backups/sft_v3_adapter")
    ap.add_argument("--prompts", default="data/train_v4_rl.jsonl")
    ap.add_argument("--out", default="runs/grpo_v4")
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--prompt-batch", type=int, default=2, help="prompts generated together per batch")
    ap.add_argument("--grad-accum-prompts", type=int, default=4, help="informative prompts per optimizer step")
    ap.add_argument("--max-prompts", type=int, default=240)
    ap.add_argument("--max-completion-len", type=int, default=640)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.02, help="KL penalty coefficient")
    ap.add_argument("--bad-penalty", type=float, default=0.5, help="penalty for empty, looped, or truncated rollout")
    ap.add_argument("--fmt-bonus", type=float, default=0.1, help="strict ANSWER: line format bonus")
    ap.add_argument("--empty-penalty", type=float, default=None, help="override penalty for empty answer")
    ap.add_argument("--loop-penalty", type=float, default=None, help="override penalty for looped rollout")
    ap.add_argument("--trunc-penalty", type=float, default=None, help="override penalty for truncated rollout")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=404)
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    t_start = time.time()

    logs_dir = os.path.join(args.out, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    adapter_out = os.path.join(args.out, "adapter")

    tok = AutoTokenizer.from_pretrained(args.base)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = [json.loads(l) for l in open(args.prompts, encoding="utf-8-sig") if l.strip()]
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.max_prompts]

    print(f"Loaded {len(rows)} RL prompts from {args.prompts}")
    print(f"Init adapter: {args.init_adapter} | G={args.num_generations} | max_comp={args.max_completion_len} | temp={args.temperature} | lr={args.lr} | beta={args.beta} | bad_pen={args.bad_penalty}")

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dtype_kw = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    base_model = AutoModelForCausalLM.from_pretrained(args.base, device_map={"": 0}, **{dtype_kw: torch.bfloat16})
    base_model.config.use_cache = False

    # Dual adapters on one frozen base: "default" (trainable) and "ref" (frozen sft_v3 KL anchor)
    model = PeftModel.from_pretrained(base_model, args.init_adapter, adapter_name="default", is_trainable=True)
    model.load_adapter(args.init_adapter, adapter_name="ref", is_trainable=False)
    model.set_adapter("default")
    # Ensure gradient checkpointing works with frozen base + trainable LoRA
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    for n, p in model.named_parameters():
        if p.requires_grad and "default" in n:
            p.data = p.data.float()
        elif "ref" in n:
            p.requires_grad_(False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_all = sum(p.numel() for p in model.parameters() if "ref" not in "")  # report single-adapter count below
    print(f"Trainable default-adapter params: {n_trainable:,}")

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))
    est_steps = max(1, (len(rows) * 3 // 4) // args.grad_accum_prompts)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=est_steps, eta_min=args.lr * 0.1)

    log_path = os.path.join(logs_dir, "log_history.jsonl")
    cfg = {
        "command": " ".join(sys.argv),
        "args": vars(args),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": __import__("peft").__version__,
        },
        "init_adapter_sha256": sha256_file(os.path.join(args.init_adapter, "adapter_model.safetensors")),
        "est_steps": est_steps,
    }
    json.dump(cfg, open(os.path.join(logs_dir, "train_config.json"), "w", encoding="utf-8"), indent=2)

    # Metrics accumulators
    hist = []
    agg = Counter()
    agg_sums = Counter()
    fam_exact = Counter()
    fam_total = Counter()
    accum_prompts = 0
    opt_steps = 0
    skipped_zero_var = 0
    seen_prompts = 0
    optimizer.zero_grad(set_to_none=True)

    log_f = open(log_path, "w", encoding="utf-8")

    p_idx = 0
    while p_idx < len(rows):
        batch_rows = rows[p_idx : p_idx + args.prompt_batch]
        p_idx += len(batch_rows)
        seen_prompts += len(batch_rows)

        prompts_txt = [build_prompt(tok, r["question"]) for r in batch_rows]
        model.eval()
        model.set_adapter("default")
        # Generate with KV cache enabled (temporarily) for speed
        base_model.config.use_cache = True
        try:
            gen_ids, full_mask, prompt_len, texts, lengths = sample_group(
                tok, model, prompts_txt, args.num_generations, args.max_completion_len, args.temperature, args.top_p
            )
        except Exception as exc:
            if "out of memory" in str(exc).lower():
                torch.cuda.empty_cache()
                print(f"[warn] OOM during generation at prompt {seen_prompts}; skipping batch")
                continue
            raise
        finally:
            base_model.config.use_cache = False

        G = args.num_generations
        for bi, r in enumerate(batch_rows):
            s = bi * G
            e = s + G
            g_texts = texts[s:e]
            g_lens = lengths[s:e]
            g_rewards = []
            for t, l in zip(g_texts, g_lens):
                rew, info = compute_reward(
                    t, l, r["answer"], r["answer_type"], args.max_completion_len,
                    bad_penalty=args.bad_penalty, fmt_bonus=args.fmt_bonus,
                    empty_penalty=args.empty_penalty, loop_penalty=args.loop_penalty, trunc_penalty=args.trunc_penalty,
                )
                g_rewards.append(rew)
                agg["rollouts"] += 1
                agg_sums["reward"] += rew
                agg_sums["exact"] += info["exact"]
                agg_sums["fmt"] += info["fmt"]
                agg_sums["empty"] += info["empty"]
                agg_sums["looped"] += info["looped"]
                agg_sums["truncated"] += info["truncated"]
                agg_sums["tokens"] += info["n_tokens"]
                fam_exact[r["family"]] += info["exact"]
                fam_total[r["family"]] += 1

            mean_r = sum(g_rewards) / G
            var_r = sum((x - mean_r) ** 2 for x in g_rewards) / G
            std_r = math.sqrt(var_r)
            if (max(g_rewards) - min(g_rewards)) < 1e-6:
                skipped_zero_var += 1
                continue

            advs = [(x - mean_r) / (std_r + 1e-4) for x in g_rewards]
            g_ids = gen_ids[s:e]
            g_mask = full_mask[s:e]

            # Compute frozen reference logprobs once for the whole group (no grad, cheap)
            model.eval()
            model.set_adapter("ref")
            with torch.no_grad():
                ref_logps_all, comp_mask_all = completion_token_logps(model, g_ids, g_mask, prompt_len)

            # Backward one rollout at a time (tiny VRAM peak, exact gradient!)
            model.train()
            model.set_adapter("default")
            denom_prompt = args.grad_accum_prompts * G
            group_kl = 0.0
            group_loss = 0.0
            try:
                for gi in range(G):
                    if abs(advs[gi]) < 1e-6:
                        continue
                    cur_logps, cur_mask = completion_token_logps(
                        model, g_ids[gi : gi + 1], g_mask[gi : gi + 1], prompt_len
                    )
                    ref_lp = ref_logps_all[gi : gi + 1]
                    n_valid = cur_mask.sum().clamp(min=1.0)
                    # Schulman k3 non-negative KL estimator, clamped for numerical safety
                    log_ratio = (ref_lp - cur_logps).clamp(-10.0, 10.0)
                    kl = torch.exp(log_ratio) - log_ratio - 1.0
                    # Policy gradient (1 update per rollout => ratio=1, exact REINFORCE/GRPO)
                    pg_loss = -advs[gi] * cur_logps
                    tok_loss = (pg_loss + args.beta * kl) * cur_mask
                    loss = tok_loss.sum() / (n_valid * denom_prompt)
                    loss.backward()

                    group_loss += float(loss.item() * denom_prompt)
                    group_kl += float((kl * cur_mask).sum().item() / n_valid.item())
            except Exception as exc:
                if "out of memory" in str(exc).lower():
                    torch.cuda.empty_cache()
                    print(f"[warn] OOM during backward at prompt {seen_prompts}; skipping group")
                    continue
                raise

            agg["informative_prompts"] += 1
            agg_sums["loss"] += group_loss / G
            agg_sums["kl"] += group_kl / G
            accum_prompts += 1

            if accum_prompts >= args.grad_accum_prompts:
                gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_prompts = 0
                opt_steps += 1
                agg_sums["grad_norm"] += gnorm

        # Periodic logging
        if seen_prompts % args.log_every == 0 or p_idx >= len(rows):
            n_roll = max(1, agg["rollouts"])
            n_inf = max(1, agg["informative_prompts"])
            dt = time.time() - t_start
            rec = {
                "prompts_seen": seen_prompts,
                "opt_steps": opt_steps,
                "skipped_zero_var": skipped_zero_var,
                "informative_prompts": agg["informative_prompts"],
                "reward_mean": round(agg_sums["reward"] / n_roll, 4),
                "exact_rate": round(agg_sums["exact"] / n_roll, 4),
                "fmt_rate": round(agg_sums["fmt"] / n_roll, 4),
                "empty_rate": round(agg_sums["empty"] / n_roll, 4),
                "loop_rate": round(agg_sums["looped"] / n_roll, 4),
                "trunc_rate": round(agg_sums["truncated"] / n_roll, 4),
                "mean_comp_tokens": round(agg_sums["tokens"] / n_roll, 1),
                "mean_kl": round(agg_sums["kl"] / n_inf, 5),
                "mean_loss": round(agg_sums["loss"] / n_inf, 5),
                "lr": round(scheduler.get_last_lr()[0], 8),
                "wall_s": round(dt, 1),
                "fam_exact": {f: round(fam_exact[f] / max(1, fam_total[f]), 3) for f in sorted(fam_total)},
            }
            hist.append(rec)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(
                f"[{seen_prompts:3d}/{len(rows)}] step={opt_steps:3d} inf={agg['informative_prompts']:3d} skip={skipped_zero_var:3d} "
                f"rew={rec['reward_mean']:+.3f} acc={rec['exact_rate']:.3f} fmt={rec['fmt_rate']:.3f} "
                f"emp={rec['empty_rate']:.3f} loop={rec['loop_rate']:.3f} trunc={rec['trunc_rate']:.3f} "
                f"tok={rec['mean_comp_tokens']:.0f} kl={rec['mean_kl']:.4f} dt={dt:.0f}s"
            )

    # Flush any leftover accumulated gradients
    if accum_prompts > 0:
        torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        opt_steps += 1

    log_f.close()

    # Save ONLY the trainable "default" adapter cleanly (standalone compatible with weights/base + solve.py)
    os.makedirs(adapter_out, exist_ok=True)
    model.set_adapter("default")
    # Save into temp dir without "ref" adapter metadata by saving only selected_adapters=["default"]
    model.save_pretrained(adapter_out, selected_adapters=["default"])
    tok.save_pretrained(adapter_out)
    # Note: peft with selected_adapters=["default"] writes directly to adapter_out when named "default"

    wall = time.time() - t_start
    weights_sha = {
        os.path.relpath(p, args.out): sha256_file(p)
        for p in sorted(glob.glob(os.path.join(args.out, "**", "*"), recursive=True))
        if p.endswith((".safetensors", ".bin", ".pt"))
    }
    n_roll = max(1, agg["rollouts"])
    summary = {
        "gpus": [torch.cuda.get_device_name(0)],
        "wall_seconds": round(wall, 1),
        "gpu_hours": round(wall / 3600, 3),
        "prompts_seen": seen_prompts,
        "informative_prompts": agg["informative_prompts"],
        "skipped_zero_var": skipped_zero_var,
        "global_steps": opt_steps,
        "final_reward_mean": round(agg_sums["reward"] / n_roll, 4),
        "final_exact_rate": round(agg_sums["exact"] / n_roll, 4),
        "final_fmt_rate": round(agg_sums["fmt"] / n_roll, 4),
        "final_empty_rate": round(agg_sums["empty"] / n_roll, 4),
        "final_loop_rate": round(agg_sums["looped"] / n_roll, 4),
        "final_trunc_rate": round(agg_sums["truncated"] / n_roll, 4),
        "mean_comp_tokens": round(agg_sums["tokens"] / n_roll, 1),
        "fam_exact": {f: round(fam_exact[f] / max(1, fam_total[f]), 3) for f in sorted(fam_total)},
        "weight_sha256": weights_sha,
    }
    json.dump(summary, open(os.path.join(logs_dir, "run_summary.json"), "w", encoding="utf-8"), indent=2)
    json.dump(summary, open(os.path.join(args.out, "train_metrics.json"), "w", encoding="utf-8"), indent=2)
    print("\nGRPO v4 complete:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

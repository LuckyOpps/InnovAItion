# 3-Minute Demo Script — Small Brain, Big Reasoning (`sft_v3`)

**Repo:** `LuckyOpps/InnovAItion` (commit `0ee9a35`) · **Model:** `Qwen/Qwen3-1.7B` + LoRA rank-32 (`sft_v3`)  
**Total target runtime:** `3:00`

---

## `0:00–0:30` · Problem & Hard Constraints

**On screen:** Title slide or `README.md` summary table.

> "In Innov-AI-tion's *Small Brain, Big Reasoning* challenge, we have to solve multi-step logic and aptitude puzzles completely offline with **at most 2.0 billion parameters**, a **1,024-token generation cap**, **120-minute runtime budget** for 1,000 puzzles, and zero external solvers or tools.
>
> We start from `Qwen/Qwen3-1.7B` — `1,720,574,976` merged parameters — on a single RTX 5080 (16 GB VRAM). Out of the box, zero-shot only scored **`0.4760`** on `dev200`, failing **76%** of blood-relation puzzles (`18/75`) because it blurted out 15-token guesses without reasoning — plus `4` empty answers from loops and truncation."

---

## `0:30–1:15` · Critical Bugs Caught & `v3` Recipe

**On screen:** `reports/ablation_table.md` and `reports/train_v3_mix_report.md`.

> "Three engineering findings drove almost all of our gain:
>
> 1. **Baseline audit:** Our original `out_sft` directory actually had `"adapter": null` and matched `out_zs` byte-for-byte — it hadn't loaded the adapter. We enforced automated `run_info.json` and SHA-256 assertions on every run.
> 2. **PyTorch `2.11` & `transformers 5.27.1` fixes:** In `solve.py`, CUDA OOM raised `torch.AcceleratorError`, bypassing `OutOfMemoryError` recovery. Fixing that and lowering `BATCH` from `48` → `24` killed KV-cache thrashing and sped up 1,000-puzzle inference from **`29.7` minutes down to `7.8` minutes**. In `train_sft.py`, using `train_sampling_strategy="group_by_length"` and `micro_bs=2` cut VRAM from `15.7` → `10.7 GiB` and doubled training speed from `1,358` → **`3,006 tok/s`**.
> 3. **Data balancing (`v2` → `v3`):** `v2` (8k rows, rank-16) boosted `dev200` to `0.8293`, but only gave 500 rows to the other 6 families, leaving full `dev.jsonl` at `0.5310` with `21` empty answers. For `v3` (rank-32, `alpha=64`, `wd=0.01`, `max_len=1280`), we scaled those 6 families **`4.0×–4.7×`** into a deduplicated, zero-leakage **`20,000`-row** mix — including **`1,000` verified synthetic 3–5 hop blood puzzles** with explicit generation tracking and **no leaked node names**."

---

## `1:15–2:00` · Live Terminal Demo

**Run live in PowerShell** (copy-paste ready):

```powershell
Set-Location "D:\starter kit\small_brain_big_reasoning_starter_kit"
$env:PYTHONUTF8="1"

# 1. Verify winning adapter is loaded, under 2B cap, and distinct from out_zs
Get-Content out_sft_v3_dev\run_info.json

# 2. Validate official submission format (1,000 puzzles)
.\.venv312\Scripts\python.exe validate.py out_sft_v3_dev\predictions.csv dev_inputs.jsonl out_sft_v3_dev\generations.jsonl

# 3. Side-by-side reasoning comparison (out_zs vs out_sft_v3_dev)
.\.venv312\Scripts\python.exe -c "
import json
zs = {r['id']: r for r in (json.loads(l) for l in open('out_zs/generations.jsonl', encoding='utf-8'))}
v3 = {r['id']: r for r in (json.loads(l) for l in open('out_sft_v3_dev/generations.jsonl', encoding='utf-8'))}
for pid in ['blood-2bab9c3a867e', 'arith-7d4dccdfc027']:
    print(f'=== {pid} ===')
    print(f'[ZERO-SHOT | {zs[pid][\"n_tokens\"]} tok]\n{zs[pid][\"text\"][-260:]}\n')
    print(f'[SFT_V3    | {v3[pid][\"n_tokens\"]} tok]\n{v3[pid][\"text\"]}\n')
"
```

**Expected verbatim talking points / side-by-side examples:**

1. **`blood-2bab9c3a867e`** *(diff 3 — "She is the wife of my son's father's father." Gold: `mother-in-law`)*
   - **Zero-shot (`19` tok — WRONG):** `"The woman being introduced is Isha's **grandfather**.  \nANSWER: grandfather"` *(wrong generation, wrong gender, skipped steps)*
   - **`sft_v3` (`85` tok — CORRECT):**
     > `Here "my" refers to Isha, who is female. Build the relation outwards from Isha.`  
     > `The father of Isha's son is Isha's husband.`  
     > `The father of Isha's husband is Isha's father-in-law.`  
     > `The woman being introduced is the wife of Isha's father-in-law, so the woman being introduced is Isha's mother-in-law.`  
     > `ANSWER: mother-in-law`

2. **`arith-7d4dccdfc027`** *(diff 3 — 21st innings score 85 raises batting average by 2. Gold: `45`)*
   - **Zero-shot (`640` tok — EMPTY / `loop_stopped`):** Derives `21x = 22x + 44 → x = -44`, prints `"This is not possible, so we must have made a mistake in the setup. Let's try a different approach."`, and loops until `LoopStop` kills it with no `ANSWER:`.
   - **`sft_v3` (`90` tok — CORRECT, `7×` shorter):**
     > `Let the average after 20 innings be x. Total then = 20x.`  
     > `After the 21st innings: 20x + 85 = 21(x + 2) = 21x + 42.`  
     > `So x = 85 - 42 = 43.`  
     > `New average = 43 + 2 = 45.`  
     > `ANSWER: 45`

*(Optional bonus mention if time permits: `blood-40b93925f9d1`, where zero-shot emitted `5` tokens — `"ANSWER: brother"` — and `sft_v3` walked through all 4 steps in `108` tokens to answer `"ANSWER: sister"`.)*

---

## `2:00–2:40` · Full 8-Family Results & Runtime

**On screen:** `reports/ablation_table.md`.

> "On `dev200`, `sft_v3` jumped from `0.4760` → `0.8293` (`v2`) → **`0.8520`**, with **`0` empty answers** and **`0/1,000` short `≤30`-token outputs**.
>
> On the full **1,000-puzzle `data/dev.jsonl`** across all 8 families, macro objective surged **`+0.1170`** over `v2` — from `0.5310` → **`0.6480`**:
> - `arith`: **`0.864`** (`+7.2%`) and `series`: **`0.864`** (`+24.0%`)
> - `blood`: **`0.808`** (`0` empty, `0` side swaps) and `direction`: **`0.776`** (`+13.6%`)
> - `calendar`: **`0.544`** (`+16.8%`, `0` truncations), `seating`: **`0.512`** (`+22.4%`), `coding`: **`0.480`** (`+16.0%`), `scheduling`: **`0.336`**
>
> Empty answers fell from `21` → **`8`** (truncations `8` → **`1`**), mean tokens dropped to **`168.8`**, and **actual end-to-end runtime was `466.8 s` (`7.8 minutes`)** — **15× under the 120-minute cap**."

---

## `2:40–3:00` · Takeaways & Reproducibility

**On screen:** `reports/sha256_manifest.md` and GitHub commit `0ee9a35`.

> "Our main remaining bottleneck is backtracking in 5-entity `scheduling` puzzles (`0.336`, `6/8` empty answers) — a clear next target for search-augmented SFT traces.
>
> Everything is reproducible and verified: merged params `1,720,574,976` (unmerged LoRA `1,755,440,128`), `validate.py` passing `VALID`, `58` files SHA-256 hashed in `reports/sha256_manifest.json`, active adapter hash `4b93b456...`, and all code, configs, reports, and training logs pushed cleanly to `LuckyOpps/InnovAItion`."

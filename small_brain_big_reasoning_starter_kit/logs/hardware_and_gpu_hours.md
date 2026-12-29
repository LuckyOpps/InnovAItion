# Hardware & GPU-Hour Summary (`grpo_v6` Winning Lineage)

- **GPU:** 1× `NVIDIA GeForce RTX 5080` (16 GB VRAM)
- **Software:** Python `3.12.10`, PyTorch `2.11.0+cu128`, `transformers 5.27.1`, `peft 0.22.0`, `accelerate 1.16.0`, `safetensors 0.8.0`
- **Environment flags:** `USE_HUB_KERNELS=0`, `DISABLE_KERNEL_MAPPING=1`, `PYTHONUTF8=1`, `HF_HUB_DISABLE_SYMLINKS_WARNING=1`
- **Merged parameter count:** `1,720,574,976` (limit `2,000,000,000`)

## Winning Model Lineage (`sft_v3 → grpo_v5 → grpo_v6`)

| Stage | Run Folder | Steps | Wall Seconds | GPU-Hours | Adapter SHA-256 |
|---|---|---:|---:|---:|---|
| Stage 1 (Balanced SFT, 20k rows) | `runs/sft_v3/` | `1,250` | `2,293.0` | `0.637` | `4b93b4562f839eb934d881774af6e5635095678fb1a3187d21befe35f3469fd2` |
| Stage 2 (RLVR / GRPO, 480 prompts) | `runs/grpo_v5/` | `132` | `4,458.2` | `1.238` | `19295ce1da220cc3b74d840cb2acd4805373584759fd5d738efa7b5fcfcda2bb` |
| **Stage 3 (3-split GRPO, 360 prompts)** | **`runs/grpo_v6/`** | **`102`** | **`3,059.0`** | **`0.850`** | **`2c7687aef956f1a11cd56e67cdf312fd369bdff81eeaefbb05303bd87714569c`** |
| **Total Winning Lineage** | — | — | **`9,810.2`** | **`2.725`** | Active at `weights/adapter/` |

## `grpo_v6` Final Training Metrics (from `run_summary.json`)

- `prompts_seen`: `360` (`203` informative, `157` skipped zero-variance)
- `final_reward_mean`: `0.6447`
- `final_exact_rate`: `0.5273`
- `final_fmt_rate`: `0.9718`
- `final_empty_rate`: `0.0125` | `final_loop_rate`: `0.0042` | `final_trunc_rate`: `0.0083`
- `mean_comp_tokens`: `150.1`

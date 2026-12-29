# Final Submission Packaging Guide & Checklist (`sft_v3`)

**Winning model:** `Qwen/Qwen3-1.7B` (`weights/base`) + LoRA rank-32 adapter `sft_v3` (`weights/adapter`)  
**GitHub repository:** `https://github.com/LuckyOpps/InnovAItion` (latest code/logs commit `0ee9a35`)  
**Do NOT commit** `weights/`, `*.safetensors`, `*.zip`, `.venv*/`, or `out_*/` to Git (enforced by `.gitignore`).

---

## 1. Local File Verification Checklist

All required artifacts were verified locally on `2026-12-29` before packaging:

| Status | Path | Size (bytes) | SHA-256 / Verification |
|---|---|---:|---|
| ✅ | `weights/adapter/adapter_model.safetensors` | 139,512,976 | `4b93b4562f839eb934d881774af6e5635095678fb1a3187d21befe35f3469fd2` |
| ✅ | `weights/adapter/adapter_config.json` | 1,242 | `c04a0252c1fd7ff907b98dd1b35501751fb94568f2d2d2ac60ac4955e2ece0e3` |
| ✅ | `weights/adapter/tokenizer.json` | 11,422,650 | `be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506` |
| ✅ | `weights/adapter/tokenizer_config.json` | 723 | `1f18fb516a5b9ec1286b09ef8df6cbe736ad8298c77d99953d85f182572b273e` |
| ✅ | `weights/adapter/chat_template.jinja` | 4,256 | `51fa65c79bb57f058dc7ef8734884bd325fe9d45bb03a61bfef59785d3bc2da9` |
| ✅ | `weights/adapter/README.md` | 5,178 | `27dd93d8cfa0d02807b64f4706db00806b8436c03eee590f5e6337880731c3c9` |
| ✅ | `out_sft_v3_dev/predictions.csv` | 28,013 | `2319daedee3aa95d006a442a3b1c55f660ebf786eda4c0ad82248399fd233c9b` (`VALID`) |
| ✅ | `out_sft_v3_dev/generations.jsonl` | 579,139 | `83f5a2cf4f2a93d76660c1a9d096b218710dddf0823d200d9e99b0c1c3e2162e` |
| ✅ | `out_sft_v3_dev/run_info.json` | 727 | `0867b5389e29fae3cc44f6b6bf2c722499843236d947400c8bf9319d4a571cd6` |
| ✅ | `reports/sha256_manifest.json` | 16,779 | 58 files hashed (incl. base shards & active adapter) |
| ✅ | `runs/sft_v3/logs/run_summary.json` | 290 | `f52f8a42712186da8c1ba5b447b56e03b4057a0a767ba5397ac7f07ef60f410e` |
| ✅ | `runs/sft_v3/logs/train_config.json` | 4,376 | `60eec2d6e458f9e09ca2ade47d89f056d8e9b8aa1451ac717683621084a4ab4c` |
| ✅ | `runs/sft_v3/logs/log_history.jsonl` | 6,846 | `67880f090abe08001cef39a8fd52dfb5b88b140425479ee425681cf27e09c98f` |
| ✅ | `solve.py` | 11,090 | UTF-8 safe, PyTorch 2.11 OOM fix, `BATCH=24`, offline |

**Base model reference hashes (do NOT modify or re-zip unless requested by organisers):**
- `weights/base/model-00001-of-00002.safetensors`: `169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5`
- `weights/base/model-00002-of-00002.safetensors`: `912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9`

**Compliance snapshot:**
- Merged params: `1,720,574,976` (limit `2,000,000,000`) · Unmerged LoRA rank-32: `1,755,440,128`
- `dev200`: `0.8520` (`0` empty, `VALID`) · Full `data/dev.jsonl`: `0.6480` (`8` empty, `7.8 min`, `VALID`)

---

## 2. Package Adapter & Submission Bundle (Windows PowerShell)

Create archives in a sibling staging folder (`D:\submission_pkg\`) so you **never touch `weights/base`** and **never pollute the Git repo**:

```powershell
$Root = "D:\starter kit\small_brain_big_reasoning_starter_kit"
$Pkg  = "D:\submission_pkg"
New-Item -ItemType Directory -Force -Path $Pkg | Out-Null

# 1. Zip ONLY the winning LoRA adapter (~156 MB uncompressed; base stays untouched)
Compress-Archive -Path "$Root\weights\adapter" `
  -DestinationPath "$Pkg\sft_v3_adapter.zip" -Force

# 2. Zip inference script, dev validation outputs, training logs, and SHA-256 manifest
$Stage = "$Pkg\submission_meta"
Remove-Item -Recurse -Force $Stage -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path "$Stage\logs", "$Stage\out_dev", "$Stage\reports" | Out-Null

Copy-Item "$Root\solve.py" "$Stage\"
Copy-Item "$Root\out_sft_v3_dev\predictions.csv","$Root\out_sft_v3_dev\generations.jsonl","$Root\out_sft_v3_dev\run_info.json" "$Stage\out_dev\"
Copy-Item "$Root\runs\sft_v3\logs\*" "$Stage\logs\"
Copy-Item "$Root\reports\sha256_manifest.json","$Root\reports\sha256_manifest.md","$Root\reports\final_report.md","$Root\reports\ablation_table.md" "$Stage\reports\"

Compress-Archive -Path "$Stage\*" -DestinationPath "$Pkg\sft_v3_submission_meta.zip" -Force

# 3. Record SHA-256 hashes of the archives for the submission form
Get-FileHash "$Pkg\sft_v3_adapter.zip","$Pkg\sft_v3_submission_meta.zip" -Algorithm SHA256
```

---

## 3. Uploading Weights (Hugging Face or Kaggle Dataset)

Choose the host listed on the official submission form; upload **`weights/adapter/` only** and reference `Qwen/Qwen3-1.7B` for `weights/base/` (matching the base SHA-256 hashes above):

**Option A — Hugging Face (recommended for clean reproducibility):**
```powershell
# Run once after `huggingface-cli login`
.\.venv312\Scripts\python.exe -c "
from huggingface_hub import HfApi
api = HfApi()
repo_id = 'YOUR-HF-USERNAME/qwen3-1.7b-sbbr-sft-v3-adapter'
api.create_repo(repo_id=repo_id, repo_type='model', private=True, exist_ok=True)
api.upload_folder(
    folder_path=r'D:\starter kit\small_brain_big_reasoning_starter_kit\weights\adapter',
    repo_id=repo_id,
    repo_type='model',
    commit_message='Upload winning sft_v3 LoRA adapter (dev.jsonl 0.6480)',
)
print('Uploaded to', repo_id)
"
```

**Option B — Kaggle Dataset (if using Kaggle offline runtime):**
```powershell
# Create dataset-metadata.json inside D:\submission_pkg\kaggle_adapter\ with:
#   {"title": "qwen3-1.7b-sbbr-sft-v3-adapter", "id": "YOUR-KAGGLE-USER/qwen3-1.7b-sbbr-sft-v3-adapter", "licenses": [{"name": "other"}]}
Copy-Item -Recurse "D:\starter kit\small_brain_big_reasoning_starter_kit\weights\adapter\*" "D:\submission_pkg\kaggle_adapter\"
kaggle datasets create -p "D:\submission_pkg\kaggle_adapter" --dir-mode zip
```

---

## 4. Final Pre-Submit Sanity Checks

1. **Form hashes match:** Paste `adapter_model.safetensors` (`4b93b4562f839eb934d881774af6e5635095678fb1a3187d21befe35f3469fd2`) and both `weights/base/*.safetensors` hashes from `reports/sha256_manifest.json`.
2. **Offline script check:** Confirm the organisers' exact command reproduces cleanly on the target layout (`weights/base/` + `weights/adapter/`):
   ```powershell
   python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
   ```
3. **Git cleanliness check:** Run `git status` — confirm no `.safetensors`, `weights/`, `.venv*/`, or `out_*/` files are tracked or staged.
4. **PDF export & video:** Export `reports/final_report.md` to PDF (verify ~4 pages with tables intact) and record the 3-minute demo following `reports/demo_script_3min.md`.
5. **Re-run check (if testing on `dev_unlabeled.jsonl`):** Note `data/dev_unlabeled.jsonl` (`u00000`–`u00999`) is a separate unlabeled set; run `solve.py` + `validate.py` against it only if the submission portal asks for `dev_unlabeled` outputs specifically.

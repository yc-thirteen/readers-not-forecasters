#!/usr/bin/env bash
# ModernBERT holdings models on the laptop GPU (tenk/PREREG.md amendment 5). Run inside WSL2 Ubuntu, in the unpacked
# folder:  bash run_tenk_finetune.sh     Rerunnable: finished steps are skipped. Output: tenk_finetune_results.zip
set -euo pipefail
cd "$(dirname "$0")"; W="$PWD"
REPO=answerdotai/ModernBERT-base; REV=8949b909ec900327062f0ebf497f51aef5e6f0c8
export HF_HOME="$W/hf"
echo "== 1. GPU"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "== 2. Python environment"
export PATH="$HOME/.local/bin:$PATH"
if [ -f "$HOME/kev/.venv/bin/activate" ]; then
  source "$HOME/kev/.venv/bin/activate"; echo "reusing ~/kev/.venv"
else
  command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
  [ -d .venv ] || uv venv --python 3.12 .venv
  source .venv/bin/activate
  uv pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu128
  uv pip install "transformers==5.22.2" "numpy>=2.5.3" pandas pyarrow huggingface_hub accelerate
fi
python -c "import pyarrow" 2>/dev/null || uv pip install pyarrow
python -c "import torch, transformers; assert torch.cuda.is_available(); print('torch', torch.__version__, '| transformers', transformers.__version__)"
echo "== 3. ModernBERT-base, pinned"
MODEL=$(python -c "from huggingface_hub import snapshot_download as s; print(s('$REPO', revision='$REV', allow_patterns=['*.json','model.safetensors']))" | tail -1)
echo "$MODEL"
echo "== 4. Embeddings and fine-tuning (several hours)"
python tenk_finetune.py --data tenk_finetune_data.parquet --subsets subsets.json --model "$MODEL" --out outputs 2>&1 | tee -a finetune_log.txt
echo "== 5. Results zip"
pip freeze > outputs/pip_freeze.txt 2>/dev/null || true
python - <<'PY'
import glob, os, zipfile
with zipfile.ZipFile("tenk_finetune_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob("outputs/*") + ["finetune_log.txt", "FIXES.md"]:
        if os.path.exists(f): z.write(f, os.path.basename(f))
print("wrote tenk_finetune_results.zip")
PY

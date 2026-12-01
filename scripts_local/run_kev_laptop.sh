#!/usr/bin/env bash
# Retrain Kev-4B with the 10 November recipe on a 12 GB laptop GPU (bf16 backbone), calibrate, score April and May-Oct.
# Run inside WSL2 Ubuntu, in the folder where kev_laptop.zip was unpacked:   bash run_kev_laptop.sh
# Safe to rerun: finished steps are skipped. Output: kev_laptop_results.zip in this folder.
set -euo pipefail
cd "$(dirname "$0")"; W="$PWD"
BASE=Qwen/Qwen3.5-4B-Base; BASE_REV=1001bb4d826a52d1f399e183466143f4da7b741b
INIT_REPO=jaredpalmer/kev-4b; INIT_REV=6cfce5c2fa4b4bd64026336ab649c5ca78857d52
CKPT="$W/kev4b_ckpt"; BENCH="$W/kev4b_bench_val"; OUT="$W/outputs"; mkdir -p "$OUT"
export HF_HOME="$W/hf"

echo "== 1. GPU"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "== 2. Python 3.12 environment (uv), torch 2.8 for CUDA 12.8, Kev"
if ! command -v uv >/dev/null 2>&1; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi
export PATH="$HOME/.local/bin:$PATH"
[ -d .venv ] || uv venv --python 3.12 .venv
source .venv/bin/activate
python -c "import torch" 2>/dev/null || uv pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu128
uv pip install -q "transformers==5.22.2" "peft==0.21.2" "numpy>=2.5.3" "scikit-learn>=1.9.1" accelerate datasets pydantic pandas huggingface_hub
[ -d kev ] || python -c "import zipfile; zipfile.ZipFile('kev_repo.zip').extractall('.')"
uv pip install -q --no-deps -e kev
python - <<'PY'
import torch
assert torch.cuda.is_available(), "PyTorch cannot see the GPU: update the NVIDIA Windows driver, then run again"
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16); (x @ x).sum().item()
print("torch", torch.__version__, "|", torch.cuda.get_device_name(0), "| bf16 OK |",
      round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), "GB")
PY

echo "== 3. Pinned models (about 10 GB download, once)"
INIT=$(python -c "
from huggingface_hub import snapshot_download as s
s('$BASE', revision='$BASE_REV'); print(s('$INIT_REPO', revision='$INIT_REV'))" | tail -1)
echo "start point: $INIT"

ARGS=(--data kev_data/train.jsonl --base "$BASE" --base_revision "$BASE_REV" --init_from "$INIT" --epochs 2 --lr 2e-5
      --batch 1 --accum 8 --dtype bf16 --weights_dtype bf16 --checkpointing 1 --device cuda --seed 0)
if [ ! -f "$CKPT/head.pt" ]; then
  echo "== 4a. Memory test: 20 steps (deleted afterwards)"
  python -m kev.train "${ARGS[@]}" --max_steps 20 --out "$W/kev_smoke" 2>&1 | tee smoke_log.txt
  rm -rf "$W/kev_smoke"
  echo "== 4b. Training: 2 epochs on 7,409 headlines (several hours; keep the laptop plugged in and awake)"
  python -m kev.train "${ARGS[@]}" --out "$CKPT" 2>&1 | tee train_log.txt
fi

echo "== 5. Calibration on validation (1,781 headlines)"
if [ ! -f "$BENCH/calibration.json" ]; then
  python -m kev.benchmark --run "$CKPT" --data kev_data/val.jsonl --out "$BENCH" --device cuda
  python -m kev.calibrate --rows "$BENCH/rows.json"
fi
python -c "import json; c=json.load(open('$BENCH/calibration.json')); print('workload temperature', c['workload_temperature'], c.get('fold_temperatures'))"

echo "== 6. Scoring April (1,726) and May-October (20,705)"
for pair in "kev4b_april_test:april_test_headlines.csv" "kev4b_may_oct:may_oct_headlines.csv"; do
  name=${pair%%:*}; csv=${pair#*:}
  [ -f "$OUT/$name.csv" ] || python kev_score.py --ckpt "$CKPT" --calib "$BENCH/calibration.json" --headlines "$csv" --out "$OUT/$name.csv"
done

echo "== 7. Results zip"
pip freeze > "$OUT/pip_freeze.txt" 2>/dev/null || uv pip freeze > "$OUT/pip_freeze.txt"
python - <<'PY'
import glob, os, zipfile, pandas as pd
for f in sorted(glob.glob("outputs/*.csv")):
    p = pd.read_csv(f)[["p_up", "p_flat", "p_down"]]
    print(os.path.basename(f), len(p), "rows | mean", p.mean().round(3).to_dict(), "| largest", round(p.max(1).max(), 3))
with zipfile.ZipFile("kev_laptop_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob("outputs/*") + ["kev4b_bench_val/calibration.json", "train_log.txt", "smoke_log.txt"]:
        if os.path.exists(f): z.write(f, os.path.basename(f))
print("wrote kev_laptop_results.zip")
PY

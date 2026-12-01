"""Stage 3: score headlines with Kev-4B (fine-tuned on our train split, calibrated on val).

Run from inside /mnt/workspace/kev-env (NOT the main environment):

    source /mnt/workspace/kev-env/bin/activate
    python -m models.kev --split val
    python -m models.kev --split test --final

Expects:
  - the fine-tuned checkpoint at /mnt/workspace/kev4b_ckpt (set by kev.train)
  - a fitted temperature at /mnt/workspace/kev4b_bench_val/calibration.json
    (workload-fit temperature from kev.calibrate; falls back to the checkpoint's own)

Writes predictions/<split>/kev4b.parquet via common.predictions.save, and times
200 single-headline forward passes on val with common.latency.measure.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Kev is only installed in /mnt/workspace/kev-env; this file must be run from there.
from kev.checkpoint import LoadOptions
from kev.predictors import LocalPredictor
from kev.suite import CONTEXT

from common import config, data, latency, predictions

CKPT = Path("/mnt/workspace/kev4b_ckpt")
BENCH_DIR = Path("/mnt/workspace/kev4b_bench_val")
KEV_DATA = Path("/mnt/workspace/kev_data")

CRITERIA = {
    "up":   "rises over the next hour",
    "flat": "moves very little",
    "down": "falls over the next hour",
}
INSTR = "Will Bitcoin go up, go down, or stay flat over the next hour?"


def make_record(headline, seed):
    """Same shape as scripts_local.build_kev_data.one_record (shuffled criteria).

    LocalPredictor.__call__ runs through materialize(), which reads `label` and `src`
    even when scoring. The label is unused for inference (only for loss during training),
    so a placeholder "up" is fine.
    """
    rng = random.Random(seed)
    keys = list(CRITERIA)
    rng.shuffle(keys)
    criteria = {k: CRITERIA[k] for k in keys}
    return {
        "state": headline,
        "questions": {
            "direction": {
                "type": "choice",
                "instructions": INSTR,
                "criteria": criteria,
                "label": "up",
                "src": "btc_1h",
            }
        },
    }


def fitted_temperature():
    """Prefer the workload temperature from kev.calibrate; else the checkpoint's own."""
    calib = BENCH_DIR / "calibration.json"
    if calib.exists():
        r = json.loads(calib.read_text())
        # kev.calibrate reports the fitted temperature at top level; folds separately.
        if "workload_temperature" in r:
            return float(r["workload_temperature"])
    return None  # LocalPredictor uses the checkpoint's own (head.temperature)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=list(config.SPLITS), default="val")
    ap.add_argument("--final", action="store_true", help="required to score test")
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        ap.error("--split test requires --final (see PROTOCOL.md)")

    T = fitted_temperature()
    opts = LoadOptions(temperature=T) if T is not None else LoadOptions()
    print(f"loading {CKPT} with temperature={opts.temperature}", flush=True)
    predictor = LocalPredictor(str(CKPT), device="cuda", opts=opts, context=CONTEXT)
    T_actual = predictor.temperature
    print(f"  loaded, T={T_actual}, GPU={torch.cuda.get_device_name(0)}", flush=True)

    df = data.load(args.split).reset_index(drop=True)
    rows = []
    t0 = time.perf_counter()
    for i, r in df.iterrows():
        rec = make_record(r[config.TEXT_COL], seed=i)
        out = predictor(rec)
        probs = out["probabilities"]["direction"]
        rows.append({"id": r["id"],
                     "p_up": probs["up"], "p_flat": probs["flat"], "p_down": probs["down"]})
        if (i + 1) % 200 == 0:
            r_ = (time.perf_counter() - t0) / (i + 1)
            print(f"  {args.split} {i + 1}/{len(df)}  ({r_ * 1000:.1f} ms/row)", flush=True)
    out_df = pd.DataFrame(rows)
    out_df["latency_ms"] = np.nan

    # Latency: 200 single-headline forward passes on val, after 10 warm-up.
    timed_ms = None
    if args.split == "val":
        print("timing 200 one-headline forward passes on val...", flush=True)
        vt = df[config.TEXT_COL].astype(str).tolist()
        def predict_one(t):
            rec = make_record(t, seed=0)
            return predictor(rec)["probabilities"]["direction"]
        timed_ms = latency.measure(predict_one, vt[: config.LATENCY_WARMUP + config.LATENCY_N])
        print(f"  latency median={np.median(timed_ms):.1f}ms "
              f"p25={np.percentile(timed_ms, 25):.1f} p75={np.percentile(timed_ms, 75):.1f}",
              flush=True)
        out_df.loc[out_df.index[config.LATENCY_WARMUP : config.LATENCY_WARMUP + len(timed_ms)],
                   "latency_ms"] = timed_ms

    info = {
        "checkpoint": str(CKPT),
        "temperature": T_actual,
        "device": "cuda",
        "gpu": torch.cuda.get_device_name(0),
        "kev_env": "/mnt/workspace/kev-env",
        "base_model": "Qwen/Qwen3.5-4B-Base",
        "base_revision": config.MODELS["qwen3.5-4b-base"][1],
        "init_from": "jaredpalmer/kev-4b@" + config.MODELS["kev-4b"][1],
    }
    path = predictions.save(out_df, "kev4b", args.split, info=info)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()

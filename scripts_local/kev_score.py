"""Score headlines with a trained Kev checkpoint (used by colab/kev_retrain_colab.ipynb).

Same question, criteria and per-row option shuffle (seed = row number) as models/kev.py, which scored the original
Kev-4B on 2026-11-10. The temperature is the workload temperature that kev.calibrate fitted on validation.

    python kev_score.py --ckpt CKPT --calib calibration.json --headlines april_test_headlines.csv --out kev_april.csv
"""
import argparse, json, random, time
from pathlib import Path

import pandas as pd
import torch
from kev.checkpoint import LoadOptions
from kev.predictors import LocalPredictor
from kev.suite import CONTEXT

CRITERIA = {"up": "rises over the next hour", "flat": "moves very little", "down": "falls over the next hour"}
INSTR = "Will Bitcoin go up, go down, or stay flat over the next hour?"


def record(headline, seed):
    keys = list(CRITERIA); random.Random(seed).shuffle(keys)
    return {"state": headline, "questions": {"direction": {
        "type": "choice", "instructions": INSTR, "criteria": {k: CRITERIA[k] for k in keys},
        "label": "up", "src": "btc_1h"}}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--headlines", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    T = float(json.loads(Path(a.calib).read_text())["workload_temperature"])
    pred = LocalPredictor(a.ckpt, device="cuda", opts=LoadOptions(temperature=T), context=CONTEXT)
    print(f"checkpoint {a.ckpt}, temperature {pred.temperature}, GPU {torch.cuda.get_device_name(0)}", flush=True)
    df = pd.read_csv(a.headlines).reset_index(drop=True)
    rows, t0 = [], time.perf_counter()
    for i, r in df.iterrows():
        p = pred(record(r["headline"], seed=i))["probabilities"]["direction"]
        rows.append({"id": r["id"], "p_up": p["up"], "p_flat": p["flat"], "p_down": p["down"]})
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(df)} ({(time.perf_counter() - t0) / (i + 1) * 1000:.1f} ms/row)", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    Path(a.out).with_suffix(".json").write_text(json.dumps({
        "checkpoint": a.ckpt, "temperature": float(pred.temperature), "gpu": torch.cuda.get_device_name(0),
        "rows": len(rows), "torch": torch.__version__, "created": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
    print(f"wrote {a.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()

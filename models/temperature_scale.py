"""Temperature-scaled versions of the zero-shot generative models.

    python -m models.temperature_scale            # fit T on train, write val predictions
    python -m models.temperature_scale --final    # also write test predictions with the same T

For each model p_T(k) is proportional to p(k)^(1/T). T is chosen on the TRAIN split, which these models
never learned from (they are zero-shot), so fitting there and scoring on val is out of sample.
T > 1 softens overconfident probabilities; argmax answers do not change (ties aside).
Writes predictions/<split>/<model>_tscaled.parquet; latency is copied from the original (scaling
costs nothing). embed_logit_mimic is left out because its train predictions are in-sample.
"""
import argparse

import numpy as np
import pandas as pd

from common import config, data, predictions

MODELS = ["claude_sonnet5", "qwen_generative", "qwen_next_token"]
GRID = np.exp(np.linspace(np.log(0.25), np.log(1000), 500))
EPS = config.LOGLOSS_EPS


def scale(P, T):
    L = np.log(np.clip(P, EPS, 1)) / T
    L -= L.max(1, keepdims=True)
    Q = np.exp(L)
    return Q / Q.sum(1, keepdims=True)


def nll(P, y):
    return float(-np.log(np.clip(P[np.arange(len(y)), y], EPS, 1)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    idx = {c: i for i, c in enumerate(config.CLASSES)}
    cols = list(config.PROB_COLS)
    y_tr = data.load("train").set_index("id")[config.TARGET].map(idx)
    for name in MODELS:
        tr = pd.read_parquet(config.PRED_DIR / "train" / f"{name}.parquet").set_index("id").loc[y_tr.index]
        P = tr[cols].to_numpy(float)
        losses = [nll(scale(P, T), y_tr.to_numpy()) for T in GRID]
        T = float(GRID[int(np.argmin(losses))])
        at_edge = T in (GRID[0], GRID[-1])
        print(f"{name}: T = {T:.2f}{' (grid edge)' if at_edge else ''} | train log loss {nll(P, y_tr.to_numpy()):.4f} -> {min(losses):.4f}")
        for split in (["val", "test"] if args.final else ["val"]):
            src = pd.read_parquet(config.PRED_DIR / split / f"{name}.parquet")
            out = src[["id"]].copy()
            out[cols] = scale(src[cols].to_numpy(float), T)
            out["latency_ms"] = src["latency_ms"]
            path = predictions.save(out, f"{name}_tscaled", split,
                                    info={"source_model": name, "temperature": T, "fit_on": "train",
                                          "rule": "p ~ p^(1/T), T minimising train log loss on a 500-point log grid 0.25..1000"})
            print(f"  wrote {path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()

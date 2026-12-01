"""The prediction file every model writes, and the rules for filling it.

One file per model and split: predictions/<split>/<model>.parquet with columns

    id          headline id, exactly the ids of the split (data/splits/<split>_ids.txt)
    split       train / val / test
    p_up, p_flat, p_down   probabilities, each in [0, 1], summing to 1
    pred        the predicted class, must be the argmax of the probabilities
    latency_ms  time to produce this prediction for one headline (NaN if not timed)
    model       model name, same as the file name
    parse_ok    False if a generative answer could not be parsed (optional column)

A sidecar <model>.json records how the file was made (checkpoint, package versions, git commit).
"""
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata

import numpy as np
import pandas as pd

from . import config, data

COLUMNS = ["id", "split", *config.PROB_COLS, "pred", "latency_ms", "model"]


def from_confidence(answer, confidence, fallback):
    """Turn a generative answer like ("up", 0.8) into three probabilities.

    The chosen class gets the stated confidence, floored at 1/3 so it stays the top class,
    and the other two share the rest equally. A stated 1.0 is kept as 1.0: overconfidence is
    what log loss should punish. If the answer is not one of the classes or the confidence is
    missing, the fallback probabilities (the training base rates) are returned and parse_ok is False.
    """
    try:
        c = float(confidence)
        ok = answer in config.CLASSES and 0 <= c <= 1
    except (TypeError, ValueError):
        ok = False
    if not ok:
        return dict(zip(config.PROB_COLS, fallback)), False
    c = max(c, 1 / 3)
    p = {f"p_{k}": (c if k == answer else (1 - c) / 2) for k in config.CLASSES}
    return p, True


def validate(df, split):
    missing = [c for c in COLUMNS if c not in df.columns]
    assert not missing, f"missing columns {missing}"
    assert (df["split"] == split).all(), "split column does not match"
    ids = data.split_ids(split)
    assert df["id"].is_unique and set(df["id"]) == set(ids), \
        f"ids must be exactly the {len(ids)} {split} ids (got {df['id'].nunique()} unique)"
    P = df[list(config.PROB_COLS)].to_numpy(float)
    assert np.isfinite(P).all() and (P >= 0).all() and (P <= 1).all(), "probabilities outside [0, 1]"
    assert np.allclose(P.sum(1), 1, atol=1e-6), "probabilities do not sum to 1"
    top = P.max(1, keepdims=True)
    unique_top = (np.isclose(P, top, atol=1e-12).sum(1) == 1)
    argmax = np.array(config.CLASSES)[P.argmax(1)]
    bad = unique_top & (df["pred"].to_numpy() != argmax)
    assert not bad.any(), f"{bad.sum()} rows where pred is not the argmax"
    assert df["pred"].isin(config.CLASSES).all(), "pred must be one of " + str(config.CLASSES)
    lat = df["latency_ms"].to_numpy(float)
    assert (np.isnan(lat) | (lat >= 0)).all(), "negative latency"
    assert df["model"].nunique() == 1, "one model per file"


def _versions():
    out = {"python": platform.python_version()}
    for pkg in ("numpy", "pandas", "scikit-learn", "torch", "transformers", "peft", "kev"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def save(df, model, split, info=None):
    """Validate and write predictions/<split>/<model>.parquet plus a .json sidecar."""
    df = df.copy()
    df["model"], df["split"] = model, split
    if "pred" not in df:
        df["pred"] = np.array(config.CLASSES)[df[list(config.PROB_COLS)].to_numpy().argmax(1)]
    validate(df, split)
    out = config.PRED_DIR / split
    out.mkdir(parents=True, exist_ok=True)
    cols = COLUMNS + [c for c in ("parse_ok",) if c in df]
    df[cols].sort_values("id").to_parquet(out / f"{model}.parquet", index=False)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.ROOT,
                                capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    side = {"model": model, "split": split, "rows": len(df), "data_version": config.DATA_VERSION,
            "target": config.TARGET, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": commit, "versions": _versions(), **(info or {})}
    (out / f"{model}.json").write_text(json.dumps(side, indent=2, default=str))
    return out / f"{model}.parquet"


def load_all(split):
    files = sorted((config.PRED_DIR / split).glob("*.parquet"))
    return {f.stem: pd.read_parquet(f) for f in files}

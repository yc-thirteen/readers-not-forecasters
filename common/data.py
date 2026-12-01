"""Load the frozen data and check it is the agreed version."""
import hashlib
import json

import numpy as np
import pandas as pd

from . import config

# Columns that define the data version. Floats are rounded to 10 significant digits before
# hashing so tiny platform differences in log() cannot change the hash.
HASH_COLS = ["id", "headline", "ingested_at", "entry_time", "split", "embargo", "news_type", "score",
             "ret_15m", "ret_1h", "ret_4h", "label_15m", "label_1h", "label_4h",
             "ret_pre_15m", "ret_pre_1h", "ret_since_published", "vol_pre_1h"]


def content_hash(df):
    d = df[HASH_COLS].sort_values("id").reset_index(drop=True).copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda x: "" if np.isnan(x) else f"{x:.10g}")
        else:
            d[c] = d[c].astype(str)
    blob = d.to_csv(index=False).encode()
    return hashlib.sha256(blob).hexdigest()


def split_ids(split):
    return (config.SPLITS_DIR / f"{split}_ids.txt").read_text().split()


def check_version(df=None):
    """Raise if the local table differs from the frozen version."""
    want = json.loads(config.DATA_VERSION_FILE.read_text())
    df = pd.read_parquet(config.DATA) if df is None else df
    got = content_hash(df)
    if want["version"] != config.DATA_VERSION or got != want["content_sha256"]:
        raise RuntimeError(f"data mismatch: expected {want['version']} {want['content_sha256'][:12]}, "
                           f"got {got[:12]}. Rebuild with scripts/build_dataset.py or talk to your partner.")
    return want


def load(split=None, check=True):
    """BTC, non-embargo rows of one split (or all splits), in ingested_at order."""
    df = pd.read_parquet(config.DATA)
    if check:
        check_version(df)
    df = df[df["is_btc"] & ~df["embargo"]]
    if split is not None:
        ids = set(split_ids(split))
        df = df[df["id"].isin(ids)]
        assert len(df) == len(ids), f"{split}: {len(df)} rows found, {len(ids)} expected"
    return df.sort_values(["ingested_at", "id"]).reset_index(drop=True)

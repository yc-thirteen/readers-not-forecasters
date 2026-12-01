"""Freeze the data version, or check a local build against it.

    python -m scripts.freeze_data --check    # anyone, after building: confirms you have data v1
    python -m scripts.freeze_data --write    # only when both agree to a new data version
"""
import argparse
import json

import pandas as pd

from common import config, data

ap = argparse.ArgumentParser()
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--check", action="store_true")
g.add_argument("--write", action="store_true")
args = ap.parse_args()

df = pd.read_parquet(config.DATA)
use = df[df["is_btc"] & ~df["embargo"]]

if args.write:
    config.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for s in config.SPLITS:
        ids = sorted(use.loc[use["split"] == s, "id"])
        (config.SPLITS_DIR / f"{s}_ids.txt").write_text("\n".join(ids) + "\n")
    info = {
        "version": config.DATA_VERSION,
        "content_sha256": data.content_hash(df),
        "rows_total": len(df),
        "rows_btc_non_embargo": {s: int((use["split"] == s).sum()) for s in config.SPLITS},
        "built_by": "scripts/build_dataset.py",
        "note": "content hash over data.HASH_COLS, floats rounded to 10 significant digits",
    }
    config.DATA_VERSION_FILE.write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
else:
    info = data.check_version(df)
    for s in config.SPLITS:
        ids = set(data.split_ids(s))
        got = set(use.loc[use["split"] == s, "id"])
        assert ids == got, f"{s} ids differ from data/splits/{s}_ids.txt"
    print(f"OK: data {info['version']} ({info['content_sha256'][:12]}), split ids match "
          + ", ".join(f"{s} {n}" for s, n in info["rows_btc_non_embargo"].items()))

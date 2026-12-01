"""The original seven-question Jev request (models/jev.py, unchanged) on the May-October BTC headlines.

    python -m ext_btc.jev_ext --key-file K
Cache: llm_outputs/jev_raw/ext.jsonl (same record format as the train/val/test caches).
"""
import argparse
import concurrent.futures as cf
import json

import pandas as pd

from ext_btc.build import PATH
from models.jev import QUESTIONS_SHA, RAW, Client, load_key, MODEL_ID

CACHE = RAW / "ext.jsonl"


def read():
    if not CACHE.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, CACHE.read_text().splitlines()) if r["questions_sha"] == QUESTIONS_SHA}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-file")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    client = Client(load_key(a.key_file))
    d = pd.read_parquet(PATH)
    done = read()
    todo = d[~d["id"].isin(done)]
    print(f"ext: {len(done)} cached, {len(todo)} to call")
    RAW.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "a") as f, cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(client.ask, h): i for i, h in zip(todo["id"], todo["headline"])}
        for n, fut in enumerate(cf.as_completed(futs), 1):
            f.write(json.dumps({"id": futs[fut], "questions_sha": QUESTIONS_SHA, "request_model": MODEL_ID,
                                "response": fut.result()}) + "\n")
            if n % 2000 == 0:
                f.flush(); print(f"  {n}/{len(todo)}")
    print(f"ext: {len(read())} cached")


if __name__ == "__main__":
    main()

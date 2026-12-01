"""Build Kev training/val JSONL files from data.load(split).

One JSON object per line. Each is a labelled System-One request: one `direction`
Choice question over up / flat / down, with the headline as the state. The three
option descriptions are order-randomised per example (deterministic from `seed`
plus the headline id).

    python -m scripts_local.build_kev_data --out /mnt/workspace/kev_data
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from common import config, data

CRITERIA = {
    "up":   "rises over the next hour",
    "flat": "moves very little",
    "down": "falls over the next hour",
}
INSTR = "Will Bitcoin go up, go down, or stay flat over the next hour?"


def one_record(rid, headline, label, seed):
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
                "label": label,
            }
        },
    }


def build_split(split, out_path, seed=0):
    df = data.load(split)
    with open(out_path, "w") as f:
        for i, row in df.reset_index(drop=True).iterrows():
            rec = one_record(row["id"], row[config.TEXT_COL], row[config.TARGET], seed + i)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{split}: wrote {len(df)} records to {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/workspace/kev_data")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val"):
        build_split(split, out / f"{split}.jsonl", seed=args.seed)

    # Show 5 training examples
    print("\n--- 5 train examples (option order is randomised per row) ---")
    with open(out / "train.jsonl") as f:
        for _ in range(5):
            r = json.loads(f.readline())
            print(json.dumps(r, indent=2, ensure_ascii=False))
            print()


if __name__ == "__main__":
    main()

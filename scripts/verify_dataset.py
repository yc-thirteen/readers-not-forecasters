"""Independent check of data/processed/headlines_btc_returns.parquet.

Recomputes entry prices and returns for a random sample of headlines straight from the raw
Binance CSVs (csv + datetime, no pandas time logic), and checks for look-ahead.
    python -I scripts/verify_dataset.py <Final_Project dir>
"""
import csv
import io
import math
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1]).resolve()
opens = {}
for z in sorted((ROOT / "data" / "raw" / "binance").glob("BTCUSDT-1m-*.zip")):
    with zipfile.ZipFile(z) as f:
        for row in csv.reader(io.TextIOWrapper(f.open(f.namelist()[0]))):
            us = int(row[0])
            sec = us / 1e6 if us > 1e15 else us / 1e3
            opens[datetime.fromtimestamp(sec, tz=timezone.utc)] = float(row[1])

h = pd.read_parquet(ROOT / "data" / "processed" / "headlines_btc_returns.parquet")
bad = 0
for _, r in h.sample(500, random_state=0).iterrows():
    ing = r["ingested_at"].to_pydatetime()
    entry = ing.replace(second=0, microsecond=0)
    if entry < ing:
        entry += timedelta(minutes=1)
    p0 = opens[entry]
    exp = {
        "entry_price": p0,
        "ret_15m": math.log(opens[entry + timedelta(minutes=15)] / p0),
        "ret_1h": math.log(opens[entry + timedelta(hours=1)] / p0),
        "ret_4h": math.log(opens[entry + timedelta(hours=4)] / p0),
        "ret_pre_1h": math.log(p0 / opens[entry - timedelta(hours=1)]),
    }
    if r["entry_time"].to_pydatetime() != entry:
        bad += 1
    for k, v in exp.items():
        if abs(r[k] - v) > 1e-12:
            bad += 1
print("sample mismatches:", bad)

lead = (h["entry_time"] - h["ingested_at"]).dt.total_seconds()
print("look-ahead: entry before ingestion:", int((lead < 0).sum()), "| entry more than 60s after:",
      int((lead >= 60).sum()))
print("labels consistent with sign of return:",
      bool(((h["label_1h"] == "up") <= (h["ret_1h"] > 0)).all()
           and ((h["label_1h"] == "down") <= (h["ret_1h"] < 0)).all()))
b = h[h["is_btc"]]
print("BTC rows by split:", b.groupby(["split", "embargo"]).size().to_dict())
print("split boundaries:", b.groupby("split")["ingested_at"].agg(["min", "max"]).to_dict("index"))

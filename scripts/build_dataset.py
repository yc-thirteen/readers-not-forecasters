"""Build the project dataset: katelabs headlines + Binance 1-minute BTCUSDT prices.

Run from anywhere:
    python -I scripts/build_dataset.py <Final_Project dir>

Inputs (downloaded once, see data/README.md):
    data/raw/huggingface/headlines_2026-02_2026-04.parquet
    data/raw/huggingface/prices_1h.parquet
    data/raw/binance/BTCUSDT-1m-2026-0{1..5}.zip

Outputs in data/processed/:
    btc_1m.parquet                    minute bars, UTC, open_time index
    headlines_btc_returns.parquet     all 25,407 headlines with BTC returns, split, labels
    btc_headlines.csv                 the BTC-tagged subset, same columns
    metadata.json                     thresholds, counts, sources
    data_checks.md                    every check run and its result
"""
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]).resolve()
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

HORIZONS = {"15m": 15, "1h": 60, "4h": 240}      # forward label horizons, minutes
PRE = {"15m": 15, "1h": 60}                      # pre-news momentum windows, minutes
VAL_START = pd.Timestamp("2026-04-01", tz="UTC")
TEST_START = pd.Timestamp("2026-04-16", tz="UTC")
EMBARGO = pd.Timedelta(minutes=max(HORIZONS.values()))
FLAT_QUANTILE = 1 / 3                            # share of training headlines labelled flat

checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))


# ---------------------------------------------------------------- Binance minute bars
cols = ["open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]
frames = []
for z in sorted((RAW / "binance").glob("BTCUSDT-1m-*.zip")):
    with zipfile.ZipFile(z) as f:
        frames.append(pd.read_csv(f.open(f.namelist()[0]), header=None, names=cols))
k = pd.concat(frames, ignore_index=True)
# Binance spot files switched from milliseconds to microseconds on 2025-01-01
unit = "us" if k["open_time"].iloc[0] > 1e15 else "ms"
k["open_time"] = pd.to_datetime(k["open_time"], unit=unit, utc=True)
k = k.drop(columns=["close_time", "ignore"]).sort_values("open_time")
check("binance: no duplicate minutes", not k["open_time"].duplicated().any())
k = k.drop_duplicates("open_time").set_index("open_time")
full = pd.date_range(k.index[0], k.index[-1], freq="1min")
missing = full.difference(k.index)
check("binance: minute grid complete", len(missing) == 0,
      f"{len(k):,} bars {k.index[0]} to {k.index[-1]}, {len(missing)} missing minutes")
check("binance: prices positive and high>=low",
      (k[["open", "high", "low", "close"]] > 0).all().all() and (k["high"] >= k["low"]).all())
k.to_parquet(OUT / "btc_1m.parquet")

# Price at an instant t = open of the minute bar starting at t.
open_px = k["open"].reindex(full)


def px(times):
    return open_px.reindex(pd.DatetimeIndex(times)).to_numpy()


# Cross-check against the dataset's own hourly closes (ts = end of the hourly bar).
p1h = pd.read_parquet(RAW / "huggingface" / "prices_1h.parquet")
b1h = p1h[p1h["symbol"] == "BTCUSDT"].copy()
b1h["binance_close"] = k["close"].reindex(pd.DatetimeIndex(b1h["ts"]) - pd.Timedelta(minutes=1)).to_numpy()
diff = (b1h["binance_close"] - b1h["close"]).abs()
check("cross-check: katelabs 1h close == Binance 1m close at bar end",
      diff.max() < 0.01 and b1h["binance_close"].notna().all(),
      f"{len(b1h):,} hourly bars, max abs diff {diff.max():.6f}, "
      f"{(diff < 0.01).mean():.2%} exact")

# ---------------------------------------------------------------- headlines
h = pd.read_parquet(RAW / "huggingface" / "headlines_2026-02_2026-04.parquet")
check("headlines: 25,407 rows, unique ids", len(h) == 25407 and h["id"].is_unique, f"{len(h):,} rows")
check("headlines: timestamps are UTC",
      str(h["ingested_at"].dt.tz) == "UTC" and str(h["published_at"].dt.tz) == "UTC")
h["coins"] = h["coins"].apply(list)
h["lag_min"] = (h["ingested_at"] - h["published_at"]).dt.total_seconds() / 60
# One CryptoSlate row has published_at after ingested_at (outlet re-stamped the story).
# Entry uses ingested_at so returns are unaffected; only ret_since_published is blanked.
check("headlines: ingested_at before published_at in at most 1 row", (h["lag_min"] < 0).sum() <= 1,
      f"{(h['lag_min'] < 0).sum()} negative lags; median lag {h['lag_min'].median():.1f} min, "
      f"p90 {h['lag_min'].quantile(.9):.1f}, max {h['lag_min'].max():.0f}")
check("headlines: no empty text", h["headline"].str.strip().str.len().gt(0).all())
h["is_btc"] = h["coins"].apply(lambda c: "BTC" in c)
h["btc_only"] = h["coins"].apply(lambda c: c == ["BTC"])

# Same story syndicated across outlets: normalise text and group.
norm = h["headline"].str.lower().str.replace(r"[^a-z0-9 ]", " ", regex=True)
norm = norm.str.replace(r"\s+", " ", regex=True).str.strip()
h["dup_group"] = norm.groupby(norm).ngroup()
h["dup_count"] = h.groupby("dup_group")["id"].transform("size")
h["dup_first"] = ~h.sort_values("ingested_at").duplicated("dup_group").reindex(h.index)

# ---------------------------------------------------------------- returns
# Entry: open of the first full minute at or after ingested_at (when a trader sees the news).
h["entry_time"] = h["ingested_at"].dt.ceil("1min")
p0 = px(h["entry_time"])
h["entry_price"] = p0
for name, m in HORIZONS.items():
    h[f"ret_{name}"] = np.log(px(h["entry_time"] + pd.Timedelta(minutes=m)) / p0)
for name, m in PRE.items():
    h[f"ret_pre_{name}"] = np.log(p0 / px(h["entry_time"] - pd.Timedelta(minutes=m)))
# Move between publication and ingestion: what the market did before we could see the story.
h["ret_since_published"] = np.log(p0 / px(h["published_at"].dt.ceil("1min")))
h.loc[h["lag_min"] < 0, "ret_since_published"] = np.nan
# Realised volatility of 1-minute log returns over the hour before entry.
r1 = np.log(open_px).diff()
vol = r1.rolling(60).std()
h["vol_pre_1h"] = vol.reindex(pd.DatetimeIndex(h["entry_time"])).to_numpy()

ret_cols = [c for c in h.columns if c.startswith("ret_") and c != "ret_since_published"]
ret_cols += ["entry_price", "vol_pre_1h"]
check("returns: no missing values", h[ret_cols].notna().all().all(),
      f"{int(h[ret_cols].isna().sum().sum())} missing")

# ---------------------------------------------------------------- split and embargo
t = h["ingested_at"]
h["split"] = np.select([t < VAL_START, t < TEST_START], ["train", "val"], "test")
emb = ((t >= VAL_START - EMBARGO) & (t < VAL_START)) | ((t >= TEST_START - EMBARGO) & (t < TEST_START))
h["embargo"] = emb.to_numpy()
# Last test label must be observable
check("split: every 4h label ends before the price data ends",
      (h["entry_time"] + pd.Timedelta(minutes=240)).max() < k.index[-1])

# ---------------------------------------------------------------- 3-class labels
# Default (label_*): flat = |z| < k, where z = return / (vol_pre_1h * sqrt(minutes)) uses only
# volatility known at entry, and k is set on training-period BTC headlines. BTC 1-minute
# volatility fell from 8.5bp in Feb-Mar to about 5bp in April, so a fixed threshold
# (label_*_fixed) labels half of the test period flat; the scaled one keeps classes stable.
fit = h["is_btc"] & (h["split"] == "train") & ~h["embargo"]
thresholds, fixed = {}, {}
for name, m in HORIZONS.items():
    r = h[f"ret_{name}"]
    z = r / (h["vol_pre_1h"] * np.sqrt(m))
    thresholds[name] = kz = float(z[fit].abs().quantile(FLAT_QUANTILE))
    fixed[name] = th = float(r[fit].abs().quantile(FLAT_QUANTILE))
    h[f"label_{name}"] = np.select([z > kz, z < -kz], ["up", "down"], "flat")
    h[f"label_{name}_fixed"] = np.select([r > th, r < -th], ["up", "down"], "flat")

# ---------------------------------------------------------------- save
order = ["id", "published_at", "ingested_at", "lag_min", "source", "domain", "url", "headline",
         "coins", "n_coins", "is_btc", "btc_only", "news_type", "score",
         "dup_group", "dup_count", "dup_first", "split", "embargo", "entry_time", "entry_price"]
order += [f"ret_{n}" for n in HORIZONS] + [f"label_{n}" for n in HORIZONS]
order += [f"label_{n}_fixed" for n in HORIZONS]
order += [f"ret_pre_{n}" for n in PRE] + ["ret_since_published", "vol_pre_1h"]
h = h[order].sort_values("ingested_at").reset_index(drop=True)
h.to_parquet(OUT / "headlines_btc_returns.parquet", index=False)
btc = h[h["is_btc"]].copy()
btc.assign(coins=btc["coins"].str.join("|")).to_csv(OUT / "btc_headlines.csv", index=False)

use = btc[~btc["embargo"]]
counts = use.groupby("split").size().reindex(["train", "val", "test"]).to_dict()
labels = {n: (use.groupby("split")[f"label_{n}"].value_counts(normalize=True).round(3)
              .unstack().reindex(["train", "val", "test"]).to_dict("index")) for n in HORIZONS}
meta = {
    "sources": {
        "headlines": "huggingface.co/datasets/katelabs/crypto-news-scored @ "
                     + (RAW / "huggingface" / "REVISION.txt").read_text().strip(),
        "prices": "data.binance.vision spot monthly klines BTCUSDT 1m, 2026-01..2026-05 (checksums verified)",
    },
    "price_convention": "price at time t = open of the 1m bar starting at t; returns are log returns",
    "entry": "first full minute at or after ingested_at",
    "splits": {"train": "< 2026-04-01", "val": "2026-04-01 to 2026-04-15", "test": "2026-04-16 to 2026-04-30"},
    "embargo": "headlines ingested in the 4h before 2026-04-01 and before 2026-04-16 are flagged embargo=True",
    "label_rule": "label_*: flat if |ret / (vol_pre_1h*sqrt(minutes))| < k; "
                  "label_*_fixed: flat if |ret| < threshold; k and threshold are the "
                  f"{FLAT_QUANTILE:.3f} quantile on non-embargo training BTC headlines",
    "flat_k_vol_scaled": thresholds,
    "flat_threshold_fixed_abs_log_return": fixed,
    "btc_headlines_non_embargo": counts,
    "btc_label_shares": labels,
    "n_headlines": len(h), "n_btc": int(h["is_btc"].sum()), "n_embargo_btc": int(btc["embargo"].sum()),
    "btc_reactive_share": round(float((btc["news_type"] == "reactive").mean()), 4),
    "btc_duplicate_rows": int((~btc["dup_first"]).sum()),
}
(OUT / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))

with open(OUT / "data_checks.md", "w") as f:
    f.write("# Data checks\n\n")
    for name, ok, detail in checks:
        f.write(f"- {'PASS' if ok else 'FAIL'}: {name}" + (f" ({detail})" if detail else "") + "\n")
print(json.dumps(meta, indent=2, default=str))

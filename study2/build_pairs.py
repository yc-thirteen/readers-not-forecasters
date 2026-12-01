"""Build the coin-headline pairs, the Q2/Q3 labels and the information levels (plan Sections 5 and 8).

    bash scripts/download_study2.sh      # Binance 1-minute spot prices for the 36 coins
    python -m study2.build_pairs

Conventions (as in the first study): entry = first full minute at or after ingested_at; price = open of the 1-minute
bar (if a minute has no bar, the last open at most 5 minutes earlier); raw prices, no adjustment.
  Q3 label: price at entry  >  price 24 hours before entry   (strictly)
  Q2 label: price 24h after entry  >  price at entry          (strictly)
Splits by ingested_at: train 1 Feb - 31 Mar, val 1 - 15 Apr, test 16 - 30 Apr. Pairs whose entry minute falls in the
24 hours before 1 April or before 16 April are dropped (24-hour purge). Pairs without a full 24-hour price window on
either side are dropped for both questions. Writes data/processed/study2_pairs.parquet, study2_prices_1m.parquet and
results/study2/data_coverage.md.
"""
import zipfile

import numpy as np
import pandas as pd

from study2 import config as C
from study2.inforule import classify


def minute_opens(coin):
    frames = []
    for z in sorted(C.BINANCE.glob(f"{coin}USDT-1m-2026-*.zip")):
        with zipfile.ZipFile(z) as f:
            frames.append(pd.read_csv(f.open(f.namelist()[0]), header=None, usecols=[0, 1], names=["t", "open"]))
    if not frames:
        return None
    k = pd.concat(frames)
    k = k[pd.to_numeric(k["t"], errors="coerce").notna()]
    t = k["t"].astype("int64")
    k["t"] = pd.to_datetime(np.where(t > 1e15, t // 1000, t), unit="ms", utc=True)   # spot files switched to microseconds
    return k.drop_duplicates("t").set_index("t")["open"].astype(float).sort_index()


def price_at(series, times):
    """Open at each time, or the last open within 5 minutes before it; NaN otherwise."""
    idx = series.index
    pos = idx.searchsorted(times, side="right") - 1
    ok = pos >= 0
    out = np.full(len(times), np.nan)
    p = np.clip(pos, 0, len(idx) - 1)
    gap = (times - idx[p]).total_seconds()
    good = ok & (gap >= 0) & (gap <= 300)
    out[good] = series.to_numpy()[p[good]]
    return out


def main(ext=False):
    """ext=False: the frozen February-April build. ext=True: the academic file, February-October (addendum 1)."""
    lines = []
    src, pairs_out, prices_out, out_dir = ((C.EXT_HEADLINES, C.EXT_PAIRS, C.EXT_PRICES, C.EXT_OUT) if ext
                                           else (C.RAW_HEADLINES, C.PAIRS, C.PRICES, C.OUT))
    h = pd.read_parquet(src)
    h["ingested_at"] = pd.to_datetime(h["ingested_at"], utc=True)
    if ext:
        h = h[h["ingested_at"] < C.EXT_END].copy()
        h["coins"] = h["coins"].fillna("").str.split("|")
    p = h[["id", "ingested_at", "headline", "coins", "news_type", "score", "n_coins"]].explode("coins")
    p = p.dropna(subset=["coins"])
    p["coin"] = p["coins"].str.lstrip("$")
    p = p[p["coin"].isin(C.COINS)].drop(columns="coins").drop_duplicates(["id", "coin"])
    lines.append(f"Coin-headline pairs in the 36-coin universe: {len(p):,} from {p['id'].nunique():,} headlines.")

    p["entry_time"] = p["ingested_at"].dt.ceil("1min")
    p["split"] = np.where(p["ingested_at"] < C.VAL_START, "train", np.where(p["ingested_at"] < C.TEST_START, "val",
                          np.where(p["ingested_at"] < C.EXT_START, "test", "ext")))
    purge = (((p["entry_time"] >= C.VAL_START - C.PURGE) & (p["entry_time"] < C.VAL_START)) |
             ((p["entry_time"] >= C.TEST_START - C.PURGE) & (p["entry_time"] < C.TEST_START)))
    lines.append(f"Purged (entry in the 24h before 1 or 16 April): {int(purge.sum()):,} pairs.")
    p = p[~purge].copy()

    prices, missing = {}, []
    for c in C.COINS:
        s = minute_opens(c)
        if s is None:
            missing.append(c)
            continue
        prices[c] = s
    if missing:
        lines.append(f"No Binance price files at all for: {', '.join(missing)}.")
    rows = []
    for c, g in p.groupby("coin"):
        if c not in prices:
            continue
        s = prices[c]
        e = pd.DatetimeIndex(g["entry_time"])
        g = g.copy()
        g["p_entry"] = price_at(s, e)
        g["p_before"] = price_at(s, e - C.HORIZON)
        g["p_after"] = price_at(s, e + C.HORIZON)
        g["p_before_7d"] = price_at(s, e - pd.Timedelta(days=7))
        rows.append(g)
    p2 = pd.concat(rows)
    full = p2[["p_entry", "p_before", "p_after"]].notna().all(axis=1)
    lines.append(f"Dropped for an incomplete 24-hour price window on either side: {int((~full).sum()):,} pairs.")
    p2 = p2[full].copy()
    p2["y_q3"] = (p2["p_entry"] > p2["p_before"]).astype(int)
    p2["y_q2"] = (p2["p_after"] > p2["p_entry"]).astype(int)
    p2["ret_pre_24h"] = np.log(p2["p_entry"] / p2["p_before"])
    p2["ret_post_24h"] = np.log(p2["p_after"] / p2["p_entry"])
    p2["ret_pre_7d"] = np.log(p2["p_entry"] / p2["p_before_7d"])
    p2["tie_q3"] = p2["p_entry"] == p2["p_before"]
    p2["tie_q2"] = p2["p_after"] == p2["p_entry"]
    lev = p2["headline"].map(classify)
    p2["info_level"] = lev.str[0]
    p2["stated_direction"] = lev.str[1]
    p2["pair_id"] = p2["id"].astype(str) + "_" + p2["coin"]
    p2["day"] = p2["entry_time"].dt.floor("D")
    p2 = p2.sort_values(["entry_time", "pair_id"]).reset_index(drop=True)
    cols = ["pair_id", "id", "coin", "ingested_at", "entry_time", "day", "split", "headline", "news_type", "score",
            "n_coins", "info_level", "stated_direction", "p_entry", "p_before", "p_after", "ret_pre_24h",
            "ret_post_24h", "ret_pre_7d", "y_q2", "y_q3", "tie_q2", "tie_q3"]
    p2[cols].to_parquet(pairs_out, index=False)
    pd.concat({c: s for c, s in prices.items()}, names=["coin", "t"]).rename("open").reset_index().to_parquet(prices_out, index=False)

    lines.append(f"Final sample: {len(p2):,} pairs from {p2['id'].nunique():,} headlines, {p2['coin'].nunique()} coins.")
    by = p2.groupby("split").agg(pairs=("pair_id", "size"), headlines=("id", "nunique"), days=("day", "nunique"),
                                 q2_yes=("y_q2", "mean"), q3_yes=("y_q3", "mean"), ties_q2=("tie_q2", "mean"),
                                 ties_q3=("tie_q3", "mean")).reindex(["train", "val", "test", "ext"]).dropna(how="all")
    lev = pd.crosstab(p2["split"], p2["info_level"], normalize="index").reindex(["train", "val", "test", "ext"]).dropna(how="all")
    cov = p2.groupby("coin").agg(pairs=("pair_id", "size"), first=("entry_time", "min"),
                                 test_pairs=("split", lambda s: int((s == "test").sum()))).sort_values("pairs", ascending=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = ["# Study 2 data coverage" + (" (extension, academic file)" if ext else ""), "", *[f"- {l}" for l in lines], "", "## By split", "", "```", by.round(3).to_string(), "```",
          "", "## Information level (keyword rule), share of pairs", "", "```", lev.round(3).to_string(), "```",
          "", "## By coin", "", "```", cov.to_string(), "```"]
    (out_dir / "data_coverage.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:12])); print(by.round(3).to_string()); print(lev.round(3).to_string())


if __name__ == "__main__":
    import sys
    main(ext="--ext" in sys.argv)

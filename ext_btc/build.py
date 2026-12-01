"""BTC headlines for May-October 2026 (katelabs academic file), labelled with the frozen data-v1 rules.

    python -m ext_btc.build

Same conventions as scripts/build_dataset.py: BTC-tagged headlines; entry = first full minute at or after
ingested_at; price = open of the 1-minute bar (exact minute); log returns; vol_pre_1h = std of 1-minute log returns
over the 60 minutes before entry; labels with the FROZEN flat thresholds k from data v1 (fitted on February-March
training headlines; data/processed/metadata.json), not refitted. Split = "ext"; no embargo (nothing is fitted here).
Also ret_pre_24h for the belief analysis. Writes data/processed/ext_btc.parquet and results/ext_btc/data_checks.md.
"""
import json
import zipfile

import numpy as np
import pandas as pd

from common import config
from study2 import config as C2

OUT = config.RESULTS_DIR / "ext_btc"
PATH = config.ROOT / "data" / "processed" / "ext_btc.parquet"
HORIZONS = {"15m": 15, "1h": 60, "4h": 240}
PRE = {"15m": 15, "1h": 60}


def btc_minutes():
    frames = []
    for z in sorted(C2.BINANCE.glob("BTCUSDT-1m-2026-*.zip")):
        with zipfile.ZipFile(z) as f:
            frames.append(pd.read_csv(f.open(f.namelist()[0]), header=None, usecols=[0, 1], names=["t", "open"]))
    k = pd.concat(frames)
    t = k["t"].astype("int64")
    k["t"] = pd.to_datetime(np.where(t > 1e15, t // 1000, t), unit="ms", utc=True)
    s = k.drop_duplicates("t").set_index("t")["open"].astype(float).sort_index()
    return s.reindex(pd.date_range(s.index[0], s.index[-1], freq="1min"))


def main():
    meta = json.loads((config.ROOT / "data" / "processed" / "metadata.json").read_text())
    kz = meta["flat_k_vol_scaled"]
    h = pd.read_parquet(C2.EXT_HEADLINES)
    for c in ("published_at", "ingested_at"):
        h[c] = pd.to_datetime(h[c], utc=True)
    h = h[(h["ingested_at"] >= C2.EXT_START) & (h["ingested_at"] < C2.EXT_END)].copy()
    h["coins"] = h["coins"].fillna("").str.split("|")
    h = h[h["coins"].apply(lambda c: "BTC" in c)].copy()
    px = btc_minutes()
    f = lambda times: px.reindex(pd.DatetimeIndex(times)).to_numpy()
    h["entry_time"] = h["ingested_at"].dt.ceil("1min")
    p0 = f(h["entry_time"])
    h["entry_price"] = p0
    for n, m in HORIZONS.items():
        h[f"ret_{n}"] = np.log(f(h["entry_time"] + pd.Timedelta(minutes=m)) / p0)
    for n, m in PRE.items():
        h[f"ret_pre_{n}"] = np.log(p0 / f(h["entry_time"] - pd.Timedelta(minutes=m)))
    h["ret_pre_24h"] = np.log(p0 / f(h["entry_time"] - pd.Timedelta(hours=24)))
    vol = np.log(px).diff().rolling(60).std()
    h["vol_pre_1h"] = vol.reindex(pd.DatetimeIndex(h["entry_time"])).to_numpy()
    for n, m in HORIZONS.items():
        z = h[f"ret_{n}"] / (h["vol_pre_1h"] * np.sqrt(m))
        h[f"label_{n}"] = np.select([z > kz[n], z < -kz[n]], ["up", "down"], "flat")
    h["split"], h["embargo"], h["is_btc"] = "ext", False, True
    need = [f"ret_{n}" for n in HORIZONS] + ["ret_pre_15m", "ret_pre_1h", "vol_pre_1h"]
    ok = h[need].notna().all(axis=1)
    dropped = int((~ok).sum())
    h = h[ok].sort_values(["ingested_at", "id"]).reset_index(drop=True)
    cols = ["id", "published_at", "ingested_at", "source", "domain", "headline", "coins", "n_coins", "news_type",
            "score", "split", "embargo", "is_btc", "entry_time", "entry_price", *[f"ret_{n}" for n in HORIZONS],
            *[f"label_{n}" for n in HORIZONS], "ret_pre_15m", "ret_pre_1h", "ret_pre_24h", "vol_pre_1h"]
    h["coins"] = h["coins"].str.join("|")
    h[cols].to_parquet(PATH, index=False)
    OUT.mkdir(parents=True, exist_ok=True)
    sh = h["label_1h"].value_counts(normalize=True).round(3).to_dict()
    lines = [f"- BTC headlines ingested 1 May - 31 Oct 2026: {len(h):,} (dropped {dropped} without a full price window)",
             f"- days: {h['entry_time'].dt.floor('D').nunique()}",
             f"- label_1h shares with the frozen k = {kz['1h']:.4f}: {sh}",
             f"- median vol_pre_1h: {h['vol_pre_1h'].median() * 1e4:.2f} bp per minute (train Feb-Mar was about 8.5)",
             f"- reactive share: {(h['news_type'] == 'reactive').mean():.3f}"]
    (OUT / "data_checks.md").write_text("# May-October BTC data\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

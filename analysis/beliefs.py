"""Generated beliefs, following Bybee's "The Ghost in the Machine". Exploratory: added after the joint test run.

    bash scripts/download_benchmarks.sh      # once: funding rates, long/short ratios, Fear & Greed
    python -m analysis.beliefs

Zero-shot models (Claude, the two Qwen readouts, Jev) and the vendor's tone score never learned from any of our
headlines, so all 89 days (train + val + test) are out of sample for them and are used here. Models trained on our
data (Kev, the copy of Claude, the logit on Jev's answers) are shown on val + test only (30 days).

1. Headline level. Correlation of each model's signal (p_up - p_down; the raw score for the vendor) with BTC's log
   return over the 24 hours before entry, the same correlation within days (signal and return demeaned by UTC day),
   and the correlation with the next hour. Day-cluster bootstrap 95% intervals.
2. Tone. How closely each model's direction signal tracks the tone of the headline (the vendor score and Jev's
   good-news minus bad-news answers).
3. Daily belief index, Bybee's balance statistic B_d = (#up - #down) / (#up + #down) over day d's headlines.
   Correlations with BTC's return on the previous day, the same day, the next day and the next 7 days, with
   10-day moving-block bootstrap intervals, and the two regressions in Bybee's paper with Newey-West t-statistics:
   B_d on the previous day's return, and future returns on B_d.
4. Mechanism. The past-24h correlation of 1. split two ways: by Jev's answer to "does the headline report a price
   move that already happened?" (yes > 0.7, no < 0.3) and by the vendor's point-in-time reactive/proactive label.
5. Investor-belief benchmark. Crypto has no investor survey, so B_d is compared with what perpetual-futures traders
   do on the same day: the funding rate, the long/short account ratio and the taker buy/sell volume ratio (Binance),
   and the Fear & Greed index. Raw correlations, and partial correlations after removing the same-day and
   previous-day BTC return from both sides.
Writes results/analysis/beliefs_{headline,tone,daily,daily_reg,mechanism,benchmarks}.csv and a figure.
"""
import json
import zipfile

import numpy as np
import pandas as pd
import statsmodels.api as sm

from common import config, data

OUT = config.RESULTS_DIR / "analysis"
BENCH = config.ROOT / "data" / "raw" / "benchmarks"
ZERO_SHOT = ["claude_sonnet5", "qwen_generative", "qwen_next_token", "jev", "vendor_tone"]
TRAINED = ["embed_logit_mimic", "kev4b", "jev_features_logit"]
N_BOOT, SEED, BLOCK = 1000, 0, 10


# ---------- data --------------------------------------------------------------------------------------------
def headlines():
    d = pd.concat([data.load(s) for s in config.SPLITS]).reset_index(drop=True)
    mo = pd.read_parquet(config.MINUTES)["open"]
    e = pd.DatetimeIndex(d["entry_time"])
    d["ret_pre_24h"] = np.log(mo.reindex(e).to_numpy() / mo.reindex(e - pd.Timedelta(hours=24)).to_numpy())
    d["day"] = e.floor("D")
    jev = pd.concat([pd.read_parquet(config.RESULTS_DIR / "jev" / f"answers_{s}.parquet") for s in config.SPLITS])
    jev = jev.set_index("id").loc[d["id"]]
    d["reports_past_move"] = jev["reports_past_move"].to_numpy()
    d["jev_tone"] = (jev["good_news"] - jev["bad_news"]).to_numpy()
    return d, mo


def signal(model, d):
    """Signal and discrete answer for every headline in d (NaN where the model has no out-of-sample prediction)."""
    if model == "vendor_tone":
        s = d["score"].to_numpy(float)
        return s, np.where(s > 0, "up", np.where(s < 0, "down", "flat"))
    splits = config.SPLITS if model in ZERO_SHOT else ("val", "test")
    p = pd.concat([pd.read_parquet(config.PRED_DIR / s / f"{model}.parquet") for s in splits]).set_index("id")
    p = p.reindex(d["id"])
    return (p["p_up"] - p["p_down"]).to_numpy(), p["pred"].to_numpy()


def daily_returns(mo):
    days = pd.date_range("2026-01-15", "2026-05-15", freq="D", tz="UTC")
    p = mo.reindex(days).to_numpy()
    return pd.Series(np.log(np.roll(p, -1) / p), index=days).iloc[:-1]       # return over day d, 00:00 to 24:00 UTC


def benchmarks():
    """Daily series for day d (UTC), each measured over day d itself."""
    f = []
    for z in sorted((BENCH / "funding").glob("*.zip")):
        with zipfile.ZipFile(z) as zz:
            f.append(pd.read_csv(zz.open(zz.namelist()[0])))
    f = pd.concat(f)
    t = pd.to_datetime(f["calc_time"], unit="ms", utc=True) - pd.Timedelta(minutes=1)   # settlement covers the 8h before it
    funding = f.groupby(t.dt.floor("D"))["last_funding_rate"].mean() * 1e4             # bp per 8 hours
    m = []
    for z in sorted((BENCH / "metrics").glob("*.zip")):
        with zipfile.ZipFile(z) as zz:
            m.append(pd.read_csv(zz.open(zz.namelist()[0])))
    m = pd.concat(m)
    m["day"] = pd.to_datetime(m["create_time"], utc=True).dt.floor("D")
    g = m.groupby("day")
    ls = np.log(g["count_long_short_ratio"].mean())
    taker = np.log(g["sum_taker_long_short_vol_ratio"].mean())
    fg = json.loads((BENCH / "fear_greed.json").read_text())["data"]
    fg = pd.Series({pd.to_datetime(x["timestamp"], format="%d-%m-%Y", utc=True): float(x["value"]) for x in fg})
    fg = fg.sort_index()
    fg.index = fg.index - pd.Timedelta(days=1)    # the value stamped d+1 is computed at 00:00 of d+1 from day d
    return pd.DataFrame({"funding rate (bp per 8h)": funding, "long/short account ratio (log)": ls,
                         "taker buy/sell volume ratio (log)": taker, "Fear & Greed index": fg})


# ---------- statistics ------------------------------------------------------------------------------------
def corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return np.corrcoef(x[ok], y[ok])[0, 1] if ok.sum() > 2 and np.std(x[ok]) > 0 else np.nan


def day_draws(day, rng):
    days = pd.unique(day)
    by = {k: np.where(day == k)[0] for k in days}
    return [np.concatenate([by[k] for k in rng.choice(days, len(days))]) for _ in range(N_BOOT)]


def ci(stat, draws):
    b = [stat(i) for i in draws]
    return np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5)


def block_draws(n, rng):
    out = []
    for _ in range(N_BOOT):
        starts = rng.integers(0, n - BLOCK + 1, size=int(np.ceil(n / BLOCK)))
        out.append(np.concatenate([np.arange(s, s + BLOCK) for s in starts])[:n])
    return out


def demean(x, day):
    return x - pd.Series(x).groupby(day).transform("mean").to_numpy()


def nw(y, x, lags):
    ok = np.isfinite(y) & np.isfinite(x)
    r = sm.OLS(y[ok], sm.add_constant(x[ok])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return r.params[1], r.tvalues[1], int(ok.sum())


def resid(v, Z):
    ok = np.isfinite(v) & np.isfinite(Z).all(1)
    out = np.full(len(v), np.nan)
    out[ok] = sm.OLS(v[ok], sm.add_constant(Z[ok])).fit().resid
    return out


# ---------- tables ----------------------------------------------------------------------------------------
def headline_table(d, rng):
    samples = {"train (59 days)": d["split"] == "train", "val (15 days)": d["split"] == "val",
               "test (15 days)": d["split"] == "test", "all 89 days": np.ones(len(d), bool),
               "val + test (30 days)": d["split"].isin(["val", "test"])}
    rows = []
    for name, mask in samples.items():
        mask = np.asarray(mask)
        sub = d[mask]
        draws = day_draws(sub["day"].to_numpy(), rng)
        past, nxt, day = sub["ret_pre_24h"].to_numpy(), sub["ret_1h"].to_numpy(), sub["day"].to_numpy()
        past_w = demean(past, day)
        for m in ZERO_SHOT + TRAINED:
            if m in TRAINED and name not in ("val (15 days)", "test (15 days)", "val + test (30 days)"):
                continue
            s = signal(m, d)[0][mask]
            s_w = demean(s, day)
            for w, x, y in (("past 24h", s, past), ("past 24h, within day", s_w, past_w), ("next 1h", s, nxt)):
                lo, hi = ci(lambda i: corr(x[i], y[i]), draws)
                rows.append({"sample": name, "model": m, "window": w, "corr": corr(x, y), "ci_low": lo, "ci_high": hi,
                             "n": int(mask.sum())})
    return pd.DataFrame(rows)


def tone_table(d):
    rows = []
    for m in ZERO_SHOT:
        s = signal(m, d)[0]
        rows.append({"model": m, "corr with vendor tone score": corr(s, d["score"].to_numpy(float)),
                     "corr with Jev good minus bad news": corr(s, d["jev_tone"].to_numpy())})
    return pd.DataFrame(rows)


def balance(pred, day):
    g = pd.DataFrame({"day": day, "up": pred == "up", "down": pred == "down"}).groupby("day").sum()
    return ((g["up"] - g["down"]) / (g["up"] + g["down"]).replace(0, np.nan)).dropna()


def daily_tables(d, r, rng):
    rows, regs, idx_all = [], [], {}
    for m in ZERO_SHOT + TRAINED:
        pred = signal(m, d)[1]
        ok = pd.notna(pred)
        B = balance(pred[ok], d["day"].to_numpy()[ok])
        idx_all[m] = B
        days = B.index
        x = B.to_numpy()
        w = {"previous day": r.reindex(days - pd.Timedelta(days=1)).to_numpy(),
             "same day": r.reindex(days).to_numpy(),
             "next day": r.reindex(days + pd.Timedelta(days=1)).to_numpy()}
        if m in ZERO_SHOT:
            w["next 7 days"] = sum(r.reindex(days + pd.Timedelta(days=k)).to_numpy() for k in range(1, 8))
        draws = block_draws(len(x), rng)
        for k, y in w.items():
            lo, hi = ci(lambda i: corr(x[i], y[i]), draws)
            rows.append({"model": m, "days": len(x), "window": k, "corr": corr(x, y), "ci_low": lo, "ci_high": hi})
        if m in ZERO_SHOT:
            for lhs, rhs, lags, label in ((x, w["previous day"], 5, "B_d on previous-day return"),
                                          (w["next day"], x, 5, "next-day return on B_d"),
                                          (w["next 7 days"], x, 10, "next-7-day return on B_d")):
                b, t, n = nw(lhs, rhs, lags)
                regs.append({"model": m, "regression": label, "coef": b, "t_newey_west": t, "nw_lags": lags, "days": n})
    return pd.DataFrame(rows), pd.DataFrame(regs), idx_all


def mechanism_table(d, rng):
    rp = d["reports_past_move"].to_numpy()
    groups = {"Jev: reports a past price move (>0.7)": rp > 0.7, "Jev: does not (<0.3)": rp < 0.3,
              "vendor label: reactive": (d["news_type"] == "reactive").to_numpy(),
              "vendor label: proactive": (d["news_type"] == "proactive").to_numpy()}
    rows = []
    for g, mask in groups.items():
        sub = d[mask]
        day = sub["day"].to_numpy()
        draws = day_draws(day, rng)
        past = sub["ret_pre_24h"].to_numpy()
        for m in ZERO_SHOT:
            s = signal(m, d)[0][mask]
            lo, hi = ci(lambda i: corr(s[i], past[i]), draws)
            rows.append({"group": g, "model": m, "corr": corr(s, past), "ci_low": lo, "ci_high": hi,
                         "within_day_corr": corr(demean(s, day), demean(past, day)), "n": int(mask.sum())})
    return pd.DataFrame(rows)


def benchmark_table(idx_all, r, rng):
    bm = benchmarks()
    rows = []
    for m in ZERO_SHOT:
        B = idx_all[m]
        days = B.index
        x = B.to_numpy()
        Z = np.column_stack([r.reindex(days).to_numpy(), r.reindex(days - pd.Timedelta(days=1)).to_numpy()])
        draws = block_draws(len(x), rng)
        for c in bm.columns:
            y = bm[c].reindex(days).to_numpy()
            xr, yr = resid(x, Z), resid(y, Z)
            lo, hi = ci(lambda i: corr(x[i], y[i]), draws)
            plo, phi = ci(lambda i: corr(xr[i], yr[i]), draws)
            rows.append({"model": m, "benchmark": c, "corr": corr(x, y), "ci_low": lo, "ci_high": hi,
                         "partial_corr": corr(xr, yr), "partial_ci_low": plo, "partial_ci_high": phi,
                         "days": int(np.isfinite(y).sum())})
    # do the traders themselves follow the previous day?
    days = idx_all["claude_sonnet5"].index
    for c in bm.columns:
        y = bm[c].reindex(days).to_numpy()
        x = r.reindex(days - pd.Timedelta(days=1)).to_numpy()
        lo, hi = ci(lambda i: corr(x[i], y[i]), block_draws(len(x), rng))
        rows.append({"model": "previous-day BTC return", "benchmark": c, "corr": corr(x, y), "ci_low": lo, "ci_high": hi,
                     "days": len(days)})
    return pd.DataFrame(rows)


def figure(idx_all, r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    B = idx_all["claude_sonnet5"]
    prev = r.reindex(B.index - pd.Timedelta(days=1))
    z = lambda s: (s - s.mean()) / s.std()
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    ax.axhline(0, color="#d0d0d0", lw=0.8)
    for cut in ("2026-04-01", "2026-04-16"):
        ax.axvline(pd.Timestamp(cut, tz="UTC"), color="#d0d0d0", lw=0.8, ls=":")
    ax.plot(B.index, z(prev).to_numpy(), color="#9aa4ad", lw=1.5, label="BTC return on the previous day")
    ax.plot(B.index, z(B).to_numpy(), color="#2b5d8a", lw=2, label="Claude daily belief index")
    ax.set_ylabel("standardised")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right", ncol=2)
    ax.tick_params(labelsize=8)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.text(pd.Timestamp("2026-04-02", tz="UTC"), ax.get_ylim()[1] * 0.92, "val", fontsize=7, color="#707070")
    ax.text(pd.Timestamp("2026-04-17", tz="UTC"), ax.get_ylim()[1] * 0.92, "test", fontsize=7, color="#707070")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def cell(r, a="corr", lo="ci_low", hi="ci_high"):
    return f"{r[a]:+.2f} [{r[lo]:+.2f}, {r[hi]:+.2f}]"


def main():
    rng = np.random.default_rng(SEED)
    d, mo = headlines()
    r = daily_returns(mo)
    h = headline_table(d, rng); h.to_csv(OUT / "beliefs_headline.csv", index=False)
    t = tone_table(d); t.to_csv(OUT / "beliefs_tone.csv", index=False)
    dd, reg, idx_all = daily_tables(d, r, rng)
    dd.to_csv(OUT / "beliefs_daily.csv", index=False); reg.to_csv(OUT / "beliefs_daily_reg.csv", index=False)
    mech = mechanism_table(d, rng); mech.to_csv(OUT / "beliefs_mechanism.csv", index=False)
    bm = benchmark_table(idx_all, r, rng); bm.to_csv(OUT / "beliefs_benchmarks.csv", index=False)
    figure(idx_all, r, OUT / "beliefs_daily_index.png")

    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 40):
        h["cell"] = h.apply(cell, axis=1)
        for w in h["window"].unique():
            print(f"\nHeadline level, {w}:")
            print(h[h.window == w].pivot(index="model", columns="sample", values="cell")
                  .reindex(ZERO_SHOT + TRAINED)[["train (59 days)", "val (15 days)", "test (15 days)", "all 89 days",
                                                  "val + test (30 days)"]].fillna("").to_string())
        print("\nTone, all 89 days:"); print(t.round(2).to_string(index=False))
        dd["cell"] = dd.apply(cell, axis=1)
        print("\nDaily balance index:")
        print(dd.pivot(index="model", columns="window", values="cell").reindex(ZERO_SHOT + TRAINED)
              [["previous day", "same day", "next day", "next 7 days"]].fillna("").to_string())
        print(reg.round(3).to_string(index=False))
        mech["cell"] = mech.apply(cell, axis=1) + mech["within_day_corr"].map(lambda v: f" ({v:+.2f})")
        print("\nMechanism, all 89 days, corr with past 24h [CI] (within-day corr):")
        print(mech.pivot(index="model", columns="group", values="cell").reindex(ZERO_SHOT).to_string())
        print(mech.groupby("group")["n"].first().to_string())
        bm["cell"] = bm.apply(cell, axis=1)
        bm["pcell"] = bm.apply(lambda r: cell(r, "partial_corr", "partial_ci_low", "partial_ci_high")
                               if pd.notna(r.get("partial_corr")) else "", axis=1)
        print("\nBenchmarks, raw corr:"); print(bm.pivot(index="model", columns="benchmark", values="cell").to_string())
        print("\nBenchmarks, partial corr (same-day and previous-day return removed):")
        print(bm[bm.pcell != ""].pivot(index="model", columns="benchmark", values="pcell").to_string())
    n_ci = len(h) + len(dd) + len(mech) + int(bm["partial_corr"].notna().sum()) + len(bm)
    print(f"\nIntervals reported in this script: {n_ci}")


if __name__ == "__main__":
    main()

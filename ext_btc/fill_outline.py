"""Three numbers for the paper outline, from data already computed (no model runs):
1. Table 1: May-October log loss by horizon for each model, with day-bootstrap intervals (levels and minus uniform).
2. Claude's daily balance index over the 273 days (Bybee tests), same statistics as ext_btc/beliefs.py.
3. The keyword count's Spearman correlation with the Dimson beta among the 478 non-holders (10-K study).
Writes results/ext_btc/table1_forecasting.csv, results/ext_btc/beliefs_daily_273_claude.csv and
results/tenk/analysis/extra_nonholders_keyword.csv.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analysis.beliefs import balance, block_draws, ci, corr, nw
from common import config
from common.evaluate import per_headline
from ext_btc.beliefs import panel
from ext_btc.build import PATH, btc_minutes

N, SEED = 2000, 0


def table1():
    rng = np.random.default_rng(SEED)
    d = pd.read_parquet(PATH)
    day = d["entry_time"].dt.floor("D").to_numpy()
    days = np.unique(day)
    by = {x: np.where(day == x)[0] for x in days}
    draws = [np.concatenate([by[x] for x in rng.choice(days, len(days))]) for _ in range(N)]
    rows = []
    for hz in ("15m", "1h", "4h"):
        y = d[f"label_{hz}"].to_numpy()
        uni = d[["id"]].assign(**{config.TARGET: y, "p_up": 1 / 3, "p_flat": 1 / 3, "p_down": 1 / 3, "pred": "up"})
        lu = per_headline(uni)["logloss"].to_numpy()
        for m in ("jev", "claude_sonnet5", "jev_tscaled", "claude_sonnet5_tscaled", "kev4b", "base_rate", "vendor_score", "momentum"):
            p = pd.read_parquet(config.ROOT / "predictions_ext" / f"{m}.parquet").set_index("id").loc[d["id"]].reset_index()
            l = per_headline(p.assign(**{config.TARGET: y}))["logloss"].to_numpy()
            lv = [l[i].mean() for i in draws]
            df = [(l[i] - lu[i]).mean() for i in draws]
            rows.append({"horizon": hz, "model": m, "log_loss": l.mean(), "ll_low": np.percentile(lv, 2.5), "ll_high": np.percentile(lv, 97.5),
                         "minus_uniform": (l - lu).mean(), "mu_low": np.percentile(df, 2.5), "mu_high": np.percentile(df, 97.5),
                         "headlines": len(d), "days": len(days)})
        rows.append({"horizon": hz, "model": "uniform", "log_loss": lu.mean(), "headlines": len(d), "days": len(days)})
    t = pd.DataFrame(rows)
    t.to_csv(config.RESULTS_DIR / "ext_btc" / "table1_forecasting.csv", index=False)
    return t


def claude_index():
    rng = np.random.default_rng(SEED)
    px = btc_minutes()
    d = panel(px)
    dd_ = pd.date_range("2026-01-20", "2026-11-10", freq="D", tz="UTC")
    p = px.reindex(dd_).to_numpy()
    r = pd.Series(np.log(np.roll(p, -1) / p), index=dd_).iloc[:-1]
    rows, regs = [], []
    for sample, sel in (("Feb-Oct, 273 days", d), ("May-Oct, 184 days", d[d["period"] == "May-Oct"])):
        B = balance(sel["claude_pred"].to_numpy(), sel["day"].to_numpy())
        days = B.index
        x = B.to_numpy()
        w = {"previous day": r.reindex(days - pd.Timedelta(days=1)).to_numpy(), "same day": r.reindex(days).to_numpy(),
             "next day": r.reindex(days + pd.Timedelta(days=1)).to_numpy(),
             "next 7 days": sum(r.reindex(days + pd.Timedelta(days=k)).to_numpy() for k in range(1, 8))}
        bd = block_draws(len(x), rng)
        for k, y in w.items():
            lo, hi = ci(lambda i: corr(x[i], y[i]), bd)
            rows.append({"model": "claude_sonnet5", "sample": sample, "days": len(x), "window": k, "corr": corr(x, y), "ci_low": lo, "ci_high": hi})
        for lhs, rhs, lags, label in ((x, w["previous day"], 5, "B_d on previous-day return"), (w["next day"], x, 5, "next-day return on B_d"),
                                      (w["next 7 days"], x, 10, "next-7-day return on B_d")):
            b, t, n = nw(lhs, rhs, lags)
            rows.append({"model": "claude_sonnet5", "sample": sample, "window": label, "coef": b, "t_newey_west": t, "days": n})
    t = pd.DataFrame(rows)
    t.to_csv(config.RESULTS_DIR / "ext_btc" / "beliefs_daily_273_claude.csv", index=False)
    return t


def nonholder_keyword():
    import tenk.analyze as T
    dd = T.frame(T.answers())
    s = dd[(dd["h1_truth"] == 0) & dd["beta_dimson"].notna() & (dd["beta_dimson_se"] <= T.BETA_SE_MAX)
           & (dd["holdings_ratio"].fillna(0) == 0)].reset_index(drop=True)
    rng = np.random.default_rng(T.SEED)
    rows = []
    for name, col in (("keyword count", "keyword_per_10k"), ("jev E1", "jev_E1_score"), ("claude E1", "claude_E1_score")):
        t = s[s[col].notna()].reset_index(drop=True)
        x, y = t[col].to_numpy(), t["beta_dimson"].to_numpy()
        dr = [rng.integers(0, len(t), len(t)) for _ in range(N)]
        b = [spearmanr(x[i], y[i]).statistic for i in dr]
        rows.append({"measure": name, "firms": len(t), "spearman": spearmanr(x, y).statistic,
                     "ci_low": np.percentile(b, 2.5), "ci_high": np.percentile(b, 97.5)})
    # paired: each model's rank correlation minus the keyword count's, on the same resampled firms
    t = s.dropna(subset=["jev_E1_score", "claude_E1_score"]).reset_index(drop=True)
    y = t["beta_dimson"].to_numpy()
    dr = [rng.integers(0, len(t), len(t)) for _ in range(N)]
    for m in ("jev_E1_score", "claude_E1_score"):
        f = lambda i: spearmanr(t[m].to_numpy()[i], y[i]).statistic - spearmanr(t["keyword_per_10k"].to_numpy()[i], y[i]).statistic
        b = [f(i) for i in dr]
        rows.append({"measure": f"{m.split('_')[0]} E1 minus keyword count", "firms": len(t), "spearman": f(np.arange(len(t))),
                     "ci_low": np.percentile(b, 2.5), "ci_high": np.percentile(b, 97.5)})
    out = pd.DataFrame(rows)
    out.to_csv(config.RESULTS_DIR / "tenk" / "analysis" / "extra_nonholders_keyword.csv", index=False)
    return out


if __name__ == "__main__":
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(table1().round(4).to_string(index=False)); print(claude_index().round(3).to_string(index=False))
        print(nonholder_keyword().round(3).to_string(index=False))


def sentiment_share():
    """How much of each model's up-minus-down signal the vendor score explains (R2 of an OLS of the signal on the
    score), and how the unexplained part relates to the past 24 hours and the next hour; plus Claude's most common
    stated confidence. May-October. Writes results/ext_btc/sentiment_share.csv."""
    import json
    import re
    import statsmodels.api as sm
    from ext_btc.build import PATH, btc_minutes
    d = pd.read_parquet(PATH)
    px = btc_minutes()
    e = pd.DatetimeIndex(d["entry_time"])
    r24 = np.log(px.reindex(e).to_numpy() / px.reindex(e - pd.Timedelta(hours=24)).to_numpy())
    rows = []
    for m in ("jev", "claude_sonnet5"):
        P = pd.read_parquet(config.ROOT / "predictions_ext" / f"{m}.parquet").set_index("id").loc[d["id"]]
        s = (P["p_up"] - P["p_down"]).to_numpy()
        f = sm.OLS(s, sm.add_constant(d["score"].to_numpy())).fit()
        ok = np.isfinite(r24)
        rows.append({"model": m, "r2_on_vendor_score": f.rsquared,
                     "residual_corr_past_24h": np.corrcoef(f.resid[ok], r24[ok])[0, 1],
                     "residual_corr_next_1h": np.corrcoef(f.resid, d["ret_1h"])[0, 1]})
    rep = [json.loads(l) for l in open(config.ROOT / "llm_outputs" / "claude_sonnet5_ext.jsonl")]
    conf = pd.Series([float(re.search(r"(\d*\.?\d+)", r["raw_text"]).group(1)) for r in rep])
    rows.append({"model": "claude_sonnet5", "share_confidence_0.55": float((conf == 0.55).mean())})
    t = pd.DataFrame(rows)
    t.to_csv(config.RESULTS_DIR / "ext_btc" / "sentiment_share.csv", index=False)
    return t

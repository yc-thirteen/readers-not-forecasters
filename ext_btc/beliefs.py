"""Bybee's tests on 273 days (1 February - 31 October 2026); pre-registration ext_btc/PREREG.md, primary test 2.

    bash ext_btc/download_benchmarks_ext.sh     # once: Binance futures metrics and funding to 1 November
    python -m ext_btc.beliefs

Daily balance index B_d = (#up - #down) / (#up + #down) for Jev (the original seven-question request) and the
vendor's raw tone (sign of the score): the two zero-shot readings available on every day. Same statistics as
analysis/beliefs.py (10-day moving-block bootstrap, Newey-West). Writes results/ext_btc/beliefs_*.csv.
"""
import numpy as np
import pandas as pd

from analysis.beliefs import BENCH, balance, benchmarks, block_draws, ci, corr, day_draws, demean, nw, resid
from common import config, data
from ext_btc.build import PATH, btc_minutes

OUT = config.RESULTS_DIR / "ext_btc"
SEED = 0


def panel(px):
    old = pd.concat([data.load(s) for s in config.SPLITS]).reset_index(drop=True)
    jo = pd.concat([pd.read_parquet(config.PRED_DIR / s / "jev.parquet") for s in config.SPLITS]).set_index("id")
    ao = pd.concat([pd.read_parquet(config.RESULTS_DIR / "jev" / f"answers_{s}.parquet") for s in config.SPLITS]).set_index("id")
    e = pd.DatetimeIndex(old["entry_time"])
    old["ret_pre_24h"] = np.log(px.reindex(e).to_numpy() / px.reindex(e - pd.Timedelta(hours=24)).to_numpy())
    old["period"] = "Feb-Apr"
    new = pd.read_parquet(PATH)
    jn = pd.read_parquet(config.ROOT / "predictions_ext" / "jev.parquet").set_index("id")
    an = pd.read_parquet(OUT / "jev_answers_ext.parquet").set_index("id")
    new["period"] = "May-Oct"
    cols = ["id", "entry_time", "score", "news_type", "ret_pre_24h", "ret_1h", "period"]
    d = pd.concat([old[cols], new[cols]]).reset_index(drop=True)
    J = pd.concat([jo, jn])
    A = pd.concat([ao, an])
    d["jev_sig"] = (J.loc[d["id"], "p_up"] - J.loc[d["id"], "p_down"]).to_numpy()
    d["jev_pred"] = J.loc[d["id"], "pred"].to_numpy()
    d["reports_past_move"] = A.loc[d["id"], "reports_past_move"].to_numpy()
    d["vendor_pred"] = np.where(d["score"] > 0, "up", np.where(d["score"] < 0, "down", "flat"))
    cl = config.ROOT / "predictions_ext" / "claude_sonnet5.parquet"
    if cl.exists():
        Co = pd.concat([pd.read_parquet(config.PRED_DIR / s / "claude_sonnet5.parquet") for s in config.SPLITS])
        Cc = pd.concat([Co, pd.read_parquet(cl)]).set_index("id")
        d["claude_sig"] = (Cc.loc[d["id"], "p_up"] - Cc.loc[d["id"], "p_down"]).to_numpy()
        d["claude_pred"] = Cc.loc[d["id"], "pred"].to_numpy()
    d["day"] = d["entry_time"].dt.floor("D")
    return d


def main():
    rng = np.random.default_rng(SEED)
    px = btc_minutes()
    d = panel(px)
    days = pd.date_range("2026-01-20", "2026-11-10", freq="D", tz="UTC")
    p = px.reindex(days).to_numpy()
    r = pd.Series(np.log(np.roll(p, -1) / p), index=days).iloc[:-1]

    # 1. headline level on May-October
    rows = []
    e = d[d["period"] == "May-Oct"]
    draws = day_draws(e["day"].to_numpy(), rng)
    sigs = [("jev", e["jev_sig"].to_numpy()), ("vendor_tone", e["score"].to_numpy(float))]
    if "claude_sig" in e:
        sigs.append(("claude_sonnet5", e["claude_sig"].to_numpy()))
    for name, s in sigs:
        for w, y in (("past 24h", e["ret_pre_24h"].to_numpy()), ("next 1h", e["ret_1h"].to_numpy())):
            lo, hi = ci(lambda i: corr(s[i], y[i]), draws)
            rows.append({"model": name, "window": w, "corr": corr(s, y), "ci_low": lo, "ci_high": hi, "n": len(e)})
        rp = e["reports_past_move"].to_numpy()
        for g, m in (("reports a past move (>0.7)", rp > 0.7), ("does not (<0.3)", rp < 0.3)):
            sub = e[m]
            dd = day_draws(sub["day"].to_numpy(), rng)
            ss, yy = s[m], sub["ret_pre_24h"].to_numpy()
            lo, hi = ci(lambda i: corr(ss[i], yy[i]), dd)
            rows.append({"model": name, "window": f"past 24h, {g}", "corr": corr(ss, yy), "ci_low": lo, "ci_high": hi,
                         "n": int(m.sum()), "within_day_corr": corr(demean(ss, sub["day"].to_numpy()),
                                                                    demean(yy, sub["day"].to_numpy()))})
    head = pd.DataFrame(rows)

    # 2. daily balance index, 273 days and May-October alone
    drows, regs, idx = [], [], {}
    bm = benchmarks()
    brows = []
    for name, col in [("jev", "jev_pred"), ("vendor_tone", "vendor_pred")] + ([("claude_sonnet5", "claude_pred")] if "claude_pred" in d else []):
        for sample, sel in (("Feb-Oct, 273 days", d), ("May-Oct, 184 days", d[d["period"] == "May-Oct"])):
            B = balance(sel[col].to_numpy(), sel["day"].to_numpy())
            dd = B.index
            x = B.to_numpy()
            w = {"previous day": r.reindex(dd - pd.Timedelta(days=1)).to_numpy(), "same day": r.reindex(dd).to_numpy(),
                 "next day": r.reindex(dd + pd.Timedelta(days=1)).to_numpy(),
                 "next 7 days": sum(r.reindex(dd + pd.Timedelta(days=k)).to_numpy() for k in range(1, 8))}
            bd = block_draws(len(x), rng)
            for k, y in w.items():
                lo, hi = ci(lambda i: corr(x[i], y[i]), bd)
                drows.append({"model": name, "sample": sample, "days": len(x), "window": k, "corr": corr(x, y),
                              "ci_low": lo, "ci_high": hi})
            for lhs, rhs, lags, label in ((x, w["previous day"], 5, "B_d on previous-day return"),
                                          (w["next day"], x, 5, "next-day return on B_d"),
                                          (w["next 7 days"], x, 10, "next-7-day return on B_d")):
                b, t, n = nw(lhs, rhs, lags)
                regs.append({"model": name, "sample": sample, "regression": label, "coef": b, "t_newey_west": t, "days": n})
            if sample.startswith("Feb-Oct"):
                Z = np.column_stack([r.reindex(dd).to_numpy(), r.reindex(dd - pd.Timedelta(days=1)).to_numpy()])
                for c in bm.columns:
                    y = bm[c].reindex(dd).to_numpy()
                    xr, yr = resid(x, Z), resid(y, Z)
                    lo, hi = ci(lambda i: corr(x[i], y[i]), bd)
                    plo, phi = ci(lambda i: corr(xr[i], yr[i]), bd)
                    brows.append({"model": name, "benchmark": c, "corr": corr(x, y), "ci_low": lo, "ci_high": hi,
                                  "partial_corr": corr(xr, yr), "partial_ci_low": plo, "partial_ci_high": phi,
                                  "days": int(np.isfinite(y).sum()),
                                  "corr_in_daily_changes": corr(np.diff(x), np.diff(y))})
    daily, reg, bench = pd.DataFrame(drows), pd.DataFrame(regs), pd.DataFrame(brows)
    head.to_csv(OUT / "beliefs_headline_ext.csv", index=False); daily.to_csv(OUT / "beliefs_daily_273.csv", index=False)
    reg.to_csv(OUT / "beliefs_daily_reg_273.csv", index=False); bench.to_csv(OUT / "beliefs_benchmarks_273.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(head.round(3).to_string(index=False)); print(daily.round(3).to_string(index=False))
        print(reg.round(3).to_string(index=False)); print(bench.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

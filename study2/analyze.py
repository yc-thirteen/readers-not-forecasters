"""Study 2 analyses (plan Section 9), for every model with a prediction file and the three baselines.

    python -m study2.jev_build        # Jev caches -> results/study2/preds/jev.parquet and the subsample tables
    python -m study2.analyze [--models jev ...]

Prediction files: results/study2/preds/<model>.parquet with pair_id, p_q2, p_q3 (probability of yes).
Baselines, fitted on train (1 Feb - 31 Mar): base_rate, vendor_lr (logistic on the vendor score, per question),
momentum_lr (Q2 only, logistic on the past 24-hour log return).
Primary sample: the 16 - 30 April test split. Secondary: all 89 days, zero-shot models only.
Intervals: day-cluster bootstrap (1,000 draws); primary differences also with contiguous 3-day blocks.
Outputs go to results/study2/analysis/.
"""
import argparse
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from study2 import config as C

OUT = C.OUT / "analysis"
PRED = C.OUT / "preds"
# Samples. Default = the frozen February-April design; --ext switches to the extension (PREREG addendum 1).
PRIMARY = "test"
SECONDARY = [("all 89 days", lambda p: np.ones(len(p), bool), False)]        # (name, mask, fitted models allowed)
SORT_SAMPLES = [("all 89 days (exploratory)", pd.Timestamp("2026-02-01", tz="UTC")), ("test split", C.TEST_START)]


def use_extension():
    global OUT, PRED, PRIMARY, SECONDARY, SORT_SAMPLES
    C.PAIRS, C.PRICES = C.EXT_PAIRS, C.EXT_PRICES
    OUT, PRED = C.EXT_OUT / "analysis", C.EXT_OUT / "preds"
    PRIMARY = "ext"
    SECONDARY = [("ext after Jev 1.14 release (14-31 Oct)",
                  lambda p: ((p["split"] == "ext") & (p["ingested_at"] >= C.JEV_RELEASE)).to_numpy(), True),
                 ("all days, Feb-Oct", lambda p: np.ones(len(p), bool), False)]
    SORT_SAMPLES = [("ext (May-Oct)", C.EXT_START), ("ext after Jev 1.14 release", C.JEV_RELEASE)]


def samples(p):
    yield PRIMARY, (p["split"] == PRIMARY).to_numpy(), True
    for name, f, fitted_ok in SECONDARY:
        yield name, f(p), fitted_ok
ZERO_SHOT = {"jev", "claude_sonnet5", "qwen_next_token", "qwen_written"}
BASELINES = ["base_rate", "vendor_lr", "momentum_lr"]
LEVELS = ["all", "none", "direction_only", "explicit"]
EPS = 1e-6
B = 1000
SEED = 0


# ---------------------------------------------------------------- data and baselines
def load():
    p = pd.read_parquet(C.PAIRS)
    preds = {f.stem: pd.read_parquet(f).set_index("pair_id").reindex(p["pair_id"]) for f in sorted(PRED.glob("*.parquet"))}
    tr = (p["split"] == "train").to_numpy()
    base = {}
    for q in ("q2", "q3"):
        y = p[f"y_{q}"].to_numpy()
        base.setdefault("base_rate", {})[q] = np.full(len(p), y[tr].mean())
        m = LogisticRegression(C=1e6).fit(p.loc[tr, ["score"]], y[tr])
        base.setdefault("vendor_lr", {})[q] = m.predict_proba(p[["score"]])[:, 1]
    m = LogisticRegression(C=1e6).fit(p.loc[tr, ["ret_pre_24h"]], p.loc[tr, "y_q2"])
    base["momentum_lr"] = {"q2": m.predict_proba(p[["ret_pre_24h"]])[:, 1], "q3": np.full(len(p), np.nan)}
    models = {k: {"q2": v["p_q2"].to_numpy(float), "q3": v["p_q3"].to_numpy(float)} for k, v in preds.items()}
    models.update(base)
    return p, models


def clip(x):
    return np.clip(x, EPS, 1 - EPS)


def logit(x):
    x = clip(x)
    return np.log(x / (1 - x))


def logloss(y, p):
    p = clip(p)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def auroc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 and np.std(p) > 0 else np.nan


def calib(y, p):
    """Logistic recalibration y ~ a + b * logit(p): returns (intercept a, slope b)."""
    if np.std(p) == 0:
        return np.nan, np.nan
    try:
        r = sm.Logit(y, sm.add_constant(logit(p))).fit(disp=0)
        return float(r.params[0]), float(r.params[1])
    except Exception:
        return np.nan, np.nan


def ece(y, p, bins=10):
    if np.std(p) == 0:
        return abs(float(p.mean() - y.mean()))
    q = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    g = pd.DataFrame({"y": y, "p": p, "b": q}).groupby("b")
    return float((g.size() / len(y) * (g["p"].mean() - g["y"].mean()).abs()).sum())


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def demean(x, day):
    return x - pd.Series(x).groupby(day).transform("mean").to_numpy()


class Boot:
    """Day-cluster bootstrap over the rows of one sample (optionally contiguous k-day blocks)."""
    def __init__(self, day, rng, block=1):
        days = np.array(sorted(pd.unique(day)))
        by = {d: np.where(day == d)[0] for d in days}
        self.draws = []
        for _ in range(B):
            if block == 1:
                pick = rng.choice(days, len(days))
            else:
                starts = rng.integers(0, len(days) - block + 1, size=int(np.ceil(len(days) / block)))
                pick = np.concatenate([days[s:s + block] for s in starts])[:len(days)]
            self.draws.append(np.concatenate([by[d] for d in pick]))

    def ci(self, f):
        v = np.array([f(i) for i in self.draws], dtype=float)
        return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


# ---------------------------------------------------------------- 9A forecasting or describing
def section_9a(p, models, names, rng):
    rows, slopes, cal = [], [], []
    edges = np.unique(np.quantile(p.loc[p["split"] == "train", "score"], [0, .2, .4, .6, .8, 1]))
    edges[0], edges[-1] = -np.inf, np.inf
    tone_bin = np.digitize(p["score"], edges[1:-1])
    for sample, S, fitted_ok in samples(p):
        for lev in LEVELS:
            m = S & ((p["info_level"] == lev).to_numpy() if lev != "all" else True)
            d = p[m]
            day = d["day"].to_numpy()
            bt = Boot(day, rng)
            score = d["score"].to_numpy(float)
            for name in names:
                if not fitted_ok and name not in ZERO_SHOT:
                    continue
                s2, s3 = models[name]["q2"][m] - 0.5, models[name]["q3"][m] - 0.5
                stats = {
                    "corr(s2,s3)": lambda i: corr(s2[i], s3[i]),
                    "same sign share": lambda i: float(np.mean(np.sign(s2[i]) == np.sign(s3[i]))),
                    "corr(s2,tone)": lambda i: corr(s2[i], score[i]),
                    "corr(s3,tone)": lambda i: corr(s3[i], score[i]),
                    "corr(s2,tone) within day": lambda i: corr(demean(s2[i], day[i]), demean(score[i], day[i])),
                    "corr(s3,tone) within day": lambda i: corr(demean(s3[i], day[i]), demean(score[i], day[i])),
                }
                for k, f in stats.items():
                    if np.all(np.isnan(s3)) and "s3" in k:
                        continue
                    lo, hi = bt.ci(f)
                    rows.append({"sample": sample, "level": lev, "model": name, "stat": k,
                                 "value": f(np.arange(len(d))), "ci_low": lo, "ci_high": hi, "pairs": len(d),
                                 "headlines": d["id"].nunique(), "days": len(np.unique(day))})
            if sample != PRIMARY:
                continue
            # error-slope test: OLS of (p - y) on tone, intercept and slope with day-bootstrap intervals
            for q in ("q2", "q3"):
                y = d[f"y_{q}"].to_numpy(float)
                X = sm.add_constant(score)
                for name in names:
                    pr = models[name][q][m]
                    if np.all(np.isnan(pr)):
                        continue
                    e = pr - y
                    fit = lambda i: np.linalg.lstsq(X[i], e[i], rcond=None)[0]
                    b0 = fit(np.arange(len(d)))
                    bs = np.array([fit(i) for i in bt.draws])
                    slopes.append({"level": lev, "question": q, "model": name, "intercept": b0[0], "slope": b0[1],
                                   "int_low": np.percentile(bs[:, 0], 2.5), "int_high": np.percentile(bs[:, 0], 97.5),
                                   "slope_low": np.percentile(bs[:, 1], 2.5), "slope_high": np.percentile(bs[:, 1], 97.5),
                                   "pairs": len(d)})
                    for b in range(len(edges) - 1):
                        k = tone_bin[m] == b
                        cal.append({"level": lev, "question": q, "model": name, "tone_bin": b + 1,
                                    "tone_range": f"{edges[b]:.2f} to {edges[b + 1]:.2f}", "pairs": int(k.sum()),
                                    "realised_yes": float(y[k].mean()) if k.any() else np.nan,
                                    "mean_p": float(np.nanmean(pr[k])) if k.any() else np.nan})
    return pd.DataFrame(rows), pd.DataFrame(slopes), pd.DataFrame(cal)


# ---------------------------------------------------------------- 9B whose probabilities are better
def section_9b(p, models, names, rng, temps):
    rows, diffs = [], []
    tr = (p["split"] == "train").to_numpy()
    for sample, S, fitted_ok in samples(p):
        for lev in LEVELS:
            m = S & ((p["info_level"] == lev).to_numpy() if lev != "all" else True)
            d = p[m]
            bt, bt3 = Boot(d["day"].to_numpy(), rng), Boot(d["day"].to_numpy(), rng, block=3)
            for q in ("q2", "q3"):
                y = d[f"y_{q}"].to_numpy(float)
                cand = {n: models[n][q][m] for n in names}
                for n in names:
                    if n in temps:
                        cand[n + "_tscaled"] = 1 / (1 + np.exp(-logit(models[n][q]) / temps[n][q]))[m]
                for n, pr in cand.items():
                    base_name = n.replace("_tscaled", "")
                    if np.all(np.isnan(pr)) or (not fitted_ok and base_name not in ZERO_SHOT):
                        continue
                    a, b = calib(y, pr)
                    lo, hi = bt.ci(lambda i: logloss(y[i], pr[i]))
                    rows.append({"sample": sample, "level": lev, "question": q, "model": n, "log_loss": logloss(y, pr),
                                 "ll_low": lo, "ll_high": hi, "brier": brier(y, pr), "auroc": auroc(y, pr),
                                 "calib_intercept": a, "calib_slope": b, "ece": ece(y, pr), "mean_p": float(pr.mean()),
                                 "share_yes": float(y.mean()), "pairs": len(d), "headlines": d["id"].nunique(),
                                 "days": d["day"].nunique()})
                if sample != PRIMARY:
                    continue
                # paired log-loss differences: each model minus the vendor baseline (and model pairs present)
                for n in names:
                    if n in BASELINES:
                        continue
                    pr, ref = models[n][q][m], models["vendor_lr"][q][m]
                    f = lambda i: logloss(y[i], pr[i]) - logloss(y[i], ref[i])
                    lo, hi = bt.ci(f)
                    lo3, hi3 = bt3.ci(f)
                    # information beyond the vendor score: add logit(p) to the vendor logistic regression (fit on train)
                    Xtr = np.column_stack([p.loc[tr, "score"], logit(models[n][q][tr])])
                    aug = LogisticRegression(C=1e6).fit(Xtr, p.loc[tr, f"y_{q}"])
                    pa = aug.predict_proba(np.column_stack([d["score"], logit(pr)]))[:, 1]
                    g = lambda i: logloss(y[i], pa[i]) - logloss(y[i], ref[i])
                    glo, ghi = bt.ci(g)
                    diffs.append({"level": lev, "question": q, "comparison": f"{n} minus vendor_lr",
                                  "diff_log_loss": f(np.arange(len(d))), "ci_low": lo, "ci_high": hi,
                                  "ci3_low": lo3, "ci3_high": hi3,
                                  "vendor_plus_model_minus_vendor": g(np.arange(len(d))), "aug_ci_low": glo,
                                  "aug_ci_high": ghi, "aug_coef_logit_p": float(aug.coef_[0][1])})
                pairs_ = [("jev", "claude_sonnet5"), ("qwen_next_token", "qwen_written")]
                for a_, b_ in pairs_:
                    if a_ in names and b_ in names:
                        pa_, pb_ = models[a_][q][m], models[b_][q][m]
                        ok = np.isfinite(pa_) & np.isfinite(pb_)
                        f = lambda i: logloss(y[i][ok[i]], pa_[i][ok[i]]) - logloss(y[i][ok[i]], pb_[i][ok[i]])
                        lo, hi = bt.ci(f)
                        lo3, hi3 = bt3.ci(f)
                        diffs.append({"level": lev, "question": q, "comparison": f"{a_} minus {b_}",
                                      "diff_log_loss": f(np.arange(len(d))), "ci_low": lo, "ci_high": hi,
                                      "ci3_low": lo3, "ci3_high": hi3})
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def fit_temps(p, models, names):
    tr = (p["split"] == "train").to_numpy()
    grid = np.exp(np.linspace(np.log(0.05), np.log(50), 400))
    out = {}
    for n in names:
        if n not in ZERO_SHOT:
            continue
        out[n] = {}
        for q in ("q2", "q3"):
            y, L = p.loc[tr, f"y_{q}"].to_numpy(float), logit(models[n][q][tr])
            ll = [logloss(y, 1 / (1 + np.exp(-L / T))) for T in grid]
            out[n][q] = float(grid[int(np.argmin(ll))])
    return out


# ---------------------------------------------------------------- 9C agreement and index-level agreement
def windows(p, prices):
    """Per coin x 12-hour window (>= 3 pairs): the window close and the coin's past 1d and 7d returns at the close."""
    p = p.copy()
    p["win"] = p["ingested_at"].dt.floor("12h")
    w = p.groupby(["coin", "win"]).size().rename("n").reset_index()
    w = w[w["n"] >= 3].copy()
    w["close"] = w["win"] + pd.Timedelta(hours=12)
    px = {c: g.set_index("t")["open"].sort_index() for c, g in prices.groupby("coin")}
    from study2.build_pairs import price_at
    for k, lag in (("p_close", pd.Timedelta(0)), ("p_1d", pd.Timedelta(days=1)), ("p_7d", pd.Timedelta(days=7)),
                   ("p_next", -pd.Timedelta(days=1)), ("p_pl0", -pd.Timedelta(days=7)), ("p_pl1", -pd.Timedelta(days=8))):
        w[k] = np.nan
        for c, g in w.groupby("coin"):
            w.loc[g.index, k] = price_at(px[c], pd.DatetimeIndex(g["close"] - lag))
    w["past_1d"], w["past_7d"] = np.log(w["p_close"] / w["p_1d"]), np.log(w["p_close"] / w["p_7d"])
    w["ret_next"] = w["p_next"] / w["p_close"] - 1
    w["ret_placebo"] = w["p_pl1"] / w["p_pl0"] - 1
    return p, w


def section_9c(p, models, names, prices):
    p2, w = windows(p, prices)
    idx = {}
    for n in names + ["vendor_score"]:
        if n in BASELINES:
            continue
        s = p2["score"] if n == "vendor_score" else pd.Series(models[n]["q2"] - 0.5, index=p2.index)
        idx[n] = s.groupby([p2["coin"], p2["win"]]).mean()
    W = w.set_index(["coin", "win"])
    for n, s in idx.items():
        W[f"idx_{n}"] = s.reindex(W.index)
    rows = []
    for n in idx:
        x = W[f"idx_{n}"]
        within = x - x.groupby(level=0).transform("mean")
        rows_r2 = W[["past_1d", "past_7d"]].sub(W[["past_1d", "past_7d"]].groupby(level=0).transform("mean"))
        ok = within.notna() & rows_r2.notna().all(1)
        r2 = sm.OLS(within[ok], sm.add_constant(rows_r2[ok])).fit().rsquared if ok.sum() > 10 else np.nan
        r = {"index": n, "windows": int(x.notna().sum()), "r2_on_past_1d_7d_within_coin": r2}
        for m2 in idx:
            if m2 == n:
                continue
            y = W[f"idx_{m2}"]
            yw = y - y.groupby(level=0).transform("mean")
            r[f"within_coin_corr_with_{m2}"] = corr(within.to_numpy(float), yw.to_numpy(float))
        rows.append(r)
    # top/bottom-third overlap with the vendor index where >= 6 coins qualify
    ov = []
    for n in idx:
        if n == "vendor_score":
            continue
        tops = []
        for win, g in W.reset_index().groupby("win"):
            g = g.dropna(subset=[f"idx_{n}", "idx_vendor_score"])
            if len(g) < 6:
                continue
            k = int(np.floor(len(g) / 3))
            a = set(g.nlargest(k, f"idx_{n}")["coin"]); b = set(g.nlargest(k, "idx_vendor_score")["coin"])
            a2 = set(g.nsmallest(k, f"idx_{n}")["coin"]); b2 = set(g.nsmallest(k, "idx_vendor_score")["coin"])
            tops.append({"top_overlap": len(a & b) / k, "bottom_overlap": len(a2 & b2) / k})
        t = pd.DataFrame(tops)
        ov.append({"index": n, "windows_with_6_coins": len(t), "top_third_overlap_with_vendor": t["top_overlap"].mean(),
                   "bottom_third_overlap_with_vendor": t["bottom_overlap"].mean()})
    return pd.DataFrame(rows), pd.DataFrame(ov), W


# ---------------------------------------------------------------- 9D trading, one sort
def betas(p, prices):
    tr_end = C.VAL_START
    px = prices[prices["t"] < tr_end].copy()
    px["h"] = px["t"].dt.floor("h")
    hourly = px.groupby(["coin", "h"])["open"].first().unstack(0)
    r = np.log(hourly).diff()
    out = {}
    for c in r.columns:
        ok = r[c].notna() & r["BTC"].notna()
        out[c] = 1.0 if ok.sum() < 500 or c == "BTC" else float(np.cov(r.loc[ok, c], r.loc[ok, "BTC"])[0, 1] / r.loc[ok, "BTC"].var())
    out["BTC"] = 1.0
    return out


def nw_mean(x, lags=2):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return np.nan, np.nan
    r = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(r.params[0]), float(r.bse[0])


def section_9d(W, names, beta):
    out, detail = [], []
    for n in [m for m in names if m not in BASELINES] + ["vendor_score"]:
        col = f"idx_{n}"
        if col not in W:
            continue
        df = W.reset_index()[["coin", "win", "close", col, "ret_next", "ret_placebo"]].dropna(subset=[col]).sort_values("win")
        # z-score against the coin's previous up to 60 qualifying windows, at least 10
        z = []
        for c, g in df.groupby("coin"):
            v = g[col].to_numpy()
            zz = np.full(len(v), np.nan)
            for i in range(len(v)):
                h = v[max(0, i - 60):i]
                if len(h) >= 10 and np.std(h, ddof=1) > 0:
                    zz[i] = (v[i] - h.mean()) / np.std(h, ddof=1)
            z.append(pd.Series(zz, index=g.index))
        df["z"] = pd.concat(z)
        df = df.dropna(subset=["z"])
        for sample, lo in SORT_SAMPLES:
            d = df[df["win"] >= lo]
            wins = sorted(d["win"].unique())
            prev = {0: {}, 1: {}}
            rec = []
            loco = {c: [] for c in d["coin"].unique()}
            for j, win in enumerate(wins):
                g = d[d["win"] == win].dropna(subset=["ret_next"])
                if len(g) < 6:
                    continue
                k_top, k_bot = int(np.ceil(len(g) / 3)), int(np.floor(len(g) / 3))
                g = g.sort_values("z")
                bot, top = g.iloc[:k_bot], g.iloc[-k_top:]
                w = {**{c: 1 / k_top for c in top["coin"]}, **{c: -1 / k_bot for c in bot["coin"]}}
                sleeve = int((pd.Timestamp(win).hour // 12) % 2)
                to = sum(abs(w.get(c, 0) - prev[sleeve].get(c, 0)) for c in set(w) | set(prev[sleeve]))
                prev[sleeve] = w
                gross = top["ret_next"].mean() - bot["ret_next"].mean()
                plc = top["ret_placebo"].mean() - bot["ret_placebo"].mean()
                pb = np.mean([beta.get(c, 1) for c in top["coin"]]) - np.mean([beta.get(c, 1) for c in bot["coin"]])
                rec.append({"win": win, "coins": len(g), "gross": gross, "turnover": to, "placebo": plc,
                            "beta_long_minus_short": pb,
                            "net10": gross - to * 0.0010 / 2, "net30": gross - to * 0.0030 / 2})
                for c in loco:
                    gg = g[g["coin"] != c]
                    if len(gg) < 6:
                        continue
                    kt, kb = int(np.ceil(len(gg) / 3)), int(np.floor(len(gg) / 3))
                    loco[c].append(gg.iloc[-kt:]["ret_next"].mean() - gg.iloc[:kb]["ret_next"].mean())
            R = pd.DataFrame(rec)
            if R.empty:
                continue
            R["model"], R["sample"] = n, sample
            detail.append(R)
            res = {"model": n, "sample": sample, "windows": len(R), "mean_coins": R["coins"].mean()}
            for k in ("gross", "net10", "net30", "placebo"):
                mu, se = nw_mean(R[k])
                res[f"{k}_bp"], res[f"{k}_t"] = mu * 1e4, mu / se if se else np.nan
                if k == "gross":
                    res["gross_ci_low_bp"], res["gross_ci_high_bp"] = (mu - 1.96 * se) * 1e4, (mu + 1.96 * se) * 1e4
                    res["mde_bp"] = 2.8 * se * 1e4
            res["turnover_per_formation"] = R["turnover"].mean()
            res["beta_long_minus_short"] = R["beta_long_minus_short"].mean()
            lc = {c: np.mean(v) * 1e4 for c, v in loco.items() if len(v) > 5}
            res["loco_min_bp"], res["loco_max_bp"] = min(lc.values()), max(lc.values())
            res["loco_min_coin"] = min(lc, key=lc.get)
            res["loco_max_coin"] = max(lc, key=lc.get)
            out.append(res)
    return pd.DataFrame(out), (pd.concat(detail) if detail else pd.DataFrame())


# ---------------------------------------------------------------- figures
def figures(cal, rel_models, p, models):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    levels = ["none", "direction_only", "explicit"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharey=True)
    colors = {"jev": "#2b5d8a", "claude_sonnet5": "#c2603b", "qwen_next_token": "#5b8a3c", "qwen_written": "#8a6d2b",
              "vendor_lr": "#9aa4ad", "base_rate": "#c9c9c9"}
    for i, q in enumerate(("q2", "q3")):
        for j, lev in enumerate(levels):
            ax = axes[i, j]
            c = cal[(cal["question"] == q) & (cal["level"] == lev)]
            first = c[c["model"] == c["model"].iloc[0]] if len(c) else c
            ax.plot(first["tone_bin"], first["realised_yes"], color="black", lw=2, marker="o", ms=4, label="realised share of yes")
            for mdl in rel_models:
                cc = c[c["model"] == mdl]
                if len(cc):
                    ax.plot(cc["tone_bin"], cc["mean_p"], color=colors.get(mdl, "#555"), lw=1.6, marker="s", ms=3, label=mdl)
            ax.set_title(f"{'Q2 forecast' if q == 'q2' else 'Q3 description'}, {lev.replace('_', ' ')}", fontsize=9)
            ax.set_xticks([1, 2, 3, 4, 5]); ax.tick_params(labelsize=8)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if i == 1:
                ax.set_xlabel("vendor tone quintile (edges fixed on Feb-Mar)", fontsize=8)
            if j == 0:
                ax.set_ylabel("share of yes / mean probability", fontsize=8)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "conditional_calibration.png", dpi=160); plt.close(fig)

    test = (p["split"] == PRIMARY).to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, q in zip(axes, ("q2", "q3")):
        y = p.loc[test, f"y_{q}"].to_numpy(float)
        ax.plot([0, 1], [0, 1], color="#c9c9c9", lw=1, ls="--")
        for mdl in rel_models:
            pr = models[mdl][q][test]
            if np.all(np.isnan(pr)):
                continue
            b = pd.qcut(pd.Series(pr).rank(method="first"), 10, labels=False)
            g = pd.DataFrame({"p": pr, "y": y, "b": b}).groupby("b").mean()
            ax.plot(g["p"], g["y"], color=colors.get(mdl, "#555"), marker="o", ms=3, lw=1.5, label=mdl)
        ax.set_title(f"Reliability, {PRIMARY} split, {'Q2 forecast' if q == 'q2' else 'Q3 description'}", fontsize=9)
        ax.set_xlabel("mean stated probability (10 equal-count bins)", fontsize=8); ax.set_ylabel("share of yes", fontsize=8)
        ax.tick_params(labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "reliability.png", dpi=160); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", help="model prediction files to analyse (default: all present)")
    ap.add_argument("--ext", action="store_true", help="the extension sample (PREREG addendum 1)")
    a = ap.parse_args()
    if a.ext:
        use_extension()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    p, models = load()
    zs = [n for n in models if n not in BASELINES and (not a.models or n in a.models)]
    names = zs + BASELINES
    prices = pd.read_parquet(C.PRICES)
    temps = fit_temps(p, models, zs)
    (OUT / "temperatures.json").write_text(json.dumps(temps, indent=1))

    a9, slopes, cal = section_9a(p, models, names, rng)
    a9.to_csv(OUT / "9a_forecast_or_describe.csv", index=False); slopes.to_csv(OUT / "9a_error_slopes.csv", index=False)
    cal.to_csv(OUT / "9a_conditional_calibration.csv", index=False)
    b9, diffs = section_9b(p, models, names, rng, temps)
    b9.to_csv(OUT / "9b_probability_scores.csv", index=False); diffs.to_csv(OUT / "9b_paired_differences.csv", index=False)
    c9, ov, W = section_9c(p, models, names, prices)
    c9.to_csv(OUT / "9c_index_agreement.csv", index=False); ov.to_csv(OUT / "9c_third_overlap.csv", index=False)
    d9, det = section_9d(W, names, betas(p, prices))
    d9.to_csv(OUT / "9d_sort.csv", index=False); det.to_csv(OUT / "9d_sort_windows.csv", index=False)
    figures(cal, zs + ["vendor_lr"], p, models)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

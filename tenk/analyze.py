"""Step 5: analyses A-C of plans/TENK_STUDY_PLAN.md, frozen before the full model runs.

    python -m tenk.analyze

Inputs: data/processed/tenk_universe.parquet (H1 truth), tenk_beta.parquet (Bitcoin beta, holdings ratio),
tenk_passages.parquet (keyword count), and the model caches llm_outputs/tenk/{jev,claude}_{jev,claude}.jsonl.
Sample: operating companies (funds and trusts excluded) with a passage. Firms are independent observations, so
intervals come from a bootstrap over firms (2,000 draws).

A (primary): H1 log loss, Jev minus Claude, paired, on companies with an H1 truth (ASU 2023-08 adopters; fair value
   without activity facts unscored). Secondary: Brier, AUROC, calibration intercept and slope, reliability bins,
   a keyword baseline (logistic regression of the truth on log(1 + keyword count), out-of-fold over 5 folds),
   and a list of disagreements (|p - truth| > 0.5) for inspection.
B (primary): Spearman correlation of E1 expected centrality (3 p_core + 2 p_material + 1 p_minor + 0 p_general)
   with the Dimson Bitcoin beta, per model; and the coefficient on E1 (standardised) in an OLS of the beta on E1,
   the holdings ratio (missing = 0), log(1 + keyword count) and SIC two-digit dummies (groups with at least 10
   firms, others pooled), robust (HC1) standard errors. Secondary: E2 in place of E1, the weekly beta, the holdings
   ratio's own correlation, and high-beta firms without holdings.
C: Jev-Claude agreement per question (correlation; share on the same side of 0.5), tokens, cost, latency.
Writes results/tenk/analysis/*.csv and a reliability figure.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import config
from tenk.ask import E1_ORDER, Q, cache, parse_claude, parse_jev
from tenk.beta import OUT as BETA
from tenk.passages import OUT as PASSAGES
from tenk.truth import h1 as apply_rulings
from tenk.universe import OUT as UNIVERSE, RES

OUT = RES / "analysis"
EPS, B, SEED = 1e-6, 2000, 0
BETA_SE_MAX = 0.5          # amendment 3: Part B's primary sample drops betas with a standard error above 0.5
WEIGHTS = {"core": 3, "material": 2, "minor": 1, "general_risk": 0}


def ll(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calib(y, p):
    x = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
    try:
        r = sm.Logit(y, sm.add_constant(x)).fit(disp=0)
        return float(r.params[0]), float(r.params[1])
    except Exception:
        return np.nan, np.nan


def boot(n, rng):
    return [rng.integers(0, n, n) for _ in range(B)]


def answers(jev_cache="jev_jev", claude_cache="claude_claude"):
    J, Cl = cache(jev_cache)[1], cache(claude_cache)[1]
    rows = []
    for a, r in J.items():
        rows.append({"adsh": a, "model": "jev", **parse_jev(r["response"]),
                     "tokens": r["response"]["usage"]["input_tokens"], "ms": r.get("ms")})
    for a, r in Cl.items():
        p, ok = parse_claude(r["text"])
        rows.append({"adsh": a, "model": "claude", **p, "parse_ok": ok, "tokens": r["input_tokens"],
                     "out_tokens": r["output_tokens"], "ms": r.get("ms")})
    A = pd.DataFrame(rows)
    A["E1_score"] = sum(WEIGHTS[k] * A[f"E1_{k}"] for k in E1_ORDER)
    return A


def frame(A):
    u = apply_rulings(pd.read_parquet(UNIVERSE))
    b = pd.read_parquet(BETA)
    ps = pd.read_parquet(PASSAGES)[["adsh", "status", "keyword_per_10k"]]
    u = u[~u["is_fund"]].merge(b, on="cik", how="left").merge(ps, on="adsh", how="left")
    u = u[u["status"] == "ok"]
    wide = A.pivot_table(index="adsh", columns="model", values=[*Q, "E1_score"]).dropna(how="all")
    wide.columns = [f"{m}_{q}" for q, m in wide.columns]
    return u.merge(wide.reset_index(), on="adsh", how="inner")


def part_a(d, rng):
    s = d[d["h1_truth"].notna() & d["jev_H1"].notna() & d["claude_H1"].notna()].reset_index(drop=True)
    y = s["h1_truth"].to_numpy()
    X = np.log1p(s[["keyword_per_10k"]].to_numpy())
    kw = np.zeros(len(s))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        kw[te] = LogisticRegression().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    P = {"jev": s["jev_H1"].to_numpy(), "claude": s["claude_H1"].to_numpy(), "keyword": kw}
    # amendment 2: hard cases = middle third of the keyword count among scored firms, plus firms the keyword baseline
    # misclassifies at the threshold that maximises Youden's J on the truth (both set from the truth data alone)
    q1, q2 = np.quantile(s["keyword_per_10k"], [1 / 3, 2 / 3])
    grid = np.unique(kw)
    j = [((kw >= t) & (y == 1)).sum() / max(y.sum(), 1) + ((kw < t) & (y == 0)).sum() / max((1 - y).sum(), 1) - 1 for t in grid]
    t_star = grid[int(np.argmax(j))]
    hard = ((s["keyword_per_10k"] >= q1) & (s["keyword_per_10k"] <= q2)).to_numpy() | ((kw >= t_star) != (y == 1))
    draws = boot(len(s), rng)
    rows = []
    for k, p in P.items():
        a, b = calib(y, p)
        lo, hi = np.percentile([ll(y[i], p[i]) for i in draws], [2.5, 97.5])
        rows.append({"model": k, "firms": len(s), "holders": int(y.sum()), "log_loss": ll(y, p), "ll_low": lo,
                     "ll_high": hi, "brier": float(np.mean((p - y) ** 2)), "auroc": roc_auc_score(y, p),
                     "calib_intercept": a, "calib_slope": b, "mean_p": float(p.mean())})
    diffs = []
    for a_, b_ in (("jev", "claude"), ("jev", "keyword"), ("claude", "keyword")):
        f = lambda i: ll(y[i], P[a_][i]) - ll(y[i], P[b_][i])
        lo, hi = np.percentile([f(i) for i in draws], [2.5, 97.5])
        diffs.append({"comparison": f"{a_} minus {b_}", "sample": "all scored", "firms": len(s),
                      "diff_log_loss": f(np.arange(len(s))), "ci_low": lo, "ci_high": hi, "primary": a_ == "jev" and b_ == "claude"})
    hi_idx = np.where(hard)[0]
    yh = y[hi_idx]
    hd = [rng.choice(hi_idx, len(hi_idx)) for _ in range(B)]
    for a_, b_ in (("jev", "claude"), ("jev", "keyword"), ("claude", "keyword")):
        f = lambda i: ll(y[i], P[a_][i]) - ll(y[i], P[b_][i])
        lo, hi = np.percentile([f(i) for i in hd], [2.5, 97.5])
        diffs.append({"comparison": f"{a_} minus {b_}", "sample": f"hard cases (t*={t_star:.3f})", "firms": len(hi_idx),
                      "holders": int(yh.sum()), "diff_log_loss": f(hi_idx), "ci_low": lo, "ci_high": hi, "primary": False,
                      "auroc_a": roc_auc_score(yh, P[a_][hi_idx]) if 0 < yh.sum() < len(yh) else np.nan,
                      "auroc_b": roc_auc_score(yh, P[b_][hi_idx]) if 0 < yh.sum() < len(yh) else np.nan})
    rel = []
    for k in ("jev", "claude"):
        q = pd.qcut(pd.Series(P[k]).rank(method="first"), 10, labels=False)
        g = pd.DataFrame({"p": P[k], "y": y, "b": q}).groupby("b").mean()
        rel += [{"model": k, "bin": i, "mean_p": r.p, "share_yes": r.y} for i, r in g.iterrows()]
    dis = s.assign(jev_err=np.abs(P["jev"] - y), claude_err=np.abs(P["claude"] - y))
    dis = dis[(dis["jev_err"] > 0.5) | (dis["claude_err"] > 0.5)][["name", "h1_truth", "crypto_fair_value", "jev_H1", "claude_H1"]]
    return pd.DataFrame(rows), pd.DataFrame(diffs), pd.DataFrame(rel), dis


def part_b(d, rng):
    s_all = d[d["beta_dimson"].notna()].copy()
    s = s_all[s_all["beta_dimson_se"] <= BETA_SE_MAX].copy()
    s["holdings_ratio"] = s["holdings_ratio"].fillna(0).clip(upper=5)
    s["log_kw"] = np.log1p(s["keyword_per_10k"])
    s["sic2"] = s["sic"].astype(str).str[:2]
    big = s["sic2"].value_counts()
    s["sic_g"] = np.where(s["sic2"].map(big) >= 10, s["sic2"], "other")
    dummies = pd.get_dummies(s["sic_g"], prefix="sic", drop_first=True, dtype=float)
    rows = []
    for target in ("beta_dimson", "beta_weekly"):
        for m in ("jev", "claude"):
            for q in ("E1_score", "E2"):
                t = s[s[f"{m}_{q}"].notna() & s[target].notna()].reset_index(drop=True)
                x, yb = t[f"{m}_{q}"].to_numpy(), t[target].to_numpy()
                rho = spearmanr(x, yb).statistic
                draws = boot(len(t), rng)
                lo, hi = np.percentile([spearmanr(x[i], yb[i]).statistic for i in draws], [2.5, 97.5])
                z = (x - x.mean()) / x.std()
                X = pd.concat([pd.Series(z, name="text"), t[["holdings_ratio", "log_kw"]].reset_index(drop=True),
                               dummies.loc[t.index if False else s.index[s[f"{m}_{q}"].notna() & s[target].notna()]].reset_index(drop=True)], axis=1)
                f = sm.OLS(yb, sm.add_constant(X)).fit(cov_type="HC1")
                rows.append({"target": target, "model": m, "measure": q, "firms": len(t), "spearman": rho,
                             "sp_low": lo, "sp_high": hi, "coef_text_std": f.params["text"], "t_text": f.tvalues["text"],
                             "coef_holdings": f.params["holdings_ratio"], "coef_log_kw": f.params["log_kw"], "r2": f.rsquared,
                             "primary": target == "beta_dimson" and q == "E1_score"})
    # robustness for amendment 3: all firms, unfiltered Spearman, and a precision-weighted regression (1 / SE^2)
    s_all["holdings_ratio"] = s_all["holdings_ratio"].fillna(0).clip(upper=5)
    s_all["log_kw"] = np.log1p(s_all["keyword_per_10k"])
    for m in ("jev", "claude"):
        t = s_all[s_all[f"{m}_E1_score"].notna()]
        z = (t[f"{m}_E1_score"] - t[f"{m}_E1_score"].mean()) / t[f"{m}_E1_score"].std()
        X = sm.add_constant(pd.DataFrame({"text": z.to_numpy(), "holdings_ratio": t["holdings_ratio"].to_numpy(), "log_kw": t["log_kw"].to_numpy()}))
        f = sm.WLS(t["beta_dimson"].to_numpy(), X, weights=1 / np.maximum(t["beta_dimson_se"].to_numpy(), 1e-3) ** 2).fit(cov_type="HC1")
        rows.append({"target": "beta_dimson, all firms (robustness)", "model": m, "measure": "E1_score", "firms": len(t),
                     "spearman": spearmanr(t[f"{m}_E1_score"], t["beta_dimson"]).statistic,
                     "coef_text_std": f.params["text"], "t_text": f.tvalues["text"], "note": "precision-weighted WLS"})
    hr = spearmanr(s["holdings_ratio"], s["beta_dimson"]).statistic
    rows.append({"target": "beta_dimson", "model": "holdings_ratio", "measure": "XBRL", "firms": len(s), "spearman": hr})
    hb = s[(s["holdings_ratio"] == 0) & (s["beta_dimson"] > s["beta_dimson"].quantile(0.9))][["name", "beta_dimson", "jev_E1_score", "claude_E1_score"]]
    return pd.DataFrame(rows), hb


def part_c(A, d):
    rows = []
    for q in [*Q, "E1_score"]:
        x, y = d[f"jev_{q}"], d[f"claude_{q}"]
        ok = x.notna() & y.notna()
        same = np.mean((x[ok] > (1.5 if q == "E1_score" else 0.5)) == (y[ok] > (1.5 if q == "E1_score" else 0.5)))
        rows.append({"question": q, "firms": int(ok.sum()), "corr": float(np.corrcoef(x[ok], y[ok])[0, 1]), "same_side": float(same)})
    eff = A.groupby("model").agg(filings=("adsh", "size"), tokens_median=("tokens", "median"), ms_median=("ms", "median"))
    eff["usd_total"] = [A.loc[A.model == "jev", "tokens"].sum() / 1e6 * 0.042 if m == "jev" else
                        (A.loc[A.model == "claude", "tokens"].sum() * 2 + A.loc[A.model == "claude", "out_tokens"].sum() * 10) / 1e6
                        for m in eff.index]
    return pd.DataFrame(rows), eff.reset_index()


def main(jev_cache="jev_jev", claude_cache="claude_claude"):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    A = answers(jev_cache, claude_cache)
    d = frame(A)
    a, adiff, rel, dis = part_a(d, rng)
    b, hb = part_b(d, rng)
    c, eff = part_c(A, d)
    for name, t in (("A_h1_scores", a), ("A_h1_paired", adiff), ("A_reliability", rel), ("A_disagreements", dis),
                    ("B_exposure", b), ("B_high_beta_no_holdings", hb), ("C_agreement", c), ("C_efficiency", eff)):
        t.to_csv(OUT / f"{name}.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(a.round(3).to_string(index=False)); print(adiff.round(4).to_string(index=False))
        print(b.round(3).to_string(index=False)); print(c.round(3).to_string(index=False)); print(eff.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

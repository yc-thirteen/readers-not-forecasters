"""Claude Sonnet 5.5 (Claude Code subagents) on 1,000 study-2 pairs, compared with Jev on the same pairs.

    python -m study2.sonnet55_eval <folder with items.csv and answers_XX.csv>

NOT the frozen Claude Sonnet 5 arm. Added 12 November 2026 at the user's request. Differences from the plan:
- model: the current Sonnet (5.5) through Claude Code subagents, not claude-sonnet-5 through the API; its training
  data reaches into 2026, so it may have seen prices from the sample period (look-ahead risk);
- 100 pairs per subagent conversation, both questions per item, so earlier answers can influence later ones;
- no latency or cost comparison is possible.
Pairs: the pre-drawn subsamples sub500_test (16-30 April) and sub500_ext (May-October).
Leakage check: if Sonnet 5.5 does much better than Jev on Q3 for event headlines (which state no move), or shows
forecasting skill on Q2, memorised prices are the likely reason.
Writes results/study2/sonnet55/{preds.parquet, comparison.csv, paired_differences.csv}.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression

from study2 import config as C
from study2.analyze import Boot, auroc, calib, corr, logloss

OUT = C.ROOT / "results" / "study2" / "sonnet55"


def main(folder):
    folder = Path(folder)
    items = pd.read_csv(folder / "items.csv")
    ans = pd.concat([pd.read_csv(f) for f in sorted(folder.glob("answers_*.csv"))])
    ans.columns = [c.strip().lower() for c in ans.columns]
    ans = ans.drop_duplicates("item")
    m = items.merge(ans, on="item", how="left")
    missing = int(m[["q2", "q3"]].isna().any(axis=1).sum())
    m[["q2", "q3"]] = m[["q2", "q3"]].clip(0, 1).fillna(0.5)          # unparsed -> 0.5, counted (plan Section 6)
    OUT.mkdir(parents=True, exist_ok=True)
    m[["pair_id", "period", "q2", "q3"]].rename(columns={"q2": "p_q2", "q3": "p_q3"}).to_parquet(OUT / "preds.parquet", index=False)

    p = pd.read_parquet(C.EXT_PAIRS)
    jev = pd.read_parquet(C.EXT_OUT / "preds" / "jev.parquet").set_index("pair_id")
    tr = p[p["split"] == "train"]
    base = {q: tr[f"y_{q}"].mean() for q in ("q2", "q3")}
    vend = {q: LogisticRegression(C=1e6).fit(tr[["score"]], tr[f"y_{q}"]) for q in ("q2", "q3")}
    d = p.set_index("pair_id").loc[m["pair_id"]].reset_index()
    d["period"] = m["period"].to_numpy()
    P = {"sonnet55": {q: m[q].to_numpy(float) for q in ("q2", "q3")},
         "jev": {q: jev.loc[d["pair_id"], f"p_{q}"].to_numpy() for q in ("q2", "q3")},
         "vendor_lr": {q: vend[q].predict_proba(d[["score"]])[:, 1] for q in ("q2", "q3")},
         "base_rate": {q: np.full(len(d), base[q]) for q in ("q2", "q3")}}
    rows, diffs = [], []
    rng = np.random.default_rng(0)
    for per in ("febapr", "mayoct", "both"):
        S = (d["period"] == per).to_numpy() if per != "both" else np.ones(len(d), bool)
        for lev in ("all", "none", "direction_only", "explicit"):
            k = S & ((d["info_level"] == lev).to_numpy() if lev != "all" else True)
            dd = d[k]
            bt = Boot(dd["day"].to_numpy(), rng)
            tone = dd["score"].to_numpy(float)
            for name, pr in P.items():
                r = {"period": per, "level": lev, "model": name, "pairs": int(k.sum()), "days": dd["day"].nunique()}
                for q in ("q2", "q3"):
                    y, x = dd[f"y_{q}"].to_numpy(float), pr[q][k]
                    r[f"{q}_logloss"], r[f"{q}_auroc"] = logloss(y, x), auroc(y, x)
                    r[f"{q}_calib_slope"] = calib(y, x)[1]
                    r[f"{q}_mean_p"] = float(x.mean())
                    X = sm.add_constant(tone)
                    r[f"{q}_tone_error_slope"] = float(np.linalg.lstsq(X, x - y, rcond=None)[0][1])
                s2, s3 = pr["q2"][k] - 0.5, pr["q3"][k] - 0.5
                r["corr_q2_q3"], r["same_sign"] = corr(s2, s3), float(np.mean(np.sign(s2) == np.sign(s3)))
                r["corr_q2_tone"], r["corr_q3_tone"] = corr(s2, tone), corr(s3, tone)
                rows.append(r)
            for q in ("q2", "q3"):
                y = dd[f"y_{q}"].to_numpy(float)
                a, b, v = P["sonnet55"][q][k], P["jev"][q][k], P["vendor_lr"][q][k]
                for lab, x1, x2 in (("sonnet55 minus jev", a, b), ("sonnet55 minus vendor_lr", a, v), ("jev minus vendor_lr", b, v)):
                    f = lambda i: logloss(y[i], x1[i]) - logloss(y[i], x2[i])
                    lo, hi = bt.ci(f)
                    diffs.append({"period": per, "level": lev, "question": q, "comparison": lab,
                                  "diff_log_loss": f(np.arange(len(y))), "ci_low": lo, "ci_high": hi})
                f = lambda i: auroc(y[i], a[i]) - auroc(y[i], b[i])
                lo, hi = bt.ci(f)
                diffs.append({"period": per, "level": lev, "question": q, "comparison": "AUROC sonnet55 minus jev",
                              "diff_log_loss": f(np.arange(len(y))), "ci_low": lo, "ci_high": hi})
    comp, dif = pd.DataFrame(rows), pd.DataFrame(diffs)
    comp.to_csv(OUT / "comparison.csv", index=False); dif.to_csv(OUT / "paired_differences.csv", index=False)
    print(f"answers missing (set to 0.5): {missing} of {len(m)}")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(comp[comp.level == "all"].round(3).to_string(index=False))
        print(dif[dif.level.isin(["all", "none"])].round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])

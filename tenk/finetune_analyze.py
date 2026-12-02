"""Analysis of the ModernBERT holdings models (PREREG amendment 5), on the Mac after the laptop run.

    python -m tenk.finetune_analyze [RESULTS_DIR]

RESULTS_DIR holds the laptop outputs (ft_n{n}_f{k}.csv with adsh, p_holder; frozen_embeddings.npz); it defaults to
results/tenk/finetune/, where they are copied. Everything is out of fold: firm i is scored by models fitted on
training firms of the other four folds only (tenk/finetune_folds.parquet), using the nested subsets of
tenk/finetune_subsets.json.

Models at each training size n (25, 50, 100, 200, all):
  finetuned  ModernBERT trained end to end on the laptop (read from the csv files);
  frozen     L2 logistic regression on the standardised mean-pooled embeddings, C from {0.001, ..., 10} by inner
             5-fold out-of-fold log loss on the training subset;
  jev_recal, claude_recal  one-parameter logistic recalibration (logit of the raw H1 probability, sklearn defaults,
             as in tenk/extra.py), fitted on the same subset;
  keyword    logistic regression on log(1 + keyword count), fitted on the same subset.
Raw Jev and Claude (no labels) are reported for reference. Primary: log loss of finetuned at n = all against
jev_recal and claude_recal at n = all, paired bootstrap over firms (2,000 draws, seed 0). Everything is repeated
against the hand-corrected truth (16 more holders, results/tenk/analysis/hand_check_16_holders.md), scoring the same
predictions; the models were trained on the pre-registered labels only.
Writes results/tenk/finetune/{curve,paired,oof_predictions,frozen_C}.csv; the paper's figure and table are drawn by
writeup/build_tables_figures.py.
"""
import re, json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from tenk import analyze as T

HERE = Path(T.__file__).parent
OUT = T.RES / "finetune"
SIZES = ("25", "50", "100", "200", "all")
CS = (0.001, 0.01, 0.1, 1, 10)
HAND = T.OUT / "hand_check_16_holders.md"


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def hand_adsh():
    acc = re.findall(r"edgar/data/\d+/(\d{18})/", HAND.read_text())
    a = [f"{x[:10]}-{x[10:12]}-{x[12:]}" for x in acc]
    assert len(set(a)) == 16, len(set(a))
    return set(a)


def frozen_fit(X, y):
    """Standardise, pick C by inner 5-fold out-of-fold log loss, refit on the whole subset."""
    best = None
    for C in CS:
        p = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            sc = StandardScaler().fit(X[tr])
            p[te] = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(X[tr]), y[tr]).predict_proba(sc.transform(X[te]))[:, 1]
        score = T.ll(y, p)
        if best is None or score < best[0]:
            best = (score, C)
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=best[1], max_iter=5000).fit(sc.transform(X), y)
    return (lambda Z: m.predict_proba(sc.transform(Z))[:, 1]), best[1]


def predictions(res):
    folds = pd.read_parquet(HERE / "finetune_folds.parquet")
    subsets = json.loads((HERE / "finetune_subsets.json").read_text())
    d = T.frame(T.answers()).set_index("adsh")
    s = folds.join(d[["jev_H1", "claude_H1", "keyword_per_10k"]], on="adsh")
    assert s[["jev_H1", "claude_H1", "keyword_per_10k"]].notna().all().all()
    z = np.load(res / "frozen_embeddings.npz")
    emb = pd.DataFrame(z["emb"], index=z["adsh"]).loc[s["adsh"]].to_numpy()
    feats = {"jev_recal": logit(s["jev_H1"].to_numpy())[:, None], "claude_recal": logit(s["claude_H1"].to_numpy())[:, None],
             "keyword": np.log1p(s[["keyword_per_10k"]].to_numpy()), "frozen": emb}
    pos = {a: i for i, a in enumerate(s["adsh"])}
    y = s["h1_truth"].to_numpy().astype(int)
    rows, chosen = [], []
    for n in SIZES:
        P = {k: np.full(len(s), np.nan) for k in [*feats, "finetuned"]}
        for k in range(5):
            te = np.where(s["fold"].to_numpy() == k)[0]
            tr = np.array([pos[a] for a in subsets[str(k)][n]])
            assert set(s["fold"].iloc[tr]) <= set(range(5)) - {k}
            for name, X in feats.items():
                if name == "frozen":
                    f, C = frozen_fit(X[tr], y[tr]); P[name][te] = f(X[te]); chosen.append({"n": n, "fold": k, "C": C})
                else:
                    P[name][te] = LogisticRegression().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            ft = pd.read_csv(res / f"ft_n{n}_f{k}.csv").set_index("adsh")["p_holder"]
            assert set(ft.index) == set(s["adsh"].iloc[te]), (n, k)
            P["finetuned"][te] = ft.loc[s["adsh"].iloc[te]].to_numpy()
        for name, p in P.items():
            assert np.isfinite(p).all(), (n, name)
            rows.append(pd.DataFrame({"adsh": s["adsh"], "n": n, "model": name, "p": p}))
    raw = [pd.DataFrame({"adsh": s["adsh"], "n": "none", "model": m, "p": s[f"{m}_H1"].to_numpy()}) for m in ("jev", "claude")]
    return pd.concat(rows + raw, ignore_index=True), s[["adsh", "h1_truth"]], pd.DataFrame(chosen)


def score(oof, truth, hand):
    out_c, out_p = [], []
    for version in ("pre-registered", "hand-corrected"):
        t = truth.copy()
        if version == "hand-corrected":
            t.loc[t["adsh"].isin(hand), "h1_truth"] = 1
        y = t["h1_truth"].to_numpy().astype(int)
        draws = T.boot(len(y), np.random.default_rng(T.SEED))
        W = oof.pivot_table(index="adsh", columns=["model", "n"], values="p").loc[t["adsh"]]
        for (m, n) in W.columns:
            p = W[(m, n)].to_numpy()
            b = [T.ll(y[i], p[i]) for i in draws]
            out_c.append({"truth": version, "model": m, "n": n, "firms": len(y), "holders": int(y.sum()),
                          "log_loss": T.ll(y, p), "ll_low": np.percentile(b, 2.5), "ll_high": np.percentile(b, 97.5),
                          "auroc": roc_auc_score(y, p), "calib_slope": T.calib(y, p)[1]})
        pairs = [(("finetuned", "all"), ("jev_recal", "all"), True), (("finetuned", "all"), ("claude_recal", "all"), True),
                 (("finetuned", "all"), ("jev", "none"), False), (("finetuned", "all"), ("claude", "none"), False),
                 (("frozen", "all"), ("claude_recal", "all"), False), (("finetuned", "all"), ("keyword", "all"), False)]
        pairs += [(("finetuned", n), ("frozen", n), False) for n in SIZES]
        pairs += [(("finetuned", n), ("claude_recal", n), False) for n in SIZES if n != "all"]   # n = all is primary
        for a, b_, primary in pairs:
            pa, pb = W[a].to_numpy(), W[b_].to_numpy()
            f = lambda i: T.ll(y[i], pa[i]) - T.ll(y[i], pb[i])
            lo, hi = np.percentile([f(i) for i in draws], [2.5, 97.5])
            out_p.append({"truth": version, "comparison": f"{a[0]} (n={a[1]}) minus {b_[0]} (n={b_[1]})",
                          "primary": primary and version == "pre-registered",
                          "diff_log_loss": f(np.arange(len(y))), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(out_c), pd.DataFrame(out_p)


def recalibrated_finetuned(oof, truth):
    """Exploratory (added after the results): the same one-step logistic correction for fine-tuned ModernBERT, fitted
    on the out-of-fold predictions of the other four folds and applied to the fifth, against recalibrated Jev and Claude."""
    y = truth["h1_truth"].to_numpy().astype(int)
    fold = pd.read_parquet(HERE / "finetune_folds.parquet").set_index("adsh").loc[truth["adsh"], "fold"].to_numpy()
    W = oof.pivot_table(index="adsh", columns=["model", "n"], values="p").loc[truth["adsh"]]
    draws = T.boot(len(y), np.random.default_rng(T.SEED))
    rows = []
    for n in SIZES:
        x, q = logit(W[("finetuned", n)].to_numpy())[:, None], np.zeros(len(y))
        for k in range(5):
            q[fold == k] = LogisticRegression().fit(x[fold != k], y[fold != k]).predict_proba(x[fold == k])[:, 1]
        r = {"n": n, "log_loss": T.ll(y, q), "auroc": roc_auc_score(y, q), "calib_slope": T.calib(y, q)[1]}
        for b in ("jev_recal", "claude_recal"):
            pb = W[(b, n)].to_numpy()
            f = lambda i: T.ll(y[i], q[i]) - T.ll(y[i], pb[i])
            lo, hi = np.percentile([f(i) for i in draws], [2.5, 97.5])
            r.update({f"minus_{b}": f(np.arange(len(y))), f"minus_{b}_low": lo, f"minus_{b}_high": hi})
        rows.append(r)
    return pd.DataFrame(rows)


def main(res=None):
    res = Path(res) if res else OUT
    OUT.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # inner folds at n = 25 have only 4 holders
        oof, truth, chosen = predictions(res)
    curve, paired = score(oof, truth, hand_adsh())
    oof.to_csv(OUT / "oof_predictions.csv", index=False)
    curve.to_csv(OUT / "curve.csv", index=False)
    paired.to_csv(OUT / "paired.csv", index=False)
    chosen.to_csv(OUT / "frozen_C.csv", index=False)
    rf = recalibrated_finetuned(oof, truth); rf.to_csv(OUT / "extra_finetuned_recalibrated.csv", index=False)
    pd.set_option("display.width", 200)
    print(curve.round(4).to_string(index=False)); print(paired.round(4).to_string(index=False))
    print(chosen.groupby("n")["C"].agg(list)); print(rf.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

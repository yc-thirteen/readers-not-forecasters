"""Score the frozen BTC models on May-October (pre-registration: ext_btc/PREREG.md, primary test 1).

    python -m ext_btc.score

Writes predictions_ext/<model>.parquet (same columns as predictions/), results/ext_btc/ext_metrics.csv and
results/ext_btc/ext_bootstrap.csv. Every model is fitted on the data-v1 training split only.
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import config, data
from common.evaluate import ece, per_headline, sharpe, strategy
from ext_btc.build import PATH, btc_minutes
from ext_btc.jev_ext import read as read_jev
from models.jev import FEATURES, answers as jev_answers, parse
from models.temperature_scale import scale

OUT = config.RESULTS_DIR / "ext_btc"
PRED = config.ROOT / "predictions_ext"
COLS = list(config.PROB_COLS)
N_BOOT, SEED = 2000, 0


def fit_lr(X, y):
    m = LogisticRegression(C=1e6, max_iter=1000).fit(X, y)
    order = [list(m.classes_).index(c) for c in config.CLASSES]
    return lambda Z: m.predict_proba(Z)[:, order]


def predictions(ext):
    train = data.load("train")
    y = train[config.TARGET].to_numpy()
    mom = lambda df: (df["ret_pre_1h"] / (df["vol_pre_1h"] * np.sqrt(60))).to_numpy()[:, None]
    sc = lambda df: df["score"].to_numpy()[:, None]
    base = train[config.TARGET].value_counts(normalize=True).reindex(config.CLASSES).to_numpy()
    P = {"base_rate": np.tile(base, (len(ext), 1)), "uniform": np.full((len(ext), 3), 1 / 3),
         "momentum": fit_lr(mom(train), y)(mom(ext)), "vendor_score": fit_lr(sc(train), y)(sc(ext))}
    # Jev: the raw answers, the train-fitted temperature, and the logit on Jev's answers (frozen settings)
    raw = read_jev()
    missing = set(ext["id"]) - set(raw)
    if missing:
        raise SystemExit(f"{len(missing)} headlines have no Jev answer; run `python -m ext_btc.jev_ext` first")
    A = pd.DataFrame([{"id": i, **parse(raw[i]["response"])} for i in ext["id"]])
    A.to_parquet(OUT / "jev_answers_ext.parquet", index=False)
    P["jev"] = A[COLS].to_numpy(float)
    T = json.loads((config.PRED_DIR / "val" / "jev_tscaled.json").read_text())["temperature"]
    P["jev_tscaled"] = scale(P["jev"], T)
    C = json.loads((config.PRED_DIR / "val" / "jev_features_logit.json").read_text())["C"]
    At = jev_answers("train")
    mu, sd = At[FEATURES].mean(), At[FEATURES].std()
    ytr = data.load("train").set_index("id").loc[At["id"], config.TARGET].to_numpy()
    m = LogisticRegression(C=C, max_iter=2000).fit(((At[FEATURES] - mu) / sd).to_numpy(), ytr)
    order = [list(m.classes_).index(c) for c in config.CLASSES]
    P["jev_features_logit"] = m.predict_proba(((A[FEATURES] - mu) / sd).to_numpy())[:, order]
    cl = PRED / "claude_sonnet5.parquet"
    if cl.exists():                                   # frozen Claude Sonnet 5 arm (addendum), if it has been run
        c = pd.read_parquet(cl).set_index("id").loc[ext["id"]]
        P["claude_sonnet5"] = c[COLS].to_numpy(float)
        Tc = json.loads((config.PRED_DIR / "val" / "claude_sonnet5_tscaled.json").read_text())["temperature"]
        P["claude_sonnet5_tscaled"] = scale(P["claude_sonnet5"], Tc)
    kv = PRED / "kev4b.parquet"
    if kv.exists():                                   # retrained Kev-4B (addendum 2), imported by ext_btc.import_kev
        P["kev4b"] = pd.read_parquet(kv).set_index("id").loc[ext["id"]][COLS].to_numpy(float)
    PRED.mkdir(exist_ok=True)
    for k, v in P.items():
        if k in ("claude_sonnet5", "kev4b"):
            continue                                  # keep the runner's / importer's file
        df = ext[["id"]].copy()
        df[COLS] = v
        df["pred"] = np.array(config.CLASSES)[v.argmax(1)]
        df["model"], df["split"] = k, "ext"
        df.to_parquet(PRED / f"{k}.parquet", index=False)
    return P, {"jev_temperature": T, "jev_logit_C": C}


def skill(pred, y):
    q, s = pd.Series(pred).value_counts(normalize=True), pd.Series(y).value_counts(normalize=True)
    return float((pred == y).mean() - sum(q.get(c, 0) * s.get(c, 0) for c in config.CLASSES))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ext = pd.read_parquet(PATH)
    P, info = predictions(ext)
    mo = btc_minutes()
    y, r = ext[config.TARGET].to_numpy(), ext[config.RETURN].to_numpy()
    day = ext["entry_time"].dt.floor("D").to_numpy()
    days = np.array(sorted(pd.unique(day)))
    by = {d: np.where(day == d)[0] for d in days}
    rng = np.random.default_rng(SEED)
    draws = [np.concatenate([by[d] for d in rng.choice(days, len(days))]) for _ in range(N_BOOT)]
    per, rows, boot = {}, [], []
    for k, v in P.items():
        df = ext[["id", "entry_time", config.TARGET, config.RETURN]].copy()
        df[COLS] = v
        df["pred"] = np.array(config.CLASSES)[v.argmax(1)]
        h = per_headline(df)
        per[k] = h
        sig = v[:, 0] - v[:, 2]
        d0, to = strategy(df.sort_values("entry_time"), mo, 0)
        d10, _ = strategy(df.sort_values("entry_time"), mo, config.COST_BP_ROUND_TRIP)
        rows.append({"model": k, "n": len(df), "days": len(days), "accuracy": h["correct"].mean(),
                     "skill_vs_class_matched": skill(df["pred"].to_numpy(), y) if k not in ("base_rate", "uniform") else np.nan,
                     "logloss": h["logloss"].mean(), "brier": h["brier"].mean(),
                     "ece": ece(h["conf"].to_numpy(), h["correct"].to_numpy()),
                     "corr_next_1h": np.corrcoef(sig, r)[0, 1] if sig.std() > 0 else np.nan,
                     "sharpe_gross": sharpe(d0), "sharpe_10bp": sharpe(d10), "daily_turnover": to})
    table = pd.DataFrame(rows).set_index("model")
    for k, h in per.items():
        sig = P[k][:, 0] - P[k][:, 2]
        pred = np.array(config.CLASSES)[P[k].argmax(1)]
        for ref in ("uniform", "base_rate"):
            if k == ref:
                continue
            diff = h["logloss"].to_numpy() - per[ref]["logloss"].to_numpy()
            b = [diff[i].mean() for i in draws]
            boot.append({"model": k, "metric": f"logloss minus {ref}", "value": diff.mean(),
                         "ci_low": np.percentile(b, 2.5), "ci_high": np.percentile(b, 97.5)})
        if k not in ("base_rate", "uniform"):
            b = [skill(pred[i], y[i]) for i in draws]
            boot.append({"model": k, "metric": "skill vs class-matched guess", "value": table.loc[k, "skill_vs_class_matched"],
                         "ci_low": np.percentile(b, 2.5), "ci_high": np.percentile(b, 97.5), "mde": 2.8 * np.std(b)})
            if sig.std() > 0:
                b = [np.corrcoef(sig[i], r[i])[0, 1] for i in draws]
                boot.append({"model": k, "metric": "corr(p_up - p_down, next 1h return)", "value": table.loc[k, "corr_next_1h"],
                             "ci_low": np.percentile(b, 2.5), "ci_high": np.percentile(b, 97.5), "mde": 2.8 * np.std(b)})
    boot = pd.DataFrame(boot)
    table.to_csv(OUT / "ext_metrics.csv"); boot.to_csv(OUT / "ext_bootstrap.csv", index=False)
    (OUT / "ext_settings.json").write_text(json.dumps(info, indent=1))
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(table.round(4).to_string()); print(boot.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

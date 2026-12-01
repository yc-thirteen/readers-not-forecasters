"""Simple baselines, fit on train and written for val (and test with --final).

    python -m models.baselines            # val predictions
    python -m models.baselines --final    # also test predictions, once, at the end

base_rate     training-period frequency of each class, same for every headline
uniform       1/3 for every class: the "no information" forecast (its log loss is ln 3; its accuracy is
              meaningless, since ties go to the first class)
momentum      multinomial logistic regression on BTC's volatility-scaled return in the hour before entry
vendor_score  multinomial logistic regression on the katelabs tone score
"""
import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression

from common import config, data, latency, predictions

ap = argparse.ArgumentParser()
ap.add_argument("--final", action="store_true")
ap.add_argument("--only", nargs="+", help="run only these baselines")
args = ap.parse_args()
splits = ["val", "test"] if args.final else ["val"]

train = data.load("train")
y = train[config.TARGET].to_numpy()


def momentum_x(df):
    return (df["ret_pre_1h"] / (df["vol_pre_1h"] * np.sqrt(60))).to_numpy()[:, None]


def score_x(df):
    return df["score"].to_numpy()[:, None]


def fit_lr(X):
    m = LogisticRegression(C=1e6, max_iter=1000).fit(X, y)
    order = [list(m.classes_).index(c) for c in config.CLASSES]
    return lambda Z: m.predict_proba(Z)[:, order]


base = train[config.TARGET].value_counts(normalize=True).reindex(config.CLASSES).to_numpy()
models = {
    "base_rate": (lambda Z: np.tile(base, (len(Z), 1)), lambda df: np.zeros((len(df), 1))),
    "uniform": (lambda Z: np.full((len(Z), len(config.CLASSES)), 1 / len(config.CLASSES)),
                lambda df: np.zeros((len(df), 1))),
    "momentum": (fit_lr(momentum_x(train)), momentum_x),
    "vendor_score": (fit_lr(score_x(train)), score_x),
}

for split in splits:
    df = data.load(split)
    for name, (predict, feats) in models.items():
        if args.only and name not in args.only:
            continue
        X = feats(df)
        P = predict(X)
        out = df[["id"]].copy()
        out[list(config.PROB_COLS)] = P
        ms = latency.measure(lambda row: predict(row[None, :]), X)
        out["latency_ms"] = np.nan
        out.loc[out.index[config.LATENCY_WARMUP:config.LATENCY_WARMUP + len(ms)], "latency_ms"] = ms
        path = predictions.save(out, name, split, info={"fit_on": "train", "features": name})
        print(f"{split} {name}: {path.relative_to(config.ROOT)}")

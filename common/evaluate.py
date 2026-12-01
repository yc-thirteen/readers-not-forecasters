"""Score every prediction file for one split with the same code.

    python -m common.evaluate --split val
    python -m common.evaluate --split test --final     # once, at the end, together

Writes results/<split>_metrics.csv, results/<split>_bootstrap.csv, results/<split>_calibration.png.

Trading rule (the proposal's "combine each hour's signals into one position"): each headline's
signal p_up - p_down is held for the HORIZON after its entry minute. At every minute the BTC
position is the average signal of the headlines active then (0 if none), so it stays in [-1, 1].
Costs are charged on every change in position: half the round-trip cost per unit traded.
Sharpe is annualised from daily P&L with sqrt(365), since BTC trades every day.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from . import config, data, predictions


def per_headline(df):
    P = df[list(config.PROB_COLS)].to_numpy(float)
    P = np.clip(P, config.LOGLOSS_EPS, 1)
    P = P / P.sum(1, keepdims=True)
    y = df[config.TARGET].map({c: i for i, c in enumerate(config.CLASSES)}).to_numpy()
    onehot = np.eye(len(config.CLASSES))[y]
    return pd.DataFrame({
        "logloss": -np.log(P[np.arange(len(y)), y]),
        "brier": ((P - onehot) ** 2).sum(1),
        "correct": (df["pred"].to_numpy() == df[config.TARGET].to_numpy()).astype(float),
        "conf": P.max(1),
    }, index=df.index)


def ece(conf, correct, bins=config.ECE_BINS):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total


def strategy(df, minute_open, cost_bp):
    """Daily P&L (simple returns) of the BTC strategy for one model."""
    start = df["entry_time"].min().floor("D")
    end = df["entry_time"].max() + pd.Timedelta(minutes=config.HORIZON_MIN)
    grid = minute_open.loc[start:end + pd.Timedelta(minutes=1)]
    t = grid.index[:-1]
    ret = (grid.to_numpy()[1:] / grid.to_numpy()[:-1]) - 1
    pos_of = {ts: i for i, ts in enumerate(t)}
    add = np.zeros(len(t) + 1)
    cnt = np.zeros(len(t) + 1)
    sig = (df["p_up"] - df["p_down"]).to_numpy()
    for e, s in zip(df["entry_time"], sig):
        i = pos_of[e]
        j = min(i + config.HORIZON_MIN, len(t))
        add[i] += s; add[j] -= s
        cnt[i] += 1; cnt[j] -= 1
    s_sum, n = np.cumsum(add)[:-1], np.cumsum(cnt)[:-1]
    pos = np.divide(s_sum, n, out=np.zeros_like(s_sum), where=n > 0)
    turnover = np.abs(np.diff(np.concatenate([[0.0], pos])))
    pnl = pos * ret - turnover * cost_bp / 2 / 1e4
    daily = pd.Series(pnl, index=t).groupby(t.floor("D")).sum()
    return daily, turnover.sum() / len(daily)


def sharpe(daily):
    sd = daily.std(ddof=1)
    return np.nan if sd == 0 else daily.mean() / sd * np.sqrt(365)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--final", action="store_true", help="required to score the test split")
    ap.add_argument("--reference", default="base_rate", help="model the bootstrap compares against")
    ap.add_argument("--models", nargs="+", help="score only these prediction files (default: all)")
    ap.add_argument("--out", help="folder for the output files (default: results/)")
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        raise SystemExit("The test split is scored once, at the end, with --final (see PROTOCOL.md).")

    truth = data.load(args.split)[["id", "entry_time", config.TARGET, config.RETURN]]
    minute_open = pd.read_parquet(config.MINUTES)["open"]
    preds = predictions.load_all(args.split)
    if args.models:
        preds = {k: preds[k] for k in args.models}
    if not preds:
        raise SystemExit(f"no prediction files in {config.PRED_DIR / args.split}")

    rows, per, daily = [], {}, {}
    for name, p in preds.items():
        predictions.validate(p, args.split)
        df = truth.merge(p, on="id", validate="one_to_one").sort_values("entry_time")
        h = per_headline(df)
        h["day"] = df["entry_time"].dt.floor("D").to_numpy()
        per[name] = h
        r = {"model": name, "n": len(df),
             "accuracy": h["correct"].mean(),
             "balanced_accuracy": balanced_accuracy_score(df[config.TARGET], df["pred"]),
             "logloss": h["logloss"].mean(), "brier": h["brier"].mean(),
             "ece": ece(h["conf"].to_numpy(), h["correct"].to_numpy()),
             "latency_ms_median": df["latency_ms"].median(),
             "parse_fail_rate": (1 - df["parse_ok"].mean()) if "parse_ok" in df else 0.0}
        for c in config.COST_GRID:
            d, to = strategy(df, minute_open, c)
            r[f"sharpe_{c}bp"] = sharpe(d)
            if c == config.COST_BP_ROUND_TRIP:
                daily[name] = d
                r["mean_daily_ret_bp"] = d.mean() * 1e4
                r["daily_turnover"] = to
        rows.append(r)
    table = pd.DataFrame(rows).set_index("model").sort_values("logloss")

    # Day-level bootstrap of differences against the reference model.
    ref = args.reference if args.reference in per else table.index[-1]
    days = np.array(sorted(per[ref]["day"].unique()))
    rng = np.random.default_rng(config.BOOTSTRAP_SEED)
    draws = rng.choice(len(days), size=(config.BOOTSTRAP_N, len(days)))
    boot = []
    for name in per:
        # Probability metrics: difference against the reference model on the same resampled days.
        if name != ref:
            for k, col in (("logloss", "logloss"), ("correct", "accuracy")):
                a = per[name].groupby("day")[k].agg(["sum", "count"]).reindex(days)
                b = per[ref].groupby("day")[k].agg(["sum", "count"]).reindex(days)
                v = [a["sum"].to_numpy()[dr].sum() / a["count"].to_numpy()[dr].sum()
                     - b["sum"].to_numpy()[dr].sum() / b["count"].to_numpy()[dr].sum() for dr in draws]
                boot.append({"model": name, "vs": ref, "metric": col,
                             "value": table.loc[name, col] - table.loc[ref, col],
                             "ci_low": np.percentile(v, 2.5), "ci_high": np.percentile(v, 97.5)})
        # Sharpe: each model's own Sharpe, since a reference's Sharpe is not a natural zero.
        d = daily[name].reindex(days).fillna(0).to_numpy()
        v = np.array([sharpe(pd.Series(d[dr])) for dr in draws])
        col = f"sharpe_{config.COST_BP_ROUND_TRIP}bp"
        boot.append({"model": name, "vs": "level", "metric": col, "value": table.loc[name, col],
                     "ci_low": np.nanpercentile(v, 2.5), "ci_high": np.nanpercentile(v, 97.5)})
    boot = pd.DataFrame(boot)
    bh = minute_open.loc[days[0]:days[-1] + pd.Timedelta(days=1)]
    bh = bh.groupby(bh.index.floor("D")).first().pct_change().dropna()

    out = config.ROOT / args.out if args.out else config.RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{args.split}_metrics.csv")
    boot.to_csv(out / f"{args.split}_bootstrap.csv", index=False)
    calibration_plot(per, out / f"{args.split}_calibration.png", args.split)
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.precision", 4):
        print(table)
        print(f"\nContext: buy-and-hold BTC Sharpe over these {len(bh)} days = {sharpe(bh):.2f}")
        print(f"\nDay bootstrap, {config.BOOTSTRAP_N} draws over {len(days)} days "
              f"(log loss and accuracy as differences vs {ref}; Sharpe as levels):")
        print(boot.to_string(index=False))


def calibration_plot(per, path, split):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    edges = np.linspace(0, 1, config.ECE_BINS + 1)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--", label="perfect calibration")
    for name, h in per.items():
        idx = np.clip(np.digitize(h["conf"], edges[1:-1]), 0, config.ECE_BINS - 1)
        g = h.groupby(idx).agg(conf=("conf", "mean"), acc=("correct", "mean"), n=("conf", "size"))
        g = g[g["n"] >= 20]
        ax.plot(g["conf"], g["acc"], marker="o", lw=1.5, label=name)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="stated probability of predicted class",
           ylabel="share correct", title=f"Calibration, {split} ({config.TARGET})")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

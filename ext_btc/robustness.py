"""Two robustness checks of the original study, repeated on May-October (added after ext_btc/PREREG.md).

    python -m ext_btc.robustness

1. Horizons: the frozen next-hour predictions scored against the 15-minute and 4-hour labels (frozen k), log loss
   minus the uniform forecast, as in the original analysis/horizons.
2. News timing: correlation of the vendor score and Jev's p_up - p_down with BTC's log return over windows before
   and after each headline (24h, 1h and 15m before entry; publication to entry; 15m, 1h, 4h and 24h after entry).
Day-cluster bootstrap, 2,000 draws. Writes results/ext_btc/horizons_ext.csv and news_timing_ext.csv.
"""
import numpy as np
import pandas as pd

from common import config
from common.evaluate import per_headline
from ext_btc.build import PATH, btc_minutes

OUT = config.RESULTS_DIR / "ext_btc"
PRED = config.ROOT / "predictions_ext"
N_BOOT, SEED = 2000, 0


def main():
    rng = np.random.default_rng(SEED)
    d = pd.read_parquet(PATH)
    day = d["entry_time"].dt.floor("D").to_numpy()
    days = np.array(sorted(pd.unique(day)))
    by = {x: np.where(day == x)[0] for x in days}
    draws = [np.concatenate([by[x] for x in rng.choice(days, len(days))]) for _ in range(N_BOOT)]

    rows = []
    models = ["base_rate", "momentum", "vendor_score", "jev", "jev_tscaled", "jev_features_logit", "claude_sonnet5", "claude_sonnet5_tscaled"]
    for hz in ("15m", "1h", "4h"):
        lab = f"label_{hz}"
        uni = d[["id", lab]].rename(columns={lab: config.TARGET}).copy()
        uni[list(config.PROB_COLS)] = 1 / 3
        uni["pred"] = "up"
        lu = per_headline(uni)["logloss"].to_numpy()
        for m in models:
            p = pd.read_parquet(PRED / f"{m}.parquet").set_index("id").loc[d["id"]].reset_index()
            df = p.assign(**{config.TARGET: d[lab].to_numpy()})
            diff = per_headline(df)["logloss"].to_numpy() - lu
            b = [diff[i].mean() for i in draws]
            rows.append({"horizon": hz, "model": m, "logloss_minus_uniform": diff.mean(),
                         "ci_low": np.percentile(b, 2.5), "ci_high": np.percentile(b, 97.5)})
    hz_t = pd.DataFrame(rows)

    px = btc_minutes()
    f = lambda t: px.reindex(pd.DatetimeIndex(t)).to_numpy()
    e = d["entry_time"]
    p0 = f(e)
    win = {"24h before": np.log(p0 / f(e - pd.Timedelta(hours=24))), "1h before": np.log(p0 / f(e - pd.Timedelta(hours=1))),
           "15m before": np.log(p0 / f(e - pd.Timedelta(minutes=15))),
           "publication to entry": np.log(p0 / f(pd.to_datetime(d["published_at"], utc=True).dt.ceil("1min"))),
           "15m after": d["ret_15m"].to_numpy(), "1h after": d["ret_1h"].to_numpy(), "4h after": d["ret_4h"].to_numpy(),
           "24h after": np.log(f(e + pd.Timedelta(hours=24)) / p0)}
    jev = pd.read_parquet(PRED / "jev.parquet").set_index("id").loc[d["id"]]
    sig = {"vendor score": d["score"].to_numpy(float), "jev": (jev["p_up"] - jev["p_down"]).to_numpy()}
    rows = []
    for sname, s in sig.items():
        for wname, y in win.items():
            ok = np.isfinite(y)
            c = lambda i: np.corrcoef(s[i][ok[i]], y[i][ok[i]])[0, 1]
            b = [c(i) for i in draws]
            rows.append({"signal": sname, "window": wname, "corr": c(np.arange(len(d))),
                         "ci_low": np.percentile(b, 2.5), "ci_high": np.percentile(b, 97.5), "n": int(ok.sum())})
    nt = pd.DataFrame(rows)
    hz_t.to_csv(OUT / "horizons_ext.csv", index=False); nt.to_csv(OUT / "news_timing_ext.csv", index=False)
    with pd.option_context("display.width", 200):
        print(hz_t.round(4).to_string(index=False)); print(nt.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

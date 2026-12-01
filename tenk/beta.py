"""Step 2b: each company's Bitcoin beta and holdings ratio (plans/TENK_STUDY_PLAN.md, ground truth 2).

    python -m tenk.beta

- Link: CIK to Compustat gvkey and primary US issue (comp.company.cik, priusa).
- Daily total return from comp.secd: tri = prccd / ajexdi * trfd (trfd missing -> carried forward, else 1).
- Bitcoin: Binance BTCUSDT one-minute open at 4:00 pm New York time on each trading day (handles daylight saving),
  so Monday's return includes the weekend. Market: S&P 500 daily (comp.idx_daily, gvkeyx 000003).
- Daily regression from the day after the 10-K filing to 31 October 2026, at least 100 trading days:
      r_i,t = a + b0 btc_t + b1 btc_t-1 + c spx_t + e;  Dimson beta = b0 + b1.
  Weekly robustness (Friday to Friday, last trading day of the week): r = a + b btc + c spx.
- Holdings ratio: crypto fair value / market value (prccd x cshoc) on the last trading day at or before the
  fiscal period end.
Writes data/processed/tenk_beta.parquet and results/tenk/beta_summary.md.
"""
import os
import zipfile

import numpy as np
import pandas as pd
import statsmodels.api as sm
import wrds

from common import config
from study2 import config as C2
from tenk.universe import OUT as UNIVERSE, RES

OUT = config.ROOT / "data" / "processed" / "tenk_beta.parquet"
END = pd.Timestamp("2026-10-31")


def btc_4pm(dates):
    frames = []
    for z in sorted(C2.BINANCE.glob("BTCUSDT-1m-2026-*.zip")) + sorted(C2.BINANCE.glob("BTCUSDT-1m-2025-12*.zip")):
        with zipfile.ZipFile(z) as f:
            frames.append(pd.read_csv(f.open(f.namelist()[0]), header=None, usecols=[0, 1], names=["t", "open"]))
    k = pd.concat(frames)
    t = k["t"].astype("int64")
    k["t"] = pd.to_datetime(np.where(t > 1e15, t // 1000, t), unit="ms", utc=True)
    s = k.drop_duplicates("t").set_index("t")["open"].sort_index()
    stamps = pd.DatetimeIndex([pd.Timestamp(d).tz_localize("America/New_York") + pd.Timedelta(hours=16) for d in dates]).tz_convert("UTC")
    return pd.Series(s.reindex(stamps).to_numpy(), index=pd.DatetimeIndex(dates))


def main():
    u = pd.read_parquet(UNIVERSE)
    u = u[~u["is_fund"]].copy()
    u["cik_s"] = u["cik"].astype(int).astype(str).str.zfill(10)
    user = [l.split(":")[3] for l in open(os.path.expanduser("~/.pgpass")) if "wrds" in l.split(":")[0]][0]
    db = wrds.Connection(wrds_username=user, verbose=False)
    link = db.raw_sql("select gvkey, cik, priusa, conm from comp.company where cik is not null")
    link["cik_s"] = link["cik"].astype(str).str.zfill(10)
    u = u.merge(link[["cik_s", "gvkey", "priusa"]], on="cik_s", how="left")
    gv = tuple(u["gvkey"].dropna().unique())
    px = db.raw_sql(f"""select gvkey, iid, datadate, prccd, ajexdi, trfd, cshoc from comp.secd
                        where gvkey in {gv} and datadate between '2025-06-01' and '2026-11-11'""", date_cols=["datadate"])
    spx = db.raw_sql("""select datadate, prccd from comp.idx_daily where gvkeyx='000003'
                        and datadate between '2025-12-01' and '2026-11-11'""", date_cols=["datadate"])
    db.close()
    for c in ("prccd", "ajexdi", "trfd", "cshoc"):
        px[c] = pd.to_numeric(px[c], errors="coerce").astype(float)
    spx["prccd"] = pd.to_numeric(spx["prccd"], errors="coerce").astype(float)
    px = px.merge(u[["gvkey", "priusa"]].drop_duplicates(), left_on=["gvkey", "iid"], right_on=["gvkey", "priusa"])
    px = px.sort_values(["gvkey", "datadate"])
    px["trfd"] = px.groupby("gvkey")["trfd"].ffill().fillna(1.0)
    px["tri"] = px["prccd"] / px["ajexdi"] * px["trfd"]
    px["ret"] = px.groupby("gvkey")["tri"].pct_change()
    spx = spx.set_index("datadate")["prccd"].sort_index()
    days = spx.index[spx.index <= pd.Timestamp("2026-11-11")]
    btc = btc_4pm(days)
    mkt = pd.DataFrame({"btc": np.log(btc).diff(), "spx": np.log(spx.reindex(days)).diff()})
    mkt["btc_lag"] = mkt["btc"].shift(1)
    rows = []
    for r in u.itertuples():
        out = {"cik": r.cik, "gvkey": r.gvkey}
        if pd.isna(r.gvkey):
            rows.append(out); continue
        g = px[px["gvkey"] == r.gvkey].set_index("datadate")
        fy = g[g.index <= pd.Timestamp(r.period_ending)].tail(1)
        if len(fy):
            out["mkt_value_fy"] = float(fy["prccd"].iloc[0] * fy["cshoc"].iloc[0])
        d = pd.concat([np.log1p(g["ret"].astype(float)).rename("r"), mkt.astype(float)], axis=1, join="inner")
        d = d[(d.index > pd.Timestamp(r.file_date)) & (d.index <= END)].dropna()
        out["days"] = len(d)
        if len(d) >= 100:
            f = sm.OLS(d["r"], sm.add_constant(d[["btc", "btc_lag", "spx"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
            V = f.cov_params()
            out["beta_dimson_se"] = float(np.sqrt(V.loc["btc", "btc"] + V.loc["btc_lag", "btc_lag"] + 2 * V.loc["btc", "btc_lag"]))
            out.update({"beta_dimson": f.params["btc"] + f.params["btc_lag"], "beta_btc": f.params["btc"],
                        "beta_btc_t": f.tvalues["btc"], "beta_spx": f.params["spx"], "r2": f.rsquared})
            w = d[["r", "btc", "spx"]].resample("W-FRI").sum()
            w = w[w.index.isin(w.index)].iloc[1:]
            fw = sm.OLS(w["r"], sm.add_constant(w[["btc", "spx"]])).fit()
            out["beta_weekly"], out["weeks"] = fw.params["btc"], len(w)
        rows.append(out)
    b = pd.DataFrame(rows)
    b["holdings_ratio"] = u["crypto_fair_value"].to_numpy() / b["mkt_value_fy"]
    b.to_parquet(OUT, index=False)
    ok = b["beta_dimson"].notna()
    lines = [f"- operating companies: {len(b)}; linked to Compustat: {int(b['gvkey'].notna().sum())}; "
             f"with at least 100 trading days: {int(ok.sum())}",
             f"- Dimson beta: median {b.loc[ok, 'beta_dimson'].median():.3f}, 90th percentile "
             f"{b.loc[ok, 'beta_dimson'].quantile(.9):.3f}, max {b.loc[ok, 'beta_dimson'].max():.2f}",
             f"- correlation of daily Dimson beta with weekly beta: {b.loc[ok, ['beta_dimson', 'beta_weekly']].corr().iloc[0, 1]:.2f}",
             f"- holders (H1 = yes) vs non-holders, median Dimson beta: "
             f"{b.loc[ok & (u['h1_truth'].to_numpy() == 1), 'beta_dimson'].median():.3f} vs "
             f"{b.loc[ok & (u['h1_truth'].to_numpy() == 0), 'beta_dimson'].median():.3f}"]
    (RES / "beta_summary.md").write_text("# Bitcoin betas (step 2b)\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

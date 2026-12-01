"""Turn Jev's cached replies into the prediction file and the Jev-only tables (plan 9B consistency checks, 9C).

    python -m study2.jev_build

Writes results/study2/preds/jev.parquet (pair_id, p_q2, p_q3) and results/study2/analysis/jev_*.csv:
  jev_consistency.csv   repeat check (spread over three runs), negation check, separate vs bundled requests,
                        Noul vs two-option Choice (both option orders)
  jev_cost.csv          tokens per request, dollars per 1,000 pairs, latency, failures
"""
import json

import numpy as np
import pandas as pd

from study2 import config as C
from study2.jev_run import cache_path, read_cache, sample

PRICE_PER_MTOK = 0.042        # TypeSafe list price, input tokens; output tokens are free
OUT = C.OUT / "analysis"


def nouls(r):
    return {k: v["noul"] for k, v in r["response"]["answers"].items() if v.get("type") == "noul"}


def build_ext():
    """Extension: Jev predictions for every pair of the academic file (main cache for Feb-Apr, ext cache for May-Oct)."""
    pairs = pd.read_parquet(C.EXT_PAIRS)
    cache = {**read_cache("main"), **read_cache("ext")}
    missing = set(pairs["pair_id"]) - set(cache)
    if missing:
        raise SystemExit(f"{len(missing)} extension pairs have no Jev answer; run `python -m study2.jev_run ext` first")
    pred = pd.DataFrame([{"pair_id": k, **{f"p_{q}": v for q, v in nouls(cache[k]).items()}} for k in pairs["pair_id"]])
    (C.EXT_OUT / "preds").mkdir(parents=True, exist_ok=True)
    pred.to_parquet(C.EXT_OUT / "preds" / "jev.parquet", index=False)
    ext = read_cache("ext")
    tok = np.array([r["response"]["usage"]["input_tokens"] for r in ext.values()])
    print(f"extension: {len(pred):,} pairs; {len(ext):,} new requests, ${tok.sum() / 1e6 * PRICE_PER_MTOK:.2f}; "
          f"models {sorted({r['response']['model'] for r in ext.values()})}")


def main():
    import sys
    if "--ext" in sys.argv:
        return build_ext()
    OUT.mkdir(parents=True, exist_ok=True)
    (C.OUT / "preds").mkdir(parents=True, exist_ok=True)
    pairs = pd.read_parquet(C.PAIRS)
    main_c = read_cache("main")
    missing = set(pairs["pair_id"]) - set(main_c)
    if missing:
        raise SystemExit(f"{len(missing)} pairs have no Jev answer; run `python -m study2.jev_run main` first")
    pred = pd.DataFrame([{"pair_id": k, **{f"p_{q}": v for q, v in nouls(r).items()}} for k, r in main_c.items()])
    pred = pred[pred["pair_id"].isin(pairs["pair_id"])]
    pred.to_parquet(C.OUT / "preds" / "jev.parquet", index=False)
    models = sorted({r["response"]["model"] for r in main_c.values()})
    frozen = sorted({r["frozen_sha"] for r in main_c.values()})

    rows = []
    M = pred.set_index("pair_id")
    rep = read_cache("repeat")
    if rep:
        R = pd.DataFrame([{"pair": k.split("|")[0], "run": int(k.split("|")[1]), **nouls(r)} for k, r in rep.items()])
        for q in ("q2", "q3"):
            w = R.pivot(index="pair", columns="run", values=q)
            sd = w.std(axis=1, ddof=0)
            rows.append({"check": "repeat (3 runs)", "question": q, "pairs": len(w), "mean_sd": sd.mean(),
                         "max_sd": sd.max(), "share_any_change": float((w.nunique(axis=1) > 1).mean()),
                         "mean_abs_diff_vs_main": float((w.sub(M.loc[w.index, f"p_{q}"], axis=0)).abs().mean().mean())})
    neg = read_cache("negation")
    if neg:
        N = pd.DataFrame([{"pair": k, **nouls(r)} for k, r in neg.items()]).set_index("pair")
        for q in ("q2", "q3"):
            gap = N[q] + M.loc[N.index, f"p_{q}"] - 1           # p(same or lower) - (1 - p(strictly higher))
            rows.append({"check": "negation", "question": q, "pairs": len(N), "mean_gap": gap.mean(),
                         "mean_abs_gap": gap.abs().mean(), "share_abs_gap_over_0.1": float((gap.abs() > 0.1).mean()),
                         "mean_p_plus_p_neg": float((N[q] + M.loc[N.index, f"p_{q}"]).mean())})
    sep = read_cache("separate")
    if sep:
        S = pd.DataFrame([{"pair": k.split("|")[0], "q": k.split("|")[1], "p": nouls(r)[k.split("|")[1]]}
                          for k, r in sep.items()]).pivot(index="pair", columns="q", values="p")
        for q in ("q2", "q3"):
            d = S[q] - M.loc[S.index, f"p_{q}"]
            rows.append({"check": "separate vs bundled request", "question": q, "pairs": len(S),
                         "mean_abs_diff": d.abs().mean(), "max_abs_diff": d.abs().max(),
                         "corr": float(np.corrcoef(S[q], M.loc[S.index, f"p_{q}"])[0, 1])})
    ch = read_cache("choice")
    if ch:
        recs = []
        for k, r in ch.items():
            a = r["response"]["answers"]
            recs.append({"pair": k, **{f"{q}_{o}": a[f"{q}_{o}"]["probabilities"]["yes"]
                                       for q in ("q2", "q3") for o in ("yesfirst", "nofirst")}})
        X = pd.DataFrame(recs).set_index("pair")
        for q in ("q2", "q3"):
            avg = (X[f"{q}_yesfirst"] + X[f"{q}_nofirst"]) / 2
            rows.append({"check": "Choice (avg of orders) vs Noul", "question": q, "pairs": len(X),
                         "mean_abs_diff": float((avg - M.loc[X.index, f"p_{q}"]).abs().mean()),
                         "corr": float(np.corrcoef(avg, M.loc[X.index, f"p_{q}"])[0, 1]),
                         "mean_order_gap_yesfirst_minus_nofirst": float((X[f"{q}_yesfirst"] - X[f"{q}_nofirst"]).mean()),
                         "mean_abs_order_gap": float((X[f"{q}_yesfirst"] - X[f"{q}_nofirst"]).abs().mean())})
    pd.DataFrame(rows).to_csv(OUT / "jev_consistency.csv", index=False)

    cost = []
    for mode in ("main", "separate", "choice", "repeat", "negation", "reports"):
        c = read_cache(mode)
        if not c:
            continue
        tok = np.array([r["response"]["usage"]["input_tokens"] for r in c.values()])
        nq = np.mean([len(r["response"]["answers"]) for r in c.values()])
        cost.append({"mode": mode, "requests": len(c), "questions_per_request": nq, "tokens_per_request": tok.mean(),
                     "usd_total": tok.sum() / 1e6 * PRICE_PER_MTOK,
                     "usd_per_1000_requests": tok.mean() * 1000 / 1e6 * PRICE_PER_MTOK,
                     "usd_per_1000_questions": tok.mean() / nq * 1000 / 1e6 * PRICE_PER_MTOK})
    lat = C.OUT / "jev_latency.json"
    if lat.exists():
        L = json.loads(lat.read_text())
        for k, v in L.items():
            cost.append({"mode": f"latency, {k}", "median_ms": v["median_ms"], "p90_ms": v["p90_ms"], "requests": v["n"]})
    cost = pd.DataFrame(cost)
    cost["answered_by"] = ", ".join(models)
    cost["frozen_sha"] = ", ".join(frozen)
    cost.to_csv(OUT / "jev_cost.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False)); print(cost.round(5).to_string(index=False))


if __name__ == "__main__":
    main()

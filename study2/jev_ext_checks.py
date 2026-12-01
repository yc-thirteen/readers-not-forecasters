"""Jev consistency, wording and request-shape checks repeated on the extension period (May-October 2026).

    python -m study2.jev_ext_checks --key-file K

Added on 12 November 2026 after addendum 1 (which had not re-run these checks); same requests as study2/jev_run.py,
on new subsamples drawn from the extension split with a fixed seed (study2/samples/*_ext.txt):
  sub500_ext (separate requests; two-option Choice, both orders), repeat200_ext (three reruns),
  negation500_ext (complement questions). Results: results/study2/extension/analysis/jev_consistency_ext.csv.
"""
import argparse
import concurrent.futures as cf
import json

import numpy as np
import pandas as pd

from study2 import config as C
from study2.jev_build import nouls
from study2.jev_run import Client, load_key

SEED = 20261113


def draw():
    p = pd.read_parquet(C.EXT_PAIRS)
    e = p[p["split"] == "ext"]
    rng = np.random.default_rng(SEED)
    out = {}
    for name, n in (("sub500_ext", 500), ("repeat200_ext", 200), ("negation500_ext", 500)):
        f = C.SAMPLES / f"{name}.txt"
        if not f.exists():
            f.write_text("\n".join(e.sample(n=n, random_state=rng.integers(1 << 31))["pair_id"].sort_values()) + "\n")
        out[name] = f.read_text().split()
    return p.set_index("pair_id"), out


def jobs(P, S):
    for pid in S["sub500_ext"]:
        h, c = P.at[pid, "headline"], P.at[pid, "coin"]
        for q in ("q2", "q3"):
            yield "separate", f"{pid}|{q}", {"headline": h}, {q: C.jev_noul(q, c)}
        yield "choice", pid, {"headline": h}, {f"{q}_{o}": C.jev_choice(q, c, order) for q in ("q2", "q3")
                                               for o, order in (("yesfirst", ("yes", "no")), ("nofirst", ("no", "yes")))}
    for pid in S["repeat200_ext"]:
        h, c = P.at[pid, "headline"], P.at[pid, "coin"]
        for run in (1, 2, 3):
            yield "repeat", f"{pid}|{run}", {"headline": h}, {"q2": C.jev_noul("q2", c), "q3": C.jev_noul("q3", c)}
    for pid in S["negation500_ext"]:
        h, c = P.at[pid, "headline"], P.at[pid, "coin"]
        yield "negation", pid, {"headline": h}, {"q2": C.jev_noul("q2", c, True), "q3": C.jev_noul("q3", c, True)}


def cache(mode):
    f = C.RAW_OUT / f"jev_ext_{mode}.jsonl"
    return f, ({r["key"]: r for r in map(json.loads, f.read_text().splitlines())} if f.exists() else {})


def summarise():
    M = pd.read_parquet(C.EXT_OUT / "preds" / "jev.parquet").set_index("pair_id")
    rows = []
    _, rep = cache("repeat")
    R = pd.DataFrame([{"pair": k.split("|")[0], "run": int(k.split("|")[1]), **nouls(r)} for k, r in rep.items()])
    for q in ("q2", "q3"):
        w = R.pivot(index="pair", columns="run", values=q)
        rows.append({"check": "repeat (3 runs)", "question": q, "pairs": len(w), "mean_sd": w.std(axis=1, ddof=0).mean(),
                     "mean_abs_diff_vs_main": float(w.sub(M.loc[w.index, f"p_{q}"], axis=0).abs().mean().mean())})
    _, neg = cache("negation")
    N = pd.DataFrame([{"pair": k, **nouls(r)} for k, r in neg.items()]).set_index("pair")
    for q in ("q2", "q3"):
        gap = N[q] + M.loc[N.index, f"p_{q}"] - 1
        rows.append({"check": "negation", "question": q, "pairs": len(N), "mean_p_plus_p_neg": float(gap.mean() + 1),
                     "mean_abs_gap": gap.abs().mean(), "share_abs_gap_over_0.1": float((gap.abs() > 0.1).mean())})
    _, sep = cache("separate")
    S = pd.DataFrame([{"pair": k.split("|")[0], "q": k.split("|")[1], "p": nouls(r)[k.split("|")[1]]}
                      for k, r in sep.items()]).pivot(index="pair", columns="q", values="p")
    for q in ("q2", "q3"):
        d = S[q] - M.loc[S.index, f"p_{q}"]
        rows.append({"check": "separate vs bundled request", "question": q, "pairs": len(S), "mean_abs_diff": d.abs().mean(),
                     "corr": float(np.corrcoef(S[q], M.loc[S.index, f"p_{q}"])[0, 1])})
    _, ch = cache("choice")
    X = pd.DataFrame([{"pair": k, **{f"{q}_{o}": r["response"]["answers"][f"{q}_{o}"]["probabilities"]["yes"]
                                      for q in ("q2", "q3") for o in ("yesfirst", "nofirst")}} for k, r in ch.items()]).set_index("pair")
    for q in ("q2", "q3"):
        avg = (X[f"{q}_yesfirst"] + X[f"{q}_nofirst"]) / 2
        rows.append({"check": "Choice (avg of orders) vs Noul", "question": q, "pairs": len(X),
                     "noul_mean": float(M.loc[X.index, f"p_{q}"].mean()), "choice_mean": float(avg.mean()),
                     "mean_abs_diff": float((avg - M.loc[X.index, f"p_{q}"]).abs().mean()),
                     "corr": float(np.corrcoef(avg, M.loc[X.index, f"p_{q}"])[0, 1]),
                     "mean_abs_order_gap": float((X[f"{q}_yesfirst"] - X[f"{q}_nofirst"]).abs().mean())})
    out = pd.DataFrame(rows)
    out.to_csv(C.EXT_OUT / "analysis" / "jev_consistency_ext.csv", index=False)
    print(out.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-file")
    a = ap.parse_args()
    P, S = draw()
    client = Client(load_key(a.key_file))
    todo = []
    for mode, key, st, qs in jobs(P, S):
        if key not in cache(mode)[1]:
            todo.append((mode, key, st, qs))
    print(f"{len(todo)} requests to make")
    handles = {m: open(cache(m)[0], "a") for m in ("separate", "choice", "repeat", "negation")}
    with cf.ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(client.ask, st, qs): (mode, key) for mode, key, st, qs in todo}
        for fut in cf.as_completed(futs):
            mode, key = futs[fut]
            resp, ms = fut.result()
            handles[mode].write(json.dumps({"key": key, "frozen_sha": C.frozen_sha(), "response": resp}) + "\n")
    for h in handles.values():
        h.close()
    summarise()


if __name__ == "__main__":
    main()

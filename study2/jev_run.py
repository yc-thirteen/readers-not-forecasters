"""Jev (TypeSafe) runs for study 2. Every request and reply is cached in llm_outputs/study2/jev_<mode>.jsonl.

    python -m study2.jev_run <mode> --key-file K

Modes (plan Sections 6, 8, 9B, 9C):
  pilot       pilot_100: both Nouls in one request (format check only, before the freeze)
  main        all pairs: Q2 and Q3 as two Nouls in one request (the primary Jev setup)
  separate    sub500_test: Q2 and Q3 in separate requests (independence check, timing)
  choice      sub500_test: two-option Choice formulation, both option orders (robustness only)
  repeat      repeat200_test: the main request three more times (run 1, 2, 3)
  negation    negation500_test: the exact complement of each question, as two Nouls in one request
  latency     latency_210_val: 10 warm-up + 200 timed calls, for the bundled and the single-question request
  ext         extension pairs (May-October, academic file; PREREG addendum 1): same request as main
  reports     labels_200 headlines: "does this headline report a price move that has already happened?"
The key is read from TYPESAFE_API_KEY or --key-file and never printed or saved.
"""
import argparse
import concurrent.futures as cf
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from study2 import config as C

URL = "https://api.typesafe.ai/v1/systemone"


class Client:
    def __init__(self, key):
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {key}", "Content-Type": "application/json"})

    def ask(self, state, questions, tries=8):
        body = {"model": C.JEV_MODEL, "state": state, "questions": questions}
        wait, err = 1.0, ""
        for _ in range(tries):
            t0 = time.perf_counter()
            try:
                r = self.s.post(URL, json=body, timeout=60)
            except requests.RequestException as e:
                err = repr(e)
            else:
                ms = (time.perf_counter() - t0) * 1000
                if r.status_code == 200:
                    return r.json(), ms
                err = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(err)
                ra = r.headers.get("retry-after")
                if ra:
                    try:
                        wait = max(wait, float(ra))
                    except ValueError:
                        pass
            time.sleep(wait * (1 + random.random() * 0.25))
            wait = min(wait * 2, 60)
        raise RuntimeError(f"gave up: {err}")


def load_key(path):
    k = os.environ.get("TYPESAFE_API_KEY") or (Path(path).expanduser().read_text().strip() if path else "")
    if not k:
        raise SystemExit("no key: set TYPESAFE_API_KEY or pass --key-file")
    return k


def sample(name):
    return (C.SAMPLES / f"{name}.txt").read_text().split()


def cache_path(mode):
    return C.RAW_OUT / f"jev_{mode}.jsonl"


def read_cache(mode):
    p = cache_path(mode)
    if not p.exists():
        return {}
    return {(r["key"]): r for r in map(json.loads, p.read_text().splitlines())}


def requests_for(mode, pairs):
    """Yield (cache key, state, questions) for a mode."""
    P = pairs.set_index("pair_id")
    if mode == "ext":
        for pid, h, coin in P.loc[P["split"] == "ext", ["headline", "coin"]].itertuples():
            yield pid, {"headline": h}, {"q2": C.jev_noul("q2", coin), "q3": C.jev_noul("q3", coin)}
        return
    if mode in ("pilot", "main", "repeat", "negation", "separate", "choice"):
        ids = {"pilot": sample("pilot_100"), "main": list(P.index), "repeat": sample("repeat200_test"),
               "negation": sample("negation500_test"), "separate": sample("sub500_test"),
               "choice": sample("sub500_test")}[mode]
        for pid in ids:
            h, coin = P.at[pid, "headline"], P.at[pid, "coin"]
            st = {"headline": h}
            if mode in ("pilot", "main"):
                yield pid, st, {"q2": C.jev_noul("q2", coin), "q3": C.jev_noul("q3", coin)}
            elif mode == "repeat":
                for run in (1, 2, 3):
                    yield f"{pid}|{run}", st, {"q2": C.jev_noul("q2", coin), "q3": C.jev_noul("q3", coin)}
            elif mode == "negation":
                yield pid, st, {"q2": C.jev_noul("q2", coin, negated=True), "q3": C.jev_noul("q3", coin, negated=True)}
            elif mode == "separate":
                for q in ("q2", "q3"):
                    yield f"{pid}|{q}", st, {q: C.jev_noul(q, coin)}
            elif mode == "choice":
                yield pid, st, {f"{q}_{o}": C.jev_choice(q, coin, order) for q in ("q2", "q3")
                                for o, order in (("yesfirst", ("yes", "no")), ("nofirst", ("no", "yes")))}
    elif mode == "reports":
        lab = pd.read_csv(C.SAMPLES / "labels_key.csv")
        text = pairs.drop_duplicates("id").set_index("id")["headline"]
        q = {"type": "noul", "instructions": "Does `headline` report a price move that has already happened?"}
        for i in lab["id"]:
            yield i, {"headline": text[i]}, {"reports": q}


def run(mode, client, workers):
    pairs = pd.read_parquet(C.EXT_PAIRS if mode == "ext" else C.PAIRS)
    C.RAW_OUT.mkdir(parents=True, exist_ok=True)
    done = read_cache(mode)
    todo = [r for r in requests_for(mode, pairs) if r[0] not in done]
    print(f"{mode}: {len(done)} cached, {len(todo)} to call")
    n = 0
    with open(cache_path(mode), "a") as f, cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(client.ask, st, qs): k for k, st, qs in todo}
        for fut in cf.as_completed(futs):
            resp, ms = fut.result()
            f.write(json.dumps({"key": futs[fut], "frozen_sha": C.frozen_sha(), "ms_concurrent": ms,
                                "response": resp}) + "\n")
            n += 1
            if n % 2000 == 0:
                f.flush()
                print(f"  {n}/{len(todo)}")
    print(f"{mode}: {len(read_cache(mode))} cached")


def latency(client):
    pairs = pd.read_parquet(C.PAIRS).set_index("pair_id")
    ids = sample("latency_210_val")
    out = {}
    for label, qs in (("bundled_q2_q3", lambda c: {"q2": C.jev_noul("q2", c), "q3": C.jev_noul("q3", c)}),
                      ("single_q2", lambda c: {"q2": C.jev_noul("q2", c)})):
        times = []
        for i, pid in enumerate(ids):
            _, ms = client.ask({"headline": pairs.at[pid, "headline"]}, qs(pairs.at[pid, "coin"]))
            if i >= 10:
                times.append(ms)
        out[label] = {"median_ms": float(np.median(times)), "p90_ms": float(np.percentile(times, 90)), "n": len(times),
                      "all_ms": times}
        print(label, round(out[label]["median_ms"], 1), "ms")
    (C.OUT / "jev_latency.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pilot", "main", "ext", "separate", "choice", "repeat", "negation", "latency", "reports"])
    ap.add_argument("--key-file")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    client = Client(load_key(a.key_file))
    if a.mode == "latency":
        latency(client)
    else:
        run(a.mode, client, a.workers)


if __name__ == "__main__":
    main()

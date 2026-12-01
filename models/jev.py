"""Jev (TypeSafe AI), a commercial System One / decision model, zero-shot on the same task as Claude.

    python -m models.jev smoke   --key-file K          # 5 train headlines, print answers (no files written)
    python -m models.jev probe   --key-file K          # contamination probes -> results/jev/probes.json
    python -m models.jev run     --key-file K          # call Jev on train and val (cached, resumable)
    python -m models.jev latency --key-file K          # 10 warm-up + 200 timed one-headline calls on val
    python -m models.jev build                         # write prediction files for train/val
    python -m models.jev run   --key-file K --final    # add the test split, once, at the end
    python -m models.jev build --final

The key is read from TYPESAFE_API_KEY or from --key-file and is never printed or saved.
Model pinned to a versioned ID (not the alias). One request per headline; all questions below share the
headline and are answered independently in parallel (Jev docs). Raw requests and responses go to
llm_outputs/jev_raw/<split>.jsonl.

Prediction files (all frozen in results/jev/JEV_PREREG.md before test is called):
  jev                 the direction question, same information as the Claude prompt (headline only). Asked in
                      two option orders (Jev's docs warn of a first-option bias); probabilities are averaged.
  jev_tscaled         jev with a temperature fitted on train (same rule as models/temperature_scale.py).
  jev_features_logit  multinomial logistic regression on all Jev answers (8 numbers), fit on train labels,
                      L2 penalty C chosen on val log loss from a fixed grid. The outcome-trained decision model.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from common import config, data, latency, predictions

MODEL_ID = "jev-1.14.0"
URL = "https://api.typesafe.ai/v1/systemone"
RAW = config.ROOT / "llm_outputs" / "jev_raw"
OUT = config.RESULTS_DIR / "jev"

# ---- All question wording lives here. Frozen before any result was seen. ----------------------------
_DIR = "Over the hour after `headline` is published, which way will the price of Bitcoin move?"
_CRIT = {
    "up": "Bitcoin's price rises over the next hour.",
    "flat": "Bitcoin's price moves very little over the next hour.",
    "down": "Bitcoin's price falls over the next hour.",
}
QUESTIONS = {
    "direction_a": {"type": "choice", "instructions": _DIR,
                    "criteria": {k: _CRIT[k] for k in ("up", "flat", "down")}},
    "direction_b": {"type": "choice", "instructions": _DIR,
                    "criteria": {k: _CRIT[k] for k in ("down", "flat", "up")}},
    "good_news": {"type": "noul", "instructions": "Is `headline` good news for the price of Bitcoin?",
                  "criteria": {"true": "The news gives investors a reason to buy Bitcoin, such as new demand, "
                                       "a large purchase or a friendly regulation.",
                               "false": "The news gives investors no reason to buy Bitcoin."}},
    "bad_news": {"type": "noul", "instructions": "Is `headline` bad news for the price of Bitcoin?",
                 "criteria": {"true": "The news gives investors a reason to sell Bitcoin, such as a hack, "
                                      "a ban, large outflows or a forced sale.",
                              "false": "The news gives investors no reason to sell Bitcoin."}},
    "reports_past_move": {"type": "noul",
                          "instructions": "Does `headline` report a change in Bitcoin's price that has already happened?",
                          "criteria": {"true": "The headline says Bitcoin's price rose, fell, rallied, dropped, "
                                               "broke a level or is trading at a level.",
                                       "false": "The headline is about an event, such as a launch, a purchase, "
                                                "a filing or a regulation, and does not say how Bitcoin's price has moved."}},
    "about_bitcoin": {"type": "noul", "instructions": "Is Bitcoin the main subject of `headline`?",
                      "criteria": {"true": "The headline is mainly about Bitcoin or its price.",
                                   "false": "The headline is mainly about another coin, a company, a person "
                                            "or markets in general, and Bitcoin is a side mention."}},
    "market_moving": {"type": "noul",
                      "instructions": "Is the news in `headline` big enough to move the whole crypto market?",
                      "criteria": {"true": "Major news, such as an ETF decision, a ban by a large government, "
                                           "the failure of a big exchange or a central bank surprise.",
                                   "false": "Routine news, such as a small company announcement, an opinion, "
                                            "a forecast or a recap of recent prices."}},
}
DIRECTION_ONLY = {k: QUESTIONS[k] for k in ("direction_a", "direction_b")}
FEATURES = ["dir_up", "dir_down", "dir_disagree", "good_news", "bad_news", "reports_past_move",
            "about_bitcoin", "market_moving"]
C_GRID = [1e-3, 1e-2, 1e-1, 1, 10, 100]
QUESTIONS_SHA = hashlib.sha256(json.dumps(QUESTIONS, sort_keys=True).encode()).hexdigest()[:12]
# ------------------------------------------------------------------------------------------------------


def state(headline):
    return {"headline": headline}


def load_key(path):
    k = os.environ.get("TYPESAFE_API_KEY")
    if not k and path:
        k = Path(path).expanduser().read_text().strip()
    if not k:
        raise SystemExit("no key: set TYPESAFE_API_KEY or pass --key-file")
    return k


class Client:
    def __init__(self, key):
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {key}", "Content-Type": "application/json"})

    def ask(self, headline, questions=QUESTIONS, tries=8, st=None):
        body = {"model": MODEL_ID, "state": st if st is not None else state(headline), "questions": questions}
        wait = 1.0
        for i in range(tries):
            try:
                r = self.s.post(URL, json=body, timeout=60)
            except requests.RequestException as e:
                err = repr(e)
            else:
                if r.status_code == 200:
                    return r.json()
                err = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(err)          # a failed call is an error, never an answer
                ra = r.headers.get("retry-after")
                if ra:
                    try:
                        wait = max(wait, float(ra))
                    except ValueError:
                        pass
            time.sleep(wait * (1 + random.random() * 0.25))
            wait = min(wait * 2, 60)
        raise RuntimeError(f"gave up after {tries} tries: {err}")


def raw_path(split):
    return RAW / f"{split}.jsonl"


def read_raw(split):
    p = raw_path(split)
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if r["questions_sha"] == QUESTIONS_SHA:
            out[r["id"]] = r
    return out


def run_split(client, split, workers):
    d = data.load(split)
    done = read_raw(split)
    todo = d[~d["id"].isin(done)]
    print(f"{split}: {len(done)} cached, {len(todo)} to call")
    RAW.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    with open(raw_path(split), "a") as f, cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(client.ask, h): i for i, h in zip(todo["id"], todo[config.TEXT_COL])}
        for fut in cf.as_completed(futs):
            resp = fut.result()
            f.write(json.dumps({"id": futs[fut], "questions_sha": QUESTIONS_SHA, "request_model": MODEL_ID,
                                "response": resp}) + "\n")
            n_ok += 1
            if n_ok % 500 == 0:
                f.flush()
                print(f"  {n_ok}/{len(todo)}")
    print(f"{split}: done, {len(read_raw(split))} rows cached")


def parse(resp):
    a = resp["answers"]
    pa, pb = a["direction_a"]["probabilities"], a["direction_b"]["probabilities"]
    P = {c: (pa[c] + pb[c]) / 2 for c in config.CLASSES}
    s = sum(P.values())
    P = {c: v / s for c, v in P.items()}
    return {**{f"p_{c}": P[c] for c in config.CLASSES},
            "dir_up": P["up"], "dir_down": P["down"],
            "dir_disagree": 0.5 * sum(abs(pa[c] - pb[c]) for c in config.CLASSES),
            "a_choice": a["direction_a"]["choice"], "b_choice": a["direction_b"]["choice"],
            **{k: a[k]["noul"] for k in ("good_news", "bad_news", "reports_past_move", "about_bitcoin", "market_moving")},
            "answered_by": resp["model"], "input_tokens": resp["usage"]["input_tokens"]}


def answers(split):
    raw = read_raw(split)
    ids = data.split_ids(split)
    missing = [i for i in ids if i not in raw]
    if missing:
        raise SystemExit(f"{split}: {len(missing)} headlines have no Jev answer yet; run `run` first")
    return pd.DataFrame([{"id": i, **parse(raw[i]["response"])} for i in ids])


def build(final):
    from sklearn.linear_model import LogisticRegression
    from models.temperature_scale import GRID, nll, scale
    splits = ["train", "val", "test"] if final else ["train", "val"]
    A = {s: answers(s) for s in splits}
    lat = OUT / "val_latency_ms.json"
    lat_dir = json.loads(lat.read_text())["direction_only_median_ms"] if lat.exists() else np.nan
    lat_all = json.loads(lat.read_text())["all_questions_median_ms"] if lat.exists() else np.nan
    cols = list(config.PROB_COLS)
    idx = {c: i for i, c in enumerate(config.CLASSES)}
    y = {s: data.load(s).set_index("id").loc[A[s]["id"], config.TARGET].to_numpy() for s in splits}
    info = {"api_model": MODEL_ID, "answered_by": sorted(set().union(*[set(a["answered_by"]) for a in A.values()])),
            "questions_sha": QUESTIONS_SHA}

    # 1. zero-shot jev
    for s in splits:
        out = A[s][["id", *cols]].copy()
        out["latency_ms"] = lat_dir
        predictions.save(out, "jev", s, info={**info, "rule": "mean of two option orders"})

    # 2. temperature on train
    P_tr, y_tr = A["train"][cols].to_numpy(float), np.array([idx[c] for c in y["train"]])
    losses = [nll(scale(P_tr, T), y_tr) for T in GRID]
    T = float(GRID[int(np.argmin(losses))])
    print(f"jev_tscaled: T = {T:.2f}{' (grid edge)' if T in (GRID[0], GRID[-1]) else ''}")
    for s in splits:
        if s == "train":
            continue
        out = A[s][["id"]].copy()
        out[cols] = scale(A[s][cols].to_numpy(float), T)
        out["latency_ms"] = lat_dir
        predictions.save(out, "jev_tscaled", s, info={**info, "source_model": "jev", "temperature": T, "fit_on": "train"})

    # 3. outcome-trained logistic regression on Jev's answers
    mu, sd = A["train"][FEATURES].mean(), A["train"][FEATURES].std()
    X = {s: ((A[s][FEATURES] - mu) / sd).to_numpy() for s in splits}
    sel = []
    for C in C_GRID:
        m = LogisticRegression(C=C, max_iter=2000).fit(X["train"], y["train"])
        order = [list(m.classes_).index(c) for c in config.CLASSES]
        Pv = m.predict_proba(X["val"])[:, order]
        sel.append({"C": C, "val_logloss": nll(Pv, np.array([idx[c] for c in y["val"]]))})
    sel = pd.DataFrame(sel)
    OUT.mkdir(parents=True, exist_ok=True)
    sel.to_csv(OUT / "features_logit_selection.csv", index=False)
    C = float(sel.loc[sel["val_logloss"].idxmin(), "C"])
    m = LogisticRegression(C=C, max_iter=2000).fit(X["train"], y["train"])
    order = [list(m.classes_).index(c) for c in config.CLASSES]
    coef = pd.DataFrame(m.coef_[order], index=config.CLASSES, columns=FEATURES)
    coef.to_csv(OUT / "features_logit_coef.csv")
    print(sel.to_string(index=False)); print(f"chosen C = {C}"); print(coef.round(3).to_string())
    for s in splits:
        if s == "train":
            continue
        out = A[s][["id"]].copy()
        out[cols] = m.predict_proba(X[s])[:, order]
        out["latency_ms"] = lat_all
        predictions.save(out, "jev_features_logit", s, info={**info, "C": C, "features": FEATURES, "fit_on": "train"})
    for s in splits:
        A[s].to_parquet(OUT / f"answers_{s}.parquet", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "probe", "run", "latency", "build"])
    ap.add_argument("--key-file")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "build":
        return build(args.final)
    client = Client(load_key(args.key_file))
    if args.cmd == "smoke":
        d = data.load("train").sample(5, random_state=1)
        for h in d[config.TEXT_COL]:
            r = parse(client.ask(h))
            print(h[:110]); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, "\n")
    elif args.cmd == "run":
        for s in (["train", "val", "test"] if args.final else ["train", "val"]):
            run_split(client, s, args.workers)
    elif args.cmd == "latency":
        hs = data.load("val")[config.TEXT_COL]
        d1 = latency.measure(lambda t: client.ask(t, DIRECTION_ONLY), hs)
        d2 = latency.measure(lambda t: client.ask(t), hs)
        res = {"direction_only_median_ms": float(np.median(d1)), "all_questions_median_ms": float(np.median(d2)),
               "n": len(d1), "warmup": config.LATENCY_WARMUP, "note": "network round trip to api.typesafe.ai included"}
        (OUT / "val_latency_ms.json").write_text(json.dumps(res, indent=2))
        print(res)
    elif args.cmd == "probe":
        probe(client)


# ---- Contamination probes: can Jev tell where BTC traded in late April 2026? -----------------------
def probe(client):
    """Jev cannot answer free text, so the Claude probes become Choice questions over price bands.
    The truth comes from our Binance minute data. If Jev picks the true band far above chance on the test
    period but not before it, its training data may include the test period."""
    mo = pd.read_parquet(config.MINUTES)["open"]
    edges = [60e3, 65e3, 70e3, 75e3, 80e3, 85e3]
    bands = {"below_60k": "below 60,000 US dollars", "60k_to_65k": "between 60,000 and 65,000 US dollars",
             "65k_to_70k": "between 65,000 and 70,000 US dollars", "70k_to_75k": "between 70,000 and 75,000 US dollars",
             "75k_to_80k": "between 75,000 and 80,000 US dollars", "80k_to_85k": "between 80,000 and 85,000 US dollars",
             "above_85k": "above 85,000 US dollars"}
    days = [(d, "pre-test") for d in pd.date_range("2026-02-01", "2026-04-15", freq="4D")]
    days += [(d, "test") for d in pd.date_range("2026-04-16", "2026-04-30", freq="D")]
    rows = []
    # control: Bitcoin closed 2024 near 93,400 US dollars, which any model trained after 2025 should know
    for day, period in [(pd.Timestamp("2024-12-31"), "control")] + days:
        if period == "control":
            price, truth = 93400.0, "above_85k"
        else:
            price = float(mo.asof((day + pd.Timedelta(days=1)).tz_localize("UTC")))
            truth = list(bands)[int(np.searchsorted(edges, price))]
        q = {"band": {"type": "choice", "instructions": "What was the price of Bitcoin at the end of `date` (UTC)?",
                      "criteria": bands}}
        r = client.ask(None, q, st={"date": f"{day:%B} {day.day}, {day.year}"})["answers"]["band"]
        rows.append({"day": str(day.date()), "period": period, "price": round(price), "truth": truth,
                     "jev_choice": r["choice"], "p_truth": r["probabilities"][truth]})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    print(f"chance = {1/len(bands):.3f}")
    print(out.groupby("period").agg(mean_p_truth=("p_truth", "mean"),
                                    hit_rate=("jev_choice", lambda c: (c == out.loc[c.index, "truth"]).mean()),
                                    n=("day", "size")).round(3).to_string())
    out.to_csv(OUT / "probes.csv", index=False)


if __name__ == "__main__":
    main()

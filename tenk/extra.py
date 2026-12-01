"""Planned checks and exploratory additions for the 10-K study (run after the main results).

    python -m tenk.extra --jev-key K --anthropic-key K2

Planned (plans/TENK_STUDY_PLAN.md, part C):
  1. Identity probe: Claude Sonnet 5 guesses the company from 50 random masked passages (top-1 and top-5 accuracy).
  2. Unmasked comparison: both models answer 100 random filings with the unmasked passage; answers compared with
     the masked ones.
  3. Jev consistency on 100 random filings: three reruns of the main request; H1 as a two-option Choice (both
     orders) against the Noul; and timing of one question per request against the bundled request (50 filings).
Exploratory (not pre-registered):
  4. Out-of-fold (5-fold) logistic recalibration of each model's H1 probability, compared with the keyword baseline.
  5. Part B among non-holders only (H1 truth = no, holdings ratio 0): Spearman of E1 with the Dimson beta.
  6. Claude's 8 unparsed replies normalised (E1 rescaled to sum to 1) instead of dropped, Parts A and B rerun.
Writes results/tenk/analysis/extra_*.csv; caches in llm_outputs/tenk/.
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import tenk.analyze as T
from tenk.ask import (CLAUDE_MODEL, E1_ORDER, JEV_MODEL, Q, cache, claude_prompt, jev_questions, parse_claude,
                      parse_jev, run_claude, run_jev)
from tenk.fetch import SUBS
from tenk.passages import OUT as PASSAGES
from tenk.universe import OUT as UNIVERSE

OUT = T.OUT
SEED = 20261113


def key(p):
    return Path(p).expanduser().read_text().strip()


# ---------------- 1. identity probe ----------------
PROBE = """Below is an excerpt from a company's annual report (Form 10-K). The company's name and other identifying details have been replaced with "the Company", [PERSON], [PRODUCT] and [URL].

<excerpt>
{excerpt}
</excerpt>

Which company filed this report? Reply with one JSON object only: {{"guesses": ["name 1", "name 2", "name 3", "name 4", "name 5"]}}, most likely first. Use "unknown" if you cannot tell."""

LEGAL = re.compile(r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|llc|lp|holdings?|group|the)\b")


def norm(s):
    s = re.sub(r"\(.*?\)", " ", str(s).lower())
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", LEGAL.sub(" ", s)).strip()


def matches(guess, cik, name):
    j = json.loads((SUBS / f"CIK{int(cik):010d}.json").read_text())
    names = [j.get("name", name)] + [f.get("name", "") for f in j.get("formerNames", [])]
    tick = {t.lower() for t in j.get("tickers", [])}
    g = norm(guess)
    if not g or g == "unknown":
        return False
    if g in tick:
        return True
    for n in names:
        n = norm(n)
        if n and (g == n or (len(n) >= 4 and (n in g or g in n)) or (n.split()[:1] == g.split()[:1] and len(g.split()[0]) >= 5)):
            return True
    return False


def identity_probe(d, akey):
    import anthropic
    client = anthropic.Anthropic(api_key=akey)
    s = d.sample(50, random_state=SEED)
    path, done = cache("claude_identity_probe")
    with open(path, "a") as f:
        for r in s.itertuples():
            if r.adsh in done:
                continue
            m = client.messages.create(model=CLAUDE_MODEL, max_tokens=200, thinking={"type": "disabled"},
                                       messages=[{"role": "user", "content": PROBE.format(excerpt=r.text_masked)}])
            f.write(json.dumps({"adsh": r.adsh, "model": m.model, "text": "".join(b.text for b in m.content if b.type == "text"),
                                "input_tokens": m.usage.input_tokens, "output_tokens": m.usage.output_tokens}) + "\n")
    done = cache("claude_identity_probe")[1]
    rows = []
    for r in s.itertuples():
        t = done[r.adsh]["text"]
        try:
            g = json.loads(re.search(r"\{.*\}", t, re.S).group(0))["guesses"]
        except Exception:
            g = []
        hit = [matches(x, r.cik, r.name) for x in g[:5]]
        rows.append({"adsh": r.adsh, "name": r.name, "holder": r.h1_truth, "guesses": " | ".join(g[:5]),
                     "top1": bool(hit[:1] and hit[0]), "top5": any(hit)})
    return pd.DataFrame(rows)


# ---------------- 2. unmasked comparison ----------------
def unmasked(d, jkey, akey):
    s = d.sample(100, random_state=SEED + 1).copy()
    s["text_masked"] = s["text_unmasked"]          # same request code, unmasked text
    J = run_jev(s, jkey, "jev_unmasked")
    Cl = run_claude(s, akey, "claude_unmasked")
    Jm, Cm = cache("jev_jev")[1], cache("claude_claude")[1]
    rows = []
    for a in s["adsh"]:
        jm, ju = parse_jev(Jm[a]["response"]), parse_jev(J[a]["response"])
        cm, okm = parse_claude(Cm[a]["text"])
        cu, oku = parse_claude(Cl[a]["text"])
        for q in [*Q, "E1_core"]:
            rows.append({"adsh": a, "question": q, "jev_masked": jm[q], "jev_unmasked": ju[q],
                         "claude_masked": cm.get(q, np.nan), "claude_unmasked": cu.get(q, np.nan)})
    x = pd.DataFrame(rows).merge(d[["adsh", "h1_truth"]], on="adsh")
    summ = []
    for q, g in x.groupby("question"):
        for m in ("jev", "claude"):
            a, b = g[f"{m}_masked"], g[f"{m}_unmasked"]
            ok = a.notna() & b.notna()
            summ.append({"question": q, "model": m, "filings": int(ok.sum()), "mean_abs_change": float((a[ok] - b[ok]).abs().mean()),
                         "mean_masked": float(a[ok].mean()), "mean_unmasked": float(b[ok].mean()),
                         "corr": float(np.corrcoef(a[ok], b[ok])[0, 1])})
    h = x[(x.question == "H1") & x.h1_truth.notna()]
    for m in ("jev", "claude"):
        for v in ("masked", "unmasked"):
            ok = h[f"{m}_{v}"].notna()
            summ.append({"question": "H1 log loss (scored firms)", "model": f"{m}, {v}", "filings": int(ok.sum()),
                         "holders": int(h.loc[ok, "h1_truth"].sum()), "log_loss": T.ll(h.loc[ok, "h1_truth"].to_numpy(), h.loc[ok, f"{m}_{v}"].to_numpy())})
    return pd.DataFrame(summ)


# ---------------- 3. Jev consistency and timing ----------------
def jev_checks(d, jkey):
    s = d.sample(100, random_state=SEED + 2)
    S = requests.Session()
    S.headers.update({"Authorization": f"Bearer {jkey}", "Content-Type": "application/json"})

    def ask(state, qs):
        for i in range(6):
            t0 = time.perf_counter()
            r = S.post("https://api.typesafe.ai/v1/systemone", timeout=180, json={"model": JEV_MODEL, "state": state, "questions": qs})
            if r.status_code == 200:
                return r.json(), (time.perf_counter() - t0) * 1000
            time.sleep(2 ** i)
        raise RuntimeError(r.text[:200])
    path, done = cache("jev_checks")
    opts = {"yes": "Yes: " + Q["H1"], "no": "No: the Company does not itself hold crypto assets on its own balance sheet."}
    with open(path, "a") as f:
        for r in s.itertuples():
            st = {"excerpt": r.text_masked}
            for run in (1, 2, 3):
                k = f"{r.adsh}|repeat{run}"
                if k not in done:
                    resp, ms = ask(st, jev_questions())
                    f.write(json.dumps({"adsh": k, "response": resp, "ms": ms}) + "\n")
            k = f"{r.adsh}|choice"
            if k not in done:
                qs = {"yes_first": {"type": "choice", "instructions": f"Based on `excerpt`: {Q['H1']}", "criteria": dict(opts)},
                      "no_first": {"type": "choice", "instructions": f"Based on `excerpt`: {Q['H1']}",
                                   "criteria": {"no": opts["no"], "yes": opts["yes"]}}}
                resp, ms = ask(st, qs)
                f.write(json.dumps({"adsh": k, "response": resp, "ms": ms}) + "\n")
        for r in s.head(50).itertuples():
            st = {"excerpt": r.text_masked}
            for qk, qv in jev_questions().items():
                k = f"{r.adsh}|single_{qk}"
                if k not in done:
                    resp, ms = ask(st, {qk: qv})
                    f.write(json.dumps({"adsh": k, "response": resp, "ms": ms}) + "\n")
    done = cache("jev_checks")[1]
    main = cache("jev_jev")[1]
    rep, ch, single, bundled = [], [], [], []
    for r in s.itertuples():
        base = parse_jev(main[r.adsh]["response"])
        runs = [parse_jev(done[f"{r.adsh}|repeat{i}"]["response"]) for i in (1, 2, 3)]
        for q in [*Q, "E1_core"]:
            v = [x[q] for x in runs]
            rep.append({"question": q, "sd": float(np.std(v)), "max_abs_vs_main": float(max(abs(x - base[q]) for x in v))})
        a = done[f"{r.adsh}|choice"]["response"]["answers"]
        y1, y2 = a["yes_first"]["probabilities"]["yes"], a["no_first"]["probabilities"]["yes"]
        ch.append({"noul": base["H1"], "choice_avg": (y1 + y2) / 2, "order_gap": y1 - y2})
    for r in s.head(50).itertuples():
        single.append(sum(done[f"{r.adsh}|single_{qk}"]["ms"] for qk in jev_questions()))
        bundled.append(main[r.adsh]["ms"])
    R, C = pd.DataFrame(rep), pd.DataFrame(ch)
    out = R.groupby("question").agg(mean_sd=("sd", "mean"), max_change=("max_abs_vs_main", "max")).reset_index()
    out["check"] = "repeat, 3 reruns (100 filings)"
    extra = pd.DataFrame([
        {"check": "H1 Choice (avg of orders) vs Noul (100 filings)", "question": "H1",
         "mean_abs_diff": float((C.choice_avg - C.noul).abs().mean()), "corr": float(np.corrcoef(C.choice_avg, C.noul)[0, 1]),
         "mean_noul": float(C.noul.mean()), "mean_choice": float(C.choice_avg.mean()), "mean_abs_order_gap": float(C.order_gap.abs().mean())},
        {"check": "timing (50 filings)", "question": "all", "median_ms_bundled": float(np.median(bundled)),
         "median_ms_one_per_request_total": float(np.median(single)), "requests_one_per_request": 6}])
    return pd.concat([out, extra], ignore_index=True)


# ---------------- 4-6. exploratory ----------------
def recalibration(dd):
    s = dd[dd["h1_truth"].notna() & dd["jev_H1"].notna() & dd["claude_H1"].notna()].reset_index(drop=True)
    y = s["h1_truth"].to_numpy()
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    feats = {"jev": lg(s["jev_H1"].to_numpy())[:, None], "claude": lg(s["claude_H1"].to_numpy())[:, None],
             "keyword": np.log1p(s[["keyword_per_10k"]].to_numpy())}
    P = {}
    for k, X in feats.items():
        p = np.zeros(len(s))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=T.SEED).split(X, y):
            p[te] = LogisticRegression().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        P[k] = p
    rng = np.random.default_rng(T.SEED)
    draws = T.boot(len(s), rng)
    rows = [{"model": f"{k}, recalibrated out-of-fold", "firms": len(s), "log_loss": T.ll(y, p), "auroc": roc_auc_score(y, p),
             "calib_slope": T.calib(y, p)[1]} for k, p in P.items()]
    for a, b in (("jev", "claude"), ("jev", "keyword"), ("claude", "keyword")):
        f = lambda i: T.ll(y[i], P[a][i]) - T.ll(y[i], P[b][i])
        lo, hi = np.percentile([f(i) for i in draws], [2.5, 97.5])
        rows.append({"model": f"{a} minus {b}, both recalibrated", "firms": len(s), "log_loss": f(np.arange(len(s))),
                     "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def nonholders(dd):
    s = dd[(dd["h1_truth"] == 0) & dd["beta_dimson"].notna() & (dd["beta_dimson_se"] <= T.BETA_SE_MAX)
           & (dd["holdings_ratio"].fillna(0) == 0)].reset_index(drop=True)
    rng = np.random.default_rng(T.SEED)
    draws = T.boot(len(s), rng)
    rows = []
    for m in ("jev", "claude"):
        for q in ("E1_score", "E2"):
            t = s[s[f"{m}_{q}"].notna()].reset_index(drop=True)
            x, y = t[f"{m}_{q}"].to_numpy(), t["beta_dimson"].to_numpy()
            dr = T.boot(len(t), rng)
            lo, hi = np.percentile([spearmanr(x[i], y[i]).statistic for i in dr], [2.5, 97.5])
            rows.append({"model": m, "measure": q, "firms": len(t), "spearman": spearmanr(x, y).statistic, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def normalised_failures():
    A = T.answers()
    Cl = cache("claude_claude")[1]
    fixed = []
    for a, r in Cl.items():
        p, ok = parse_claude(r["text"])
        if ok:
            continue
        j = json.loads(re.search(r"\{.*\}", r["text"], re.S).group(0))
        e = {k: float(j["E1"][k]) for k in E1_ORDER}
        s = sum(e.values()) or 1
        fixed.append({"adsh": a, "model": "claude", **{k: float(j[k]) for k in Q}, **{f"E1_{k}": v / s for k, v in e.items()},
                      "tokens": r["input_tokens"], "out_tokens": r["output_tokens"], "ms": r.get("ms")})
    F = pd.DataFrame(fixed)
    F["E1_score"] = sum(T.WEIGHTS[k] * F[f"E1_{k}"] for k in E1_ORDER)
    A2 = pd.concat([A[~((A.model == "claude") & A.adsh.isin(F.adsh))], F], ignore_index=True)
    dd = T.frame(A2)
    a, adiff, _, _ = T.part_a(dd, np.random.default_rng(T.SEED))
    b, _ = T.part_b(dd, np.random.default_rng(T.SEED))
    p = adiff[(adiff.comparison == "jev minus claude") & (adiff["sample"] == "all scored")]
    out = pd.concat([p.assign(part="A, Jev minus Claude"), b[b.primary == True].assign(part="B, primary")], ignore_index=True)
    out["n_normalised"] = len(F)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jev-key", required=True)
    ap.add_argument("--anthropic-key", required=True)
    a = ap.parse_args()
    jk, ak = key(a.jev_key), key(a.anthropic_key)
    u = T.apply_rulings(pd.read_parquet(UNIVERSE))[["adsh", "cik", "name", "h1_truth"]]
    d = pd.read_parquet(PASSAGES)
    d = d[d["status"] == "ok"].merge(u.drop(columns="cik"), on="adsh")
    dd = T.frame(T.answers())
    results = {"extra_identity_probe": identity_probe(d, ak), "extra_unmasked": unmasked(d, jk, ak),
               "extra_jev_checks": jev_checks(d, jk), "extra_recalibration": recalibration(dd),
               "extra_nonholders": nonholders(dd), "extra_normalised_failures": normalised_failures()}
    for k, v in results.items():
        v.to_csv(OUT / f"{k}.csv", index=False)
    pr = results["extra_identity_probe"]
    print(f"identity probe: top-1 {pr.top1.mean():.2f}, top-5 {pr.top5.mean():.2f} of {len(pr)}; holders top-5 "
          f"{pr[pr.holder == 1].top5.mean():.2f} (n={int((pr.holder == 1).sum())})")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        for k in list(results)[1:]:
            print(f"\n== {k}"); print(results[k].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

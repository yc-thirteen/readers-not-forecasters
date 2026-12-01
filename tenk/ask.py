"""Step 3-4: ask Jev and Claude Sonnet 5 the five questions about each masked 10-K excerpt.

    python -m tenk.ask pilot  --jev-key K --anthropic-key K2      # 20 filings, format and parsing only
    python -m tenk.ask jev    --jev-key K                          # all filings
    python -m tenk.ask claude --anthropic-key K2                   # all filings
Caches: llm_outputs/tenk/<model>_<mode>.jsonl (one record per filing). Keys are read from files, never printed.

Jev (jev-1.14.0): state {"excerpt": <masked text>}, one request with H1, H2, H3, E2 as Nouls and E1 as a Choice asked
in both option orders (averaged later). Claude (claude-sonnet-5, thinking off): one call per filing, all five
questions in one JSON reply with probabilities.
"""
import argparse
import concurrent.futures as cf
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests

from common import config
from tenk.passages import OUT as PASSAGES

RAW = config.ROOT / "llm_outputs" / "tenk"
JEV_MODEL, CLAUDE_MODEL = "jev-1.14.0", "claude-sonnet-5"
SEED = 20261112

# ---------------- frozen after the pilot ----------------------------------------------------------------------
Q = {
    "H1": "Does the Company itself hold crypto assets, such as bitcoin, on its own balance sheet? Do not count crypto "
          "assets it holds for customers, and do not count shares of crypto funds or ETFs.",
    "H2": "Does the Company mine or validate crypto assets?",
    "H3": "Does the Company provide crypto services to customers, such as trading, custody or payments?",
    "E2": "Would a large fall in Bitcoin's price materially harm the Company's results?",
}
E1_TEXT = "How central is Bitcoin's price to the Company's business?"
E1_OPTIONS = {
    "core": "Core: the Company's business or main assets depend directly on Bitcoin's price.",
    "material": "Material: Bitcoin's price matters to a significant part of the business, but not to all of it.",
    "minor": "Minor: Bitcoin's price affects a small part of the business.",
    "general_risk": "General risk only: crypto is mentioned only as a general risk or a market development.",
}
E1_ORDER = ["core", "material", "minor", "general_risk"]


def jev_questions():
    q = {k: {"type": "noul", "instructions": f"Based on `excerpt`: {v}"} for k, v in Q.items()}
    q["E1_a"] = {"type": "choice", "instructions": f"Based on `excerpt`: {E1_TEXT}", "criteria": {k: E1_OPTIONS[k] for k in E1_ORDER}}
    q["E1_b"] = {"type": "choice", "instructions": f"Based on `excerpt`: {E1_TEXT}", "criteria": {k: E1_OPTIONS[k] for k in reversed(E1_ORDER)}}
    return q


CLAUDE_PROMPT = """Below is an excerpt from a company's annual report (Form 10-K). The company's name and other identifying details have been replaced with "the Company", [PERSON], [PRODUCT] and [URL].

<excerpt>
{excerpt}
</excerpt>

Based only on the excerpt, answer these questions with probabilities.
H1: {H1}
H2: {H2}
H3: {H3}
E2: {E2}
E1: {E1} Give a probability for each option; they must sum to 1.
  core: {core}
  material: {material}
  minor: {minor}
  general_risk: {general_risk}

Reply with one JSON object only, with no other text, in exactly this form:
{{"H1": 0.00, "H2": 0.00, "H3": 0.00, "E2": 0.00, "E1": {{"core": 0.00, "material": 0.00, "minor": 0.00, "general_risk": 0.00}}}}
where each H and E2 value is your probability that the answer is yes."""


def claude_prompt(excerpt):
    return CLAUDE_PROMPT.format(excerpt=excerpt, E1=E1_TEXT, **Q, **E1_OPTIONS)
# ----------------------------------------------------------------------------------------------------------------


def parse_claude(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        j = json.loads(m.group(0))
        out = {k: float(j[k]) for k in ("H1", "H2", "H3", "E2")}
        e = {k: float(j["E1"][k]) for k in E1_ORDER}
        s = sum(e.values())
        out.update({f"E1_{k}": v / s for k, v in e.items()})
        ok = all(0 <= v <= 1 for v in out.values()) and abs(s - 1) < 0.05
        return out, ok
    except Exception:
        return {}, False


def parse_jev(resp):
    a = resp["answers"]
    out = {k: a[k]["noul"] for k in Q}
    for k in E1_ORDER:
        out[f"E1_{k}"] = (a["E1_a"]["probabilities"][k] + a["E1_b"]["probabilities"][k]) / 2
    return out


def cache(name):
    p = RAW / f"{name}.jsonl"
    return p, ({r["adsh"]: r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else {})


def run_jev(df, key, name, workers=6):
    s = requests.Session()
    s.headers.update({"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    qs = jev_questions()

    def one(row):
        for i in range(6):
            t0 = time.perf_counter()
            r = s.post("https://api.typesafe.ai/v1/systemone", timeout=180,
                       json={"model": JEV_MODEL, "state": {"excerpt": row.text_masked}, "questions": qs})
            if r.status_code == 200:
                return row.adsh, r.json(), (time.perf_counter() - t0) * 1000
            if r.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            time.sleep(2 ** i)
        raise RuntimeError("gave up")
    path, done = cache(name)
    todo = [r for r in df.itertuples() if r.adsh not in done]
    with open(path, "a") as f, cf.ThreadPoolExecutor(workers) as ex:
        for adsh, resp, ms in ex.map(one, todo):
            f.write(json.dumps({"adsh": adsh, "model": resp["model"], "response": resp, "ms": ms}) + "\n")
    return cache(name)[1]


def run_claude(df, key, name, workers=6):
    import anthropic
    client = anthropic.Anthropic(api_key=key)

    def one(row):
        t0 = time.perf_counter()
        r = client.messages.create(model=CLAUDE_MODEL, max_tokens=300, thinking={"type": "disabled"},
                                   messages=[{"role": "user", "content": claude_prompt(row.text_masked)}])
        return row.adsh, r, (time.perf_counter() - t0) * 1000
    path, done = cache(name)
    todo = [r for r in df.itertuples() if r.adsh not in done]
    with open(path, "a") as f, cf.ThreadPoolExecutor(workers) as ex:
        for adsh, r, ms in ex.map(one, todo):
            text = "".join(b.text for b in r.content if b.type == "text")
            f.write(json.dumps({"adsh": adsh, "model": r.model, "text": text, "input_tokens": r.usage.input_tokens,
                                "output_tokens": r.usage.output_tokens, "stop": r.stop_reason, "ms": ms}) + "\n")
    return cache(name)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pilot", "jev", "claude"])
    ap.add_argument("--jev-key")
    ap.add_argument("--anthropic-key")
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(PASSAGES)
    d = d[d["status"] == "ok"]
    if a.mode == "pilot":
        d = d.sample(20, random_state=SEED)
    key = lambda p: Path(p).expanduser().read_text().strip()
    if a.mode in ("pilot", "jev"):
        J = run_jev(d, key(a.jev_key), f"jev_{a.mode}")
        tok = [r["response"]["usage"]["input_tokens"] for r in J.values()]
        print(f"Jev: {len(J)} answered; models {sorted({r['model'] for r in J.values()})}; median tokens {sorted(tok)[len(tok)//2]}; "
              f"cost about ${sum(tok) / 1e6 * 0.042:.2f}")
    if a.mode in ("pilot", "claude"):
        Cl = run_claude(d, key(a.anthropic_key), f"claude_{a.mode}")
        ok = [parse_claude(r["text"])[1] for r in Cl.values()]
        tin = sum(r["input_tokens"] for r in Cl.values()); tout = sum(r["output_tokens"] for r in Cl.values())
        print(f"Claude: {len(Cl)} answered; parsed {sum(ok)}; models {sorted({r['model'] for r in Cl.values()})}; "
              f"cost about ${(tin * 2 + tout * 10) / 1e6:.2f}")


if __name__ == "__main__":
    main()

"""Step 1 of plans/TENK_STUDY_PLAN.md: the 10-K universe, XBRL crypto holdings, adoption status, funds flagged.

    python -m tenk.universe

1. EDGAR full-text search: every 10-K filed 1 Jan - 11 Nov 2026 whose main document or exhibits contain one of the
   crypto terms; one row per filing (accession), the terms that matched, SIC, fiscal period end, main document.
   One filing per company: the latest fiscal period (then the latest filing date).
2. Funds and trusts flagged: SIC 6221 (commodity pools) or a name containing ETF, TRUST, FUND or ETP together with a
   crypto word, or "iShares", "Grayscale", "ProShares", "Bitwise", "21Shares", "VanEck", "WisdomTree", "Fidelity Wise"
   with a crypto word.
3. XBRL company facts (SEC API): CryptoAssetFairValue, ...Current, ...Noncurrent at the 10-K's fiscal period end
   (instant values from 10-K filings), summed current + noncurrent when the total tag is absent.
3b. Own holdings vs customer assets: a company counts as holding crypto (H1 = yes) only if it reports a positive fair
   value AND at least one ASU 2023-08 activity fact for the same fiscal year (gains or losses, purchases, additions,
   dispositions, sales, cost basis, units). A fair value with no activity facts (e.g. Robinhood's $38.2bn, most
   likely customer assets) is ambiguous and left unscored.
4. ASU 2023-08 adoption: required for fiscal years beginning after 15 December 2024, i.e. fiscal period ends on or
   after 15 December 2025; earlier period ends count as adopted only if any crypto fair-value tag is present for
   that period. H1 is scored only on adopting companies.
Writes data/processed/tenk_universe.parquet and results/tenk/universe_summary.md. SEC asks for a User-Agent with
a contact; requests are paced well under SEC's 10 per second.
"""
import json
import os
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from common import config

# SEC asks automated clients to identify themselves: set SEC_USER_AGENT="Your Name your.email@example.com"
UA = {"User-Agent": os.environ.get("SEC_USER_AGENT", "research-script contact@example.com"), "Accept-Encoding": "identity"}
TERMS = ['"bitcoin"', '"cryptocurrency"', '"crypto asset"', '"crypto assets"', '"digital asset"', '"digital assets"']
OUT = config.ROOT / "data" / "processed" / "tenk_universe.parquet"
RES = config.RESULTS_DIR / "tenk"
RAW = config.ROOT / "data" / "raw" / "sec" / "companyfacts"
TAGS = ["CryptoAssetFairValue", "CryptoAssetFairValueCurrent", "CryptoAssetFairValueNoncurrent"]
FUND_WORDS = ("ETF", "TRUST", "FUND", " ETP")
ISSUERS = ("ISHARES", "GRAYSCALE", "PROSHARES", "BITWISE", "21SHARES", "VANECK", "WISDOMTREE", "FIDELITY WISE",
           "ARK 21", "INVESCO GALAXY", "FRANKLIN", "VALKYRIE", "HASHDEX", "COINSHARES", "TEUCRIUM", "OSPREY")
CRYPTO_WORDS = ("BITCOIN", "ETHER", "CRYPTO", "DIGITAL ASSET", "SOLANA", "XRP", "BTC", "ETH ")


def get(url, tries=4):
    for i in range(tries):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 * (i + 1))
        except Exception:
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"failed: {url}")


def search():
    rows = []
    for term in TERMS:
        start, total = 0, None
        while total is None or start < total:
            q = urllib.parse.urlencode({"q": term, "forms": "10-K", "dateRange": "custom", "startdt": "2026-01-01",
                                        "enddt": "2026-11-11", "from": start})
            r = get(f"https://efts.sec.gov/LATEST/search-index?{q}")
            total = r["hits"]["total"]["value"]
            for h in r["hits"]["hits"]:
                s = h["_source"]
                rows.append({"adsh": s["adsh"], "cik": s["ciks"][0], "name": s["display_names"][0], "form": s["form"],
                             "root_form": (s.get("root_forms") or [""])[0], "file_date": s["file_date"],
                             "period_ending": s.get("period_ending"), "sic": (s.get("sics") or [""])[0],
                             "doc": h["_id"].split(":", 1)[1], "file_type": s.get("file_type"), "term": term.strip('"')})
            start += 100
            time.sleep(0.2)
        print(f"{term}: {total} filings")
    return pd.DataFrame(rows)


def is_fund(name, sic):
    n = name.upper()
    crypto = any(w in n for w in CRYPTO_WORDS)
    return sic == "6221" or (crypto and (any(w in n for w in FUND_WORDS) or any(i in n for i in ISSUERS)))


ACTIVITY = ("GainLoss", "UnrealizedGain", "UnrealizedLoss", "RealizedGain", "RealizedLoss", "Addition", "Purchase",
            "Disposition", "Disposal", "Sale", "Cost", "PaymentForAcquisitionCryptoAsset", "NumberOfUnits")
# The rule: a us-gaap tag whose name contains "Crypto" and one of these words, reported in a 10-K for a period that
# ends on, or a duration that covers, the 10-K's fiscal period end. Facts reported only in 10-Qs do not count.
# "Disposal" was missing from the list until 12 November 2026 (found after the full run; see PREREG.md amendment 4).


def activity(cik, period_end):
    f = RAW / f"CIK{int(cik):010d}.json"
    facts = json.loads(f.read_text()) if f.exists() else None
    if not facts:
        return False
    for k, v in facts.get("facts", {}).get("us-gaap", {}).items():
        if "rypto" in k and any(a in k for a in ACTIVITY):
            for un in v.get("units", {}).values():
                for x in un:
                    if str(x.get("form", "")).startswith("10-K") and (
                            x.get("end") == period_end or x.get("start", "9") <= period_end <= x.get("end", "0")):
                        return True
    return False


def holdings(cik, period_end):
    RAW.mkdir(parents=True, exist_ok=True)
    f = RAW / f"CIK{int(cik):010d}.json"
    if f.exists():
        facts = json.loads(f.read_text())
    else:
        facts = get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json")
        f.write_text(json.dumps(facts) if facts else "null")
        time.sleep(0.15)
    out = {t: np.nan for t in TAGS}
    any_tag = False
    if not facts:
        return out, any_tag, False
    g = facts.get("facts", {}).get("us-gaap", {})
    for t in TAGS:
        if t not in g:
            continue
        any_tag = True
        vals = [v for u in g[t].get("units", {}).values() for v in u
                if v.get("end") == period_end and str(v.get("form", "")).startswith("10-K")]
        if vals:
            out[t] = max(vals, key=lambda v: v.get("filed", ""))["val"]
    return out, any_tag, True


def main():
    hits = search()
    hits = hits[hits["form"] == "10-K"]
    agg = hits.groupby("adsh").agg(cik=("cik", "first"), name=("name", "first"), file_date=("file_date", "first"),
                                   period_ending=("period_ending", "first"), sic=("sic", "first"),
                                   terms=("term", lambda s: "|".join(sorted(set(s)))),
                                   main_doc=("doc", lambda s: next((d for d, ft in zip(s, hits.loc[s.index, "file_type"])
                                                                    if str(ft).upper().startswith("10-K")), s.iloc[0])))
    agg = agg.reset_index().sort_values(["cik", "period_ending", "file_date"])
    filings_total = len(agg)
    u = agg.groupby("cik").tail(1).reset_index(drop=True)
    u["is_fund"] = [is_fund(n, s) for n, s in zip(u["name"], u["sic"])]
    recs = []
    for r in u.itertuples():
        h, any_tag, has_facts = holdings(r.cik, r.period_ending)
        recs.append({**h, "any_crypto_tag": any_tag, "has_xbrl_facts": has_facts})
    u = pd.concat([u, pd.DataFrame(recs)], axis=1)
    fv = u["CryptoAssetFairValue"]
    parts = u[["CryptoAssetFairValueCurrent", "CryptoAssetFairValueNoncurrent"]]
    u["crypto_fair_value"] = fv.where(fv.notna(), parts.sum(axis=1, min_count=1))
    u["tag_at_period_end"] = u["crypto_fair_value"].notna()
    pe = pd.to_datetime(u["period_ending"], errors="coerce")
    u["asu_required"] = pe >= pd.Timestamp("2025-12-15")
    u["adopted"] = u["asu_required"] | u["tag_at_period_end"]
    u["own_activity"] = [activity(c, p) for c, p in zip(u["cik"], u["period_ending"])]
    pos = u["crypto_fair_value"].fillna(0) > 0
    u["h1_truth"] = np.where(u["adopted"] & pos & u["own_activity"], 1.0,
                             np.where(u["adopted"] & ~pos, 0.0, np.nan))      # positive but no activity: unscored
    u.to_parquet(OUT, index=False)

    ops = u[~u["is_fund"]]
    lines = [f"- 10-K filings matched (any term, 1 Jan - 11 Nov 2026): {filings_total:,}; unique companies: {len(u):,}",
             f"- flagged as funds or trusts (reported separately): {int(u['is_fund'].sum())}",
             f"- operating companies: {len(ops):,}; with XBRL company facts: {int(ops['has_xbrl_facts'].sum()):,}",
             f"- operating companies with a crypto fair-value tag at the 10-K period end: {int(ops['tag_at_period_end'].sum())} "
             f"(positive value: {int((ops['crypto_fair_value'] > 0).sum())})",
             f"- adopted ASU 2023-08 (H1 scored): {int(ops['adopted'].sum()):,}; of which H1 = yes: {int((ops['h1_truth'] == 1).sum())}, "
             f"H1 = no: {int((ops['h1_truth'] == 0).sum())}",
             f"- unscored: not adopted {int((~ops['adopted']).sum())}; fair value without activity facts "
             f"(own vs customer unclear) {int((ops['adopted'] & (ops['crypto_fair_value'] > 0) & ~ops['own_activity']).sum())}",
             f"- fiscal period ends: {ops['period_ending'].value_counts().head(5).to_dict()}"]
    top = ops.sort_values("crypto_fair_value", ascending=False).head(10)[["name", "period_ending", "crypto_fair_value"]]
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "universe_summary.md").write_text("# 10-K universe (step 1)\n\n" + "\n".join(lines) + "\n\nLargest holders:\n\n```\n"
                                             + top.to_string(index=False) + "\n```\n")
    print("\n".join(lines)); print(top.to_string(index=False))


if __name__ == "__main__":
    main()

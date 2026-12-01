"""Step 2c: crypto passages from each 10-K, masked and unmasked, plus the keyword-count baseline.

    python -m tenk.passages

Paragraphs: leaf block elements (p, div, li) after removing scripts, styles, inline-XBRL headers, hidden elements
and tables. A paragraph is kept if it contains a crypto term, together with the paragraph before and after, in
filing order, capped at 150,000 characters (about 28,000 Jev tokens; earliest kept). Identical input for both models.

Masking (rule-based; its leakage is measured later by the identity probe and the unmasked comparison):
  company: SEC name, former names, tickers, the name without legal suffixes, and its distinctive first word when
           that word is rarely written in lower case in the filing   -> "the Company"
  people:  names signed with "/s/" in the filing, in full and by surname; "Mr./Ms./Mrs./Dr. Surname" -> "[PERSON]"
  brands:  capitalised words or phrases followed by (R) or (TM), and capitalised phrases containing the company's
           distinctive word                                        -> "[PRODUCT]"
  web:     URLs, web domains and email addresses                   -> "[URL]"
Keyword baseline: crypto terms per 10,000 words of the whole 10-K text (tables included), where "digital asset"
counts only if another crypto term appears in the filing.
Writes data/processed/tenk_passages.parquet and results/tenk/passages_summary.md.
"""
import json
import re

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

from common import config
from tenk.fetch import DOCS, SUBS
from tenk.universe import OUT as UNIVERSE, RES

OUT = config.ROOT / "data" / "processed" / "tenk_passages.parquet"
CAP = 150_000
CRYPTO = re.compile(r"\b(bitcoins?|btc|cryptocurrenc(?:y|ies)|crypto[- ]?assets?|crypto|digital[- ]assets?|blockchains?|"
                    r"stablecoins?|ether(?:eum)?|altcoins?|tokeni[sz]ed|on-chain)\b", re.I)
STRONG = re.compile(r"\b(bitcoins?|cryptocurrenc(?:y|ies)|crypto[- ]?assets?|crypto|blockchains?|stablecoins?|ethereum)\b", re.I)
LEGAL = re.compile(r"[,.]?\s+(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|llc|lp|l\.p|s\.a|n\.v|ag|se|holdings?)\.?$", re.I)
URL = re.compile(r"(https?://\S+|www\.\S+|\b[\w.-]+@[\w.-]+\.\w+\b|\b[\w-]+\.(?:com|io|org|net|co|ai|xyz)\b)", re.I)
HONORIFIC = re.compile(r"\b(Mr|Ms|Mrs|Dr)\.?\s+[A-Z][a-zA-Z'\-]+(?:\s+[A-Z][a-zA-Z'\-]+)?")
BRAND = re.compile(r"\b([A-Z][\w&\-]*(?:\s+[A-Z][\w&\-]*){0,3})\s*(?:®|™|\(R\)|\(TM\))")


def paragraphs(html):
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style"]):
        t.decompose()
    for t in soup.find_all(lambda t: t.name and t.name.lower() in ("ix:header", "ix:hidden")):
        t.decompose()
    for t in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        t.decompose()
    full = re.sub(r"\s+", " ", soup.get_text(" "))
    for t in soup.find_all("table"):
        t.decompose()
    out = []
    for el in soup.find_all(["p", "div", "li"]):
        if el.find(["p", "div", "li"]):
            continue
        s = re.sub(r"\s+", " ", el.get_text(" ")).strip()
        if len(s) >= 25:
            out.append(s)
    return out, full


def mask_terms(cik, full):
    sub = SUBS / f"CIK{int(cik):010d}.json"
    j = json.loads(sub.read_text()) if sub.exists() else {}
    names = [j.get("name", "")] + [f.get("name", "") for f in j.get("formerNames", [])]
    tickers = [t for t in j.get("tickers", []) if len(t) >= 2]
    company = set()
    for n in names:
        n = re.sub(r"\s+", " ", n).strip()
        if not n:
            continue
        company.add(n)
        core = n
        for _ in range(3):
            core = LEGAL.sub("", core).strip(" ,.")
        if len(core) >= 3:
            company.add(core)
            first = core.split()[0].strip(",.")
            if len(first) >= 4 and full.count(first) > 10 * full.count(first.lower()) + 2:
                company.add(first)
    people = set()
    stop = {"Director", "Chairman", "Chairwoman", "Chief", "President", "Officer", "Executive", "Financial", "Accounting",
            "Principal", "Vice", "Secretary", "Treasurer", "General", "Counsel", "Manager", "Partner", "Trustee", "Founder",
            "January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
            "November", "December", "Date", "Name", "Title", "By", "Its", "And", "Independent", "Lead", "Co", "Member"}
    for m in re.finditer(r"/s/\s*([A-Z][a-zA-Z.'\-]+(?:\s+[A-Z][a-zA-Z.'\-]+){1,4})", full):
        parts = []
        for w in m.group(1).split():
            if w.strip(".,") in stop or w in parts:
                break
            parts.append(w)
        if len(parts) < 2:
            continue
        nm = " ".join(parts[:4]).strip(" ,.")
        people.add(nm)
        last = nm.split()[-1]
        if len(last) >= 4:
            people.add(last)
    distinctive = [w for w in company if " " not in w and len(w) >= 4]
    return sorted(company, key=len, reverse=True), sorted(people, key=len, reverse=True), tickers, distinctive


def mask(text, company, people, tickers, distinctive):
    n = {"company": 0, "person": 0, "product": 0, "url": 0}

    def sub(pattern, repl, s, key, flags=0):
        s2, k = re.subn(pattern, repl, s, flags=flags)
        n[key] += k
        return s2
    text = sub(URL, "[URL]", text, "url")
    text = sub(BRAND, "[PRODUCT]", text, "product")
    for w in distinctive:
        text = sub(rf"\b{re.escape(w)}(?:\s+[A-Z][\w\-]+){{1,3}}\b(?<!Inc)(?<!Corp)", "[PRODUCT]", text, "product")
    for c in company:
        text = sub(rf"(?<!\w){re.escape(c)}(?:'s)?(?!\w)", "the Company", text, "company", re.I if " " in c else 0)
    for t in tickers:
        text = sub(rf"(?<![\w$])(?:NASDAQ:\s*|NYSE:\s*)?{re.escape(t)}\b", "the Company", text, "company")
    text = sub(HONORIFIC, "[PERSON]", text, "person")
    for p in people:
        text = sub(rf"\b{re.escape(p)}\b", "[PERSON]", text, "person")
    text = re.sub(r"\bthe Company(?:\s+the Company)+", "the Company", text)
    return text, n


def main():
    u = pd.read_parquet(UNIVERSE)
    u = u[~u["is_fund"]]
    rows = []
    for k, r in enumerate(u.itertuples(), 1):
        f = DOCS / f"{r.adsh}_{r.main_doc}"
        if not f.exists():
            rows.append({"cik": r.cik, "adsh": r.adsh, "status": "missing document"}); continue
        paras, full = paragraphs(f.read_bytes().decode("utf-8", "ignore"))
        words = len(full.split())
        hits = [i for i, p in enumerate(paras) if CRYPTO.search(p)]
        keep = sorted({j for i in hits for j in (i - 1, i, i + 1) if 0 <= j < len(paras)})
        text, used = "", 0
        for j in keep:
            if used + len(paras[j]) > CAP:
                break
            text += paras[j] + "\n\n"
            used += len(paras[j]) + 2
        strong = len(STRONG.findall(full))
        allc = len(CRYPTO.findall(full))
        kw = (allc if strong else 0) / max(words, 1) * 1e4
        company, people, tickers, distinctive = mask_terms(r.cik, full)
        masked, n = mask(text, company, people, tickers, distinctive)
        rows.append({"cik": r.cik, "adsh": r.adsh, "status": "ok" if hits else "no crypto paragraph",
                     "n_paragraphs": len(keep), "crypto_paragraphs": len(hits), "chars": len(text), "words_10k": words,
                     "keyword_per_10k": kw, "text_unmasked": text.strip(), "text_masked": masked.strip(),
                     **{f"masked_{a}": b for a, b in n.items()}, "truncated": used >= CAP - 5000})
        if k % 100 == 0:
            print(f"{k}/{len(u)}")
    d = pd.DataFrame(rows)
    d.to_parquet(OUT, index=False)
    ok = d["status"] == "ok"
    lines = [f"- operating companies: {len(d)}; passages built: {int(ok.sum())}; no crypto paragraph found: "
             f"{int((d['status'] == 'no crypto paragraph').sum())}; missing document: {int((d['status'] == 'missing document').sum())}",
             f"- passage length (characters): median {d.loc[ok, 'chars'].median():,.0f}, 90th percentile "
             f"{d.loc[ok, 'chars'].quantile(.9):,.0f}; truncated at the cap: {int(d.loc[ok, 'truncated'].sum())}",
             f"- masked per filing (median / mean): company {d.loc[ok, 'masked_company'].median():.0f} / {d.loc[ok, 'masked_company'].mean():.1f}, "
             f"person {d.loc[ok, 'masked_person'].median():.0f} / {d.loc[ok, 'masked_person'].mean():.1f}, "
             f"product {d.loc[ok, 'masked_product'].median():.0f} / {d.loc[ok, 'masked_product'].mean():.1f}, "
             f"url {d.loc[ok, 'masked_url'].median():.0f} / {d.loc[ok, 'masked_url'].mean():.1f}",
             f"- keyword count per 10,000 words: median {d.loc[ok, 'keyword_per_10k'].median():.2f}, 90th percentile "
             f"{d.loc[ok, 'keyword_per_10k'].quantile(.9):.1f}"]
    (RES / "passages_summary.md").write_text("# Crypto passages (step 2c)\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

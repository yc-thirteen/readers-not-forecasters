"""Step 2a: download each operating company's 10-K main document and its SEC submissions profile.

    python -m tenk.fetch

Files go to data/raw/sec/10k/<accession>_<doc> and data/raw/sec/submissions/CIK<10 digits>.json (gitignored).
Funds and trusts are skipped (reported separately). Resumable; about 6 requests a second at most.
"""
import time
import urllib.request

import pandas as pd

from common import config
from tenk.universe import OUT as UNIVERSE, UA

DOCS = config.ROOT / "data" / "raw" / "sec" / "10k"
SUBS = config.ROOT / "data" / "raw" / "sec" / "submissions"


def fetch(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return True
    for i in range(4):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()
            dest.write_bytes(data)
            time.sleep(0.15)
            return True
        except Exception:
            time.sleep(2 * (i + 1))
    return False


def main():
    DOCS.mkdir(parents=True, exist_ok=True)
    SUBS.mkdir(parents=True, exist_ok=True)
    u = pd.read_parquet(UNIVERSE)
    u = u[~u["is_fund"]]
    bad = []
    for n, r in enumerate(u.itertuples(), 1):
        cik = int(r.cik)
        ok1 = fetch(f"https://www.sec.gov/Archives/edgar/data/{cik}/{r.adsh.replace('-', '')}/{r.main_doc}",
                    DOCS / f"{r.adsh}_{r.main_doc}")
        ok2 = fetch(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", SUBS / f"CIK{cik:010d}.json")
        if not (ok1 and ok2):
            bad.append(r.adsh)
        if n % 100 == 0:
            print(f"{n}/{len(u)}")
    print(f"done: {len(u) - len(bad)} of {len(u)}; failed: {bad[:10]}")


if __name__ == "__main__":
    main()

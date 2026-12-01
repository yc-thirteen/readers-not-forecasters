"""Folds, learning-curve subsets and the input file for the ModernBERT holdings models (PREREG amendment 5).

    python -m tenk.finetune_prep OUT_DIR

Writes tenk/finetune_folds.parquet (adsh, h1_truth, fold, in_n25 ... in_n200 for the firm's own training role) and,
in OUT_DIR, tenk_finetune_data.parquet (adsh, h1_truth, fold, text_masked) plus subsets.json for the laptop run.
The folds are Part A's: StratifiedKFold(5, shuffle=True, random_state=0) on the Part A firm order.
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from tenk import analyze as T

SIZES = (25, 50, 100, 200)


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    d = T.frame(T.answers())
    s = d[d["h1_truth"].notna() & d["jev_H1"].notna() & d["claude_H1"].notna()].reset_index(drop=True)
    y = s["h1_truth"].astype(int).to_numpy()
    fold = np.full(len(s), -1)
    for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=T.SEED).split(np.zeros((len(s), 1)), y)):
        fold[te] = k
    f = s[["adsh"]].assign(h1_truth=y, fold=fold)
    rng = np.random.default_rng(0)
    subsets = {}
    for k in range(5):
        tr = np.where(fold != k)[0]
        pos, neg = rng.permutation(tr[y[tr] == 1]), rng.permutation(tr[y[tr] == 0])
        share = len(pos) / len(tr)
        subsets[k] = {"all": f.adsh.iloc[tr].tolist()}
        for n in SIZES:                                    # nested: each subset is a prefix of the shuffled classes
            npos = max(2, int(round(n * share)))
            idx = np.concatenate([pos[:npos], neg[:n - npos]])
            subsets[k][str(n)] = f.adsh.iloc[np.sort(idx)].tolist()
    f.to_parquet(Path(T.__file__).with_name("finetune_folds.parquet"), index=False)
    (Path(T.__file__).with_name("finetune_subsets.json")).write_text(json.dumps(subsets))
    ps = pd.read_parquet(T.PASSAGES)[["adsh", "text_masked"]]
    data = f.merge(ps, on="adsh", how="left")
    assert data["text_masked"].notna().all() and len(data) == 754, (len(data), data.text_masked.isna().sum())
    data.to_parquet(out / "tenk_finetune_data.parquet", index=False)
    (out / "subsets.json").write_text(json.dumps(subsets))
    print(f"{len(f)} firms, {int(y.sum())} holders; per fold:",
          f.groupby("fold").h1_truth.agg(["size", "sum"]).to_dict("index"))
    print({n: [sum(f.set_index("adsh").loc[subsets[k][n], "h1_truth"]) for k in range(5)] for n in ("25", "50", "100", "200", "all")})


if __name__ == "__main__":
    main(sys.argv[1])

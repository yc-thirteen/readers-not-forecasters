"""Import the retrained Kev-4B (laptop run, 30 November; ext_btc/PREREG.md addendum 2) into predictions_ext/.

    python -m ext_btc.import_kev /path/to/unpacked/kev_laptop_results

Writes predictions_ext/kev4b.parquet (May-October), results/ext_btc/kev/ (run info, calibration, the retrained April
probabilities and the April check against the original Kev). Headlines the model could not read (over 384 tokens;
one, a 1,619-character press-release paragraph) get the training class shares, the same fallback the frozen rule
gives Claude's unparsable replies.
"""
import json, shutil, sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import config, data
from ext_btc.build import PATH

COLS = list(config.PROB_COLS)
OUT = config.RESULTS_DIR / "ext_btc" / "kev"


def logloss(p, y):
    idx = y.map({c: i for i, c in enumerate(config.CLASSES)}).to_numpy()
    return float(-np.log(p[np.arange(len(idx)), idx]).mean())


def main(src):
    src = Path(src); OUT.mkdir(parents=True, exist_ok=True)
    for f in ("calibration.json", "kev4b_april_test.json", "kev4b_may_oct.json", "kev4b_may_oct_rejected.json", "FIXES.md",
              "pip_freeze.txt", "smoke_log.txt", "train_log.txt"):
        if (src / f).exists():
            shutil.copy(src / f, OUT / f)
    # May-October
    ext = pd.read_parquet(PATH)[["id"]]
    k = pd.read_csv(src / "kev4b_may_oct.csv")
    base = data.load("train")[config.TARGET].value_counts(normalize=True).reindex(config.CLASSES).to_numpy()
    m = ext.merge(k, on="id", how="left")
    miss = m[COLS[0]].isna()
    m.loc[miss, COLS] = base
    m["filled_with_base_rate"] = miss
    m["pred"] = np.array(config.CLASSES)[m[COLS].to_numpy(float).argmax(1)]
    m["model"], m["split"] = "kev4b", "ext"
    (config.ROOT / "predictions_ext").mkdir(exist_ok=True)
    m.to_parquet(config.ROOT / "predictions_ext" / "kev4b.parquet", index=False)
    print(f"May-October: {len(m)} rows, {int(miss.sum())} filled with the training base rates")
    # April: retrained vs original
    t = data.load("test")[["id", config.TARGET]]
    new = t.merge(pd.read_csv(src / "kev4b_april_test.csv"), on="id")
    old = t.merge(pd.read_parquet(config.PRED_DIR / "test" / "kev4b.parquet")[["id"] + COLS], on="id")
    new[["id"] + COLS].to_parquet(OUT / "kev4b_april_retrained.parquet", index=False)
    pn, po = new[COLS].to_numpy(float), old[COLS].to_numpy(float)
    rows = [{"model": lab, "headlines": len(x), "log_loss": logloss(p, x[config.TARGET]),
             "accuracy": float((np.array(config.CLASSES)[p.argmax(1)] == x[config.TARGET]).mean()),
             "largest_probability": float(p.max())} for lab, p, x in (("original (10 Nov)", po, old), ("retrained (30 Nov)", pn, new))]
    both = old[["id"] + COLS].merge(new[["id"] + COLS], on="id", suffixes=("_o", "_n"))
    agree = {f"corr_{c}": float(np.corrcoef(both[c + "_o"], both[c + "_n"])[0, 1]) for c in COLS}
    agree["same_predicted_class"] = float((both[[c + "_o" for c in COLS]].to_numpy().argmax(1)
                                           == both[[c + "_n" for c in COLS]].to_numpy().argmax(1)).mean())
    agree["temperature_original"], agree["temperature_retrained"] = 4.0, json.loads((src / "calibration.json").read_text())["workload_temperature"]
    pd.DataFrame(rows).to_csv(OUT / "april_check.csv", index=False)
    (OUT / "april_agreement.json").write_text(json.dumps(agree, indent=1))
    print(pd.DataFrame(rows).round(4).to_string(index=False)); print(json.dumps(agree, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])

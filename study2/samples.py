"""Draw every subsample once, with a fixed seed, before any Q2 or Q3 answer exists (plan Sections 6-9, 12).

    python -m study2.samples

Writes study2/samples/<name>.txt (one pair_id per line) and the 200-headline labelling sheets:
  pilot_100            100 February pairs: format and request-shape pilot (no return is looked at)
  latency_210_val      210 validation pairs: 10 warm-up and 200 timed single-headline calls per model
  sub500_test          500 test pairs: Jev separate requests, Jev Choice robustness, the four efficiency configurations
  repeat200_test       200 test pairs answered three times (repeat check)
  negation500_test     500 test pairs asked the exact complement of each question (negation check)
  qwen_written_train2000   2,000 February-March pairs for Qwen's written answer and the matched temperature fit
  labels_200           200 unique headlines from March and April (the rule was developed on February text),
                       stratified by BTC-or-other and by the rule's label; labels_key.csv holds the strata and weights
"""
import numpy as np
import pandas as pd

from study2 import config as C

SEED = 20261112
RUBRIC = """# Labelling rubric (200 headlines)

Label each headline on your own, without looking at the other annotator's sheet, the keyword rule or any model.
Read the headline text as given (title plus the start of the summary). Fill in two columns:

direction_stated: does the text say the price of a crypto asset has already moved?
  up    it says a price rose (rises, surged, jumped 8%, hits a record, rebounds, back above $70K)
  down  it says a price fell (falls, slid, plunged, dips below $60K, hits a low)
  mixed it reports moves in both directions (Bitcoin rises while ETH falls) or a fall and a recovery
  none  no past price move is stated (an event, an opinion, a forecast, "could fall", "eyes $80K", a level
        with no move such as "trades at $68K")

window_stated: if a move is stated, over what period?
  day     within about a day (today, 24 hours, overnight, on Thursday, intraday, this session, "in a daily rally")
  longer  a longer or unclear-but-longer period (this week, in a month, from its all-time high, since October)
  none    no period is stated, or no move is stated

Examples
  "Bitcoin rises 8% in 24 hours"                      up, day
  "SOL falls today as liquidations mount"             down, day
  "Solana surges on ETF speculation"                  up, none
  "Ethereum slides 35% in a month"                    down, longer
  "XRP could fall to $0.85, analyst warns"            none, none
  "Ethereum developers announce network upgrade"      none, none
When unsure, choose the label a careful reader would give from the text alone, and note it in the comment column.
"""


def draw(df, n, rng):
    return df.sample(n=min(n, len(df)), random_state=rng.integers(1 << 31))["pair_id"].sort_values()


def main():
    rng = np.random.default_rng(SEED)
    p = pd.read_parquet(C.PAIRS)
    C.SAMPLES.mkdir(parents=True, exist_ok=True)
    feb = p[(p["split"] == "train") & (p["ingested_at"] < pd.Timestamp("2026-03-01", tz="UTC"))]
    test, val, train = p[p["split"] == "test"], p[p["split"] == "val"], p[p["split"] == "train"]
    out = {
        "pilot_100": draw(feb, 100, rng),
        "latency_210_val": draw(val, 210, rng),
        "sub500_test": draw(test, 500, rng),
        "repeat200_test": draw(test, 200, rng),
        "negation500_test": draw(test, 500, rng),
        "qwen_written_train2000": draw(train, 2000, rng),
    }
    for k, v in out.items():
        (C.SAMPLES / f"{k}.txt").write_text("\n".join(v) + "\n")
        print(f"{k}: {len(v)}")

    # 200 unique headlines, March-April, stratified by BTC-or-other x rule label (6 strata, about 33 each)
    hl = p[p["ingested_at"] >= pd.Timestamp("2026-03-01", tz="UTC")].groupby("id").agg(
        headline=("headline", "first"), info_level=("info_level", "first"),
        btc=("coin", lambda s: "btc" if "BTC" in set(s) else "other")).reset_index()
    strata = hl.groupby(["btc", "info_level"])
    sizes = strata.size()
    per = {k: 200 // len(sizes) + (1 if i < 200 % len(sizes) else 0) for i, k in enumerate(sizes.index)}
    picks = []
    for k, g in strata:
        s = g.sample(n=min(per[k], len(g)), random_state=rng.integers(1 << 31)).copy()
        s["stratum_size"], s["n_drawn"] = len(g), len(s)
        s["weight"] = len(g) / len(s)
        picks.append(s)
    lab = pd.concat(picks).reset_index(drop=True)
    lab[["id", "btc", "info_level", "stratum_size", "n_drawn", "weight"]].to_csv(C.SAMPLES / "labels_key.csv", index=False)
    for who, seed in (("A", 1), ("B", 2)):
        sheet = lab[["id", "headline"]].sample(frac=1, random_state=seed).reset_index(drop=True)
        sheet["direction_stated"], sheet["window_stated"], sheet["comment"] = "", "", ""
        sheet.to_csv(C.SAMPLES / f"labels_annotator_{who}.csv", index=False)
    (C.SAMPLES / "LABELLING_RUBRIC.md").write_text(RUBRIC)
    print("labels_200:", len(lab), sizes.to_dict())


if __name__ == "__main__":
    main()

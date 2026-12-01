"""One wide table of every BTC headline, February-October 2026, with each model's answer side by side.

    python -m ext_btc.merge

Rows: data-v1 BTC headlines (train / val / original test, non-embargo) plus the May-October headlines ("new test").
Per model: p_up, p_flat, p_down, pred. Jev also keeps its five yes/no answers; Claude keeps its raw reply and
parse flag. Columns for a model that has not been run on a period are empty. Writes
data/processed/btc_all_models_feb_oct.parquet (gitignored: contains katelabs text) and
results/ext_btc/merged_coverage.csv.
"""
import numpy as np
import pandas as pd

from common import config, data
from ext_btc.build import PATH as EXT_PATH, btc_minutes
from models.jev import answers as jev_answers

OUT = config.ROOT / "data" / "processed" / "btc_all_models_feb_oct.parquet"
NEW = config.ROOT / "predictions_ext"
# Pre-analysis data only: headline, outcomes and each model's own answer under its frozen readout rule. Nothing fitted
# on our data (baselines, temperatures: Claude T = 91, Jev T = 113) is stored here; the analysis code computes those.
MODELS = ["jev", "claude_sonnet5"]
JEV_EXTRA = ["good_news", "bad_news", "reports_past_move", "about_bitcoin", "market_moving", "dir_disagree"]
BASE = ["id", "ingested_at", "entry_time", "day", "headline", "news_type", "score", "label_15m", "label_1h",
        "label_4h", "ret_1h", "ret_pre_1h", "ret_pre_24h", "vol_pre_1h"]
# No period column: the zero-shot models never used one. Periods are cut from ingested_at in the analysis code
# (train < 1 Apr, val < 16 Apr, original test < 1 May, new test after). The 48 headlines in the 4 hours before
# 1 April and before 16 April, removed from data v1's splits by the embargo, are included here (answered by
# ext_btc/embargo_fill.py); the analysis code drops them wherever a fitted model or a split boundary needs that.
CUTS = [("train", "2026-04-01"), ("val", "2026-04-16"), ("original test", "2026-05-01"), ("new test", "2026-11-01")]


def embargo_preds():
    """Jev and Claude predictions for the 48 embargoed headlines, with the same frozen readout rules."""
    from ext_btc.embargo_fill import CLAUDE_CACHE, JEV_CACHE, read
    from models.api_generative import base_rates, parse_answer
    from models.jev import parse
    from common.predictions import from_confidence
    J = pd.DataFrame([{"id": i, **parse(r["response"])} for i, r in read(JEV_CACHE).items()])
    J["pred"] = np.array(config.CLASSES)[J[list(config.PROB_COLS)].to_numpy().argmax(1)]
    rows, fb = [], base_rates()
    for i, r in read(CLAUDE_CACHE).items():
        ans, conf, ok = parse_answer(r["raw_text"])
        pr, ok = from_confidence(ans if ok else None, conf, fb)
        rows.append({"id": i, **pr, "parse_ok": ok, "raw_text": r["raw_text"]})
    Cl = pd.DataFrame(rows)
    Cl["pred"] = np.array(config.CLASSES)[Cl[list(config.PROB_COLS)].to_numpy().argmax(1)]
    return J, Cl


def main():
    full = pd.read_parquet(config.DATA)
    emb = full[full["is_btc"] & full["embargo"]].copy()
    old = pd.concat([data.load(s) for s in config.SPLITS] + [emb]).reset_index(drop=True)
    new = pd.read_parquet(EXT_PATH)
    px = btc_minutes()
    e = pd.DatetimeIndex(old["entry_time"])
    old["ret_pre_24h"] = np.log(px.reindex(e).to_numpy() / px.reindex(e - pd.Timedelta(hours=24)).to_numpy())
    for d in (old, new):
        d["day"] = d["entry_time"].dt.floor("D")
    t = pd.concat([old[BASE], new[BASE]]).reset_index(drop=True)
    Jemb, Cemb = embargo_preds()
    for m in MODELS:
        files = [config.PRED_DIR / s / f"{m}.parquet" for s in config.SPLITS] + [NEW / f"{m}.parquet"]
        got = [pd.read_parquet(f) for f in files if f.exists()] + [{"jev": Jemb, "claude_sonnet5": Cemb}[m]]
        P = pd.concat(got).drop_duplicates("id").set_index("id")
        for c in ("p_up", "p_flat", "p_down", "pred"):
            t[f"{m}_{c}"] = P[c].reindex(t["id"]).to_numpy() if c in P else np.nan
        if m == "claude_sonnet5" and "parse_ok" in P:
            t["claude_sonnet5_parse_ok"] = P["parse_ok"].reindex(t["id"]).to_numpy()
    A = pd.concat([jev_answers(s) for s in config.SPLITS] +
                  [pd.read_parquet(config.RESULTS_DIR / "ext_btc" / "jev_answers_ext.parquet"), Jemb]).set_index("id")
    for c in JEV_EXTRA:
        t[f"jev_{c}"] = A[c].reindex(t["id"]).to_numpy()
    raw_old = config.ROOT / "llm_outputs" / "claude_sonnet5_raw_replies.csv"
    raw_new = config.ROOT / "llm_outputs" / "claude_sonnet5_ext.jsonl"
    replies = {}
    if raw_old.exists():
        r = pd.read_csv(raw_old)
        col = next(c for c in r.columns if "raw" in c.lower() or "reply" in c.lower() or "text" in c.lower())
        replies.update(dict(zip(r["id"], r[col])))
    if raw_new.exists():
        replies.update({x["id"]: x["raw_text"] for x in map(__import__("json").loads, raw_new.read_text().splitlines())})
    replies.update(dict(zip(Cemb["id"], Cemb["raw_text"])))
    t["claude_sonnet5_reply"] = t["id"].map(replies)
    t = t.sort_values("entry_time").reset_index(drop=True)
    t.to_parquet(OUT, index=False)
    period = pd.cut(t["ingested_at"], [pd.Timestamp("2026-01-01", tz="UTC")] + [pd.Timestamp(d, tz="UTC") for _, d in CUTS],
                    labels=[n for n, _ in CUTS], right=False)
    cov = t.groupby(period, observed=True).agg(rows=("id", "size"), **{
        f"{m}_answered": (f"{m}_p_up", lambda s: int(s.notna().sum())) for m in MODELS})
    cov.to_csv(config.RESULTS_DIR / "ext_btc" / "merged_coverage.csv")
    print(f"wrote {OUT.relative_to(config.ROOT)}: {len(t):,} rows x {t.shape[1]} columns")
    print(cov.to_string())


if __name__ == "__main__":
    main()

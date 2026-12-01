"""Jev-Claude agreement in Part 1 (May-October test period), for Section 7."""
import pandas as pd
d = pd.read_parquet("data/processed/btc_all_models_feb_oct.parquet")
d = d[(d.day >= "2026-05-01") & (d.day <= "2026-10-31")]
sj = d.jev_p_up - d.jev_p_down
sc = d.claude_sonnet5_p_up - d.claude_sonnet5_p_down
out = pd.DataFrame([{"headlines": len(d),
    "corr_up_minus_down": round(sj.corr(sc), 3),
    "same_predicted_class": round((d.jev_pred == d.claude_sonnet5_pred).mean(), 3),
    "same_sign_signal": round(((sj > 0) == (sc > 0)).mean(), 3)}])
out.to_csv("results/ext_btc/agreement_ext.csv", index=False); print(out.to_string(index=False))

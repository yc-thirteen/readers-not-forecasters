# Original BTC study, out-of-sample extension to May-October 2026: pre-registration

Written 12 November 2026, after the original study (test 16-30 April, scored once on 10 November) and its write-up,
and after the study-2 Jev extension. Committed before any model in this folder is scored on the new months.

## Why

The original test split has 15 days, so it can only detect large effects (a next-hour correlation of 0.04-0.07, or
2-3 accuracy points of skill). The katelabs academic file (February-October 2026, CC BY-NC; cite Senkevich 2026,
SSRN 7669918) adds 184 days that no model has seen. Every model below is frozen as it was on 10 November.

## Data (`ext_btc/build.py`)

BTC-tagged headlines ingested 1 May - 31 October 2026 (20,705; 184 days), labelled with the data-v1 rules and the
frozen flat thresholds (k = 0.394 at one hour, fitted on February-March). Label shares: flat 0.352, down 0.327,
up 0.321. Volatility is lower than in training (median 4.2 vs about 8.5 bp per minute); the scaled labels absorb that.

## Models scored, all frozen

- base_rate, uniform, momentum, vendor_score: refitted on the data-v1 training split exactly as `models/baselines.py`.
- jev (the original seven-question request, `models/jev.py`, same QUESTIONS sha), jev_tscaled (T = 113.34, fitted on
  train), jev_features_logit (same features and standardisation from train, C = 0.001 as chosen on validation).
- Claude, the Qwen readouts, the embedding models and Kev are not scored in this step (they need the teammate's key
  or a GPU); if run later, they use exactly the frozen prompts, checkpoints and fitted heads.

## Primary tests

1. Per-headline, next hour (`label_1h`), on May-October: log loss against the uniform forecast and the base rate,
   accuracy skill against a random guess with the model's own class shares, and the correlation of p_up - p_down
   with the next-hour return. Day-cluster bootstrap (2,000 draws). Success, as in the original Jev pre-registration:
   a model beats the base rate on log loss with an interval excluding zero.
2. Bybee's two tests on the daily balance index (Jev and the vendor's raw tone; the only zero-shot readings that
   cover all 273 days, 1 February - 31 October): the index on the previous day's return, and future returns (next
   day, next 7 days) on the index, Newey-West t-statistics (5 and 10 lags) and 10-day block-bootstrap intervals for
   the correlations. The new test is the second one, which 89 days could not power.

## Secondary

Headline-level correlation with the past 24 hours (all models, May-October), the split by Jev's "reports a price
move that already happened" (yes > 0.7, no < 0.3), and the investor-positioning benchmarks (Fear & Greed; Binance
long/short account ratio, taker ratio and funding) over all 273 days. The trading rule of `common/evaluate.py`
(gross and at 10 bp), reported for completeness.

## Addendum (12 November 2026): the frozen Claude Sonnet 5 arm on May-October

Added before any Claude call on the new months. Same arm as the original study: `claude-sonnet-5`, the frozen prompt
`LLM_part/prompt.txt` (sha 897ae597103d), one call per headline, thinking disabled, at most 256 output tokens, no
sampling parameters; probability rule `common.predictions.from_confidence` with the training base rates as the
fallback for unparsable replies; temperature-scaled version with the train-fitted T (91). Run with
`python -m models.api_generative --model claude_sonnet5 --ext` (a 20-headline pilot with `--limit 20` first, to check
parsing only). Scored with the same primary tests 1 and 2 above (`ext_btc/score.py`, `ext_btc/beliefs.py`), which
pick Claude up automatically. Qwen, the embedding models and Kev are not run on the new months for now.
The merged table of all models is `data/processed/btc_all_models_feb_oct.parquet` (`ext_btc/merge.py`).

## Addendum 2 (30 November 2026): Kev-4B retrained with the frozen recipe, scored on April and May-October

Added before any retraining or scoring, after the professor's feedback asked how much fine-tuning matters. The
original Kev-4B weights (fine-tuned 10 November) were not kept, so Kev is retrained once with the identical recipe:
the same 7,409 February-March training records (`scripts_local/build_kev_data.py`, seed 0, data v1), base
`Qwen/Qwen3.5-4B-Base@1001bb4d`, warm start `jaredpalmer/kev-4b@6cfce5c2`, 2 epochs, lr 2e-5, batch 1, accumulation 8,
bf16, gradient checkpointing, seed 0 (`colab/kev_retrain_colab.ipynb`, Colab A100 or L4). Calibration as before:
`kev.benchmark` on the 1,781 validation records, then `kev.calibrate`, whose workload temperature is used unchanged.
No other settings are tried. The retrained model is scored once on the April test (1,726 headlines) and once on
May-October (20,705), with `scripts_local/kev_score.py` (same question, criteria and per-row option shuffle as
`models/kev.py`).

Reported: the retrained Kev's April test log loss and accuracy next to the original Kev's (1.0991 and 0.313), with the
correlation of their April probabilities, as a check that the retrain reproduces the original; then Kev as one more
row of the May-October forecasting table with the same tests as every other model (log loss and the difference from
one third each, skill over a class-matched guess, correlation with the next-hour return, day-bootstrap intervals).
Kev's probabilities already carry its validation temperature, so it gets no second correction. The paper calls it
"Kev-4B, fine-tuned on February-March (retrained 30 November with the 10 November recipe)".

Amendment to addendum 2 (30 November 2026, before any training): no Colab GPU with more than 16 GB was available, so
Kev is retrained on a laptop RTX 5070 GPU with 12 GB (WSL2, `scripts_local/run_kev_laptop.sh`). To fit in 12 GB the
frozen backbone is held in bf16 (`--weights_dtype bf16`; the 10 November run kept it in fp32). Every other setting is
unchanged, and the checkpoint is then scored in bf16, Kev's default for a bf16-backbone checkpoint. A 20-step smoke run
(separate output directory, deleted) checks the memory first. The April comparison with the original Kev is the check
that this change does not matter; the paper states the change.

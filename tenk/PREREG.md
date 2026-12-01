# 10-K study: pre-registration record (frozen 12 November 2026, before the full model runs)

Plan: `plans/TENK_STUDY_PLAN.md` (v2). This file records what is frozen and every choice made while implementing it.

## Frozen

- Universe (`tenk/universe.py`): 865 companies with a 2026 10-K mentioning bitcoin, cryptocurrency, crypto
  asset(s) or digital asset(s) (EDGAR full-text search, 12 November 2026); 70 crypto funds and trusts excluded
  (SIC 6221, or a fund/trust/ETF name with a crypto word); 795 operating companies.
- H1 truth: XBRL company facts at the 10-K fiscal period end. Yes = positive crypto fair value AND at least one
  ASU 2023-08 activity fact for the year; no = no positive crypto fair value; unscored = not adopted (fiscal period
  end before 15 December 2025 without a crypto tag) or a fair value without activity facts (6 firms, including
  Robinhood's $38.2bn, most likely customer assets). Result: 99 yes, 678 no, 18 unscored.
- Bitcoin beta (`tenk/beta.py`): Dimson beta (Bitcoin at 4 pm New York time, one lag, S&P 500 control) from the day
  after the filing to 31 October 2026, at least 100 trading days: 634 companies. Weekly beta for robustness.
  Compustat-built returns spot-checked against Yahoo Finance for 30 random firms (median correlation 1.0000).
- Passages and masking (`tenk/passages.py`): 769 companies with a passage (26 have crypto terms only in tables or
  exhibits); cap 150,000 characters (42 truncated). Masking rules as in the module docstring.
- Questions, the Jev request and the Claude prompt (`tenk/ask.py`, the block marked "frozen after the pilot").
  E1 is asked of Jev in both option orders and averaged.
- Analysis (`tenk/analyze.py`), including the two primary results:
  A: H1 log loss, Jev minus Claude, paired, bootstrap over firms.
  B: Spearman correlation of E1 expected centrality (3/2/1/0 weights) with the Dimson beta, and the E1 coefficient
     in the regression with the holdings ratio, log keyword count and SIC two-digit dummies.

## Pilot (20 random filings; format only)

Jev: 20 of 20 answered by jev-1.14.0, median 1,206 input tokens. Claude: 20 of 20 answered by claude-sonnet-5,
20 of 20 valid JSON, $0.13. No answer was compared with any truth. No wording was changed after the pilot.

## Seen before the full runs (disclosed)

- While testing `tenk/analyze.py` on random answers (no model output), the baselines' own results printed: the
  keyword baseline's H1 AUROC on the scored firms (0.95) and the holdings ratio's Spearman correlation with the
  Dimson beta (0.33). The questions, prompts and analysis were already fixed and were not changed.
- Medians of the beta by H1 truth (holders 0.52, non-holders 0.00), from the step-2b summary.

## To run next (not part of this freeze's results)

Jev and Claude on all 769 passages; then the identity probe (50 masked passages), the unmasked comparison
(100 filings), Jev's repeat and Noul-vs-Choice checks, and one-question-per-request timing, each recorded here as
it is added.

## Amendments before the full run (12 November 2026, after the 20-filing pilot; no full-run answer existed)

1. H1 case rulings (`tenk/truth.py`), prompted by the pilot: both models called Tradeweb (unscored: a fair value
   without activity facts) a holder and a validator. The truth data were checked, using only the 10-K text and no
   model output: exactly 6 firms have a positive tagged fair value but no activity facts. A blanket "positive fair
   value = holder" rule would count Robinhood's $38.2bn of customer crypto as a holding, so each case was ruled from
   its filing: Tradeweb (Canton Coins received as validator compensation), OLB Group (bitcoin treasury "for our
   own account") and Awareness Group (tokens held in treasury at fair value) become holders; Robinhood (customer
   crypto), Mawson (note headed "held for customers") and All In FutureTech (no explanation) stay unscored.
   H1 truth is now 102 yes, 678 no, 15 unscored (754 scored firms with a passage).
2. Hard cases for Part A (secondary): firms in the middle third of the keyword count among scored firms, plus firms
   the keyword baseline misclassifies at the threshold maximising Youden's J against the truth (both set from the
   truth data alone). Reported: Jev minus Claude, and each minus the keyword baseline, on that subset.
3. Beta precision for Part B: the primary sample drops firms whose Dimson beta has a standard error above 0.5
   (57 of 634; the median standard error is 0.12). Robustness: all firms, unfiltered Spearman, and a regression
   weighted by 1 / SE^2.

## Amendment 4 (after the full run, disclosed): corrections to the six H1 rulings

A blind hand check of the six rulings by the team found two wrong: All In FutureTech holds Ethereum and Bitcoin it
owns and controls (holder, not unscored), and Awareness Group's tokens include its own Candela Coin, which ASU
2023-08 excludes (unscored, not holder). It also found a keyword bug in the activity rule ("Disposal" missing), which
is why Tradeweb needed a manual ruling at all. Corrected rulings are in `tenk/truth.py` (RULINGS_CORRECTED), with the
reasons in `results/tenk/truth_rulings.md`. Part A is reported three ways (pre-registered rulings, corrected
rulings, all six excluded); the primary result is identical in all three: Jev minus Claude, log loss, +0.025
[+0.003, +0.045]. The pre-registered rulings remain the primary specification.

## Amendment 5 (30 November 2026, before any training): models trained on the holdings labels

Added after the professor's feedback asked how much fine-tuning matters. Written and committed before any embedding
or training run; the Jev and Claude results above are already known, so this part is a new comparison, not a blind one.

Question. Given the audited holdings labels, does a model trained on them beat the general models (Jev, Claude), and
how many labels does it need? Task H1 only, on the same 754 scored firms with the pre-registered rulings, the same
masked passages the general models read, and the same 5 folds as Part A (`StratifiedKFold(5, shuffle=True,
random_state=0)` on the Part A firm order; written to `tenk/finetune_folds.parquet` by `tenk/finetune_prep.py`).
Every firm is scored by a model that never saw it.

Model. `answerdotai/ModernBERT-base@8949b909ec900327062f0ebf497f51aef5e6f0c8` (released January 2025), reading the
first 8,192 tokens of each masked passage. Two arms on the same backbone:
- Frozen: ModernBERT unchanged; each passage's mean-pooled last hidden state (768 numbers) feeds an L2 logistic
  regression, standardised on the training firms, with C picked from {0.001, 0.01, 0.1, 1, 10} by inner 5-fold log loss
  on the training firms only.
- Fine-tuned: the whole model trained as a two-class classifier (mean pooling, the model's default head): AdamW,
  learning rate 3e-5, weight decay 0.01, 10% linear warm-up then linear decay, 1 passage per step with gradient
  accumulation 8, bf16 autocast, gradient clipping at norm 1.0 (the Hugging Face default), gradient checkpointing, seed 0, a fresh
  classifier head for every run, no early stopping and no validation-based choice.
  Epochs = min(20, max(3, ceil(600 / n))) for n training firms, so small samples get a similar number of steps.

Learning curve. In each fold, nested stratified subsets of the training firms of size 25, 50, 100, 200 and all
(about 603), drawn once with seed 0 (`tenk/finetune_folds.parquet`). Both ModernBERT arms are trained on each subset.
For a fair comparison, Jev's and Claude's one-parameter recalibration (the logistic correction of Section 6.1) and the
keyword logistic are refitted on exactly the same subsets.

Tests. Primary: out-of-fold log loss on all 754 firms of the fine-tuned model with all training firms, against Jev
and Claude recalibrated on the same firms (0.130 and 0.125), with paired bootstrap intervals over firms (2,000 draws,
seed 0). Secondary: the fine-tuned minus frozen difference (what training the whole model adds), AUROC, the learning
curve at each n, and everything again against the hand-corrected truth (the 16 confirmed holders,
`results/tenk/analysis/error_A_hand_corrected.csv`). Raw Jev and Claude (no labels used) are shown for reference.
Runs on the laptop GPU (RTX 5070 Laptop, 12 GB) with `scripts_local/run_tenk_finetune.sh`; analysis on the Mac with
`tenk/finetune_analyze.py`. Nothing else is tried; if a run fails it is reported, not tuned.

Outcome (30 November 2026, recorded after the analysis). All 50 fine-tuning runs and the frozen embeddings finished on
the laptop with no change to the script, data or subsets (`results/tenk/finetune/FIXES.md`: environment only; the
pip freeze was rewritten with `uv pip freeze`). The memory check peaked at 7.3 GB; 114 of 754 passages exceed 8,192
tokens and were cut there, as planned. `tenk/finetune_analyze.py` reproduces the Part A recalibration exactly at
n = all (Jev 0.1299, Claude 0.1248). The hand-corrected version scores the same predictions against the corrected
truth; no model was retrained on corrected labels. Primary: fine-tuned (all) minus recalibrated Jev +0.070
[+0.025, +0.121], minus recalibrated Claude +0.075 [+0.030, +0.125]; the fine-tuned model is worse.

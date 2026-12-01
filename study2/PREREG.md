# Study 2 pre-registration record

The plan is `plans/FINAL_STUDY_PLAN.md` (version 5.1). This file records how it is implemented and every choice the
plan leaves open. It is committed, with the code below, before any Q2 or Q3 answer exists for the full sample.

## What exists at the freeze

- `study2/config.py`: universe, coin names, splits, purge, the frozen prompts for Claude and Qwen, Jev's Noul and
  Choice instructions, and the Jev model ID (`jev-1.14.0`). `frozen_sha()` fingerprints all of it; every cached
  Jev reply records the fingerprint.
- `study2/build_pairs.py` and `data/processed/study2_pairs.parquet` (rebuilt from the public data):
  25,380 coin-headline pairs from 22,179 headlines, as the plan stated; 704 purged; none lacking a price window;
  final 24,676 pairs from 21,559 headlines; test split 4,236 pairs, 3,707 headlines, 15 days.
- `study2/inforule.py`: the keyword rule, developed on February headline text only. No return, model output or
  vendor tag was looked at while writing it.
- `study2/samples.py` and `study2/samples/`: every subsample (fixed seed 20261112) and the labelling sheets.
- `study2/jev_run.py`, `study2/jev_build.py`, `study2/analyze.py`: all Jev runs and every Section 9 analysis.
- The Jev pilot (`llm_outputs/study2/jev_pilot.jsonl`, 100 February pairs): 100 of 100 replies valid, no failure,
  426 input tokens per request. Only the reply format was checked.
- The analysis code was run once on a random-number "model" to check that it works; that file and its outputs
  were deleted. No analysis has been run on any real model's Q2 or Q3 answers.

## Choices the plan leaves open

1. Split assignment uses ingested_at, as in the first study; the 24-hour purge uses the entry minute.
2. Price at a minute = open of that 1-minute bar, or the last open at most 5 minutes earlier.
3. The keyword rule reads the headline field as stored (title plus the start of the summary). A move verb preceded
   within two words by a modal or "to" (could, may, will, set to, eyes, targets...) is not counted. Both an up and a
   down move give the stated direction "mixed".
4. The 200 labelled headlines are drawn from March and April (the rule was written on February text), 6 strata
   (BTC or other x rule level), 33 or 34 each; weights = stratum size / number drawn (`samples/labels_key.csv`).
   A headline is "BTC" if one of its pairs is BTC.
5. Subsamples for the consistency, robustness and efficiency checks are drawn from the test split; the latency
   sample from the validation split; the pilot from February.
6. Jev: state `{"headline": <text>}`; each Noul's instructions name the coin and refer to `headline`; no criteria
   field. Choice robustness: options "yes" and "no" described in full sentences, both orders in one request.
7. Baselines are unpenalised logistic regressions (C = 10^6) fitted on train pairs. Temperatures: one per model and
   question, p_T = sigmoid(logit(p) / T), T on a 400-point log grid from 0.05 to 50, fitted on train log loss.
8. Calibration intercept and slope: logistic regression of the outcome on logit(p). Calibration error: 10
   equal-count bins.
9. Tone bins for the conditional-calibration table: quintile edges of the vendor score on train pairs (ties in
   the score make some bins unequal).
10. Information beyond the vendor score: logistic regression of the outcome on the score and logit(p), fitted on
    train, compared with the vendor baseline on test log loss.
11. Day-cluster bootstrap with 1,000 draws; the primary paired differences also use contiguous 3-day blocks.
12. Index windows: 12-hour windows by ingested_at, at least 3 pairs; purged pairs are absent from the index too.
    Model index = mean of p(Q2) - 0.5; vendor index = mean score. Index agreement is measured within coin
    (each coin's mean removed). Past returns for the R-squared are log returns over 1 and 7 days to the window close.
13. Sort (9D): z against the coin's previous up to 60 qualifying windows, at least 10; at least 6 coins with a z
    and a 24-hour return; long ceil(n/3), short floor(n/3), equal weights; simple returns from the window close;
    two sleeves by window start hour (00:00 and 12:00 UTC); turnover = sum of absolute weight changes against the
    same sleeve's previous formation; net = gross - turnover x half the round-trip cost (10 and 30 basis points);
    Newey-West with 2 lags; placebo = the same portfolio's return from 7 to 8 days after the close; portfolio beta =
    mean beta of the long leg minus the short leg, betas from February-March hourly returns against BTC (1 for BTC
    and for coins with fewer than 500 hours). Samples: all formation windows from 1 February (exploratory) and
    those from 16 April (test). A dry run gave 114 and 22 windows.
14. The 9D panel regression ("if time allows") is not yet implemented; if it is added it will be labelled as added
    after the freeze.

## Not yet frozen by a pilot

Claude and Qwen have not been piloted, because they run later (a teammate's API key and a Colab GPU). Their prompts
are frozen here. If either model's parse-failure rate on the same 100 February pilot pairs exceeds 2%, only its
reply-format instruction may be changed, on the pilot alone, and the change will be recorded here as an amendment.

## Addendum 1 (12 November 2026): extension to May-October 2026

Decided after the Jev-stage results on February-April (commit 461ec0d) were seen, when katelabs provided an academic
file of all its headlines from 1 February to 31 October 2026 (`data/raw/katelabs_academic/`, CC BY-NC 4.0, not
committed; cite Senkevich 2026, SSRN 7669918, and the katelabs dataset). Its February-April rows are identical to the
public slice (25,407 headlines; same ids, text, scores, types, timestamps and coin tags), and the extension build
reproduces the frozen February-April pairs exactly (24,676 pairs; same labels, prices, scores and levels).

Nothing about the questions changes: same 36 coins, entry rule, labels, prompts, Jev request, keyword rule, baselines
and temperatures (still fitted on February-March only), and the same analysis code, switched by `--ext`.

- New primary sample: every pair ingested 1 May - 31 October 2026 (split "ext"): 50,344 pairs, 44,741 headlines,
  184 days. No model or baseline has been fitted on it, and no Jev answer exists for it at this commit.
- Secondary: ext pairs ingested on or after 14 October 2026 (Jev 1.14's release; 8,632 pairs), and all days
  February-October for the zero-shot models.
- Sort (9D): z-scores use each coin's index history continuously from February; formation windows from 1 May
  (primary) and from 14 October.
- The February-April results stay as they are; the extension is a replication on new data, reported separately.
- Not re-run on the extension: the consistency, wording and latency subsamples (they test Jev, not the period).
- Caveat recorded in advance: October has about twice the headlines of earlier months (more outlets in the feed).

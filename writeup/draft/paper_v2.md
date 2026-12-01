<!-- SUPERSEDED (30 November 2026): the final paper is writeup/latex/paper_v2_edited.tex (edited by hand; build with latexmk -pdf paper_v2_edited.tex). This file and paper_v2.tex are the earlier draft and are not kept in sync. -->

# Readers, Not Forecasters: A Decision Model's Strengths and Limits with Financial Text

Mesha Patel and Yishan Chen, Business 35137, Autumn 2026

<!-- Base text: the team's shortened draft "Readers Not Forecasters - Draft (pre-LaTeX).docx" (30 November 2026). Changes from it: facts checked against the results files, a few further cuts, the fine-tuned Kev-4B added to Part 1 (ext_btc/PREREG.md addendum 2), and the fine-tuned ModernBERT added to Part 2 (tenk/PREREG.md amendment 5). -->

## Abstract

We compare Jev, a decision model that returns a probability for each of a question's fixed answer options without writing text, with Claude Sonnet 5, a generative model, on two financial tasks. In the first, both models forecast Bitcoin's next move from 31,669 crypto news headlines. Over 184 out-of-sample days, neither beats a uniform forecast at horizons from 15 minutes to 4 hours, even after recalibration, and neither does a 4-billion-parameter model fine-tuned on our own headlines. Their answers instead track Bitcoin's return over the previous day, because many headlines report moves that have already happened. In the second, both models read the crypto passages of 769 annual reports (10-Ks) filed in 2026, with company names hidden, and are scored against audited crypto holdings and each stock's Bitcoin beta. Both identify crypto holders with an AUROC of 0.98 and rank Bitcoin exposure about as well as audited holdings do, and better than a word count among firms that hold no crypto. Jev reaches nearly the same answers as Claude at about one seventieth of the cost and eleven times the speed, but its raw probabilities are miscalibrated and need a correction fitted on a labeled sample. That correction needs few labels: fitted on 25 firms, it beats a smaller open model fine-tuned on all 603 training firms. <!-- results/ext_btc/table1_forecasting.csv; results/tenk/RESULTS.md -->

# 1. Introduction

Most language models used in finance write text, but newer kinds are built to make decisions instead. One of them is Jev, released by TypeSafe AI in 2026. You give it a document and a question with fixed answer options, and it returns a probability for each option in a single step. If a model like this is as accurate as a frontier generative model and much cheaper, it could do a large share of the reading that analysts and researchers now pay generative models to do.

Our proposal asked whether a decision model beats a generative model at predicting crypto prices from news, and Part 1 tests this directly. We give Jev and Claude Sonnet 5 nine months of Bitcoin headlines, ask whether Bitcoin will go up, stay flat or go down, and score their probabilities against what followed. We also fine-tune an open model on our own headlines, to see whether training on the task helps where general models fail. No model can forecast, and the answers turn out to read back price moves the headlines already report. The models are readers, not forecasters.

That result changed our research question. Part 2 tests the models on a reading task with a right answer that can be checked. We give them the crypto passages of 2026 annual reports (10-Ks) with each company's identity hidden, ask whether the company holds crypto and how much Bitcoin matters to its business, and check the answers against the audited financial statements and how each stock moves with Bitcoin. Because these labels contain a right answer, we also train a smaller open model on them, to see whether a specialist beats the general models when there is something to learn.

Each part builds on an existing paper. In Part 1 we follow Bybee (2023), who turns a language model's reading of news into a daily index of investor beliefs, and build the same index with both models. In Part 2 we follow Kim, Muhn and Nikolaev (2023), who show that a language model's reading of earnings call transcripts measures firms' exposure to political, climate and AI risk better than earlier word-count measures (Hassan et al., 2019; Sautner et al., 2023). We do the same for crypto exposure in 10-Ks, with three additions: a true answer from audited statements, masked company names so that the models must read the filing rather than recall the company, and a comparison of a decision model with a generative one. We wrote down every main test before running it, and label analyses added afterward as exploratory.

We have four main findings:

- Neither model forecasts Bitcoin from headlines at horizons from 15 minutes to 4 hours, and neither does a model fine-tuned on the headlines. Their beliefs follow past returns, because many headlines report moves that have already happened.
- Both models read filings well. They identify crypto holders (AUROC near 0.98) and rank Bitcoin exposure about as well as the audited holdings do, and better than a word count where the statements show no crypto. A smaller model fine-tuned on the holdings labels does worse than either.
- Jev reaches almost the same answers as Claude on the 10-Ks, about 11 times faster and 70 times cheaper.
- Jev's raw probabilities are too extreme when nothing can be known and too cautious when the answer is in the text, but a correction fitted on as few as 25 labeled firms fixes them.

# 2. The models

Claude Sonnet 5, made by Anthropic, is a generative model. It reads the prompt and writes a reply, one word at a time. To get a probability from it, we ask it to state one, as a line such as "up: 0.70" in Part 1 or a structured list of probabilities in Part 2. Its training data end in January 2026, before the start of our data.

Jev 1.14, made by TypeSafe AI, is a decision model. It takes a document and a question with fixed answer options and returns a probability for each option in a single step, and it can answer several yes/no and multiple-choice questions about the same document at once. In Part 1 we ask it one three-option question (up, flat or down), and in Part 2 four yes/no questions and one four-option question. TypeSafe does not publish Jev's training cutoff, so we fixed the version (jev-1.14.0) for every run.

Both models receive the same text and questions, are scored the same way, and are not trained on our data. They differ in size, training and price as well as in how they answer, so we can say which product does the job better, not why. We report ranking and probability scores, since only a probability on the right scale can size a position or set a threshold.

In Part 1 we add a third model that is trained on our data. Kev-4B is an open model with 4 billion parameters (Qwen3.5-4B), turned into a decision model with Kev, an open-source reconstruction of the Jev approach, which we fine-tuned on our February and March headlines (Section 3.1). In Part 2 we fine-tune ModernBERT, a small open text encoder, on the audited holdings labels (Section 4.5).

# 3. Part 1: Can the models forecast Bitcoin from news?

## 3.1 Data and setup

The headlines come from katelabs, a vendor that collects English-language crypto news from about 70 outlets and attaches a sentiment score from -1 (strongly negative) to +1 (strongly positive). We used every headline tagged with Bitcoin from February 1 to October 31, 2026, 31,669 in all. Prices are one-minute Bitcoin prices from Binance. <!-- results/ext_btc/merged_coverage.csv; outlets computed from the katelabs academic file -->

For each headline, we start the clock at the first full minute after the vendor's feed received it, the earliest moment a trader using the feed could act. We record Bitcoin's move over the next 15 minutes, 1 hour and 4 hours, and sort each move into three classes. A move counts as flat if it is small compared with how much Bitcoin had been moving in the hour before the headline, and up or down otherwise. The cutoff was set once, on February and March, so that each class held about a third of headlines, and it still does in the test period (at one hour, 35% flat, 33% down and 32% up). <!-- results/ext_btc/data_checks.md -->

Claude answers a one-line prompt adapted from Bybee's with a reply such as "up: 0.70" (Appendix B gives the prompt and settings). We turn each reply into three probabilities by giving the chosen class max(c, 1/3), where c is the stated confidence, and splitting the rest equally between the other two. <!-- common/predictions.py: from_confidence --> Jev answers the same question as a three-option multiple-choice question and returns a probability for each option directly. Because Jev's documentation warns that it can lean toward whichever option is listed first, we ask it twice with the options in opposite orders and average the two answers.

Kev-4B was fine-tuned on the 7,409 February and March headlines and their one-hour labels and calibrated on April 1-15. Its original weights were not kept, so we retrained it on November 30 with the same recipe and data; to fit a laptop GPU, the retrain held the frozen part of the model at half precision. The retrained model reproduces the original on the April test (log loss 1.1004 against 1.0991, the same predicted class for 91% of headlines). <!-- results/ext_btc/kev/april_check.csv; results/ext_btc/kev/april_agreement.json; ext_btc/PREREG.md addendum 2 -->

We fixed every setting on February and March, checked it on April 1-15, and scored the second half of April once. Our main test is all of May to October, 184 days and 20,705 headlines on which no model was tuned, with the tests written down before scoring. Claude's training data end in January 2026, so it cannot have seen these months; Jev's training cutoff is not published. A check before the full run found no sign that Claude knows these months (Appendix B).

We also score three simple benchmarks: always predicting the class shares seen in February and March (the base rate), a logistic regression on the vendor's sentiment score, and a logistic regression on Bitcoin's move in the hour before the headline (momentum).

## 3.2 Result: no model forecasts

We score the forecasts with log loss, where lower is better and a confident wrong answer is punished heavily. Guessing one third for each class gives 1.0986, so any model that knows something about the next move should score below that. Neither Jev nor Claude does (Table 1). At one hour, Jev scores 1.669 and Claude 1.282, both far worse than guessing one third, and the pattern is the same at 15 minutes and 4 hours. <!-- results/ext_btc/table1_forecasting.csv -->

Most of that gap comes from overconfidence, not from getting the direction wrong. Temperature scaling, a one-number correction fitted on February and March that stretches or shrinks a model's probabilities, gives temperatures of 113 for Jev and 91 for Claude, large enough to flatten both models almost completely. After the correction, both score 1.0984 to 1.0985 at one hour, within three ten-thousandths of guessing one third. Either model's stated confidence is best ignored.

Fine-tuning does not help. Kev-4B, trained on the same kind of labels from February and March, scores 1.0989 [1.0984, 1.0994] at one hour, and its probabilities never move far from one third (the largest it gives any May to October headline is 0.36). That is what a model learns when the labels carry no signal it can find in the text. One item, a 1,619-character press-release paragraph, was too long for Kev to read and gets the training class shares, the rule we also use for Claude's unreadable replies. <!-- results/ext_btc/table1_forecasting.csv; predictions_ext/kev4b.parquet; results/ext_btc/kev/kev4b_may_oct_rejected.json -->

The benchmarks do no better: the base rate, the vendor score and momentum all land within a thousandth of guessing one third. The one small exception has nothing to do with text. Momentum is right slightly more often than a random guess (+1.1 percentage points [+0.2, +2.1]), though its log loss is no better than one third each, so whatever small predictability exists comes from prices, not headlines. <!-- results/ext_btc/ext_bootstrap.csv -->

The answers are no better than the probabilities. Each model is right about as often as a random guesser with the same mix of answers (Jev +0.5 percentage points [-0.3, +1.1], Claude +0.4 [-0.3, +1.1], Kev -0.04 [-0.7, +0.6]), and each model's up-minus-down signal is unrelated to Bitcoin's next-hour return (+0.016 for Jev and Claude, -0.009 for Kev, all with intervals that include zero). With 184 days of data these nulls are precise: they rule out a correlation of about 0.03 or an accuracy edge of about 1 percentage point. <!-- results/ext_btc/ext_bootstrap.csv -->

[Table 1 here: writeup/tables/table1_compact.md]

## 3.3 Overconfident probabilities

Jev's raw score is worse than Claude's because its probabilities are more extreme. Its most likely answer gets a median probability of 0.66, and 0.9 or more 8% of the time, on a question no one can answer. Claude has the opposite habit, giving a confidence of 0.55 on half of all headlines (49.5%). Appendix Figure A1 shows both habits in a reliability diagram, which plots each model's stated probability against how often its answer turned out right. <!-- ext_btc/fill_outline.py; results/ext_btc/sentiment_share.csv -->

## 3.4 Daily beliefs, following Bybee

Following Bybee, we turn each model's answers into a daily index of beliefs: the number of up answers minus down answers, divided by their total. Over all 273 days from February to October, both indexes follow the previous day's Bitcoin return (+0.51 for Jev and +0.53 for Claude) but do not predict the next day's (+0.05 and +0.06), and 273 days are enough to rule out a next-day correlation below about -0.10 (Appendix Table A1). Bybee's first finding holds for both models, but unlike in his data, optimistic days are not followed by low returns. Crypto has no survey like the ones Bybee uses, so we compare Jev's index with the Crypto Fear and Greed index, which it moves with (+0.41), and with Bitcoin futures traders on Binance, whose share of long accounts it moves against (-0.64). Unlike Bybee's index, ours does not stand in for what these traders expect. <!-- results/ext_btc/beliefs_daily_273.csv; beliefs_daily_273_claude.csv; beliefs_benchmarks_273.csv -->

## 3.5 The models read the past

Figure 1 shows how each model's up-minus-down signal moves with Bitcoin's return in windows before and after each headline. The link with the past 24 hours is strong (+0.26 for both models), fades in the shorter windows before the headline, and is close to zero after we enter (+0.016 for both at one hour). The one exception is the 24 hours after entry, where Claude's +0.060 just clears zero and Jev's +0.057 just misses it; as one borderline result among the figure's 16 intervals, that is about what chance alone would produce. <!-- results/ext_btc/figure2_windows.csv -->

[Figure 1 here: writeup/figures_short/figure2_windows.png]

Appendix Table A2 shows where this comes from. We split the headlines by whether they report a price move that already happened, such as "Bitcoin falls 5% as...", using Jev's own yes/no answer to that question. For headlines that do, each model's signal correlates +0.48 (Jev) and +0.45 (Claude) with the past 24 hours, against only +0.07 and +0.08 for headlines that do not. Because this split uses Jev's own answer, we repeat it with the vendor's reactive or proactive label, which the vendor attaches when the headline arrives; the pattern holds, at +0.29 for reactive headlines against +0.08 for proactive ones for both models. Put simply, a headline saying Bitcoin fell gets a "down". <!-- writeup/tables/table2_price_reports.md -->

Sentiment explains part of this, but not all of it. The vendor's sentiment score explains about half of each model's signal (an R-squared of 58% for Jev and 47% for Claude), and the rest still follows the past day (+0.17 for both) rather than the next hour (+0.01). The models add something beyond sentiment, but what they add is more information about the past. <!-- results/ext_btc/sentiment_share.csv -->

A direct test on 50,344 headlines about 36 coins asked Jev two matched questions: was the price higher than 24 hours before, and will it be higher 24 hours after? Jev describes the past (AUROC 0.63, and 0.84 when the headline states the move; 0.5 is a coin flip) but cannot forecast (0.49), and its forecasts mostly copy its descriptions (correlation 0.80). <!-- results/study2/EXTENSION_RESULTS.md -->

# 4. Part 2: Can the models read financial filings?

## 4.1 Documents and masking

Every US public company files an annual report, the 10-K, with the SEC. We searched all 10-Ks filed from January 1 to November 11, 2026, for the words bitcoin, cryptocurrency, crypto asset and digital asset, and kept the latest report of each company: 865 companies. We set aside 70 bitcoin and crypto funds and trusts, which exist to hold crypto and would make the test trivial, leaving 795 operating companies, from Bitcoin miners and exchanges to banks that mention crypto only as a risk. <!-- results/tenk/universe_summary.md -->

We gave both models only the paragraphs that mention crypto, plus the paragraph before and after each, in their original order and with tables removed. This gave a passage for 769 companies; the other 26 mention crypto only inside tables or exhibits. Passages were capped at 150,000 characters (about 28,000 of Jev's tokens), and the 42 filings that reached the cap kept their earliest paragraphs. <!-- results/tenk/passages_summary.md -->

Both models already know a lot about famous crypto companies, so to make them read rather than recall, we hid each company's identity: its name and former names, ticker, brand and product names, the names of the people who signed the report, and web addresses were replaced with "the Company", "[PRODUCT]", "[PERSON]" and "[URL]". Section 4.7 measures how well this works.

## 4.2 The five questions

Both models answer the same five questions about each masked passage:

- H1 (fact): does the Company itself hold crypto assets, such as bitcoin, on its own balance sheet, not counting assets it holds for customers or shares of crypto funds or ETFs?
- E1 (judgment): how central is Bitcoin's price to the Company's business: core, material, minor, or mentioned only as a general risk?
- E2 (judgment): would a large fall in Bitcoin's price materially harm the Company's results?
- H2 and H3 (descriptions): does it mine or validate crypto, and does it offer crypto services such as trading, custody or payments? There is no outside answer for these, so we report only agreement between the models.

Each model answered all five in one request. Jev answered four as yes/no questions and E1 as a multiple-choice question, asked in both option orders and averaged; Claude wrote one structured reply with a probability for each answer. We turn E1's four probabilities into a centrality score from 0 (general risk) to 3 (core), weighting material as 2 and minor as 1. <!-- tenk/ask.py -->

## 4.3 Measuring the right answers

The right answer for H1 comes from audited financial statements. Under a new accounting rule, ASU 2023-08, companies must report the crypto they own at fair value on the balance sheet for fiscal years beginning after December 15, 2024, and the SEC publishes these values in machine-readable form (XBRL). We count a company as a holder if it reports a positive crypto fair value at year-end along with at least one other fact the rule requires for a company's own crypto, such as gains, purchases or cost. The second condition excludes firms like Robinhood, whose $38.2 billion of reported crypto is held for customers. This leaves 754 companies we can score, 101 of them holders, and our main result does not change however we rule the six unusual cases that needed a manual reading. <!-- results/tenk/truth_rulings.md; results/tenk/analysis/A_truth_versions.csv -->

For E1 and E2 the right answer comes from the stock market, since a company that truly depends on Bitcoin should have a stock that moves with it. We measure each stock's Bitcoin beta: how much it moves on average when Bitcoin moves 1%, after removing the move of the S&P 500. Because thinly traded stocks react late, the beta also includes the previous day's Bitcoin return (a Dimson beta), with Bitcoin's price taken at the 4 p.m. New York close. Daily returns come from Compustat through WRDS, and we keep the 561 firms with at least 100 trading days between their filing and October 31, 2026, and a beta standard error of at most 0.5. <!-- results/tenk/beta_summary.md -->

We compare the models with three simple measures: the number of crypto words per 10,000 words in the full 10-K (the word count), the company's industry, and its crypto holdings relative to its market value (the holdings ratio). All tests, questions and prompts were written down before the full run; a 20-filing pilot only checked the answer format.

## 4.4 Result: both models identify crypto holders

Table 2 reports each model's AUROC, log loss and Brier score (the mean squared error of its probabilities) for H1, along with the calibration slope, which shows whether the probabilities are on the right scale: 1 is right, above 1 too cautious and below 1 too extreme.

Jev and Claude sort firms equally well, with AUROCs of 0.977 and 0.978. Claude's probabilities score slightly better: the log loss difference, Jev minus Claude, is +0.025 [+0.003, +0.045], our pre-registered main result for Part 2. The gap comes from the scale of Jev's probabilities, not its ranking. Jev is too cautious and says "maybe" where it should say yes or no (calibration slope 1.29, against 1.08 for Claude). The result is the same however the six edge cases are ruled. <!-- results/tenk/analysis/A_h1_scores.csv; A_h1_paired.csv -->

The word count scores better on log loss (0.190), but only because its probabilities come from a regression fitted to the truth. In an exploratory comparison we gave both models the same one-step correction, a logistic recalibration fitted out of sample. After it, Jev and Claude tie (+0.005 [-0.013, +0.023]) and both clearly beat the word count, by 0.060 for Jev and 0.065 for Claude. A pre-registered set of hard cases held only 5 holders, too few to judge. <!-- results/tenk/analysis/extra_recalibration.csv -->

[Table 2 here: writeup/tables/table4_holdings.md]

The reliability diagram (Appendix Figure A2) also shows both models looking overconfident at the top end: in the second-highest tenth of answers (average probability 0.82 for Jev and 0.91 for Claude), only 53% and 47% of firms are audited holders. An exploratory check suggests much of this is an error in our truth. Of the 31 firms both models call holders with a probability above 0.8 but the audited data call non-holders, we read the first 20 filings with the help of an AI assistant and found that 16 do hold crypto; ten of them report it under company-specific tags that the SEC's published data do not keep. Counting them as holders raises AUROC to 0.989 for Jev and 0.991 for Claude and widens Jev's gap to +0.038 [+0.018, +0.056], so both models read better than Table 2 shows. <!-- results/tenk/analysis/A_reliability.csv; error_false_holders.csv; hand_check_16_holders.md; error_A_hand_corrected_paired.csv --> <!-- CHECK: the team confirms the 16 holders before submitting -->


## 4.5 Does training on the labels help?

The audited labels let us ask whether a model trained on the task beats the general models when the text holds the answer. We fine-tuned ModernBERT (Warner et al., 2024), an open text encoder of 150 million parameters that reads up to 8,192 tokens, to answer H1, with the same masked passages, the same five folds as the correction above, and a recipe written down before training. We also used it frozen, feeding its average word vectors to a logistic regression, to see what training the whole model adds. To see how many labels each needs, we trained on nested samples of 25, 50, 100, 200 and all (about 603) training firms per fold, refitting Jev's and Claude's correction on the same firms. <!-- tenk/PREREG.md amendment 5; scripts_local/tenk_finetune.py -->

The general models win at every size (Figure 2 and Appendix Table A4). Trained on all firms, the fine-tuned model scores 0.200, worse than corrected Jev and Claude by +0.070 [+0.025, +0.121] and +0.075 [+0.030, +0.125], our pre-registered test, and no better than the word count. It also ranks worse (AUROC 0.964 against 0.977), and its probabilities are much too extreme (calibration slope 0.55). With 200 labels or fewer it fits its training firms almost perfectly and is confidently wrong on new ones, scoring worse than raw Jev and Claude, which use no labels at all. The frozen version behaves better but still trails (0.160). The correction, in contrast, needs almost no data: fitted on only 25 firms, it gives 0.142 for Jev and 0.127 for Claude. Against the hand-corrected truth the gap to Claude widens to +0.104. A small labeled sample is better spent correcting a general model than training a small specialist. <!-- results/tenk/finetune/curve.csv; paired.csv -->

[Figure 2 here: writeup/figures_short/figure5_finetune.png]

## 4.6 Reading and Bitcoin exposure

Table 3 compares the models' exposure answers with each stock's Bitcoin beta. Both models rank firms about as well as the audited holdings ratio does: the rank correlation of the E1 centrality score with beta is +0.375 for Jev and +0.372 for Claude, against +0.366 for the holdings ratio. Our pre-registered test asks whether the reading adds anything once the holdings ratio, word count and industry are known, and it does not (t = -0.97 for Jev and -0.18 for Claude), although a robustness version that keeps noisier firms and weights each by the precision of its beta finds a small positive addition (t = 2.4 and 2.9). <!-- results/tenk/analysis/B_exposure.csv -->

[Table 3 here: writeup/tables/table5_exposure.md]

The clearest test of what reading adds is the 478 firms whose statements show no crypto, where the holdings ratio is zero and cannot help. In this exploratory check both models still rank Bitcoin exposure (+0.30 for Jev and +0.26 for Claude), and both beat the word count (+0.16) by +0.14 and +0.10, with intervals that exclude zero. <!-- results/tenk/analysis/extra_nonholders_keyword.csv -->

Appendix Figure A3 shows the reverse case: four audited holders with a beta above 1.2 get a centrality score below 1 from both models. All four hold other crypto, such as Solana or Ether, so calling Bitcoin peripheral is a literal reading of the question. <!-- results/tenk/RESULTS.md: exploratory error analysis -->

## 4.7 Reading or remembering

Masking is not perfect: asked to name the company behind 50 random masked passages, Claude was right 42% of the time on its first guess and 52% within five guesses, including all six crypto holders in the sample. But it does not seem to matter much. Rerunning 100 random filings with the names left in, Jev's answers barely moved (correlations of 0.994 to 0.999 with the masked answers) and Claude's moved a little more (0.78 to 0.97). On the 95 scored firms neither model benefited (Jev's log loss went from 0.240 to 0.231, Claude's from 0.242 to 0.276), and all but 8 of the 865 10-Ks were filed after Claude's training data end. <!-- results/tenk/analysis/extra_identity_probe.csv; extra_unmasked.csv -->


# 5. Can Jev replace Claude?

The two parts agree, with one qualification. First, the models carry almost the same information. In Part 1 their up-minus-down signals correlate 0.77 and they pick the same class for 78% of headlines; in Part 2 their holdings answers correlate 0.96 and land on the same side of one half for 98% of firms, and their centrality scores correlate 0.84. <!-- results/ext_btc/agreement_ext.csv; results/tenk/RESULTS.md: section C -->

Second, Jev is 11 times faster and 70 times cheaper on the 10-Ks (Appendix Table A3). Jev is also consistent: three reruns on 100 filings moved its answers by at most 0.005 (standard deviation), and its probabilities always add up to one, while Claude's did not on 8 filings. <!-- results/tenk/RESULTS.md: sections C and planned checks; exploratory addition 3 -->

The qualification is the scale of Jev's probabilities. When nothing could be known, as in Part 1, Jev was more extreme than Claude (Table 1); when the answer was in the text, as in Part 2, it was too cautious (Table 2). Its level also shifts with how a question is asked: as a two-option choice instead of yes/no, the holdings answers kept their ranking (correlation 0.996) but their average fell from 0.29 to 0.21. Because its rankings match Claude's, a correction fitted on a labeled sample closes the gap on the 10-Ks (+0.005 [-0.013, +0.023], exploratory). <!-- results/tenk/RESULTS.md: Jev consistency; extra_recalibration.csv -->

In practice, Jev with a simple correction is a credible and much cheaper alternative to a frontier generative model for labeling large numbers of financial documents, and a small labeled sample is better spent on that correction than on training a smaller model. For forecasting prices from news headlines, neither model helps, and fine-tuning a model on the headlines does not change that.

# 6. Limitations

Part 1 covers one asset and one news feed, which records when the vendor received each headline rather than when it was first published, so a faster feed might show predictability we cannot. Jev's unpublished training cutoff would matter only had it forecast well, which it did not. Kev-4B is a close but not identical retrain of our first fine-tuned model, whose weights were not kept.

Part 2 covers a single year of filings, and the Bitcoin beta is measured over the same months, so we test whether the reading measures exposure, not whether it predicts it. Masking cannot fully separate reading from remembering for well-known crypto firms. The audited truth is imperfect: six cases needed a manual ruling, we found and fixed one keyword bug in the holdings rule after the main results, and the SEC's published data miss holders that use non-standard tags (11 of the 31 suspect filings remain unchecked). Our specialist is one small model with one fixed recipe that reads only the first 8,192 tokens (cutting 114 passages); a larger model or a tuned recipe might do better. Results marked exploratory were added after we saw the main results.

# 7. Conclusion

No model, general or fine-tuned, can forecast Bitcoin from these headlines; the headlines mostly report past moves, and the models read them back. For reading a company's crypto exposure from its annual report, both general models do well and beat a smaller model trained on the answers, and Jev matches Claude at a seventieth of the cost. Its raw probabilities need one correction; its rankings do not. For the large-scale reading that much of finance depends on, decision models are worth taking seriously.

# Acknowledgments

Headline data are from the katelabs crypto news dataset (Senkevich 2026, SSRN 7669918), used under a CC BY-NC 4.0 license; we thank Aleksandr Senkevich for providing the February to October 2026 academic file.

# References

Bybee, J. L. (2023). The Ghost in the Machine: Generating Beliefs with Large Language Models. Working paper.

Dimson, E. (1979). Risk measurement when shares are subject to infrequent trading. Journal of Financial Economics, 7(2), 197-226.

Financial Accounting Standards Board (2023). Accounting Standards Update 2023-08, Intangibles - Goodwill and Other - Crypto Assets (Subtopic 350-60): Accounting for and Disclosure of Crypto Assets.

Hassan, T. A., Hollander, S., van Lent, L., and Tahoun, A. (2019). Firm-level political risk: Measurement and effects. Quarterly Journal of Economics, 134(4), 2135-2202.

Kim, A. G., Muhn, M., and Nikolaev, V. V. (2023). From Transcripts to Insights: Uncovering Corporate Risks Using Generative AI. arXiv:2310.17721; Becker Friedman Institute Working Paper 2023-132.

Newey, W. K., and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. Econometrica, 55(3), 703-708.

Sautner, Z., van Lent, L., Vilkov, G., and Zhang, R. (2023). Firm-level climate change exposure. Journal of Finance, 78(3), 1449-1498.

Senkevich, A. (2026). SSRN 7669918.

Warner, B., Chaffin, A., Clavié, B., et al. (2024). Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference. arXiv:2412.13663.

katelabs (2026). crypto-news-scored dataset, Hugging Face, CC BY-NC 4.0.

# Appendix

# Additional tables and figures

[Table A1 here: writeup/tables/table3_belief_index.md]

[Table A2 here: writeup/tables/table2_price_reports.md]

[Table A3 here: writeup/tables/table6_cost.md]

[Figure A1 here: writeup/figures_short/figure1_reliability_part1.png]

[Table A4 here: writeup/tables/table7_finetune.md]

[Figure A2 here: writeup/figures_short/figure3_reliability_part2.png]

[Figure A3 here: writeup/figures_short/figure4_beta_scatter.png]

[FloatBarrier]

# Prompts and checks

We sent every headline to Claude through Anthropic's API as one user message, with no system prompt, thinking disabled, at most 256 output tokens and no sampling settings. The prompt, adapted from Bybee's, was:

> Here is a piece of crypto news: "{headline}" Do you think this news will make the price of Bitcoin go up, go down, or stay flat (move very little) over the next hour? Write your answer as: {up/down/flat}: {confidence (0-1)} Reply with that one line only, with no explanation.

Without the last line, Claude added an explanation of about 190 tokens in a 10-call pilot; with it, replies are about 9 tokens, and every reply could be read. <!-- CHECK: pilot figures from Mesha's run; no results file in the repo records them -->

Before the full run we asked Claude seven questions to check what it knows. It said it did not know Bitcoin's price at the end of April 20 or April 28, 2026, or its highest price in April 2026, and it did not recognize three of our headlines, while it did answer a control question about Bitcoin's price at the end of 2024. <!-- llm_outputs/claude_sonnet5_probes.csv -->

The 10-K questions and the exact wording of every Jev question and option are in the code repository (tenk/ask.py and models/jev.py), with the pre-registrations (ext_btc/PREREG.md, study2/PREREG.md, tenk/PREREG.md).

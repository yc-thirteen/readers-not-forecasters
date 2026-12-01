# Jev arm: rules frozen before any Jev answer on our headlines was seen (2026-11-11)

Jev (TypeSafe AI) is added after the joint test run of 2026-11-10, so the rules are written down here first.
The main results of the write-up do not change. Jev is reported as a model added after the main results.

**Model.** `jev-1.14.0`, pinned (not the `jev-latest` alias), zero-shot. Jev is a discriminative "System One"
model: it returns probabilities over the options it is given and does not generate text.

**Input.** The headline only, sent as state `{"headline": <text>}`, the same information Claude got. No prices, no
time, no source. One request per headline.

**Questions.** Exactly the `QUESTIONS` dict in `models/jev.py` (sha `QUESTIONS_SHA` in each prediction sidecar).
The direction question asks which way BTC moves over the next hour, with options up / flat / down described in
words. Jev's docs warn that Choice answers lean toward the first option, so it is asked twice in one request, in the
orders up-flat-down and down-flat-up, and the two probability vectors are averaged. This rule was fixed before
seeing any answer. Five yes/no questions are asked in the same request: good news, bad news, reports a price move
that already happened, Bitcoin is the main subject, big enough to move the whole market. Questions are answered
independently, so the extra questions cannot change the direction answer.

**Checks done before the run.** A 5-headline smoke test on train (only to check that the call works) and the price-band
contamination probes in `results/jev/probes.csv`: Jev picked the true price band for 0 of 15 test days and 2 of
19 earlier days (chance 1 in 7), and missed the end-2024 control as well, so it does not recall BTC prices.

**Prediction files.**
1. `jev`: the averaged direction probabilities.
2. `jev_tscaled`: `jev` with one temperature fitted on train log loss, the rule of `models/temperature_scale.py`.
3. `jev_features_logit`: multinomial logistic regression on 8 numbers from Jev (direction p_up, p_down, the
   disagreement between the two orders, and the five yes/no probabilities), standardised with train means,
   fit on train labels, L2 penalty C chosen by val log loss from {0.001, 0.01, 0.1, 1, 10, 100}.

**Latency.** Same protocol as every model (10 warm-up and 200 timed one-headline calls on val, median), measured
for the direction-only request (used for `jev`, `jev_tscaled`) and for the full request (`jev_features_logit`).
It includes the network round trip, as Claude's does.

**Test.** After the val files are written, the test split is called once and scored once with the same code as
the other models (`common.evaluate` functions), against `base_rate`, with the day bootstrap. Nothing is changed
after test is seen. The headline-level and daily belief analyses (`analysis/beliefs.py`) then include `jev` like
the other models.

**What would count as a success.** `jev` or `jev_features_logit` beating `base_rate` on test log loss with a
day-bootstrap 95% interval that excludes zero. Anything else is reported as a null, as for the other models.

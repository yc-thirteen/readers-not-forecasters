# Team protocol

These rules keep the generative arm (Mesha) and the decision-model arm (Yishan) comparable. Anything under "Frozen" changes only if both of us agree, and then it changes for every model.

## Frozen

**Data, version v1.** Build with the commands in `README.md`, then run `python -m scripts.freeze_data --check`. It must print `OK: data v1 (0c3188977363)`. Every model uses only the rows listed in `data/splits/{train,val,test}_ids.txt`: BTC-tagged, not embargoed, with 7,409 train, 1,781 val and 1,726 test rows. Load them with `common.data.load(split)`, which checks the version for you. If we ever change `build_dataset.py`, it becomes data v2 and everything is rerun.

**Target.** `label_1h`, the volatility-scaled up / flat / down label (see `data/README.md`). 15 minutes and 4 hours are robustness checks, run by changing `HORIZON` in `common/config.py`.

**Input.** Each model sees the `headline` field exactly as stored and nothing else: no prices, no source, no date, no tone score. Momentum and the tone score are separate baselines.

**Checkpoints.** Load every model with the `revision=` given in `common/config.py`, in bfloat16, with seed 0:

| use | model | revision |
|---|---|---|
| generative arm, and the embeddings for the logistic model | `Qwen/Qwen3.5-4B` | `851bf6e8` |
| Kev's base | `Qwen/Qwen3.5-4B-Base` | `1001bb4d` |
| fine-tuned decision model | `jaredpalmer/kev-4b` | `6cfce5c2` |
| optional upgrade | `jaredpalmer/kev-9b` on `Qwen/Qwen3.5-9B-Base` | `db029f08` / `68c46c4b` |
| API generative arm | `claude-sonnet-5` (training data to Jan 2026) | pinned model ID |
| API generative arm, optional | `gpt-5.5-2026-04-23` (knowledge cutoff 1 Dec 2025) | pinned snapshot |

Both API models were trained only on data from before our sample starts (1 February 2026), per Anthropic's and OpenAI's model pages. Each one also has to pass the contamination probe in `LLM_part/probe_questions.txt` before its results are used. The answer key is `results/probe_answer_key.json`.

**Prediction files.** Every model writes its predictions with `common.predictions.save(df, model_name, split)`, which validates the file. The format is described at the top of `common/predictions.py`: one row per split id, `p_up`, `p_flat`, `p_down` summing to 1, `pred` equal to the argmax, and `latency_ms`. `predictions/val/base_rate.parquet` is a working example.

**Turning a generative answer into probabilities.** Use `common.predictions.from_confidence(answer, confidence, fallback)`, with the training base rates as the fallback. The chosen class gets the stated confidence, floored at 1/3, and the other two split the remainder. An unparseable answer gets the base rates and `parse_ok=False`. It stays in the evaluation and counts against the model; parse failures are never dropped.

**Prompt.** Every generative model uses the single prompt in `LLM_part/prompt.txt`, adapted from Bybee's Lecture 6 prompt. It asks for up / down / flat over the next hour plus a confidence, sees the headline only, and has no system prompt. The prompt is fixed: no variants are tried, and its hash is recorded with every reply. Its last line ("Reply with that one line only, with no explanation.") was added on 2026-11-08, before any full run, because Claude Sonnet 5 otherwise appended an explanation that inflated latency and cost. The current hash is `897ae597103d`. Thinking and reasoning are off, output is capped at 256 tokens, and no sampling settings are sent. Each headline is asked once.

**Latency.** API models are timed as `LLM_part/BRIEF.md` specifies: 200 validation calls, one at a time after 10 warm-up calls, measured end to end including the network. They are reported in their own row as "what a desk calling the API would see", because they can't be compared with the GPU timings. Local models are measured with `common.latency.measure` on the same GPU for every model. It makes one headline per call, after 10 warm-up calls, over 200 timed calls. The timed function must do the whole job: tokenise, run the model and return probabilities, which for the generative model includes generating and parsing the answer. Write the 200 timings into `latency_ms` and leave the other rows as NaN. Record the GPU in the `info` argument of `save`.

**Evaluation.** Only `python -m common.evaluate` computes results. No metric is computed by hand for the write-up. The cost, bootstrap and calibration settings are in `common/config.py`.

**Test set.** Everything is tuned on validation, including the prompt wording and parsing, the embedding layer and pooling, the penalty, and Kev's training settings. The test split is predicted and scored once, at the end, together: `python -m models.<x> --final`, then `python -m common.evaluate --split test --final`. Nobody looks at test labels or test metrics before then.

## Who does what

**Mesha: generative arm, API models.** She gets `LLM_part.zip` (built by `python -m scripts.make_handoff`), which holds `BRIEF.md`, `prompt.txt` and `headlines.csv` (test labels blank). The brief fixes what must match: rows, input, prompt, model IDs and settings, one answer per headline, the probability rule, the output format, latency and the contamination probe. How she implements it is up to her. `models/api_generative.py` is a reference implementation she can use or ignore.
- Claude Sonnet 5 (`claude_sonnet5`) on train, val and test is required. GPT-5.5 (`gpt55`) is optional.
- Returned CSVs are imported with `python -m scripts.import_predictions <csvs> --raw <raw folder>`, which validates them and writes `predictions/<split>/` and `llm_outputs/`.

**Yishan: decision-model arm**
- `models/baselines.py` (done): `base_rate`, `momentum` and `vendor_score`.
- `models/embed_logit.py`: Qwen3.5-4B headline embeddings fed into a ridge / lasso multinomial logistic regression, with the penalty tuned on val. Two models: `embed_logit_outcome`, trained on `label_1h`, and `embed_logit_mimic`, trained to reproduce an API model's train answers (Bybee's transfer step).
- Optional but recommended, `models/qwen_generative.py`: run the same frozen prompt on Qwen3.5-4B as written answers (`qwen_generative`), and read the next-token probabilities of up / flat / down (`qwen_next_token`). This keeps the proposal's same-model comparison, the same Qwen read two ways, and runs on the same GPU as the embeddings.
- `models/kev.py`: fine-tune Kev-4B on train, calibrate its temperature on val, and save it as `kev4b`. Check Kev's published training data for overlap with our test period.

**Together:** the final test run, the write-up and the presentation.

## Git

Each of us works on our own branch (`mesha/...`, `yishan/...`) and merges into `main` through a pull request. Changes to `common/`, `data/`, `scripts/` or this file need the other person's approval on the pull request. Data files are never committed; prediction files and results are.

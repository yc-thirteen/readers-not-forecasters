"""API generative arm (Claude Sonnet 5; GPT-5.5 optional), following LLM_part/BRIEF.md.

    python -m models.api_generative --model claude_sonnet5 --probe
    python -m models.api_generative --model claude_sonnet5 --split val --limit 20
    python -m models.api_generative --model claude_sonnet5 --split val [--name claude_sonnet5_pilot]

Needs ANTHROPIC_API_KEY (or OPENAI_API_KEY for gpt55). Raw replies are appended to
llm_outputs/<name>_<split>.jsonl as they arrive, so an interrupted run resumes; calls that fail with
an API error are not saved and are retried next time. On val the first 10 calls are warm-up and the
next 200 are timed one at a time; the rest run in parallel. Writes predictions/<split>/<name>.parquet.
"""
import argparse
import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from common import config, data, predictions

PROMPT = (config.ROOT / "LLM_part" / "prompt.txt").read_text()
PROMPT_SHA = hashlib.sha256(PROMPT.encode()).hexdigest()[:12]
PRICE_PER_MTOK = {"claude_sonnet5": (2.0, 10.0), "gpt55": (5.0, 30.0)}   # input, output (USD)
WARMUP, TIMED = 10, 200
_ANSWER = re.compile(r"\b(up|down|flat)\b\s*\}?\s*[:\-=]\s*\{?\s*(\d*\.?\d+)\s*(%?)", re.IGNORECASE)


def parse_answer(text):
    """(answer, confidence, ok) from a reply like 'up: 0.7', '{flat}: {0.6}' or 'down: 85%'."""
    m = _ANSWER.search(text or "")
    if not m:
        return None, None, False
    answer, conf = m.group(1).lower(), float(m.group(2)) / (100 if m.group(3) else 1)
    return answer, conf, 0 <= conf <= 1


def base_rates():
    """Training base rates rounded as in LLM_part/BRIEF.md (6 decimals, summing to 1)."""
    r = data.load("train")[config.TARGET].value_counts(normalize=True).reindex(config.CLASSES).round(6)
    r.iloc[-1] = round(1 - r.iloc[:-1].sum(), 6)
    return tuple(r)


def make_caller(name):
    model_id = config.API_MODELS[name]
    if name.startswith("claude"):
        import anthropic
        client = anthropic.Anthropic()

        def call(prompt):
            r = client.messages.create(model=model_id, max_tokens=config.GEN_MAX_OUTPUT_TOKENS,
                                       thinking={"type": "disabled"},
                                       messages=[{"role": "user", "content": prompt}])
            text = "".join(b.text for b in r.content if b.type == "text")
            return text, r.usage.input_tokens, r.usage.output_tokens, r.stop_reason
    else:
        import openai
        client = openai.OpenAI()

        def call(prompt):
            r = client.responses.create(model=model_id, input=prompt, reasoning={"effort": "none"},
                                        max_output_tokens=config.GEN_MAX_OUTPUT_TOKENS, store=False)
            return r.output_text, r.usage.input_tokens, r.usage.output_tokens, r.status
    return call


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(config.API_MODELS))
    ap.add_argument("--split", choices=list(config.SPLITS))
    ap.add_argument("--name", help="output model name (default: --model)")
    ap.add_argument("--limit", type=int, help="only the first N headlines (smoke test)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-usd", type=float, default=5.0, help="stop when this run has spent this much")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--ext", action="store_true",
                    help="May-October BTC headlines (ext_btc/PREREG.md, addendum); writes predictions_ext/<name>.parquet")
    args = ap.parse_args()
    name = args.name or args.model
    call = make_caller(args.model)
    out_dir = config.ROOT / "llm_outputs"
    out_dir.mkdir(exist_ok=True)

    if args.probe:
        qs = json.loads((config.RESULTS_DIR / "probe_questions.json").read_text())
        recs = []
        for q in qs:
            text, tin, tout, stop = call(q)
            recs.append({"question": q, "answer": text, "stop": stop})
            print(f"Q: {q}\nA: {text}\n")
        (out_dir / f"probe_{name}.json").write_text(json.dumps(recs, indent=2) + "\n")
        print("answer key: results/probe_answer_key.json")
        return
    if args.ext:
        args.split = "ext"
    if not args.split:
        ap.error("--split is required unless --probe or --ext")

    if args.ext:
        from ext_btc.build import PATH as EXT_PATH
        heads = pd.read_parquet(EXT_PATH)[["id", config.TEXT_COL]]
    else:
        heads = data.load(args.split)[["id", config.TEXT_COL]]
    if args.limit:
        heads = heads.head(args.limit)
    raw_path = out_dir / (f"{name}_{args.split}_first{args.limit}.jsonl" if args.limit else f"{name}_{args.split}.jsonl")
    done = {}
    if raw_path.exists():
        for line in raw_path.read_text().splitlines():
            rec = json.loads(line)
            done[rec["id"]] = rec
    todo = [r for r in heads.itertuples() if r.id not in done]
    print(f"{raw_path.name}: {len(done)} done, {len(todo)} to call")

    lock = threading.Lock()
    spent = {"in": 0, "out": 0, "errors": 0}
    pin, pout = PRICE_PER_MTOK[args.model]
    usd = lambda: (spent["in"] * pin + spent["out"] * pout) / 1e6

    def one(row, timed):
        t0 = time.perf_counter()
        try:
            text, tin, tout, stop = call(PROMPT.replace("{headline}", getattr(row, config.TEXT_COL)))
        except Exception as e:  # API error: not an answer, retried on the next run
            with lock:
                spent["errors"] += 1
            print(f"API error on {row.id}: {type(e).__name__}: {str(e)[:150]}")
            return
        ms = (time.perf_counter() - t0) * 1000
        rec = {"id": row.id, "raw_text": text, "stop": stop, "input_tokens": tin, "output_tokens": tout,
               "latency_ms": ms if timed else None, "model_id": config.API_MODELS[args.model],
               "prompt_sha": PROMPT_SHA, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with lock:
            spent["in"] += tin
            spent["out"] += tout
            with open(raw_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            done[row.id] = rec

    if args.split == "val" and not args.limit:
        first = list(heads["id"].iloc[:WARMUP + TIMED])
        timed_ids = set(first[WARMUP:])
        seq = [r for r in todo if r.id in set(first)]
        todo = [r for r in todo if r.id not in set(first)]
        for r in seq:                                   # one at a time, for latency
            if usd() > args.max_usd:
                break
            one(r, r.id in timed_ids)
    with ThreadPoolExecutor(args.workers) as ex:
        futures = [ex.submit(one, r, False) for r in todo]
        for f in as_completed(futures):
            f.result()
            if usd() > args.max_usd:
                print(f"spending cap ${args.max_usd} reached; rerun to continue")
                ex.shutdown(cancel_futures=True)
                break
    print(f"this run: {spent['in']:,} input + {spent['out']:,} output tokens, about ${usd():.2f}, "
          f"{spent['errors']} API errors")

    missing = set(heads["id"]) - set(done)
    if missing:
        print(f"{len(missing)} headlines still missing; rerun the same command to finish.")
        return
    fallback = base_rates()
    rows = []
    for rid in heads["id"]:
        rec = done[rid]
        ans, conf, ok = parse_answer(rec["raw_text"])
        p, ok = predictions.from_confidence(ans if ok else None, conf, fallback)
        rows.append({"id": rid, **p, "latency_ms": rec["latency_ms"] if rec["latency_ms"] is not None else np.nan,
                     "parse_ok": ok})
    out = pd.DataFrame(rows)
    out["latency_ms"] = out["latency_ms"].astype(float)
    if args.limit:
        print(f"smoke test: {int(out['parse_ok'].sum())}/{len(out)} parsed; replies in {raw_path.name}")
        return
    info = {"api_model": config.API_MODELS[args.model], "prompt_sha": PROMPT_SHA, "raw": raw_path.name}
    if args.ext:                                     # not a data-v1 split, so the v1 id check does not apply
        P = out[list(config.PROB_COLS)].to_numpy()
        assert np.allclose(P.sum(1), 1) and out["id"].is_unique
        out["pred"] = np.array(config.CLASSES)[P.argmax(1)]
        out["model"], out["split"] = name, "ext"
        d = config.ROOT / "predictions_ext"
        d.mkdir(exist_ok=True)
        path = d / f"{name}.parquet"
        out.to_parquet(path, index=False)
        (d / f"{name}.json").write_text(json.dumps(info, indent=2))
    else:
        path = predictions.save(out, name, args.split, info=info)
    print(f"wrote {path.relative_to(config.ROOT)}  ({int((~out['parse_ok']).sum())} parse failures)")


if __name__ == "__main__":
    main()

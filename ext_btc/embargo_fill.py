"""Answers for the 48 BTC headlines removed from data v1 by the 4-hour embargo (ingested in the 4 hours before
1 April and before 16 April), so the all-model table covers every BTC headline.

    python -m ext_btc.embargo_fill --jev-key K --anthropic-key K2

Same frozen requests as everywhere else: the original seven-question Jev request (models/jev.py) and the frozen
Claude Sonnet 5 prompt (LLM_part/prompt.txt, one call per headline, thinking off, 256 tokens). Caches:
llm_outputs/jev_raw/embargo.jsonl and llm_outputs/claude_sonnet5_embargo.jsonl. These rows were never part of any
fitted model or scored split.
"""
import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd

from common import config
from models.api_generative import PROMPT, PROMPT_SHA
from models.jev import MODEL_ID, QUESTIONS_SHA, RAW, Client

JEV_CACHE = RAW / "embargo.jsonl"
CLAUDE_CACHE = config.ROOT / "llm_outputs" / "claude_sonnet5_embargo.jsonl"


def rows():
    h = pd.read_parquet(config.DATA)
    return h[h["is_btc"] & h["embargo"]].sort_values("ingested_at").reset_index(drop=True)


def read(path, key="id"):
    return {r[key]: r for r in map(json.loads, path.read_text().splitlines())} if path.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jev-key", required=True)
    ap.add_argument("--anthropic-key", required=True)
    a = ap.parse_args()
    e = rows()
    jev = Client(Path(a.jev_key).expanduser().read_text().strip())
    done = read(JEV_CACHE)
    with open(JEV_CACHE, "a") as f:
        for i, h in zip(e["id"], e[config.TEXT_COL]):
            if i not in done:
                f.write(json.dumps({"id": i, "questions_sha": QUESTIONS_SHA, "request_model": MODEL_ID,
                                    "response": jev.ask(h)}) + "\n")
    os.environ["ANTHROPIC_API_KEY"] = Path(a.anthropic_key).expanduser().read_text().strip()
    import anthropic
    client = anthropic.Anthropic()
    done = read(CLAUDE_CACHE)
    with open(CLAUDE_CACHE, "a") as f:
        for i, h in zip(e["id"], e[config.TEXT_COL]):
            if i in done:
                continue
            r = client.messages.create(model=config.API_MODELS["claude_sonnet5"], max_tokens=config.GEN_MAX_OUTPUT_TOKENS,
                                       thinking={"type": "disabled"},
                                       messages=[{"role": "user", "content": PROMPT.replace("{headline}", h)}])
            f.write(json.dumps({"id": i, "raw_text": "".join(b.text for b in r.content if b.type == "text"),
                                "stop": r.stop_reason, "input_tokens": r.usage.input_tokens,
                                "output_tokens": r.usage.output_tokens, "model_id": r.model, "prompt_sha": PROMPT_SHA,
                                "time": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
    print(f"Jev: {len(read(JEV_CACHE))} of {len(e)}; Claude: {len(read(CLAUDE_CACHE))} of {len(e)}; "
          f"Claude models {sorted({r['model_id'] for r in read(CLAUDE_CACHE).values()})}")


if __name__ == "__main__":
    main()

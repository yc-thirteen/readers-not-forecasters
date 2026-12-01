"""Shared settings. Change only with both team members' agreement (see PROTOCOL.md)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "headlines_btc_returns.parquet"
MINUTES = ROOT / "data" / "processed" / "btc_1m.parquet"
SPLITS_DIR = ROOT / "data" / "splits"
DATA_VERSION_FILE = ROOT / "data" / "DATA_VERSION.json"
PRED_DIR = ROOT / "predictions"
RESULTS_DIR = ROOT / "results"

DATA_VERSION = "v1"

# Rows every model is trained, tuned and evaluated on: BTC-tagged, not embargoed.
SPLITS = ("train", "val", "test")

# Model input: the headline text exactly as stored, nothing else (no prices, no source).
TEXT_COL = "headline"

# Main target. 15m and 4h are robustness checks with the same code.
HORIZON = "1h"
TARGET = f"label_{HORIZON}"
RETURN = f"ret_{HORIZON}"
HORIZON_MIN = {"15m": 15, "1h": 60, "4h": 240}[HORIZON]
CLASSES = ("up", "flat", "down")
PROB_COLS = tuple(f"p_{c}" for c in CLASSES)

# Exact checkpoints (Hugging Face commit hashes). Load with revision=... so everyone gets the same weights.
MODELS = {
    "qwen3.5-4b": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    "qwen3.5-4b-base": ("Qwen/Qwen3.5-4B-Base", "1001bb4d826a52d1f399e183466143f4da7b741b"),
    "kev-4b": ("jaredpalmer/kev-4b", "6cfce5c2fa4b4bd64026336ab649c5ca78857d52"),
    # optional upgrade
    "qwen3.5-9b-base": ("Qwen/Qwen3.5-9B-Base", "68c46c4b3498877f3ef123c856ecfde50c39f404"),
    "kev-9b": ("jaredpalmer/kev-9b", "db029f08b290afd9fee4aa4bbcd9ae48602d1eb0"),
}
# API generative arm (LLM_part/BRIEF.md states the same IDs and settings)
API_MODELS = {"claude_sonnet5": "claude-sonnet-5", "gpt55": "gpt-5.5-2026-04-23"}
GEN_MAX_OUTPUT_TOKENS = 256      # thinking / reasoning off, no sampling parameters, one call per headline
DTYPE = "bfloat16"
SEED = 0

# Evaluation
LOGLOSS_EPS = 1e-6           # probabilities are clipped to [eps, 1] and renormalised
ECE_BINS = 10                # equal-width bins on the top-class probability
COST_BP_ROUND_TRIP = 10      # main cost assumption; COST_GRID is the robustness check
COST_GRID = (0, 10, 20, 50)
BOOTSTRAP_N = 2000           # resampling unit is the calendar day (UTC)
BOOTSTRAP_SEED = 0
LATENCY_WARMUP = 10          # untimed calls before timing
LATENCY_N = 200              # timed calls, one headline each; report the median

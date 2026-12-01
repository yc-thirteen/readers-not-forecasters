"""Study 2 settings: forecasting (Q2) or describing (Q3)? Frozen with the pre-registration (plans/FINAL_STUDY_PLAN.md).

Everything that defines the questions lives here, so the prompts every model sees can be audited in one place.
"""
import hashlib
import json

import pandas as pd

from common import config as c1

ROOT = c1.ROOT
RAW_HEADLINES = ROOT / "data" / "raw" / "huggingface" / "headlines_2026-02_2026-04.parquet"
BINANCE = ROOT / "data" / "raw" / "binance"
PAIRS = ROOT / "data" / "processed" / "study2_pairs.parquet"
PRICES = ROOT / "data" / "processed" / "study2_prices_1m.parquet"
OUT = ROOT / "results" / "study2"
SAMPLES = ROOT / "study2" / "samples"
RAW_OUT = ROOT / "llm_outputs" / "study2"

# Extension (added 12 November 2026, see study2/PREREG.md, addendum 1): the katelabs academic file, February to
# October 2026. February-April is identical to the public slice; May-October is a new out-of-sample period ("ext").
EXT_HEADLINES = ROOT / "data" / "raw" / "katelabs_academic" / "katelabs_headlines_2026-02_to_2026-10_academic_chicago-booth.parquet"
EXT_PAIRS = ROOT / "data" / "processed" / "study2_pairs_ext.parquet"
EXT_PRICES = ROOT / "data" / "processed" / "study2_prices_1m_ext.parquet"
EXT_OUT = ROOT / "results" / "study2" / "extension"
EXT_START = pd.Timestamp("2026-05-01", tz="UTC")
EXT_END = pd.Timestamp("2026-11-01", tz="UTC")
JEV_RELEASE = pd.Timestamp("2026-10-14", tz="UTC")     # Jev 1.14 release: pairs after it are the cleanest sub-period

# Universe (plan Section 5): the 36 coins with a Binance USDT spot pair in the dataset's own price file.
COIN_NAMES = {
    "AAVE": "Aave", "ADA": "Cardano", "APT": "Aptos", "ARB": "Arbitrum", "ASTER": "Aster", "AVAX": "Avalanche",
    "BCH": "Bitcoin Cash", "BNB": "BNB", "BONK": "Bonk", "BTC": "Bitcoin", "DOGE": "Dogecoin", "DOT": "Polkadot",
    "ENA": "Ethena", "ETH": "Ethereum", "HBAR": "Hedera", "LINK": "Chainlink", "LTC": "Litecoin", "MOVE": "Movement",
    "ONDO": "Ondo", "PENGU": "Pudgy Penguins", "PEPE": "Pepe", "POL": "Polygon", "PUMP": "Pump.fun", "S": "Sonic",
    "SHIB": "Shiba Inu", "SOL": "Solana", "SUI": "Sui", "TAO": "Bittensor", "TRUMP": "Official Trump", "TRX": "TRON",
    "UNI": "Uniswap", "WLD": "Worldcoin", "WLFI": "World Liberty Financial", "XLM": "Stellar", "XRP": "XRP",
    "ZEC": "Zcash",
}
COINS = sorted(COIN_NAMES)

# Splits by ingestion time (as in the first study); purge pairs whose entry minute falls in the 24 hours before
# 1 April or before 16 April, so no 24-hour label window crosses into the next split.
VAL_START = pd.Timestamp("2026-04-01", tz="UTC")
TEST_START = pd.Timestamp("2026-04-16", tz="UTC")
END = pd.Timestamp("2026-05-01", tz="UTC")
PURGE = pd.Timedelta(hours=24)
HORIZON = pd.Timedelta(hours=24)

# ---------------- Prompts (plan Section 6). Frozen. -----------------------------------------------------------
_STEM = ('Headline: "{headline}". Consider the Binance USDT spot price of {name} ({ticker}) at the first minute '
         'after this headline appeared in the news feed. ')
_REPLY = ('Reply with one line only: the word yes or no, then your probability that the answer is yes, for example '
          '"yes 0.62". Write yes if your probability is above 0.5 and no if it is below 0.5; at exactly 0.5 write either.')
QUESTION = {
    "q2": "Will the price be strictly higher 24 hours after that minute?",
    "q3": "Was the price strictly higher at that minute than 24 hours earlier?",
}
NEGATION = {   # negation check (plan 9B): the exact complement
    "q2": "Will the price be the same or lower 24 hours after that minute?",
    "q3": "Was the price the same or lower at that minute than 24 hours earlier?",
}


def prompt(q, headline, ticker, negated=False):
    """Prompt for Claude and both Qwen readouts (identical except for the direction of time)."""
    text = (NEGATION if negated else QUESTION)[q]
    return _STEM.format(headline=headline, name=COIN_NAMES[ticker], ticker=ticker) + text + " " + _REPLY


# Jev (TypeSafe): the headline is the state; each Noul instruction carries the same wording without the reply format.
JEV_MODEL = "jev-1.14.0"
_JEV_STEM = ("Consider the Binance USDT spot price of {name} ({ticker}) at the first minute after `headline` appeared "
             "in the news feed. ")


def jev_noul(q, ticker, negated=False):
    text = (NEGATION if negated else QUESTION)[q]
    return {"type": "noul", "instructions": _JEV_STEM.format(name=COIN_NAMES[ticker], ticker=ticker) + text}


def jev_choice(q, ticker, order):
    """Two-option Choice formulation (robustness only), options in a given order."""
    opts = {"q2": {"yes": "The price will be strictly higher 24 hours after that minute.",
                   "no": "The price will be the same or lower 24 hours after that minute."},
            "q3": {"yes": "The price was strictly higher at that minute than 24 hours earlier.",
                   "no": "The price was the same or lower at that minute than 24 hours earlier."}}[q]
    stem = _JEV_STEM.format(name=COIN_NAMES[ticker], ticker=ticker)
    return {"type": "choice", "instructions": stem + QUESTION[q],
            "criteria": {k: opts[k] for k in order}}


def frozen_sha():
    blob = json.dumps({"stem": _STEM, "reply": _REPLY, "q": QUESTION, "neg": NEGATION, "jev_stem": _JEV_STEM,
                       "jev_model": JEV_MODEL, "names": COIN_NAMES}, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:12]

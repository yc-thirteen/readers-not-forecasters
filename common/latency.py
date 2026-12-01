"""One latency protocol for every model: one headline per call, warm-up first, median reported."""
import time

import numpy as np

from . import config


def _sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def measure(predict_one, headlines, warmup=config.LATENCY_WARMUP, n=config.LATENCY_N):
    """Time predict_one(text) on n headlines after `warmup` untimed calls.

    predict_one must do the whole job for one headline: tokenise, run the model, and return
    probabilities (for a generative model, that includes generating and parsing the answer).
    Returns per-call milliseconds; report np.median of it.
    """
    texts = list(headlines)
    for t in texts[:warmup]:
        predict_one(t)
    out = []
    for t in texts[warmup:warmup + n]:
        _sync()
        s = time.perf_counter()
        predict_one(t)
        _sync()
        out.append((time.perf_counter() - s) * 1000)
    return np.array(out)

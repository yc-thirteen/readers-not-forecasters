# Readers, Not Forecasters

Code for "Readers, Not Forecasters: A Decision Model's Strengths and Limits with Financial Text" (Mesha Patel and
Yishan Chen, Business 35137, Autumn 2026). The paper is `writeup/latex/paper_v2.pdf`.

The repository holds code and pre-registrations only. No data are included: the headlines are licensed (katelabs,
CC BY-NC 4.0), the stock returns come from Compustat through WRDS, and model outputs are not redistributed.

## What is where

| Folder | Part of the paper |
|---|---|
| `common/`, `scripts/` | Shared configuration, dataset build for the February-April headlines, frozen splits, scoring |
| `models/` | Jev (TypeSafe API), Claude Sonnet 5 (Anthropic API), Kev-4B scoring, temperature scaling, baselines |
| `ext_btc/` | Part 1 on May-October 2026: build, Jev and Claude runs, scoring, Bybee belief index, robustness, Kev import |
| `analysis/beliefs.py` | Daily belief index helpers used by `ext_btc/beliefs.py` |
| `study2/` | Section 3.5: the 36-coin describe-versus-forecast test with Jev |
| `tenk/` | Part 2: 10-K universe, passages and masking, XBRL holdings truth, Dimson betas, model runs, analysis |
| `scripts_local/` | GPU runs: Kev-4B retraining and scoring, ModernBERT holdings models (frozen and fine-tuned) |
| `writeup/` | Tables and figures from the results files, the paper source (`draft/paper_v2.md`) and its LaTeX build |

Pre-registrations: `PROTOCOL.md`, `docs/JEV_PREREG.md`, `ext_btc/PREREG.md`, `study2/PREREG.md`, `tenk/PREREG.md`.
Every test reported as pre-registered was written there and committed before it was run.

## Running it

Python 3.11 or newer. `pip install -r requirements.txt`, plus `anthropic` for the Claude runs and `statsmodels`,
`scipy` for the analyses. GPU runs use the environments set up by the scripts in `scripts_local/`.

1. Data. `bash scripts/download_data.sh`, then `python scripts/build_dataset.py .` (February-April headlines and
   Binance prices). May-October needs the katelabs academic file under `data/raw/katelabs_academic/`
   (available from katelabs for research use), then `python -m ext_btc.build`.
2. Part 1. Keys are read from the environment (`TYPESAFE_API_KEY`, `ANTHROPIC_API_KEY`) or passed as arguments; see the
   docstring at the top of each module. `python -m ext_btc.jev_ext`, `python -m models.api_generative --model
   claude_sonnet5 --ext`, then `python -m ext_btc.score` and `python -m ext_btc.fill_outline`. Kev-4B:
   `bash scripts_local/run_kev_laptop.sh` on a GPU with 12 GB or more, then `python -m ext_btc.import_kev DIR`.
3. Part 2. Set `SEC_USER_AGENT="Your Name your.email@example.com"` for the SEC's EDGAR API, and a WRDS login in
   `~/.pgpass`. Then `python -m tenk.universe`, `tenk.fetch`, `tenk.passages`, `tenk.truth`, `tenk.beta`,
   `tenk.ask`, `tenk.analyze` and `tenk.extra`, in that order. ModernBERT: `python -m tenk.finetune_prep DIR`, then
   `bash scripts_local/run_tenk_finetune.sh` on a GPU with 12 GB or more, copy its `outputs/` to
   `results/tenk/finetune/`, and run `python -m tenk.finetune_analyze`.
4. Paper. `python writeup/build_tables_figures.py --short` for the tables and figures, then
   `latexmk -pdf writeup/latex/paper_v2_edited.tex` (the final, hand-edited paper). `build_tex.py --v2` builds the
   earlier draft `paper_v2.tex` from `writeup/draft/paper_v2.md`.

## Data sources and terms

- Headlines: katelabs crypto-news-scored (Senkevich 2026, SSRN 7669918), CC BY-NC 4.0, non-commercial research use.
- Prices: Binance public market data.
- 10-K filings and XBRL facts: SEC EDGAR (public).
- Daily stock returns: Compustat through WRDS (licensed; not redistributable).

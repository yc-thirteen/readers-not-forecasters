# Project data

Headlines from Hugging Face `katelabs/crypto-news-scored` (CC BY-NC 4.0, research use only), joined to Binance 1-minute BTCUSDT prices.

## Rebuild from scratch

From the repo root:

```bash
bash scripts/download_data.sh          # raw files, Hugging Face pinned to revision e0e0eeaa, Binance checksums verified
python scripts/build_dataset.py .      # writes data/processed/
python scripts/verify_dataset.py .     # independent recheck, expect 0 mismatches
```

The data files are not in the repo (licence and size), so run these after cloning.

The public Hugging Face repo holds only this three-month slice. The full history from October 2024 is sold separately by katelabs.

## Files in `processed/`

| file | contents |
|---|---|
| `headlines_btc_returns.parquet` | all 25,407 headlines with BTC returns, split and labels (main file) |
| `btc_headlines.csv` | the 10,964 BTC-tagged rows, same columns, `coins` joined with `\|` |
| `btc_1m.parquet` | Binance BTCUSDT 1-minute bars, 2026-01-01 to 2026-05-31 UTC, no gaps |
| `metadata.json` | label thresholds, split counts, label shares, sources |
| `data_checks.md` | every check the build runs and its result |

## Conventions

All times are UTC. The price at time t is the open of the 1-minute bar starting at t. Returns are log returns. Every headline enters at `entry_time`, the first full minute at or after `ingested_at`, because that is when a live trader would see it. `published_at` is the outlet's own claim and is only used for `ret_since_published`.

## Columns

| column | meaning |
|---|---|
| `id` … `score` | original katelabs fields (see `raw/huggingface/README.md`) |
| `lag_min` | minutes from `published_at` to `ingested_at` |
| `is_btc`, `btc_only` | BTC among the tagged coins, or the only tagged coin |
| `dup_group`, `dup_count`, `dup_first` | identical headlines after normalising case and punctuation (no BTC duplicates were found) |
| `split` | `train` before 2026-04-01, `val` 2026-04-01 to 04-15, `test` 2026-04-16 to 04-30, by `ingested_at` |
| `embargo` | True for headlines in the 4 hours before each split boundary, whose 4h label window would cross it. Drop these when training and tuning. |
| `entry_time`, `entry_price` | entry minute and BTC price there |
| `ret_15m`, `ret_1h`, `ret_4h` | forward BTC log return from entry |
| `label_15m`, `label_1h`, `label_4h` | up / flat / down, volatility-scaled (default, see below) |
| `label_*_fixed` | up / flat / down with a fixed return threshold (alternative) |
| `ret_pre_15m`, `ret_pre_1h` | BTC log return over the 15 minutes and hour before entry (momentum baseline) |
| `ret_since_published` | BTC move between publication and entry, i.e. what happened before we could see the story. Blank for the one row where `published_at` is after `ingested_at`. |
| `vol_pre_1h` | standard deviation of 1-minute log returns over the hour before entry |

## Labels

The default label scales each return by the volatility known at entry: z = ret / (vol_pre_1h · √minutes), and the headline is flat if |z| < k. The cutoff k is the one-third quantile of |z| on non-embargo training BTC headlines (k = 0.36, 0.39, 0.38 for 15m, 1h, 4h), so training is about one third each class. No test information is used.

A fixed threshold on |ret| was built too, but BTC 1-minute volatility fell from 8.5bp in February–March to about 5bp in April. With a threshold set in training, about half the validation and test headlines become flat, compared with a third in training. The scaled label keeps the classes close to a third in every split. The proposal says flat is "an absolute move below a threshold set from training-period volatility", and the scaled label is the version of that which survives the regime change.

## Things to know before modelling

- **Headlines arrive in 15-minute batches.** 99% of `ingested_at` values fall exactly on :00, :15, :30 or :45, so the 11.8-minute median lag is mostly the feed's polling interval. The 10,964 BTC headlines fall in only 5,628 distinct entry times, and headlines in the same batch share their label, so the effective sample is closer to 5,600 than 11,000. Bootstrap by day or by batch, never by headline.
- **Sample sizes (BTC, non-embargo):** train 7,409, val 1,781, test 1,726. 48 BTC headlines are embargoed.
- **83.4% of BTC headlines are labelled reactive** by the provider.
- **Training starts with a crash.** BTC fell from 78.7k on 1 February to 60.1k on 6 February, then mostly traded between 66k and 71k through March. It rose to about 75k–76k by the end of April. Training therefore covers a sell-off, and the test covers a calmer, rising market.
- **Data checks:** the Binance minute grid has no missing minutes, and the katelabs hourly closes match Binance's 1-minute closes exactly on all 2,209 BTC hours. `verify_dataset.py` recomputed 500 random rows from the raw CSVs and found no mismatches and no look-ahead.

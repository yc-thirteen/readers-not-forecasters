#!/usr/bin/env bash
# Download the raw data into data/raw/. Run from the repo root: bash scripts/download_data.sh
set -euo pipefail

SHA=e0e0eeaaf39fff2d9d6f8f0c2097e47da4cfb626   # katelabs/crypto-news-scored revision used
HF=data/raw/huggingface
BN=data/raw/binance
mkdir -p "$HF" "$BN"

for f in headlines_2026-02_2026-04.parquet prices_1h.parquet README.md example.ipynb; do
  curl -sfL -o "$HF/$f" "https://huggingface.co/datasets/katelabs/crypto-news-scored/resolve/$SHA/$f"
done
echo "$SHA" > "$HF/REVISION.txt"

for m in 2026-01 2026-02 2026-03 2026-04 2026-05; do
  u="https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-$m.zip"
  curl -sfL -o "$BN/BTCUSDT-1m-$m.zip" "$u"
  curl -sfL -o "$BN/BTCUSDT-1m-$m.zip.CHECKSUM" "$u.CHECKSUM"
done
(cd "$BN" && shasum -a 256 -c ./*.CHECKSUM)
echo "Raw data downloaded."

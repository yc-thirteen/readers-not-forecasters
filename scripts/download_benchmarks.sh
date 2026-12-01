#!/usr/bin/env bash
# Daily investor-positioning series used as the "human belief" benchmark in analysis/beliefs.py
# (Bybee checks generated beliefs against investor surveys; crypto has no survey, so we use what traders do).
# Run from the repo root: bash scripts/download_benchmarks.sh
#   Binance USD-M BTCUSDT perpetual: funding rates (8-hourly) and 5-minute metrics (long/short account ratio,
#   taker buy/sell volume ratio), from data.binance.vision, the same public site as our spot prices.
#   Crypto Fear & Greed Index (alternative.me), daily.
set -euo pipefail
OUT=data/raw/benchmarks
mkdir -p "$OUT/funding" "$OUT/metrics"
B=https://data.binance.vision/data/futures/um

for m in 2026-01 2026-02 2026-03 2026-04 2026-05; do
  u="$B/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-$m.zip"
  curl -sfL -o "$OUT/funding/BTCUSDT-fundingRate-$m.zip" "$u"
  curl -sfL -o "$OUT/funding/BTCUSDT-fundingRate-$m.zip.CHECKSUM" "$u.CHECKSUM"
done
(cd "$OUT/funding" && shasum -a 256 -c ./*.CHECKSUM >/dev/null)

d=2026-01-20
while [[ "$d" < "2026-05-09" ]]; do
  u="$B/daily/metrics/BTCUSDT/BTCUSDT-metrics-$d.zip"
  curl -sfL -o "$OUT/metrics/BTCUSDT-metrics-$d.zip" "$u"
  d=$(python3 -c "import datetime as t; print(t.date.fromisoformat('$d') + t.timedelta(days=1))")
done

curl -sfL -o "$OUT/fear_greed.json" "https://api.alternative.me/fng/?limit=0&format=json&date_format=world"
echo "Benchmarks downloaded to $OUT"

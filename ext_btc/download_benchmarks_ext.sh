#!/usr/bin/env bash
# Extend the investor-positioning benchmarks (scripts/download_benchmarks.sh) to 1 November 2026.
set -euo pipefail
OUT=data/raw/benchmarks
B=https://data.binance.vision/data/futures/um
for m in 2026-06 2026-07 2026-08 2026-09 2026-10; do
  f="$OUT/funding/BTCUSDT-fundingRate-$m.zip"; [ -f "$f" ] && continue
  curl -sfL -o "$f" "$B/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-$m.zip"
  curl -sfL -o "$f.CHECKSUM" "$B/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-$m.zip.CHECKSUM"
done
(cd "$OUT/funding" && shasum -a 256 -c ./*.CHECKSUM >/dev/null)
d=2026-05-09
while [[ "$d" < "2026-11-03" ]]; do
  f="$OUT/metrics/BTCUSDT-metrics-$d.zip"
  [ -f "$f" ] || curl -sfL -o "$f" "$B/daily/metrics/BTCUSDT/BTCUSDT-metrics-$d.zip"
  d=$(python3 -c "import datetime as t; print(t.date.fromisoformat('$d') + t.timedelta(days=1))")
done
curl -sfL -o "$OUT/fear_greed.json" "https://api.alternative.me/fng/?limit=0&format=json&date_format=world"
echo "benchmarks extended"

#!/usr/bin/env bash
# Binance 1-minute spot klines for the 36-coin study (Q2/Q3). Skips files already present.
# Run from the repo root: bash scripts/download_study2.sh
set -uo pipefail
BN=data/raw/binance
mkdir -p "$BN"
COINS="AAVE ADA APT ARB ASTER AVAX BCH BNB BONK BTC DOGE DOT ENA ETH HBAR LINK LTC MOVE ONDO PENGU PEPE POL PUMP S SHIB SOL SUI TAO TRUMP TRX UNI WLD WLFI XLM XRP ZEC"
for c in $COINS; do
  for m in 2026-01 2026-02 2026-03 2026-04 2026-05; do
    f="${c}USDT-1m-$m.zip"; u="https://data.binance.vision/data/spot/monthly/klines/${c}USDT/1m/$f"
    [ -f "$BN/$f" ] && continue
    if curl -sfL -o "$BN/$f" "$u" && curl -sfL -o "$BN/$f.CHECKSUM" "$u.CHECKSUM"; then :; else echo "missing $f"; rm -f "$BN/$f"; fi
  done
done
(cd "$BN" && shasum -a 256 -c ./*.CHECKSUM | grep -v ': OK' || echo "all checksums OK")

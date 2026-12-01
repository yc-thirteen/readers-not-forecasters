#!/usr/bin/env bash
# Binance 1-minute spot klines for the study 2 extension (May-October 2026 headlines; Q2 labels need prices to 2 November).
# Run from the repo root: bash scripts/download_study2_ext.sh
set -uo pipefail
BN=data/raw/binance
mkdir -p "$BN"
COINS="AAVE ADA APT ARB ASTER AVAX BCH BNB BONK BTC DOGE DOT ENA ETH HBAR LINK LTC MOVE ONDO PENGU PEPE POL PUMP S SHIB SOL SUI TAO TRUMP TRX UNI WLD WLFI XLM XRP ZEC"
for c in $COINS; do
  for m in 2026-05 2026-06 2026-07 2026-08 2026-09 2026-10; do
    f="${c}USDT-1m-$m.zip"; u="https://data.binance.vision/data/spot/monthly/klines/${c}USDT/1m/$f"
    [ -f "$BN/$f" ] && continue
    if curl -sfL -o "$BN/$f" "$u" && curl -sfL -o "$BN/$f.CHECKSUM" "$u.CHECKSUM"; then :; else echo "missing $f"; rm -f "$BN/$f"; fi
  done
  for d in 2026-11-01 2026-11-02 2026-11-03; do
    f="${c}USDT-1m-$d.zip"; u="https://data.binance.vision/data/spot/daily/klines/${c}USDT/1m/$f"
    [ -f "$BN/$f" ] && continue
    if curl -sfL -o "$BN/$f" "$u" && curl -sfL -o "$BN/$f.CHECKSUM" "$u.CHECKSUM"; then :; else echo "missing $f"; rm -f "$BN/$f"; fi
  done
done
(cd "$BN" && shasum -a 256 -c ./*.CHECKSUM | grep -v ': OK' || echo "all checksums OK")

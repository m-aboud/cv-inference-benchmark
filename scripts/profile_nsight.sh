#!/usr/bin/env bash
set -euo pipefail

CONFIG=${1:-configs/synthetic_benchmark.yaml}
OUT=${2:-runs/nsight}
mkdir -p "$OUT"

nsys profile \
  --trace=cuda,nvtx,osrt \
  --output="$OUT/profile" \
  python -m cvinferbench.cli benchmark --config "$CONFIG" --out "$OUT/benchmark"

#!/usr/bin/env bash
set -euo pipefail

python -m cvinferbench.cli benchmark --config configs/synthetic_benchmark.yaml --out runs/smoke
python -m cvinferbench.cli report --results runs/smoke/results.jsonl --out runs/smoke
cat runs/smoke/summary.md

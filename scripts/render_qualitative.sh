#!/usr/bin/env bash
# Run the Colab notebook headless in self-test or paper mode.
#
# Usage:
#   scripts/render_qualitative.sh selftest   # no data, synthetic stand-ins
#   scripts/render_qualitative.sh paper      # requires every dataset
set -euo pipefail

MODE="${1:-selftest}"
NB="notebooks/01_qualitative_analysis_colab.ipynb"
OUT="figures/generated/_notebook_out.ipynb"

if ! command -v jupyter >/dev/null 2>&1; then
  echo "jupyter not found; falling back to python -m jupyter"
  JUPYTER="python -m jupyter"
else
  JUPYTER="jupyter"
fi

mkdir -p "$(dirname "$OUT")"
NB_MODE="$MODE" $JUPYTER nbconvert --to notebook --execute "$NB" --output "$(realpath "$OUT")" --ExecutePreprocessor.timeout=1800
echo "wrote $OUT"

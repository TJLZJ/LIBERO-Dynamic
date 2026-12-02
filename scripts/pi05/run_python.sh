#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "$0")/../.." && pwd)
export PYTHONPATH="$project/scripts/pi05:$project/external/openpi/src:$project/external/openpi/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$project/.tmp"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
export WANDB_MODE=disabled PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR"
exec "$project/.pi05-venv/bin/python" "$@"

#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "$0")/../.." && pwd)
cd "$project"
export TMPDIR="$project/.tmp" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH="$project/libero/libero/configs"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONPATH="$project/scripts/pi05:$project/scripts:$project:$project/external/openpi/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$TMPDIR"
MUJOCO_EGL_DEVICE_ID=$(.venv/bin/python scripts/pi05/select_egl_device.py)
export MUJOCO_EGL_DEVICE_ID
exec .venv/bin/python -u "$@"

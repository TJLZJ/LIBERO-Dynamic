#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "$0")/../.." && pwd)
cd "$project"
steps=${1:-100}
run=${2:-pilot-fsdp1}
resume=${3:-}
mkdir -p /mnt/public/jzc/.locks /mnt/public/jzc/LIBERO-Dynamic/logs
exec 9>"/mnt/public/jzc/.locks/pi05-gpu-7.lock"
flock -n 9 || { echo 'LIBERO GPU7 lock is held'; exit 1; }
used=$(nvidia-smi -i 7 --query-gpu=memory.used --format=csv,noheader,nounits)
(( used < 512 )) || { echo "GPU7 busy: ${used} MiB"; exit 1; }
export CUDA_VISIBLE_DEVICES=7 XLA_PYTHON_CLIENT_MEM_FRACTION=.95
export OPENPI_DATA_HOME=/mnt/public/jzc/.cache/openpi
args=()
if [[ "$resume" == resume ]]; then args+=(--resume); fi
exec bash scripts/pi05/run_python.sh scripts/pi05/train.py \
 --task libero_spatial_task00 --horizon 10 --batch-size 32 --fsdp-devices 1 \
 --data /mnt/public/jzc/LIBERO-Dynamic/data/spatial-task0-v1 \
 --base-params /mnt/public/jzc/.cache/openpi/openpi-assets/checkpoints/pi05_base/params \
 --output "/mnt/public/jzc/LIBERO-Dynamic/runs/v1/$run" --steps "$steps" --validate-every 1000 "${args[@]}"

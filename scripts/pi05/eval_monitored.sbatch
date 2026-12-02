#!/usr/bin/env bash
#SBATCH --job-name=libero-pi05-formal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/shared/public/%u/LIBERO-Dynamic/logs/%x-%j.log
set -euo pipefail
cd "$HOME/Projects/LIBERO-Dynamic"
contract=${1:?Pass the frozen formal contract}
resume=${2:-}
[[ "${SLURM_ARRAY_TASK_ID:-}" =~ ^[0-9]+$ ]] && (( SLURM_ARRAY_TASK_ID < 162 ))
# This validates all frozen policy/native/wrapper code and the model's full SHA.
bash scripts/pi05/run_python.sh scripts/pi05/formal_remote.py verify --contract "$contract" > /dev/null
mapfile -t locations < <(python3 - "$contract" <<'PY'
import json,sys
c=json.load(open(sys.argv[1]));print(c['checkpoint']);print(c['output'])
PY
)
checkpoint=${locations[0]}
output=${locations[1]}
cell="$output/cell-$SLURM_ARRAY_TASK_ID"
mkdir -p "$cell"
ready="$cell/gpu-ready-$SLURM_JOB_ID"
test ! -e "$ready"
python3 scripts/pi05/gpu_monitor.py \
  --output "$cell/gpu-$SLURM_JOB_ID.json" --ready "$ready" > "$cell/gpu-$SLURM_JOB_ID.log" 2>&1 &
monitor_pid=$!
cleanup() {
  kill -TERM "$monitor_pid" 2>/dev/null || true
  wait "$monitor_pid" 2>/dev/null || true
}
trap cleanup EXIT
for ((i=0;i<30;i++)); do
  if test -s "$ready"; then break; fi
  kill -0 "$monitor_pid"
  sleep 1
done
test -s "$ready"
# Existing evaluator, trajectories, delay semantics and episode counts are unchanged.
bash scripts/pi05/eval.sbatch "$checkpoint" "$output" formal "$resume"

#!/usr/bin/env bash
#SBATCH --job-name=libero-pi05-pilot
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/shared/public/%u/LIBERO-Dynamic/logs/%x-%j.log
set -euo pipefail
cd "$HOME/Projects/LIBERO-Dynamic"
checkpoint=${1:?Pass an exported content-verified checkpoint directory}
output=${2:?Pass a new evaluation output directory}
phase=${3:-pilot}
resume=${4:-}
cell=${SLURM_ARRAY_TASK_ID:-${5:-}}
if [[ -n "$cell" ]]; then output="$output/cell-$cell"; fi
mkdir -p "$output" .tmp
exec 9>"$output/.eval.lock"
flock -n 9 || { echo 'This evaluation output is already locked'; exit 1; }
if [[ -e "$output/comparison/comparison.json" && "$resume" != resume ]]; then
  echo 'Existing comparison requires explicit resume argument'; exit 1
fi
ready="$output/server-ready-${SLURM_JOB_ID}.json"
test ! -e "$ready" || { echo 'Readiness path for this job already exists'; exit 1; }
export TMPDIR="$PWD/.tmp" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export OPENPI_DATA_HOME="/shared/public/$(id -un)/ReflexBench/pi05/openpi-cache"
export XLA_PYTHON_CLIENT_MEM_FRACTION=.65
lock_root="/shared/public/$(id -un)/.locks/pi05-ports"
mkdir -p "$lock_root"
base=$((20000 + ($(id -u) - 2001) * 50))
port=''
for ((offset=3;offset<50;offset++)); do
  candidate=$((base+offset))
  exec 8>"$lock_root/$(hostname -s)-$candidate.lock"
  if flock -n 8; then port=$candidate; break; fi
  exec 8>&-
done
[[ -n "$port" ]] || { echo 'No policy port lock available'; exit 1; }
bash scripts/pi05/run_python.sh scripts/pi05/policy_server.py --checkpoint "$checkpoint" --port "$port" \
 --run-id "libero-${SLURM_JOB_ID}" --ready-file "$ready" > "$output/server-${SLURM_JOB_ID}.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT
for ((i=0;i<900;i++)); do
  if test -s "$ready"; then break; fi
  kill -0 "$server_pid"
  sleep 1
done
test -s "$ready"
extra=()
if [[ "$phase" == pilot ]]; then extra+=(--pilot); fi
if [[ "$resume" == resume ]]; then extra+=(--resume); fi
if [[ -n "$cell" ]]; then extra+=(--cell-index "$cell"); fi
export PYTHONPATH="$PWD/scripts/pi05:$PWD/scripts:$PWD:$PWD/external/openpi/packages/openpi-client/src"
bash scripts/pi05/run_sim.sh scripts/pi05/evaluate.py --output "$output/comparison" --policy-url "http://127.0.0.1:$port" "${extra[@]}"

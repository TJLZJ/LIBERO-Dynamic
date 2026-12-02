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
test ! -e "$output/server-ready.json" || { echo "Output contains an old readiness file"; exit 1; }
mkdir -p "$output" .tmp
export TMPDIR="$PWD/.tmp" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export OPENPI_DATA_HOME="/shared/public/$(id -un)/ReflexBench/pi05/openpi-cache"
export XLA_PYTHON_CLIENT_MEM_FRACTION=.65
port=20975
bash scripts/pi05/run_python.sh scripts/pi05/policy_server.py --checkpoint "$checkpoint" --port "$port" \
 --run-id "libero-${SLURM_JOB_ID}" --ready-file "$output/server-ready.json" > "$output/server.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT
for ((i=0;i<900;i++)); do
  if test -s "$output/server-ready.json"; then break; fi
  kill -0 "$server_pid"
  sleep 1
done
test -s "$output/server-ready.json"
extra=()
if [[ "$phase" == pilot ]]; then extra+=(--pilot); fi
export PYTHONPATH="$PWD/scripts/pi05:$PWD/scripts:$PWD:$PWD/external/openpi/packages/openpi-client/src"
bash scripts/pi05/run_sim.sh scripts/pi05/evaluate.py --output "$output/comparison" --policy-url "http://127.0.0.1:$port" "${extra[@]}"

"""Read-only NVML CLI sampling; telemetry never changes policy or simulation."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def parse_sample(text):
    rows = list(csv.reader(io.StringIO(text.strip())))
    if len(rows) != 1 or len(rows[0]) != 5:
        raise ValueError('Expected exactly one allocated GPU')
    uuid, index, used, total, utilization = [value.strip() for value in rows[0]]
    values = [int(value) for value in (index, used, total, utilization)]
    if not uuid.startswith('GPU-') or not 0 <= values[1] <= values[2] or not 0 <= values[3] <= 100:
        raise ValueError('Invalid GPU telemetry')
    return dict(uuid=uuid, index=values[0], memory_used_MiB=values[1], memory_total_MiB=values[2],
                utilization_percent=values[3])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ready', type=Path, required=True)
    args = parser.parse_args()
    stop = False
    def terminate(_signal, _frame):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    result = {'job_id': os.environ.get('SLURM_JOB_ID'), 'array_index': os.environ.get('SLURM_ARRAY_TASK_ID'),
              'host': os.uname().nodename, 'slurm_job_gpus': os.environ.get('SLURM_JOB_GPUS'),
              'samples': 0, 'peak_memory_used_MiB': 0,
              'peak_utilization_percent': 0, 'errors': [], 'started_at': time.time(), 'finished': False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        temporary = args.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, indent=2) + '\n')
        temporary.replace(args.output)
    try:
        while not stop:
            try:
                # Match the existing EGL selector: Slurm exposes exactly one GPU.
                # Use its UUID after discovery; global Slurm IDs and visible NVML
                # ordinal indices need not be the same.
                command = ['nvidia-smi', '--query-gpu=uuid,index,memory.used,memory.total,utilization.gpu',
                           '--format=csv,noheader,nounits']
                if result['samples']:
                    command.append('--id=' + result['last']['uuid'])
                sample = parse_sample(subprocess.check_output(command, text=True, timeout=15))
                if result['samples'] and result['last']['uuid'] != sample['uuid']:
                    raise ValueError('Allocated GPU identity changed')
                result['last'] = sample
                result['samples'] += 1
                result['peak_memory_used_MiB'] = max(result['peak_memory_used_MiB'], sample['memory_used_MiB'])
                result['peak_utilization_percent'] = max(result['peak_utilization_percent'], sample['utilization_percent'])
                result['updated_at'] = time.time()
                save()
                if not args.ready.exists():
                    args.ready.write_text(sample['uuid'] + '\n')
            except Exception as exc:
                result['errors'].append({'time': time.time(), 'error': str(exc)})
                save()
                if result['samples'] == 0:
                    raise
            for _ in range(10):
                if stop:
                    break
                time.sleep(1)
    finally:
        result['finished'] = True
        result['finished_at'] = time.time()
        save()


if __name__ == '__main__':
    main()

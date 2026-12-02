"""CPU-only provenance gates and durable submission for the one-model formal run."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

from checkpoint_manifest import content_id, verify
from provenance import fingerprints, validate_resume

ROOT = Path(__file__).resolve().parents[2]
RUN = Path('/mnt/public/jzc/LIBERO-Dynamic/runs/v1/pilot-fsdp1/pi05_libero_dynamic_libero_spatial_task00_h10/seed42')
OUTPUT = Path('/shared/public/jianzhongchen/LIBERO-Dynamic/pi05')
BASELINE = Path('/mnt/public/jzc/LIBERO-Dynamic/logs/checkpoint-audits/step200/run.json')
FROZEN_FILES = (
    'scripts/pi05/evaluate.py', 'scripts/pi05/controlled.py', 'scripts/pi05/policy_server.py',
    'scripts/pi05/rtc.py', 'scripts/pi05/protocol.py', 'scripts/pi05/journal.py',
    'scripts/pi05/aggregate.py', 'scripts/pi05/eval.sbatch', 'scripts/pi05/run_sim.sh',
    'scripts/pi05/run_python.sh', 'scripts/pi05/checkpoint_manifest.py',
    'scripts/pi05/libero_config.py', 'scripts/pi05/provenance.py',
    'scripts/pi05/formal_remote.py', 'scripts/pi05/eval_monitored.sbatch',
    'scripts/pi05/gpu_monitor.py', 'scripts/pi05/select_egl_device.py',
    'scripts/realtime_eval/runtime.py', 'scripts/realtime_eval/control.py',
    'scripts/eval_dynamic_libero_style.py', 'libero/libero/envs/env_wrapper.py',
)


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def training_ready(run=RUN, baseline=BASELINE, root=ROOT, exit_log=None):
    """Old 200-step completion can never authorize formal evaluation."""
    marker = run / 'completed.json'
    exited_cleanly = exit_log is None
    if exit_log is not None and Path(exit_log).exists():
        with Path(exit_log).open('rb') as stream:
            stream.seek(max(0, stream.seek(0, 2) - 65536))
            statuses = re.findall(r'LIBERO_TRAIN_EXIT=(\d+)', stream.read().decode(errors='replace'))
        if statuses:
            if statuses[-1] != '0':
                raise RuntimeError('Training wrapper exited unsuccessfully: ' + statuses[-1])
            exited_cleanly = True
    if not marker.exists():
        return {'ready': False}
    completed = read(marker)
    if completed.get('steps') != 10000:
        return {'ready': False, 'completed_steps': completed.get('steps')}
    if not exited_cleanly:
        return {'ready': False, 'completed_steps': 10000, 'waiting_for_clean_exit': True}
    meta, prior = read(run / 'run.json'), read(baseline)
    assert meta['requested_steps'] == 10000
    assert (meta['task'], meta['horizon'], meta['batch_size'], meta['fsdp_devices'], meta['seed']) == (
        'libero_spatial_task00', 10, 32, 1, 42)
    validate_resume(prior, meta)
    validate_resume(meta, {**meta, **fingerprints(root, Path(meta['data']), meta['task'], meta['openpi_commit'])})
    best = read(run / 'best.json')
    assert best == completed['best'] and best['val_frames'] == 386
    events = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
    validation = [row for row in events if 'val_loss' in row]
    assert validation and all(math.isfinite(row['val_loss']) and row['val_frames'] == 386 for row in validation)
    assert {row['step'] for row in validation}.issuperset(range(1000, 10001, 1000))
    chosen = min(validation, key=lambda row: (row['val_loss'], row['step']))
    assert (best['step'], best['val_loss']) == (chosen['step'], chosen['val_loss'])
    checkpoint = Path(best['checkpoint']).resolve()
    assert checkpoint.parent == run.resolve() and re.fullmatch(r'best-step-\d+', checkpoint.name)
    identity = verify(checkpoint)
    assert identity['training_step'] == best['step'] <= 10000
    validate_resume(read(checkpoint / 'run.json'), meta)
    return {'ready': True, 'completed_steps': 10000, 'checkpoint': str(checkpoint),
            'checkpoint_id': identity['checkpoint_id'], 'training_step': best['step'],
            'best': best, 'completed_sha256': hashlib.sha256(marker.read_bytes()).hexdigest(),
            'training_identity': {key: meta[key] for key in ('task', 'horizon', 'batch_size', 'fsdp_devices',
                'seed', 'openpi_commit', 'data_fingerprints', 'training_code_fingerprints')}}


def snapshot(root=ROOT):
    from protocol import plan
    files = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in FROZEN_FILES}
    configs = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted((root / 'libero/libero/dynamic_configs').glob('libero_dynamic_l*.yaml'))}
    dependency = root / 'external/openpi'
    commit = subprocess.check_output(['git', '-C', str(dependency), 'rev-parse', 'HEAD'], text=True).strip()
    assert commit == 'd711565315886bb571dfcb12a1288a99cfee1857'
    subprocess.run(['git', '-C', str(dependency), 'diff', '--quiet'], check=True)
    subprocess.run(['git', '-C', str(dependency), 'diff', '--cached', '--quiet'], check=True)
    return {'protocol': 'fixed_d2_native20hz_v1', 'max_steps': 600, 'episodes': 8100, 'cells': 162,
            'matrix_sha256': content_id({'plan': plan(False)}), 'code_sha256': files,
            'native_configs': configs, 'openpi_commit': commit}


def validate_contract(contract, current=None):
    assert contract['contract_id'] == content_id({k: v for k, v in contract.items() if k != 'contract_id'})
    assert contract['schema'] == 1 and contract['max_parallel'] == 4
    assert contract['training']['ready'] and contract['training']['completed_steps'] == 10000
    cid = contract['training']['checkpoint_id']
    assert re.fullmatch(r'[0-9a-f]{64}', cid)
    assert Path(contract['checkpoint']) == OUTPUT / 'checkpoints/formal' / cid
    assert Path(contract['output']).parent == OUTPUT / 'formal'
    assert Path(contract['output']).name == 'h10-' + contract['token']
    assert re.fullmatch(r'[0-9a-f]{16}', contract['token'])
    assert contract['evaluation'] == (snapshot() if current is None else current)
    return contract


def verify_target(contract, full=True):
    validate_contract(contract)
    identity = verify(contract['checkpoint'], full=full)
    assert identity['checkpoint_id'] == contract['training']['checkpoint_id']
    assert identity['training_step'] == contract['training']['training_step']
    return identity


def durable_submit(contract_path, attempt=0, indices=None, runner=subprocess.run):
    """A durable intent without a receipt is ambiguous and must never resubmit."""
    contract_path = Path(contract_path).resolve()
    contract = read(contract_path)
    verify_target(contract)
    assert 0 <= attempt < 1000
    indices = list(range(162)) if indices is None else indices
    assert indices and indices == sorted(set(indices)) and all(0 <= i < 162 for i in indices)
    assert attempt > 0 or indices == list(range(162))
    folder = Path(contract['output']) / 'submissions'
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _submit_locked(contract_path, contract, attempt, indices, folder, runner)


def _submit_locked(contract_path, contract, attempt, indices, folder, runner):
    intent_path, receipt_path = folder / f'{attempt}-intent.json', folder / f'{attempt}-receipt.json'
    identity = {'contract_id': contract['contract_id'], 'attempt': attempt, 'indices': indices}
    if receipt_path.exists():
        receipt = read(receipt_path)
        assert all(receipt[key] == value for key, value in identity.items())
        return receipt
    if intent_path.exists():
        raise RuntimeError(f'Uncertain Slurm submission; reconcile {intent_path}, do not retry sbatch')
    job_name = f"libero-f-{contract['token']}-{attempt}"
    save(intent_path, {**identity, 'job_name': job_name, 'created_at': time.time()})
    command = ['sbatch', '--parsable', '--job-name=' + job_name,
        '--comment=libero-contract-' + contract['contract_id'],
        '--array=' + ','.join(map(str, indices)) + '%4',
        str(ROOT / 'scripts/pi05/eval_monitored.sbatch'), str(contract_path),
        'resume' if attempt else '']
    result = runner(command, text=True, capture_output=True, check=True, timeout=120)
    job = result.stdout.strip().split(';')[0]
    if not job.isdigit():
        raise RuntimeError('Unrecognized sbatch receipt; reconcile durable intent')
    receipt = {**identity, 'job_name': job_name, 'job_id': int(job), 'submitted_at': time.time()}
    save(receipt_path, receipt)
    return receipt


def reconcile_job(contract_path, attempt, job_id, runner=subprocess.run):
    """Attach a known Slurm job only after exact token/comment/array verification."""
    contract = read(contract_path)
    verify_target(contract)
    assert isinstance(job_id, int) and job_id > 0
    folder = Path(contract['output']) / 'submissions'
    with (folder / 'submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        intent = read(folder / f'{attempt}-intent.json')
        assert intent['contract_id'] == contract['contract_id'] and intent['attempt'] == attempt
        receipt_path = folder / f'{attempt}-receipt.json'
        if receipt_path.exists():
            receipt = read(receipt_path)
            assert receipt['job_id'] == job_id and receipt['contract_id'] == contract['contract_id']
            return receipt
        result = runner(['sacct', '-j', str(job_id), '--array', '--allocations', '--noheader', '--parsable2',
            '--format=JobID%64,JobName%128,Comment%128'], text=True, capture_output=True, check=True, timeout=120)
        indices = set()
        for line in result.stdout.splitlines():
            identifier, name, comment, *_ = line.split('|')
            if re.fullmatch(str(job_id) + r'_\d+', identifier):
                assert name == intent['job_name'] and comment == 'libero-contract-' + contract['contract_id']
                indices.add(int(identifier.split('_')[1]))
            elif identifier != str(job_id):
                raise ValueError('Unexpected or compressed accounting record; cannot reconcile safely')
        assert indices == set(intent['indices']), 'Missing or unexpected Slurm array elements'
        receipt = {key: intent[key] for key in ('contract_id', 'attempt', 'indices', 'job_name')}
        receipt.update(job_id=job_id, reconciled_at=time.time(), submitted_at=intent['created_at'])
        save(receipt_path, receipt)
        return receipt


def validate_report_identity(report, contract):
    if report['protocol_identity'] is None:
        assert report['episodes'] == 0 and report['checkpoint_id'] is None
        return
    semantic = ('evaluate.py', 'controlled.py', 'policy_server.py', 'rtc.py', 'protocol.py', 'journal.py')
    expected = {'protocol': contract['evaluation']['protocol'], 'pilot': False,
        'max_steps': contract['evaluation']['max_steps'], 'native_configs': contract['evaluation']['native_configs'],
        'evaluation_code_sha256': {name: contract['evaluation']['code_sha256']['scripts/pi05/' + name] for name in semantic},
        'checkpoint_id': contract['training']['checkpoint_id'], 'training_step': contract['training']['training_step']}
    assert report['protocol_identity'] == expected, 'Aggregate identity differs from frozen formal contract'
    assert report['checkpoint_id'] == expected['checkpoint_id']


def aggregate(contract, partial=False):
    validate_contract(contract)
    args = [str(ROOT / '.pi05-venv/bin/python'), str(ROOT / 'scripts/pi05/aggregate.py'), contract['output']]
    if partial:
        args.append('--partial')
    subprocess.run(args, check=True)
    report = read(Path(contract['output']) / 'summary.json')
    validate_report_identity(report, contract)
    if not partial:
        gpu = {}
        for index in range(162):
            samples = [read(p) for p in (Path(contract['output']) / f'cell-{index}').glob('gpu-*.json')]
            assert samples and all(item['samples'] > 0 for item in samples)
            gpu[str(index)] = {'sampled_peak_memory_used_MiB': max(item['peak_memory_used_MiB'] for item in samples),
                              'runs': samples}
        save(Path(contract['output']) / 'gpu-summary.json', {
            'cells': gpu, 'note': '10-second read-only samples; a sampled peak is a lower bound on the instantaneous maximum.'})
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('training', 'snapshot', 'verify', 'submit', 'reconcile', 'aggregate', 'resume-plan'))
    parser.add_argument('--contract', type=Path)
    parser.add_argument('--attempt', type=int, default=0)
    parser.add_argument('--indices')
    parser.add_argument('--job-id', type=int)
    args = parser.parse_args()
    if args.action == 'training':
        result = training_ready(exit_log=Path('/mnt/public/jzc/LIBERO-Dynamic/logs/train10000.log'))
    elif args.action == 'snapshot':
        result = snapshot()
    elif args.action == 'submit':
        result = durable_submit(args.contract, args.attempt,
            list(map(int, args.indices.split(','))) if args.indices else None)
    elif args.action == 'reconcile':
        result = reconcile_job(args.contract, args.attempt, args.job_id)
    else:
        contract = read(args.contract)
        if args.action == 'verify':
            result = verify_target(contract)
        elif args.action == 'aggregate':
            result = aggregate(contract)
        else:
            from journal import load_results
            validate_contract(contract)
            # Only invoked after the controller verified every prior array is terminal.
            for i in range(162):
                folder = Path(contract['output']) / f'cell-{i}'
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / '.eval.lock').open('a') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    load_results(folder / 'comparison/results.jsonl', resume=True)
            result = aggregate(contract, partial=True)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()

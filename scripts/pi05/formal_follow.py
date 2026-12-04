"""Persistent local tmux: completed-10000 -> verified relay -> formal Slurm array.

No cloud writes. Ambiguous submissions stop for reconciliation. Failed cells are
resubmitted only with the explicit --resume-failed option after all jobs stopped.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time

from checkpoint_manifest import content_id
from formal_remote import save
from transfer_checkpoint import stop

ROOT = Path(__file__).resolve().parents[2]
SOURCE_PROJECT = '/root/Projects/LIBERO-Dynamic'
TARGET_PROJECT = '/shared/home/jianzhongchen/Projects/LIBERO-Dynamic'
OUTPUT = '/shared/public/jianzhongchen/LIBERO-Dynamic/pi05'
ACTIVE = {'PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING', 'SUSPENDED', 'REQUEUED', 'RESIZING'}
_cancel_requested = False


class CommandFailed(RuntimeError):
    def __init__(self, returncode, stderr):
        self.returncode = returncode
        super().__init__(f'Command failed ({returncode}): {stderr[-8000:]}')


def request_cancel(*_args):
    # Do not raise from a signal handler: Popen may have created a child but not
    # returned its handle yet. The owning execute() frame performs cleanup.
    global _cancel_requested
    _cancel_requested = True


def check_cancel():
    if _cancel_requested:
        raise SystemExit('Controller terminated')


def pause(seconds):
    deadline = time.monotonic() + seconds
    while True:
        check_cancel()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(1, remaining))


def execute(args, timeout=600, pass_fds=(), grace=5):
    proc = None
    try:
        check_cancel()
        proc = subprocess.Popen(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                start_new_session=True, pass_fds=pass_fds)
        deadline = time.monotonic() + timeout
        while True:
            check_cancel()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(args, timeout)
            try:
                out, err = proc.communicate(timeout=min(1, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
        check_cancel()
        if proc.returncode:
            raise CommandFailed(proc.returncode, err)
        return out.strip()
    except BaseException:
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                pass
        raise
    finally:
        if proc is not None:
            stop(proc)
            proc.stdout.close()
            proc.stderr.close()


def ssh(host, args, timeout=600, *, readonly=False):
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', host, shlex.join(args)]
    attempts = 3 if readonly else 1
    for attempt in range(attempts):
        try:
            return execute(command, timeout)
        except (CommandFailed, subprocess.TimeoutExpired) as exc:
            transient = isinstance(exc, subprocess.TimeoutExpired) or exc.returncode == 255
            if not transient or attempt + 1 == attempts:
                raise
            print(f'Retrying read-only SSH query after {type(exc).__name__} ({attempt + 1}/{attempts})', flush=True)
            pause((5, 15)[attempt])


def remote(action, *args, source=False, timeout=600):
    host, project = ('wuwen-2', SOURCE_PROJECT) if source else ('4090-40ka', TARGET_PROJECT)
    output = ssh(host, ['bash', project + '/scripts/pi05/run_python.sh',
        project + '/scripts/pi05/formal_remote.py', action, *map(str, args)], timeout,
        readonly=action in {'snapshot', 'training', 'verify'})
    return json.loads(output.splitlines()[-1])


def remote_python(code, *args, timeout=600):
    return ssh('4090-40ka', ['python3', '-c', code, *map(str, args)], timeout)


def make_contract(training, evaluation):
    assert training['ready'] and training['completed_steps'] == 10000
    token = content_id({'training': training, 'evaluation': evaluation})[:16]
    contract = {'schema': 1, 'token': token, 'max_parallel': 4, 'training': training, 'evaluation': evaluation,
        'checkpoint': OUTPUT + '/checkpoints/formal/' + training['checkpoint_id'],
        'output': OUTPUT + '/formal/h10-' + token}
    return {**contract, 'contract_id': content_id(contract)}


def publish_contract(contract):
    path = OUTPUT + '/formal/contracts/' + contract['token'] + '.json'
    remote_python('''import json,sys
from pathlib import Path
p=Path(sys.argv[1]);text=sys.argv[2];p.parent.mkdir(parents=True,exist_ok=True)
if p.exists():assert json.loads(p.read_text())==json.loads(text)
else:
 with p.open('x') as f:f.write(text+'\\n')
''', path, json.dumps(contract, sort_keys=True))
    return path


def transfer(contract, state_path, lock_path):
    # The lock is also inherited by the helper, so killing only this parent
    # cannot immediately let another benchmark overlap a live helper.
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as gate:
        while True:
            check_cancel()
            try:
                fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                pause(1)
        receipt_path = state_path.parent / ('transfer-' + contract['training']['checkpoint_id'] + '.json')
        transcript = execute([sys.executable, str(ROOT / 'scripts/pi05/transfer_checkpoint.py'),
            '--source-host', 'wuwen-2', '--source', contract['training']['checkpoint'],
            '--target-host', '4090-40ka', '--destination-root', OUTPUT + '/checkpoints/formal',
            '--checkpoint-id', contract['training']['checkpoint_id'], '--state', str(receipt_path), '--workers', '8'],
            timeout=21600, pass_fds=(gate.fileno(),), grace=60)
        receipt_path.with_suffix('.log').write_text(transcript + '\n')
        receipt = json.loads(receipt_path.read_text())
        assert receipt['checkpoint_id'] == contract['training']['checkpoint_id']
        assert receipt['destination'] == contract['checkpoint']
        return receipt


def receipt_path(contract, attempt):
    return f"{contract['output']}/submissions/{attempt}-receipt.json"


def get_receipt(contract, attempt):
    value = remote_python('''import json,sys
from pathlib import Path
p=Path(sys.argv[1]);print(p.read_text() if p.exists() else 'null')
''', receipt_path(contract, attempt))
    receipt = json.loads(value)
    if receipt is not None:
        assert receipt['contract_id'] == contract['contract_id'] and receipt['attempt'] == attempt
        assert isinstance(receipt['job_id'], int) and receipt['job_id'] > 0
    return receipt


def begin_submission(state, state_path, indices):
    contract, attempt = state['contract'], len(state['submissions'])
    state['pending_submission'] = {'attempt': attempt, 'indices': indices,
        'tmux': f"libero-formal-{contract['token']}-{attempt}", 'started_at': time.time()}
    state['status'] = 'submitting'
    save(state_path, state)  # Intent precedes any remote action; never blind-retry.
    log = f"{contract['output']}/submit-{attempt}.log"
    argv = ['bash', TARGET_PROJECT + '/scripts/pi05/run_python.sh',
        TARGET_PROJECT + '/scripts/pi05/formal_remote.py', 'submit', '--contract', state['contract_path'],
        '--attempt', str(attempt), '--indices', ','.join(map(str, indices))]
    command = shlex.join(argv) + ' > ' + shlex.quote(log) + ' 2>&1'
    remote_python('''import subprocess,sys
from pathlib import Path
Path(sys.argv[1]).mkdir(parents=True,exist_ok=True)
subprocess.run(['tmux','new-session','-d','-s',sys.argv[2],sys.argv[3]],check=True)
''', contract['output'], state['pending_submission']['tmux'], command)


def reconcile_submission(state, state_path):
    pending = state['pending_submission']
    receipt = get_receipt(state['contract'], pending['attempt'])
    if receipt:
        assert receipt['indices'] == pending['indices']
        state['submissions'].append(receipt)
        state.pop('pending_submission')
        state['status'] = 'evaluating'
        save(state_path, state)
        return
    alive = remote_python('''import subprocess,sys
r=subprocess.run(['tmux','has-session','-t',sys.argv[1]],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
print(r.returncode==0)
''', pending['tmux']) == 'True'
    if not alive:
        raise RuntimeError('Uncertain submission: no durable receipt and submit tmux ended; reconcile Slurm by token, do not resubmit')


def array_states(job):
    output = ssh('4090-40ka', ['sacct', '-j', str(job), '--array', '--allocations', '--noheader', '--parsable2',
        '--format=JobID%64,State%32,ExitCode'], timeout=60, readonly=True)
    result = {}
    for line in output.splitlines():
        job_id, status, code, *_ = line.split('|')
        if re.fullmatch(str(job) + r'_\d+', job_id):
            result[int(job_id.split('_')[1])] = (status.split()[0], code)
        elif job_id.startswith(str(job) + '_'):
            raise RuntimeError('Unexpected compressed array accounting row: ' + line)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--resume-failed', action='store_true')
    parser.add_argument('--transfer-lock', type=Path,
        default=ROOT.parents[1] / '.locks/pi05-secondary-transfer.lock')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps(remote('training', source=True), indent=2))
        return
    if not os.environ.get('TMUX'):
        raise RuntimeError('Run this long-lived controller inside local tmux')
    signal.signal(signal.SIGTERM, request_cancel)
    signal.signal(signal.SIGINT, request_cancel)
    args.state.parent.mkdir(parents=True, exist_ok=True)
    lock = args.state.with_suffix('.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = json.loads(args.state.read_text()) if args.state.exists() else {
        'schema': 1, 'status': 'waiting_training', 'evaluation': remote('snapshot'), 'submissions': [],
        'local_code_sha256': {name: hashlib.sha256((ROOT / 'scripts/pi05' / name).read_bytes()).hexdigest()
                              for name in ('formal_follow.py', 'transfer_checkpoint.py')}}
    assert state['schema'] == 1 and state['evaluation'] == remote('snapshot')
    assert state['local_code_sha256'] == {name: hashlib.sha256((ROOT / 'scripts/pi05' / name).read_bytes()).hexdigest()
                                        for name in ('formal_follow.py', 'transfer_checkpoint.py')}
    if state.get('error'):
        state.setdefault('error_history', []).append({'error': state.pop('error'), 'resumed_at': time.time()})
    save(args.state, state)
    resume_authorized = args.resume_failed
    try:
        while True:
            check_cancel()
            if state['status'] == 'complete':
                return
            if state['status'] == 'waiting_training':
                training = remote('training', source=True, timeout=900)
                state['training_check'] = training
                if training['ready']:
                    state['contract'] = make_contract(training, state['evaluation'])
                    state['contract_path'] = publish_contract(state['contract'])
                    state['status'] = 'transferring'
                save(args.state, state)
            if state['status'] == 'transferring':
                # Recheck the completed source identity after any controller restart.
                assert remote('training', source=True, timeout=900) == state['contract']['training']
                state['transfer_receipt'] = transfer(state['contract'], args.state, args.transfer_lock)
                identity = remote('verify', '--contract', state['contract_path'], timeout=900)
                assert identity['checkpoint_id'] == state['contract']['training']['checkpoint_id']
                state['status'] = 'transferred'
                save(args.state, state)
            if state['status'] == 'transferred':
                begin_submission(state, args.state, list(range(162)))
            if state['status'] == 'submitting':
                reconcile_submission(state, args.state)
            if state['status'] == 'evaluating':
                latest = state['submissions'][-1]
                statuses = array_states(latest['job_id'])
                assert set(statuses).issubset(latest['indices'])
                state['cell_states'] = {str(k): v for k, v in statuses.items()}
                if set(statuses) == set(latest['indices']) and not any(s in ACTIVE for s, _ in statuses.values()):
                    failed = [i for i, value in statuses.items() if value != ('COMPLETED', '0:0')]
                    if failed:
                        if not resume_authorized:
                            raise RuntimeError(f'Formal cells failed {failed}; inspect and explicitly resume-failed')
                        report = remote('resume-plan', '--contract', state['contract_path'], timeout=900)
                        missing = report['missing_or_incomplete_cells']
                        if not missing:
                            raise RuntimeError('Slurm failures but all result markers complete; reconcile before accepting')
                        resume_authorized = False
                        begin_submission(state, args.state, missing)
                    else:
                        state['status'] = 'validating'
                        save(args.state, state)
            if state['status'] == 'validating':
                report = remote('aggregate', '--contract', state['contract_path'], timeout=1800)
                assert report['complete'] and report['episodes'] == 8100 and report['paired_initial_states_verified'] == 1350
                state['status'] = 'complete'
                state['summary'] = {k: v for k, v in report.items() if k != 'cells'}
                print('FORMAL_COMPLETE 8100 episodes', flush=True)
            state['updated_at'] = time.time()
            save(args.state, state)
            pause(60)
    except BaseException as exc:
        state['error'] = str(exc)
        state['needs_attention_at'] = time.time()
        save(args.state, state)
        raise


if __name__ == '__main__':
    main()

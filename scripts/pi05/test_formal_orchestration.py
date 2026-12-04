"""CPU-only failure-boundary tests; never SSH, allocate a GPU or submit Slurm."""
import json
import os
from pathlib import Path
import subprocess
import stat
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import formal_follow as follow
import formal_remote as remote
from gpu_monitor import parse_sample
from provenance import IMMUTABLE


class OrchestrationTests(unittest.TestCase):
    def test_readonly_ssh_retries_transient_errors_with_bound(self):
        errors = [follow.CommandFailed(255, 'connection closed'), subprocess.TimeoutExpired('ssh', 60)]
        with patch.object(follow, 'execute', side_effect=[*errors, 'ok']) as execute, patch.object(follow, 'pause') as pause:
            self.assertEqual(follow.ssh('host', ['sacct'], readonly=True), 'ok')
            self.assertEqual(execute.call_count, 3)
            self.assertEqual([x.args[0] for x in pause.call_args_list], [5, 15])
        with patch.object(follow, 'execute', side_effect=errors[0]) as execute, patch.object(follow, 'pause'):
            with self.assertRaises(follow.CommandFailed):
                follow.ssh('host', ['sacct'], readonly=True)
            self.assertEqual(execute.call_count, 3)

    def test_write_ssh_and_nontransient_read_errors_never_retry(self):
        for readonly, error in [(False, follow.CommandFailed(255, 'closed')),
                (False, subprocess.TimeoutExpired('ssh', 60)),
                (True, follow.CommandFailed(1, 'contract mismatch')),
                (True, RuntimeError('invalid accounting'))]:
            with self.subTest(readonly=readonly, error=type(error).__name__):
                with patch.object(follow, 'execute', side_effect=error) as execute, patch.object(follow, 'pause') as pause:
                    with self.assertRaises(type(error)):
                        follow.ssh('host', ['command'], readonly=readonly)
                    self.assertEqual(execute.call_count, 1)
                    pause.assert_not_called()

    def test_remote_retry_allowlist_excludes_mutations(self):
        for action in ['snapshot', 'training', 'verify', 'submit', 'reconcile', 'aggregate', 'resume-plan']:
            with patch.object(follow, 'ssh', return_value='{}') as ssh:
                follow.remote(action)
                self.assertEqual(ssh.call_args.kwargs['readonly'], action in {'snapshot', 'training', 'verify'})
        with patch.object(follow, 'ssh', return_value='163251_0|RUNNING|0:0') as ssh:
            self.assertEqual(follow.array_states(163251), {0: ('RUNNING', '0:0')})
            self.assertTrue(ssh.call_args.kwargs['readonly'])

    def setUp(self):
        directory = Path(__file__).resolve().parents[2] / '.tmp'
        directory.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=directory)
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def training_fixture(self):
        run = self.root / 'seed42'
        run.mkdir()
        meta = {key: 'same' for key in IMMUTABLE}
        meta.update(task='libero_spatial_task00', horizon=10, batch_size=32, fsdp_devices=1, seed=42,
                    requested_steps=10000, data=str(self.root / 'data'))
        remote.save(run / 'run.json', meta)
        baseline = self.root / 'baseline.json'
        remote.save(baseline, {**meta, 'requested_steps': 200})
        checkpoint = run / 'best-step-1000'
        checkpoint.mkdir()
        remote.save(checkpoint / 'run.json', {**meta, 'requested_steps': 10000})
        best = dict(step=1000, val_loss=.01, val_frames=386, checkpoint=str(checkpoint))
        remote.save(run / 'best.json', best)
        remote.save(run / 'completed.json', dict(steps=10000, best=best))
        events = [dict(step=i, val_loss=.01 if i == 1000 else .02, val_frames=386)
                  for i in [100, 200, *range(1000, 10001, 1000)]]
        (run / 'metrics.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in events))
        return run, baseline, best

    def test_old_completion_never_ready(self):
        remote.save(self.root / 'completed.json', {'steps': 200})
        self.assertFalse(remote.training_ready(self.root)['ready'])

    def test_10000_gate_selects_best_not_last(self):
        run, baseline, _ = self.training_fixture()
        with patch.object(remote, 'fingerprints', return_value={}), patch.object(remote, 'verify',
                return_value={'training_step': 1000, 'checkpoint_id': 'a' * 64}):
            self.assertEqual(remote.training_ready(run, baseline, self.root)['training_step'], 1000)

    def test_wrong_best_rejected_even_with_completed_marker(self):
        run, baseline, best = self.training_fixture()
        best['val_loss'] = .03
        remote.save(run / 'best.json', best)
        remote.save(run / 'completed.json', {'steps': 10000, 'best': best})
        with patch.object(remote, 'fingerprints', return_value={}):
            with self.assertRaises(AssertionError):
                remote.training_ready(run, baseline, self.root)

    def test_failed_training_exit_cannot_authorize_export(self):
        run, baseline, _ = self.training_fixture()
        log = self.root / 'training.log'
        log.write_text('LIBERO_TRAIN_EXIT=137\n')
        with self.assertRaisesRegex(RuntimeError, 'unsuccessfully'):
            remote.training_ready(run, baseline, self.root, exit_log=log)

    def test_contract_detects_protocol_change(self):
        contract = follow.make_contract({'ready': True, 'completed_steps': 10000,
            'checkpoint_id': 'a' * 64}, {'frozen': 'original'})
        remote.validate_contract(contract, current={'frozen': 'original'})
        with self.assertRaises(AssertionError):
            remote.validate_contract(contract, current={'frozen': 'modified'})

    def test_internally_consistent_wrong_batch_cannot_pass_contract(self):
        import copy
        names = ('evaluate.py', 'controlled.py', 'policy_server.py', 'rtc.py', 'protocol.py', 'journal.py')
        contract = {'evaluation': {'protocol': 'fixed_d2_native20hz_v1', 'max_steps': 600,
            'native_configs': {'l1.yaml': 'native'}, 'code_sha256': {'scripts/pi05/' + n: 'expected' for n in names}},
            'training': {'checkpoint_id': 'a' * 64, 'training_step': 1000}}
        identity = {'protocol': 'fixed_d2_native20hz_v1', 'pilot': False, 'max_steps': 600,
            'native_configs': {'l1.yaml': 'native'}, 'evaluation_code_sha256': {n: 'expected' for n in names},
            'checkpoint_id': 'a' * 64, 'training_step': 1000}
        report = {'protocol_identity': identity, 'checkpoint_id': 'a' * 64, 'episodes': 8100}
        remote.validate_report_identity(report, contract)
        for field, wrong in [('max_steps', 300), ('training_step', 200),
                ('evaluation_code_sha256', {n: 'old-code' for n in names})]:
            with self.subTest(field=field):
                bad = copy.deepcopy(report)
                bad['protocol_identity'][field] = wrong
                with self.assertRaises(AssertionError):
                    remote.validate_report_identity(bad, contract)

    def submit_contract(self):
        path = self.root / 'contract.json'
        remote.save(path, {'contract_id': 'a' * 64, 'output': str(self.root / 'output'), 'token': 'b' * 16})
        return path

    def test_receipt_reuse_does_not_resubmit(self):
        path = self.submit_contract()
        runner = Mock(return_value=subprocess.CompletedProcess([], 0, stdout='12345\n', stderr=''))
        with patch.object(remote, 'verify_target'):
            first = remote.durable_submit(path, runner=runner)
            second = remote.durable_submit(path, runner=runner)
        self.assertEqual(first, second)
        self.assertEqual(runner.call_count, 1)
        self.assertIn('--array=' + ','.join(map(str, range(162))) + '%4', runner.call_args.args[0])

    def test_uncertain_submission_fails_closed(self):
        path = self.submit_contract()
        runner = Mock(side_effect=subprocess.TimeoutExpired('sbatch', 120))
        with patch.object(remote, 'verify_target'):
            with self.assertRaises(subprocess.TimeoutExpired):
                remote.durable_submit(path, runner=runner)
            with self.assertRaisesRegex(RuntimeError, 'Uncertain'):
                remote.durable_submit(path, runner=runner)
        self.assertEqual(runner.call_count, 1)

    def test_lost_receipt_without_tmux_never_retries(self):
        state = {'contract': {}, 'pending_submission': {'attempt': 0, 'indices': [0], 'tmux': 'fake'}}
        with patch.object(follow, 'get_receipt', return_value=None), patch.object(follow, 'remote_python', return_value='False'):
            with self.assertRaisesRegex(RuntimeError, 'Uncertain'):
                follow.reconcile_submission(state, self.root / 'state.json')

    def test_reconcile_requires_exact_slurm_identity_and_array(self):
        path = self.submit_contract()
        intent = {'contract_id': 'a' * 64, 'attempt': 0, 'indices': [0, 1],
                  'job_name': 'libero-test', 'created_at': 1.0}
        remote.save(self.root / 'output/submissions/0-intent.json', intent)
        comment = 'libero-contract-' + 'a' * 64
        bad = Mock(return_value=subprocess.CompletedProcess([], 0,
            stdout=f'123_0|wrong-name|{comment}|\n123_1|libero-test|{comment}|\n'))
        good = Mock(return_value=subprocess.CompletedProcess([], 0,
            stdout=f'123_0|libero-test|{comment}|\n123_1|libero-test|{comment}|\n'))
        with patch.object(remote, 'verify_target'):
            with self.assertRaises(AssertionError):
                remote.reconcile_job(path, 0, 123, runner=bad)
            self.assertEqual(remote.reconcile_job(path, 0, 123, runner=good)['job_id'], 123)

    def test_accounting_is_unambiguous(self):
        with patch.object(follow, 'ssh', return_value='123_0|COMPLETED|0:0|\n123_1|RUNNING|0:0|'):
            self.assertEqual(follow.array_states(123), {0: ('COMPLETED', '0:0'), 1: ('RUNNING', '0:0')})
        with patch.object(follow, 'ssh', return_value='123_[0-3]|PENDING|0:0|'):
            with self.assertRaises(RuntimeError):
                follow.array_states(123)

    def test_gpu_sample_requires_exactly_one_valid_gpu(self):
        self.assertEqual(parse_sample('GPU-test, 7, 32000, 49140, 97')['memory_used_MiB'], 32000)
        for value in ('GPU-test,7,50000,49140,50', 'GPU-test,7,1,49140,0\nGPU-other,6,1,49140,0'):
            with self.assertRaises(ValueError):
                parse_sample(value)

    def test_cancel_during_spawn_reaps_returned_child(self):
        original = subprocess.Popen
        children = []
        def spawning(*args, **kwargs):
            child = original(*args, **kwargs)
            children.append(child)
            follow.request_cancel()  # Signal window: child exists, handle not returned.
            return child
        with patch.object(follow, '_cancel_requested', False), patch.object(follow.subprocess, 'Popen', side_effect=spawning):
            with self.assertRaises(SystemExit):
                follow.execute([sys.executable, '-c', 'import time; time.sleep(30)'])
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].poll())
        with self.assertRaises(ProcessLookupError):
            os.kill(children[0].pid, 0)

    def test_save_fsyncs_file_then_rename_then_directory(self):
        events = []
        original = Path.replace
        def replacing(path, target):
            events.append('rename')
            return original(path, target)
        def syncing(descriptor):
            events.append('directory' if stat.S_ISDIR(os.fstat(descriptor).st_mode) else 'file')
        with patch.object(Path, 'replace', replacing), patch.object(remote.os, 'fsync', side_effect=syncing):
            remote.save(self.root / 'saved.json', {'test': True})
        self.assertEqual(events, ['file', 'rename', 'directory'])

    def test_monitor_sigterm_preserves_sampled_peak_without_gpu(self):
        fake = self.root / 'nvidia-smi'
        fake.write_text("#!/bin/sh\nprintf 'GPU-fake, 0, 12345, 49140, 88\\n'\n")
        fake.chmod(0o700)
        output, ready = self.root / 'gpu.json', self.root / 'ready'
        proc = subprocess.Popen([sys.executable, str(Path(remote.__file__).with_name('gpu_monitor.py')),
            '--output', str(output), '--ready', str(ready)],
            env={**os.environ, 'PATH': str(self.root) + os.pathsep + os.environ['PATH']})
        try:
            for _ in range(100):
                if ready.exists():
                    break
                self.assertIsNone(proc.poll())
                time.sleep(.02)
            self.assertTrue(ready.exists())
            proc.terminate()
            proc.wait(timeout=5)
            report = remote.read(output)
            self.assertTrue(report['finished'])
            self.assertGreaterEqual(report['samples'], 1)
            self.assertEqual(report['peak_memory_used_MiB'], 12345)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


if __name__ == '__main__':
    unittest.main()

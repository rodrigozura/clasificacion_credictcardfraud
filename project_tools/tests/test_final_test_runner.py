import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

from project_tools import evaluate_top3
from project_tools.final_test import runner


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='project with spaces ')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.identity = 'a' * 32
        self.nonce = 'b' * 32
        self.protocol = {'synthetic': True}

    def test_launch_checks_before_creating_or_spawning(self):
        for ready, receipt in [(False, None), (True, {'status': 'completed'})]:
            with self.subTest(ready=ready, receipt=receipt), patch.object(runner, 'collect_preflight', return_value={'ready': ready}), patch.object(runner.ReceiptStore, 'read', return_value=receipt), patch.object(runner.guard, 'run_guarded') as guard:
                with self.assertRaises(ValueError):
                    runner.launch(self.root, self.protocol, io.StringIO())
                guard.assert_not_called()
                self.assertFalse((self.root / 'artifacts').exists())

    def test_launch_creates_owned_run_and_only_calls_guard(self):
        with patch.object(runner, 'collect_preflight', return_value={'ready': True}), patch.object(runner.guard, 'run_guarded', return_value={'exit_code': 0}) as guard:
            stream = io.StringIO()
            result = runner.launch(self.root, self.protocol, stream)
        run_dir = result['run_dir']
        self.assertEqual(set(result), {'root', 'protocol', 'evaluation_id', 'owner_nonce', 'run_dir', 'guard', 'worker_result_path'})
        self.assertEqual(json.loads((run_dir / 'owner.json').read_text(encoding='utf-8')), {'root': str(self.root), 'evaluation_id': result['evaluation_id'], 'owner_nonce': result['owner_nonce'], 'pid': os.getpid(), 'process_create_time': runner.guard.psutil.Process(os.getpid()).create_time()})
        self.assertEqual(result['worker_result_path'], run_dir / 'notebook_result.json')
        args, kwargs = guard.call_args
        self.assertEqual(args[0], [sys.executable, '-m', 'project_tools.evaluate_top3', '--internal-notebook', result['evaluation_id'], '--internal-nonce', result['owner_nonce']])
        self.assertEqual((kwargs['root'], kwargs['run_dir'], kwargs['timeout_seconds'], kwargs['stream']), (self.root, run_dir, 3600, stream))
        self.assertEqual(kwargs['env']['FINAL_TEST_EVALUATION_ID'], result['evaluation_id'])
        self.assertEqual(kwargs['env']['FINAL_TEST_OWNER_NONCE'], result['owner_nonce'])
        self.assertEqual(kwargs['env']['PYTHONDONTWRITEBYTECODE'], '1')
        self.assertEqual(kwargs['env']['PYTHONIOENCODING'], 'utf-8')
        guard.assert_called_once()
        self.assertFalse((self.root / 'artifacts/final_test/holdout_receipt.json').exists())

    def owner(self, pid=None):
        run = self.root / 'artifacts/final_test/runs' / self.identity
        run.mkdir(parents=True)
        (run / 'owner.json').write_text(json.dumps({'root': str(self.root), 'evaluation_id': self.identity, 'owner_nonce': self.nonce, 'pid': os.getppid() if pid is None else pid}), encoding='utf-8')
        return run

    def test_hidden_worker_writes_bound_result_without_completion(self):
        run = self.owner()
        env = {'FINAL_TEST_EVALUATION_ID': self.identity, 'FINAL_TEST_OWNER_NONCE': self.nonce}
        with patch.dict(os.environ, env), patch('project_tools.final_test.notebook.execute_notebook', return_value={'proof': 'synthetic'}) as worker, patch.object(runner.ReceiptStore, 'complete_by_guard') as complete, patch.object(runner.os, 'replace', wraps=os.replace) as replace:
            self.assertEqual(evaluate_top3.main(['--internal-notebook', self.identity, '--internal-nonce', self.nonce], root=self.root), 0)
        worker.assert_called_once_with(self.root, self.identity, self.nonce)
        complete.assert_not_called()
        replace.assert_called_once()
        self.assertEqual(json.loads((run / 'notebook_result.json').read_text(encoding='utf-8')), {'result': {'proof': 'synthetic'}, 'owner_nonce': self.nonce})
        self.assertEqual(sorted(p.name for p in run.iterdir()), ['notebook_result.json', 'owner.json'])

    def test_hidden_worker_rejects_bad_owner_before_work(self):
        run = self.owner()
        env = {'FINAL_TEST_EVALUATION_ID': self.identity, 'FINAL_TEST_OWNER_NONCE': self.nonce}
        for identity, nonce, pid in [(self.identity, 'c' * 32, os.getppid()), (self.identity, self.nonce, 0), (self.identity, self.nonce, os.getppid() + 1), ('../escape', self.nonce, os.getppid())]:
            owner = json.loads((run / 'owner.json').read_text(encoding='utf-8'))
            owner['pid'] = pid
            (run / 'owner.json').write_text(json.dumps(owner), encoding='utf-8')
            with self.subTest(identity=identity, pid=pid), patch.dict(os.environ, env), patch('project_tools.final_test.notebook.execute_notebook') as worker, contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(evaluate_top3.main(['--internal-notebook', identity, '--internal-nonce', nonce], root=self.root), 1)
                worker.assert_not_called()
                self.assertNotIn(nonce, err.getvalue())
        self.assertFalse((run / 'notebook_result.json').exists())

    def test_hidden_worker_rejects_mismatched_environment(self):
        self.owner()
        with patch.dict(os.environ, {'FINAL_TEST_EVALUATION_ID': self.identity, 'FINAL_TEST_OWNER_NONCE': 'c' * 32}), patch('project_tools.final_test.notebook.execute_notebook') as worker, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(evaluate_top3.main(['--internal-notebook', self.identity, '--internal-nonce', self.nonce], root=self.root), 1)
        worker.assert_not_called()

    def test_worker_diagnostic_retains_reason_without_secrets(self):
        self.owner()
        env = {'FINAL_TEST_EVALUATION_ID': self.identity, 'FINAL_TEST_OWNER_NONCE': self.nonce}
        with patch.dict(os.environ, env), patch('project_tools.final_test.notebook.execute_notebook', side_effect=RuntimeError('synthetic failure ' + self.nonce)), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(evaluate_top3.main(['--internal-notebook', self.identity, '--internal-nonce', self.nonce], root=self.root), 1)
        self.assertIn('RuntimeError', err.getvalue())
        self.assertIn('synthetic failure', err.getvalue())
        self.assertIn('notebook execute', err.getvalue())
        self.assertNotIn(self.nonce, err.getvalue())

    def test_real_venv_child_binding_synthetic_only(self):
        run = self.root / 'artifacts/final_test/runs' / self.identity
        run.mkdir(parents=True)
        (run / 'owner.json').write_text(json.dumps({'root': str(self.root), 'evaluation_id': self.identity, 'owner_nonce': self.nonce, 'pid': os.getpid(), 'process_create_time': runner.guard.psutil.Process(os.getpid()).create_time()}), encoding='utf-8')
        env = os.environ.copy()
        env.update(FINAL_TEST_EVALUATION_ID=self.identity, FINAL_TEST_OWNER_NONCE=self.nonce, PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8', PYTHONUTF8='1', SYNTHETIC_ROOT=str(self.root))
        code = """import json, os, sys, psutil
from project_tools.final_test import notebook, runner
p = psutil.Process()
parent = p.parent()
print(json.dumps({'pid': os.getpid(), 'ppid': os.getppid(), 'executable': sys.executable, 'parent_exe': parent.exe(), 'grandparent_pid': parent.ppid()}), flush=True)
notebook.execute_notebook = lambda *args: {'proof': 'synthetic'}
runner.run_worker(os.environ['SYNTHETIC_ROOT'], os.environ['FINAL_TEST_EVALUATION_ID'], os.environ['FINAL_TEST_OWNER_NONCE'])
"""
        child = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, timeout=30)
        print('Synthetic parent:', json.dumps({'pid': os.getpid(), 'ppid': os.getppid(), 'executable': sys.executable}))
        print('Synthetic child:', child.stdout, child.stderr)
        self.assertEqual(child.returncode, 0)
        self.assertEqual(json.loads((run / 'notebook_result.json').read_text(encoding='utf-8'))['result'], {'proof': 'synthetic'})

    def test_wrapper_requires_exact_image_and_owner_identity(self):
        owner = SimpleNamespace(pid=123, create_time=Mock(return_value=42.0))
        wrapper = SimpleNamespace(exe=Mock(return_value=sys.executable), parent=Mock(return_value=owner))
        with patch.object(runner.sys, 'platform', 'win32'), patch.object(runner.os, 'getppid', return_value=456), patch.object(runner.guard.psutil, 'Process', return_value=wrapper):
            self.assertTrue(runner._owned_parent(123, 42.0))
            self.assertFalse(runner._owned_parent(124, 42.0))
            self.assertFalse(runner._owned_parent(123, 41.0))
            self.assertFalse(runner._owned_parent(123, None))
            wrapper.exe.return_value = 'foreign-interpreter.exe'
            self.assertFalse(runner._owned_parent(123, 42.0))
            wrapper.exe.side_effect = runner.guard.psutil.AccessDenied()
            self.assertFalse(runner._owned_parent(123, 42.0))

    def test_default_refuses_unready(self):
        with patch('subprocess.Popen', side_effect=AssertionError('real spawn forbidden')), patch.object(runner, 'launch') as launch, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(evaluate_top3.main([], root=self.root), 1)
        launch.assert_not_called()

    def fixture(self):
        from project_tools.final_test.protocol import notebook_digest
        self.protocol = {'data': {'source_sha256': 'a' * 64, 'split_index_sha256': 'b' * 64},
                         'models': [{'config_id': str(i), 'role': 'primary' if i == 0 else 'secondary', 'params': {}} for i in range(3)], 'prediction_rule': 'predict'}
        run = self.owner()
        nb = {'cells': [{'cell_type': 'code', 'source': 'pass', 'metadata': {}}]}
        raw = json.dumps(nb).encode()
        (self.root / '06_evaluacion_final_test.ipynb').write_bytes(raw)
        (run / 'executed_notebook.ipynb').write_bytes(raw)
        digest = notebook_digest(nb)
        (run / 'execution_manifest.json').write_text(json.dumps({'notebook_digest': digest}))
        result = {'evaluation_id': self.identity, 'notebook_path': str(run / 'executed_notebook.ipynb'), 'notebook_sha256': hashlib.sha256(raw).hexdigest(), 'code_digest': digest}
        (run / 'notebook_result.json').write_text(json.dumps({'owner_nonce': self.nonce, 'result': result}))
        store = runner.ReceiptStore(self.root)
        paths = {str(i): f'artifacts/final_test/runs/{self.identity}/{i}.json' for i in range(3)}
        store.claim(self.protocol, self.identity, self.nonce)
        store.mark_fitted(self.protocol, self.identity, self.nonce, paths)
        store.mark_consumed(self.protocol, self.identity, self.nonce)
        store.mark_evaluated(self.protocol, self.identity, self.nonce, paths, paths)
        evidence = {'exit_code': 0, 'reason': None, 'cleanup_errors': [], 'finished_at': time.monotonic(), 'remaining_seconds': 100}
        return {'root': self.root, 'protocol': self.protocol, 'evaluation_id': self.identity, 'owner_nonce': self.nonce, 'run_dir': run, 'guard': evidence, 'worker_result_path': run / 'notebook_result.json'}

    def test_finish_seals_owned_receipt(self):
        ctx = self.fixture()
        audit = {'status': 'verified', 'evaluation_id': self.identity, 'model_count': 3, 'run_count': 3, 'summary': [], 'confusion': {}, 'paths': {}}
        with patch('project_tools.final_test.audit.verify_evaluation', return_value=audit), patch.object(runner.guard, '_resources', return_value=(4 * 2**30, 21 * 2**30)):
            self.assertEqual(runner.finish(ctx, io.StringIO()), 0)
        receipt = runner.ReceiptStore(self.root).read()
        self.assertEqual(receipt['status'], 'completed')
        self.assertEqual(receipt['notebook_evidence'], (ctx['run_dir'] / 'notebook_result.json').relative_to(self.root).as_posix())
        self.assertEqual(receipt['audit_evidence'], (ctx['run_dir'] / 'audit.json').relative_to(self.root).as_posix())

    def test_guard_failure_never_seals(self):
        ctx = self.fixture()
        ctx['guard']['reason'] = 'resource breach'
        self.assertEqual(runner.finish(ctx, io.StringIO()), 1)
        receipt = runner.ReceiptStore(self.root).read()
        self.assertEqual(receipt['status'], 'failed_after_test')
        self.assertTrue(receipt['test_consumed'])

    def test_finalization_rejects_tampering_and_boundaries(self):
        for case in ('nonce', 'hash', 'source', 'deadline', 'memory', 'disk', 'interrupt'):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp).resolve()
                ctx = self.fixture()
                result_file = ctx['worker_result_path']
                data = json.loads(result_file.read_text())
                if case == 'nonce':
                    data['owner_nonce'] = 'wrong'
                if case == 'hash':
                    data['result']['notebook_sha256'] = 'wrong'
                result_file.write_text(json.dumps(data))
                if case == 'source':
                    (self.root / '06_evaluacion_final_test.ipynb').write_text(json.dumps({'cells': [{'cell_type': 'code', 'source': 'changed'}]}))
                if case == 'deadline':
                    ctx['guard']['finished_at'] = 0
                audit = {'status': 'verified', 'evaluation_id': self.identity, 'model_count': 3, 'run_count': 3}
                resources = (0 if case == 'memory' else 4 * 2**30, 0 if case == 'disk' else 21 * 2**30)
                with patch('project_tools.final_test.audit.verify_evaluation', side_effect=KeyboardInterrupt if case == 'interrupt' else None, return_value=audit), patch.object(runner.guard, '_resources', return_value=resources):
                    self.assertEqual(runner.finish(ctx, io.StringIO()), 130 if case == 'interrupt' else 1)
                self.assertEqual(runner.ReceiptStore(self.root).read()['status'], 'failed_after_test')

    def test_completed_default_reuses_without_launch(self):
        ctx = self.fixture()
        audit = {'status': 'verified', 'evaluation_id': self.identity, 'model_count': 3, 'run_count': 3, 'summary': [], 'confusion': {}, 'paths': {}}
        with patch('project_tools.final_test.audit.verify_evaluation', return_value=audit), patch.object(runner.guard, '_resources', return_value=(4 * 2**30, 21 * 2**30)):
            self.assertEqual(runner.finish(ctx, io.StringIO()), 0)
        with patch('subprocess.Popen', side_effect=AssertionError('real spawn forbidden')), patch.object(runner, 'launch') as launch, patch('project_tools.final_test.protocol.resolve_protocol', return_value=self.protocol), patch('project_tools.final_test.audit.verify_evaluation', return_value=audit) as verify, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(evaluate_top3.main([], root=self.root), 0)
        launch.assert_not_called()
        verify.assert_called_once_with(self.root, self.identity)

    def test_partial_default_refuses_before_launch(self):
        self.fixture()
        with patch('subprocess.Popen', side_effect=AssertionError('real spawn forbidden')), patch.object(runner, 'launch') as launch, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(evaluate_top3.main([], root=self.root), 1)
        launch.assert_not_called()

    def test_fresh_default_dispatches_mocked_launcher(self):
        with patch('subprocess.Popen', side_effect=AssertionError('real spawn forbidden')), patch.object(runner, 'launch', return_value={'fake': True}) as launch, patch.object(runner, 'finish', return_value=0) as finish, patch('project_tools.final_test.preflight.collect_preflight', return_value={'ready': True, 'mode': 'fresh'}), patch('project_tools.final_test.protocol.resolve_protocol', return_value=self.protocol):
            self.assertEqual(evaluate_top3.main([], root=self.root), 0)
        launch.assert_called_once()
        self.assertEqual(finish.call_args.args[0], {'fake': True})

    def test_check_only_does_not_seal_evaluated_receipt(self):
        self.fixture()
        before = runner.ReceiptStore(self.root).path.read_bytes()
        with patch('subprocess.Popen', side_effect=AssertionError('real spawn forbidden')), patch.object(runner, 'launch') as launch, patch('project_tools.final_test.audit.verify_evaluation', return_value={'status': 'verified'}), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(evaluate_top3.main(['--check-only'], root=self.root), 0)
        self.assertEqual(json.loads(out.getvalue())['receipt_status'], 'evaluated')
        self.assertEqual(before, runner.ReceiptStore(self.root).path.read_bytes())
        launch.assert_not_called()

    def test_display_interrupt_does_not_unseal(self):
        ctx = self.fixture()
        audit = {'status': 'verified', 'evaluation_id': self.identity, 'model_count': 3, 'run_count': 3}
        with patch('project_tools.final_test.audit.verify_evaluation', return_value=audit), patch.object(runner.guard, '_resources', return_value=(4 * 2**30, 21 * 2**30)), patch.object(runner, 'display', side_effect=KeyboardInterrupt):
            self.assertEqual(runner.finish(ctx, io.StringIO()), 0)
        self.assertEqual(runner.ReceiptStore(self.root).read()['status'], 'completed')

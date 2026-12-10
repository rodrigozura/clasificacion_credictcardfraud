"""Focused tests for the guarded reproduction orchestration."""
import unittest
import json
import os
import subprocess
import sys
import tempfile
import csv
import contextlib
import io
from pathlib import Path
from unittest.mock import patch, MagicMock

from project_tools import reproduce


class ReproductionCliTests(unittest.TestCase):
    def test_individual_05_publishes_all_22_rows(self):
        from project_tools.reproduction import state
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            state.create_run(root, 'profesor', {'source': 'a' * 64})
            record = state.complete_run(root, 'profesor', {'index': 'b' * 64})
            record['development'] = {'status': 'complete', 'stages': [{'stage': item} for item in ('001', '002', '003')]}
            state._write(state._directory(root, 'profesor') / 'state.json', record)
            rows = [{'config_id': f'cfg{i:02}'} for i in range(22)]
            output = io.StringIO()
            with patch.object(reproduce, 'collect_preflight', return_value={'ready': True}), \
                 patch.object(reproduce, 'source_snapshot', return_value=record['sources']), \
                 patch.object(reproduce, '_guarded', return_value={'exit_code': 0}), \
                 patch('project_tools.reproduction.development.run_development', return_value={'rows': rows[9:], 'cumulative_rows': rows}), \
                 contextlib.redirect_stdout(output):
                self.assertEqual(reproduce.run_pipeline(root, 'profesor', stages=('05',)), 0)
            with (state._directory(root, 'profesor') / 'cv_cumulative.csv').open(newline='', encoding='utf-8') as stream:
                self.assertEqual(list(csv.DictReader(stream)), rows)
            self.assertEqual(sum(line.startswith('cfg') for line in output.getvalue().splitlines()), 22)

    def test_final_audit_failure_never_seals(self):
        from project_tools.reproduction import state
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            state.create_run(root, 'profesor', {'source': 'a' * 64})
            record = state.complete_run(root, 'profesor', {'index': 'b' * 64})
            record['development'] = {'status': 'complete', 'stages': [{'stage': i} for i in ('001', '002', '003')],
                                     'final': {'evaluation_id': 'f' * 32, 'owner_nonce': 'nonce'}}
            state._write(state._directory(root, 'profesor') / 'state.json', record)
            receipt = MagicMock()
            calls = []
            def guarded(root, run_id, stage, record):
                calls.append(stage)
                if stage == 'audit06':
                    raise RuntimeError('audit timeout')
                return {'exit_code': 0}
            with patch.object(reproduce, 'collect_preflight', return_value={'ready': True}), \
                 patch.object(reproduce, 'source_snapshot', return_value=record['sources']), \
                 patch.object(reproduce, '_guarded', side_effect=guarded), \
                 patch('project_tools.final_test.receipt.ReceiptStore', return_value=receipt), \
                 patch.object(reproduce, '_fail_owned_receipt'):
                self.assertEqual(reproduce.run_pipeline(root, 'profesor', stages=('06',)), 1)
            receipt.complete_by_guard.assert_not_called()
            self.assertEqual(calls, ['06', 'audit06'])

    def test_failed_audit_worker_exit_never_seals(self):
        from project_tools.reproduction import state
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            state.create_run(root, 'profesor', {'source': 'a' * 64})
            record = state.complete_run(root, 'profesor', {'index': 'b' * 64})
            record['development'] = {'status': 'complete', 'stages': [{'stage': i} for i in ('001', '002', '003')],
                                     'final': {'evaluation_id': 'f' * 32, 'owner_nonce': 'nonce'}}
            state._write(state._directory(root, 'profesor') / 'state.json', record)
            receipt = MagicMock()
            calls = []
            def guarded(root, run_id, stage, record):
                calls.append(stage)
                if stage == 'audit06':
                    raise RuntimeError('Worker failed with exit code 1')
                return {'exit_code': 0}
            with patch.object(reproduce, 'collect_preflight', return_value={'ready': True}), \
                 patch.object(reproduce, 'source_snapshot', return_value=record['sources']), \
                 patch.object(reproduce, '_guarded', side_effect=guarded), \
                 patch('project_tools.final_test.receipt.ReceiptStore', return_value=receipt), \
                 patch.object(reproduce, '_fail_owned_receipt'):
                self.assertEqual(reproduce.run_pipeline(root, 'profesor', stages=('06',)), 1)
            self.assertEqual(calls, ['06', 'audit06'])
            receipt.complete_by_guard.assert_not_called()

    def test_full_command_dispatches_ordered_stages(self):
        with patch.object(reproduce, 'run_pipeline', return_value=0) as runner:
            self.assertEqual(reproduce.main(['--run-id', 'profesor']), 0)
        self.assertEqual(runner.call_args.kwargs['stages'], ('prepare', '04', '05', '06'))

    def test_individual_command_dispatches_one_stage(self):
        with patch.object(reproduce, 'run_pipeline', return_value=0) as runner:
            self.assertEqual(reproduce.main(['--stage', '05', '--run-id', 'profesor']), 0)
        self.assertEqual(runner.call_args.kwargs['stages'], ('05',))

    def test_worker_rejects_unbound_root(self):
        from project_tools.reproduction import worker
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises((ValueError, OSError)):
                worker.main([directory, 'profesor', '04', 'digest', 'a' * 32, '0'])

    def test_subprocess_worker_rejects_unbound_root(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(__file__).resolve().parents[2]
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
            child = subprocess.run([sys.executable, '-m', 'project_tools.reproduction.worker',
                                    directory, 'profesor', '04', 'digest', 'a' * 32, str(os.getpid())],
                                   cwd=repo, env=env, capture_output=True, text=True, timeout=30)
            self.assertNotEqual(child.returncode, 0)
            self.assertIn('Invalid worker parent or root', child.stderr)

    def test_guard_refuses_low_resources_before_spawn(self):
        from project_tools.reproduction import state
        from project_tools.final_test import guard
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            record = state.create_run(root, 'profesor', {'source': 'a' * 64})
            with state.run_lock(root, 'profesor'), \
                 patch.object(guard, '_resources', return_value=(0, 0)), \
                 patch.object(reproduce.subprocess, 'Popen') as spawn:
                with self.assertRaisesRegex(RuntimeError, 'Insufficient'):
                    reproduce._guarded(root, 'profesor', '04', record)
                spawn.assert_not_called()

    def test_full_pipeline_seals_only_after_audit(self):
        from project_tools.reproduction import state
        from project_tools.final_test import guard
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            stages_seen, sequence = [], []
            receipt = MagicMock()
            receipt.read.return_value = None
            receipt._validate.return_value = {'status': 'evaluated'}
            receipt.complete_by_guard.side_effect = lambda *args: sequence.append('sealed')

            def worker(root, run_id, stage, record):
                if stage == 'audit06':
                    sequence.append('audited')
                    return {'exit_code': 0, 'worker_result': {'audit': {'status': 'verified',
                            'evaluation_id': 'f' * 32, 'protocol_sha256': 'p', 'selection_sha256': 's',
                            'rows': [{'config_id': f'fixture{i}'} for i in range(3)]}}}
                stages_seen.append(stage)
                current = state.load_run(root, run_id)
                current['development'] = {'status': 'complete', 'stages': [{'stage': item} for item in
                                          (('001',) if stage == '04' else ('001', '002', '003'))]}
                if stage == '06':
                    eid = 'f' * 32
                    current['development']['final'] = {'evaluation_id': eid, 'owner_nonce': 'nonce',
                                                       'protocol_sha256': 'p', 'selection_sha256': 's'}
                    output = root / 'artifacts/final_test/runs' / eid
                    output.mkdir(parents=True)
                    (state._directory(root, run_id) / 'selection.json').write_text(json.dumps({'protocol': {}}))
                state._write(state._directory(root, run_id) / 'state.json', current)
                return {'exit_code': 0}

            with patch.object(reproduce, 'collect_preflight', return_value={'ready': True}), \
                 patch.object(reproduce, 'source_snapshot', return_value={'source': 'a' * 64}), \
                 patch('project_tools.reproduction.prepare.prerequisite_status'), \
                 patch('project_tools.reproduction.prepare.prepare', return_value={'hashes': {'index': 'b' * 64}}), \
                 patch.object(reproduce, '_guarded', side_effect=worker), \
                 patch('project_tools.reproduction.development.run_development', return_value={'rows': [{'x': 1}], 'cumulative_rows': [{'x': 1}]}), \
                 patch('project_tools.final_test.receipt.ReceiptStore', return_value=receipt), \
                 patch.object(guard, '_resources', return_value=(100 * guard.GIB, 100 * guard.GIB)), \
                 patch.object(reproduce, '_write_table'):
                self.assertEqual(reproduce.run_pipeline(root, 'profesor', stages=('prepare', '04', '05', '06')), 0)
            self.assertEqual(stages_seen, ['04', '05', '06'])
            self.assertEqual(sequence, ['audited', 'sealed'])

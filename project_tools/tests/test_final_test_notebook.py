import json
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from contextlib import ExitStack
from unittest.mock import patch, Mock

import nbformat

from project_tools.final_test.notebook import execute_notebook
from project_tools.final_test.protocol import notebook_digest


class OwnershipTests(unittest.TestCase):
    def test_wrong_environment_rejected_before_run_directory_access(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                execute_notebook(directory, 'a' * 32, 'b' * 32)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_wrong_owner_rejected_before_notebook_access(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            run = root / 'artifacts/final_test/runs' / ('a' * 32)
            run.mkdir(parents=True)
            (run / 'owner.json').write_text(json.dumps({'root': str(root), 'evaluation_id': 'a' * 32,
                                                        'owner_nonce': 'wrong', 'pid': 1}), encoding='utf-8')
            with patch.dict(os.environ, {'FINAL_TEST_EVALUATION_ID': 'a' * 32,
                                         'FINAL_TEST_OWNER_NONCE': 'b' * 32}):
                with self.assertRaises(ValueError):
                    execute_notebook(root, 'a' * 32, 'b' * 32)
            self.assertEqual(sorted(p.name for p in run.iterdir()), ['owner.json'])


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.eid, self.nonce = 'a' * 32, 'b' * 32
        self.run = self.root / 'artifacts/final_test/runs' / self.eid
        self.run.mkdir(parents=True)
        self.owner = {'root': str(self.root), 'evaluation_id': self.eid,
                      'owner_nonce': self.nonce, 'pid': 42}
        self.write_owner()
        self.path = self.root / '06_evaluacion_final_test.ipynb'
        self.original = nbformat.v4.new_notebook(cells=[
            nbformat.v4.new_markdown_cell('Frozen protocol', metadata={'tags': ['predeclared_protocol']}),
            nbformat.v4.new_code_cell('print("safe mock only")'),
            nbformat.v4.new_markdown_cell('Pending', metadata={'tags': ['final_test_interpretation']}),
        ])
        nbformat.write(self.original, self.path)
        self.original_bytes = self.path.read_bytes()
        self.older = self.root / '05_old.ipynb'
        self.older.write_bytes(b'unchanged historical notebook')
        ids = ['xgb_300_lr005_depth4_001', 'rf_depth20_003', 'knn_k3_003']
        self.protocol = {'models': [{'config_id': key, 'role': 'primary' if i == 0 else 'secondary',
                                    'selection_evidence': {'cv_mean': {'f1': .7}}}
                                   for i, key in enumerate(ids)]}
        self.result = {'summary': [{'config_id': key, 'test_precision': .8, 'test_recall': .6,
                                    'test_f1': value, 'test_accuracy': .9}
                                   for key, value in zip(ids, [.6, .8, .5])],
                       'confusion': [{'config_id': key, 'tp': 60, 'fn': 39, 'fp': 15} for key in ids]}
        (self.run / 'protocol.json').write_text(json.dumps(self.protocol), encoding='utf-8')
        (self.run / 'result.json').write_text(json.dumps(self.result), encoding='utf-8')
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ, {'FINAL_TEST_EVALUATION_ID': self.eid,
                                                        'FINAL_TEST_OWNER_NONCE': self.nonce}))
        self.stack.enter_context(patch('project_tools.final_test.notebook.resolve_protocol', return_value=self.protocol))
        self.receipt = self.stack.enter_context(patch('project_tools.final_test.notebook.ReceiptStore'))
        self.receipt.return_value.read.return_value = {'evaluation_id': self.eid, 'status': 'evaluated', 'test_consumed': True}
        self.receipt.return_value.complete_by_guard.side_effect = AssertionError('worker cannot complete receipt')
        self.audit = self.stack.enter_context(patch('project_tools.final_test.audit.verify_evaluation',
                                                    return_value={'status': 'verified', 'evaluation_id': self.eid}))
        self.execute = self.stack.enter_context(patch('project_tools.final_test.notebook._execute_document', side_effect=self.execute_ok))
        self.api = self.stack.enter_context(patch('project_tools.final_test.api.evaluate_from_notebook',
                                                 side_effect=AssertionError('API must not run in tests')))

    def write_owner(self):
        (self.run / 'owner.json').write_text(json.dumps(self.owner), encoding='utf-8')

    @staticmethod
    def execute_ok(document, root):
        document.cells[1].execution_count = 1
        document.cells[1].outputs = [nbformat.v4.new_output('stream', name='stdout', text='mock output\n')]
        return document

    def invoke(self):
        return execute_notebook(self.root, self.eid, self.nonce)

    def test_success_preserves_snapshot_and_renders_only_interpretation_and_outputs(self):
        returned = self.invoke()
        executed = self.run / 'executed_notebook.ipynb'
        self.assertEqual((self.run / 'initial_notebook.ipynb').read_bytes(), self.original_bytes)
        self.assertEqual(self.path.read_bytes(), executed.read_bytes())
        document = nbformat.read(executed, as_version=4)
        self.assertEqual(notebook_digest(document), notebook_digest(self.original))
        self.assertEqual(document.cells[0], self.original.cells[0])
        self.assertEqual(document.cells[1].source, self.original.cells[1].source)
        self.assertEqual(document.cells[1].execution_count, 1)
        self.assertIn('0.8000', document.cells[2].source)
        self.assertNotIn(self.nonce, executed.read_text(encoding='utf-8'))
        self.assertEqual(returned['notebook_sha256'], hashlib.sha256(executed.read_bytes()).hexdigest())
        self.assertEqual(returned['code_digest'], notebook_digest(self.original))
        self.assertEqual(returned['notebook_path'], str(executed))
        self.assertEqual(returned['result_path'], str(self.run / 'result.json'))
        json.dumps(returned, allow_nan=False)
        self.audit.assert_called_once_with(self.root, self.eid)
        self.receipt.return_value.complete_by_guard.assert_not_called()
        self.api.assert_not_called()
        self.assertEqual(self.older.read_bytes(), b'unchanged historical notebook')

    def test_owner_mismatches_fail_before_execution(self):
        for key, value in [('root', 'wrong'), ('evaluation_id', 'c' * 32), ('owner_nonce', 'wrong'), ('pid', 0)]:
            with self.subTest(field=key):
                self.write_owner()
                bad = dict(self.owner, **{key: value})
                (self.run / 'owner.json').write_text(json.dumps(bad), encoding='utf-8')
                with self.assertRaises(ValueError):
                    self.invoke()
        self.execute.assert_not_called()
        self.api.assert_not_called()
        self.audit.assert_not_called()

    def test_execution_error_preserves_partial_outputs_without_retry(self):
        def fail(document, root):
            self.execute_ok(document, root)
            raise RuntimeError('synthetic failure')
        self.execute.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, 'synthetic failure'):
            self.invoke()
        self.assertEqual(self.path.read_bytes(), self.original_bytes)
        self.assertEqual((self.run / 'initial_notebook.ipynb').read_bytes(), self.original_bytes)
        partial = nbformat.read(self.run / 'executed_notebook.ipynb', as_version=4)
        self.assertEqual(partial.cells[1].outputs[0].text, 'mock output\n')
        self.execute.assert_called_once()
        self.audit.assert_not_called()
        self.receipt.return_value.fail.assert_not_called()
        self.receipt.return_value.complete_by_guard.assert_not_called()
        self.api.assert_not_called()
        self.assertEqual(self.older.read_bytes(), b'unchanged historical notebook')

    def test_concurrent_code_edit_preserves_both_versions(self):
        def edit(document, root):
            self.execute_ok(document, root)
            changed = nbformat.read(self.path, as_version=4)
            changed.cells[1].source = 'print("human edit")'
            nbformat.write(changed, self.path)
        self.execute.side_effect = edit
        with self.assertRaisesRegex(ValueError, 'Root notebook changed'):
            self.invoke()
        self.assertEqual(nbformat.read(self.path, as_version=4).cells[1].source, 'print("human edit")')
        self.assertEqual(nbformat.read(self.run / 'executed_notebook.ipynb', as_version=4).cells[1].source,
                         self.original.cells[1].source)
        self.receipt.return_value.complete_by_guard.assert_not_called()
        self.receipt.return_value.fail.assert_not_called()

    def test_owner_nonce_output_is_rejected_and_redacted(self):
        def leak(document, root):
            self.execute_ok(document, root)
            document.cells[1].outputs[0].text = self.nonce
        self.execute.side_effect = leak
        with self.assertRaisesRegex(ValueError, 'exposed the owner token'):
            self.invoke()
        self.assertEqual(self.path.read_bytes(), self.original_bytes)
        self.assertNotIn(self.nonce, (self.run / 'executed_notebook.ipynb').read_text(encoding='utf-8'))
        self.audit.assert_not_called()
        self.receipt.return_value.complete_by_guard.assert_not_called()


if __name__ == '__main__':
    unittest.main()

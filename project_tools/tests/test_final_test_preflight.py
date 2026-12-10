import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from project_tools.final_test import preflight
from project_tools import evaluate_top3


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'project'
        self.root.mkdir()
        (self.root.parent / 'creditcard.csv').touch()
        for name in preflight.REQUIRED_FILES:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        (self.root / '06_evaluacion_final_test.ipynb').write_text(json.dumps({'cells': [
            {'cell_type': 'markdown', 'metadata': {'tags': ['predeclared_protocol']}, 'source': 'plan'},
            {'cell_type': 'code', 'source': 'pass'}]}), encoding='utf-8')
        self.protocol = {'models': [{'role': role, 'config_id': name, 'params': dict(params)} for (role, name), params in zip(preflight.FIXED_MODELS, preflight.FIXED_PARAMETERS)],
                         'data': {'counts': preflight.EXPECTED_COUNTS}}
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(preflight, 'resolve_protocol', return_value=self.protocol))
        self.stack.enter_context(patch.object(preflight, 'protocol_digest', return_value='a' * 64))
        self.stack.enter_context(patch.object(preflight, 'notebook_digest', return_value='b' * 64))
        self.stack.enter_context(patch.object(preflight.ReceiptStore, '_identity', return_value={}))
        self.stack.enter_context(patch.object(preflight, '_versions', return_value=({'python': 'test'}, [])))
        self.stack.enter_context(patch.object(preflight, '_resources', return_value=({'available_memory_bytes': 4 * 2**30, 'free_disk_bytes': 21 * 2**30}, [])))
        self.stack.enter_context(patch.object(preflight, '_interpreter_error', return_value=None))

    def test_fresh_is_read_only(self):
        result = preflight.collect_preflight(self.root)
        self.assertTrue(result['ready'], result['errors'])
        self.assertEqual(result['mode'], 'fresh')
        self.assertFalse((self.root / 'artifacts' / 'final_test').exists())

    def test_failed_and_mismatched_receipts_block(self):
        for receipt in ({'status': 'failed_before_test'}, {'status': 'completed', 'protocol_digest': 'wrong'}):
            with self.subTest(receipt=receipt), patch.object(preflight.ReceiptStore, 'read', return_value=receipt):
                self.assertFalse(preflight.collect_preflight(self.root)['ready'])

    def test_completed_cache_uses_receipt_validation(self):
        with patch.object(preflight.ReceiptStore, 'read', return_value={'status': 'completed'}), patch.object(preflight.ReceiptStore, 'load_completed', return_value={'status': 'completed'}):
            result = preflight.collect_preflight(self.root)
        self.assertTrue(result['ready'], result['errors'])
        self.assertEqual(result['mode'], 'cached_results')

    def test_resources_and_invalid_roles_block(self):
        self.protocol['models'][0]['role'] = 'secondary'
        with patch.object(preflight, '_resources', return_value=({}, ['insufficient memory'])):
            result = preflight.collect_preflight(self.root)
        self.assertFalse(result['ready'])
        self.assertGreaterEqual(len(result['errors']), 2)

    def test_invalid_parameters_block(self):
        self.protocol['models'][0]['params']['max_depth'] = 99
        self.assertFalse(preflight.collect_preflight(self.root)['ready'])

    def test_help_and_preflight(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            with self.assertRaises(SystemExit) as stopped:
                evaluate_top3.main(['--help'], root=self.root)
        self.assertEqual(stopped.exception.code, 0)
        self.assertIn('--preflight', out.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(evaluate_top3.main(['--preflight'], root=self.root), 0)
        self.assertTrue(json.loads(out.getvalue())['ready'])

    def test_check_only_delegates(self):
        with patch('project_tools.final_test.audit.verify_evaluation', return_value={'proof': True}) as audit, contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(evaluate_top3.main(['--check-only'], root=self.root), 0)
        audit.assert_called_once_with(self.root)
        self.assertEqual(json.loads(out.getvalue()), {'proof': True, 'check_only': True, 'receipt_status': None, 'receipt_sealed_by_check': False})


if __name__ == '__main__':
    unittest.main()

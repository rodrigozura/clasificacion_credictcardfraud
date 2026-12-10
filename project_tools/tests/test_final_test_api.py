"""Synthetic tests of the notebook manager boundary; no real holdout is used."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from project_tools.final_test import api
from project_tools.final_test.receipt import ReceiptStore


class ApiImportTest(unittest.TestCase):
    def test_public_entry_exists(self):
        self.assertTrue(callable(api.evaluate_from_notebook))


class ManagerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.eid, self.nonce = 'a' * 32, 'secret'
        self.output = self.root / 'artifacts/final_test/runs' / self.eid
        self.output.mkdir(parents=True)
        (self.output / 'owner.json').write_text(json.dumps({'root': str(self.root), 'evaluation_id': self.eid,
                                                            'owner_nonce': self.nonce}))
        self.ids = ['one', 'two', 'three']
        self.protocol = {'models': [{'config_id': name, 'role': 'primary' if i == 0 else 'secondary',
                                     'params': {}, 'selection_evidence': {'cv_mean': {'f1': .5}}}
                                    for i, name in enumerate(self.ids)],
                         'data': {'source_sha256': 'a' * 64, 'split_index_sha256': 'b' * 64},
                         'prediction_rule': 'predict'}
        self.events = []
        self.store = ReceiptStore(self.root)
        self.context = {'root': self.root}
        self.bundle = {'models': {name: {'model_path': self.rel('models/' + name + '.pkl')} for name in self.ids}}
        self.result = {'evaluation_id': self.eid, 'summary': [{'config_id': n, 'test_f1': 0.123456789} for n in self.ids],
                       'confusion': [{'config_id': n, 'tn': 1} for n in self.ids],
                       'paths': {'predictions': {n: self.rel(n + '/predictions.csv') for n in self.ids},
                                 'results': {n: self.rel(n + '/metrics.json') for n in self.ids}}}
        def mock_fit(*args):
            self.events.append('fit')
            self.assertEqual(self.store.read()['status'], 'claimed')
            self.assertTrue((self.output / 'execution_manifest.json').exists())
            return self.bundle
        def mock_score(*args):
            self.events.append('score')
            self.assertEqual(self.store.read()['status'], 'consumed')
            (self.output / 'result.json').write_text(json.dumps(self.result))
            return self.result
        def mock_audit(root, eid):
            self.events.append('audit')
            self.assertIn(self.store.read()['status'], ('evaluated', 'completed'))
        self.fit, self.score, self.audit = mock_fit, mock_score, mock_audit
        for target, value in [('project_tools.final_test.api.resolve_protocol', lambda root: self.protocol),
                              ('project_tools.final_test.api._snapshot', lambda root: (self.events.append('snapshot') or {'file': 'hash'}, 'nb', {'python': 'test'})),
                              ('project_tools.final_test.api.load_current_inputs', lambda root: (self.events.append('load') or self.context)),
                              ('project_tools.final_test.api._auditor', lambda: self.audit)]:
            p = patch(target, value); p.start(); self.addCleanup(p.stop)
        self.env = patch.dict(os.environ, {'FINAL_TEST_EVALUATION_ID': self.eid, 'FINAL_TEST_OWNER_NONCE': self.nonce})
        self.env.start(); self.addCleanup(self.env.stop)

    def rel(self, suffix):
        return f'artifacts/final_test/runs/{self.eid}/{suffix}'

    def run_api(self):
        with patch('project_tools.final_test.fitting.fit_models', self.fit), patch('project_tools.final_test.scoring.evaluate_models', self.score):
            return api.evaluate_from_notebook(self.root)

    def test_flow_and_completed_readonly(self):
        self.assertEqual(self.run_api(), self.result)
        self.assertEqual(self.events, ['snapshot', 'load', 'fit', 'score', 'audit'])
        self.assertEqual(self.store.read()['status'], 'evaluated')
        manifest = json.loads((self.output / 'execution_manifest.json').read_text())
        self.assertEqual(manifest['roles']['one'], 'primary')
        self.assertEqual(json.loads((self.output / 'fit_bundle.json').read_text()), self.bundle)
        self.assertEqual(json.loads((self.output / 'protocol.json').read_text()), self.protocol)
        self.assertIn('0.123456789', (self.output / 'summary.csv').read_text())
        with self.assertRaises(ValueError):
            self.run_api()
        self.store.complete_by_guard(self.protocol, self.eid, self.nonce, self.rel('notebook.ipynb'), self.rel('audit.json'))
        self.events.clear()
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(self.run_api(), self.result)
        self.assertEqual(self.events, ['audit'])

    def test_missing_owner_and_wrong_nonce_refuse(self):
        for env in ({'FINAL_TEST_EVALUATION_ID': '', 'FINAL_TEST_OWNER_NONCE': ''},
                    {'FINAL_TEST_EVALUATION_ID': self.eid, 'FINAL_TEST_OWNER_NONCE': 'wrong'}):
            with patch.dict(os.environ, env), self.assertRaises(ValueError):
                self.run_api()
        self.assertIsNone(self.store.read())

    def test_fit_and_score_failure_preserve_consumption(self):
        def fail(*args):
            raise RuntimeError('synthetic')
        self.fit = fail
        with self.assertRaises(RuntimeError):
            self.run_api()
        self.assertEqual(self.store.read()['status'], 'failed_before_test')
        self.assertFalse(self.store.read()['test_consumed'])
        with self.assertRaises(ValueError):
            self.run_api()

    def test_score_failure_marks_consumed(self):
        def fail(*args):
            raise RuntimeError('synthetic')
        self.score = fail
        with self.assertRaises(RuntimeError):
            self.run_api()
        self.assertEqual(self.store.read()['status'], 'failed_after_test')
        self.assertTrue(self.store.read()['test_consumed'])

    def test_missing_auditor_refuses_before_claim(self):
        with patch('project_tools.final_test.api._auditor', side_effect=ImportError('missing audit')):
            with self.assertRaises(ImportError):
                self.run_api()
        self.assertIsNone(self.store.read())

    def test_incompatible_receipt_refuses_before_fit(self):
        other = dict(self.protocol, prediction_rule='different')
        self.store.claim(other, self.eid, self.nonce)
        with self.assertRaises(ValueError):
            self.run_api()
        self.assertEqual(self.events, [])

    def test_receipt_transition_order(self):
        calls = []
        names = ('claim', 'mark_fitted', 'mark_consumed', 'mark_evaluated')
        patches = []
        for name in names:
            original = getattr(ReceiptStore, name)
            def wrap(instance, *args, _original=original, _name=name, **kwargs):
                calls.append(_name)
                return _original(instance, *args, **kwargs)
            patches.append(patch.object(ReceiptStore, name, wrap))
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        self.run_api()
        self.assertEqual(calls, list(names))

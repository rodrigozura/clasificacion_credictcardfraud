import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from project_tools.final_test.protocol import notebook_digest, protocol_digest


class AuditCompositionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.eid = 'a' * 32
        self.run = self.root / 'artifacts/final_test/runs' / self.eid
        self.run.mkdir(parents=True)
        self.protocol = {'models': [{'config_id': str(i), 'role': 'primary' if i == 0 else 'secondary',
                                     'params': {}, 'selection_evidence': {'id': i}} for i in range(3)],
                         'data': {'counts': {'test': {'rows': 2}}}, 'prediction_rule': 'predict'}
        self.digest = protocol_digest(self.protocol)
        self.source = self.root / 'source.py'
        self.source.write_text('original', encoding='utf-8')
        self.notebook = {'cells': [{'cell_type': 'code', 'source': ['x = 1'], 'outputs': []},
                                   {'cell_type': 'markdown', 'source': 'interpretation'}]}
        self.write(self.root / '06_evaluacion_final_test.ipynb', self.notebook)
        self.manifest = {'evaluation_id': self.eid, 'protocol_sha256': self.digest,
                         'notebook_digest': notebook_digest(self.notebook),
                         'source_sha256': {str(self.source): hashlib.sha256(b'original').hexdigest()},
                         'versions': {'python': 'test'}, 'data_identity': self.protocol['data'],
                         'selected_cv_evidence': {str(i): {'id': i} for i in range(3)},
                         'roles': {str(i): 'primary' if i == 0 else 'secondary' for i in range(3)},
                         'prediction_rule': 'predict'}
        self.result = {'evaluation_id': self.eid, 'protocol_digest': self.digest,
                       'summary': [], 'confusion': [], 'paths': {'predictions': {}, 'results': {}}}
        self.bundle = {'models': {}}
        self.receipt = {'evaluation_id': self.eid, 'test_consumed': True, 'status': 'evaluated',
                        'protocol_digest': self.digest, 'protocol': self.protocol,
                        'predictions': {}, 'results': {}}
        self.write(self.run.parent.parent / 'holdout_receipt.json', self.receipt)
        for name, value in [('protocol.json', self.protocol), ('execution_manifest.json', self.manifest),
                            ('fit_bundle.json', self.bundle), ('result.json', self.result)]:
            self.write(self.run / name, value)

    def write(self, path, value):
        path.write_text(json.dumps(value), encoding='utf-8')

    def invoke(self, prediction_error=None, model_error=None):
        from project_tools.final_test.audit import verify_evaluation
        context = {'sentinel': object()}
        calls = []
        def predictions(*args):
            calls.append(('predictions', args))
            if prediction_error:
                raise prediction_error
            return {'verified_counts': {'test': 2}, 'prediction_sha256': {}}
        def models(*args):
            calls.append(('models', args))
            if model_error:
                raise model_error
            return {'model_count': 3, 'run_count': 3, 'max_scaler_errors': {}, 'model_sha256': {}}
        with patch('project_tools.final_test.audit.resolve_protocol', return_value=self.protocol), \
             patch('project_tools.final_test.audit.load_current_inputs', return_value=context), \
             patch('project_tools.final_test.audit.verify_predictions', side_effect=predictions), \
             patch('project_tools.final_test.audit.verify_models_tracking', side_effect=models):
            output = verify_evaluation(self.root)
        return output, calls, context

    def test_composes_and_returns_json_safe_evidence(self):
        output, calls, context = self.invoke()
        self.assertEqual([c[0] for c in calls], ['predictions', 'models'])
        self.assertEqual(calls[0][1], (self.root, self.protocol, self.result, context))
        self.assertEqual(calls[1][1], (self.root, self.protocol, self.result, self.bundle, context))
        self.assertEqual(output['status'], 'verified')
        self.assertEqual(output['evaluation_id'], self.eid)
        json.dumps(output, allow_nan=False)

    def test_rejects_tampering_before_components(self):
        for kind in ('receipt', 'protocol', 'source', 'notebook'):
            with self.subTest(kind=kind):
                if kind == 'receipt':
                    self.write(self.run.parent.parent / 'holdout_receipt.json', {**self.receipt, 'status': 'consumed'})
                elif kind == 'protocol':
                    self.write(self.run / 'protocol.json', {})
                elif kind == 'source':
                    self.source.write_text('changed', encoding='utf-8')
                else:
                    self.write(self.root / '06_evaluacion_final_test.ipynb', {'cells': [{'cell_type': 'code', 'source': 'changed'}]})
                with self.assertRaises(ValueError):
                    self.invoke()
                self.write(self.run.parent.parent / 'holdout_receipt.json', self.receipt)
                self.write(self.run / 'protocol.json', self.protocol)
                self.source.write_text('original', encoding='utf-8')
                self.write(self.root / '06_evaluacion_final_test.ipynb', self.notebook)

    def test_outputs_and_interpretation_are_mutable(self):
        self.notebook['cells'][0]['outputs'] = [{'text': 'changed'}]
        self.notebook['cells'][1]['source'] = 'changed'
        self.write(self.root / '06_evaluacion_final_test.ipynb', self.notebook)
        self.assertEqual(self.invoke()[0]['status'], 'verified')

    def test_component_errors_propagate(self):
        for kw in ('prediction_error', 'model_error'):
            with self.subTest(component=kw), self.assertRaisesRegex(RuntimeError, 'component failed'):
                self.invoke(**{kw: RuntimeError('component failed')})

    def test_pipeline_methods_are_not_used(self):
        from sklearn.pipeline import Pipeline
        with patch.object(Pipeline, 'fit', side_effect=AssertionError('fit')), \
             patch.object(Pipeline, 'predict', side_effect=AssertionError('predict')), \
             patch.object(Pipeline, 'transform', side_effect=AssertionError('transform')), \
             patch.object(Pipeline, 'predict_proba', side_effect=AssertionError('predict_proba')):
            self.assertEqual(self.invoke()[0]['status'], 'verified')

    def test_completed_receipt_is_accepted(self):
        self.write(self.run.parent.parent / 'holdout_receipt.json', {**self.receipt, 'status': 'completed'})
        self.assertEqual(self.invoke()[0]['status'], 'verified')

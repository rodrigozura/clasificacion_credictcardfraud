import unittest
import hashlib
from unittest.mock import patch

import joblib
from sklearn.preprocessing import StandardScaler

from stage3_comparison.audit import audit_saved_results
from stage3_comparison.audit_models import audit_models
from stage3_comparison.audit_records import audit_records
from stage3_comparison.production import run_stage3
from stage3_comparison.training import BoundedPredictionPipeline
import test_production


class AuditImports(unittest.TestCase):
    def test_auditors_available(self):
        self.assertTrue(callable(audit_saved_results))
        self.assertTrue(callable(audit_models))


class ModelAuditTests(unittest.TestCase):
    setUp = test_production.OrchestrationTests.setUp

    def test_default_validator_replays_all_models_without_writes_or_test_rows(self):
        real_predict = BoundedPredictionPipeline.predict
        calls = []
        reserved = set(self.bundle['indices'].loc[self.bundle['indices'].partition == 'test', 'row_index'])
        def predict(model, x, **kwargs):
            self.assertFalse(set(x.index) & reserved)
            calls.append(tuple(x.index))
            return real_predict(model, x, **kwargs)
        def snapshot():
            return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in self.root.rglob('*') if p.is_file()}
        def default_audit(root, batch_id):
            self.assertFalse((root / 'artifacts/stage3_comparison/latest_comparison.json').exists())
            with patch.object(BoundedPredictionPipeline, 'fit', side_effect=AssertionError('fit')), \
                 patch.object(StandardScaler, 'fit', side_effect=AssertionError('fit')), \
                 patch.object(BoundedPredictionPipeline, 'predict', predict):
                return audit_saved_results(root, batch_id)
        with patch('stage3_comparison.inputs.load_stage3_inputs', return_value=self.bundle), \
             patch('stage3_comparison.audit.load_stage3_inputs', return_value=self.bundle):
            with patch('stage3_comparison.audit.audit_saved_results', side_effect=default_audit):
                manifest = run_stage3(self.root, expected_baseline=0, publish=True)
            self.assertEqual(len(calls), 35)
            before = snapshot()
            with patch.object(BoundedPredictionPipeline, 'fit', side_effect=AssertionError('fit')), \
                 patch.object(StandardScaler, 'fit', side_effect=AssertionError('fit')), \
                 patch.object(BoundedPredictionPipeline, 'predict', predict), \
                 patch('scripts.mlflow_tracking.LocalTracking', side_effect=AssertionError('tracker')):
                result = audit_saved_results(self.root)
                self.assertEqual(result['models']['models'], 35)
                self.assertEqual(len(calls), 70)
                audit_saved_results(self.root, manifest['batch_id'])
            self.assertEqual(len(calls), 105)
            self.assertEqual(before, snapshot())

    def test_tampered_model_is_rejected_after_record_verification(self):
        def validate(root, batch_id):
            context = audit_records(root, batch_id, self.bundle['data'], self.bundle['indices'])
            manifest = context['manifest']
            name = next(iter(manifest['results']))
            path = root / 'artifacts/stage3_comparison/batches' / batch_id / manifest['results'][name]['models'][0]['path']
            original = path.read_bytes()
            try:
                model = joblib.load(path)
                model.named_steps['scaler'].mean_[0] += 10
                joblib.dump(model, path)
                with self.assertRaisesRegex(ValueError, 'Scaler mean'):
                    audit_models(context, self.bundle['data'], self.bundle['indices'])
                path.write_bytes(original)
                model = joblib.load(path)
                model.named_steps['classifier'].max_depth = 999
                joblib.dump(model, path)
                with self.assertRaisesRegex(ValueError, 'parameters'):
                    audit_models(context, self.bundle['data'], self.bundle['indices'])
                path.write_bytes(original)
                real_predict = BoundedPredictionPipeline.predict
                def wrong_prediction(model, x, **kwargs):
                    return 1 - real_predict(model, x, **kwargs)
                with patch.object(BoundedPredictionPipeline, 'predict', wrong_prediction):
                    with self.assertRaisesRegex(ValueError, 'predictions'):
                        audit_models(context, self.bundle['data'], self.bundle['indices'])
            finally:
                path.write_bytes(original)
        test_production.OrchestrationTests.invoke(self, validate)

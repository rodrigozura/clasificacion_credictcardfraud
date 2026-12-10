import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from project_tools.final_test.api import _csv, _write_atomic
from project_tools.final_test.audit_models import verify_models_tracking
from project_tools.final_test.audit_predictions import verify_predictions
from project_tools.final_test.fitting import _sha, fit_models
from project_tools.final_test.receipt import ReceiptStore
from project_tools.final_test.scoring import evaluate_models
from project_tools.tests.final_test_fixtures import synthetic_protocol
from project_tools.tests import test_final_test_fitting as fixtures


class RealSyntheticIntegrationTests(unittest.TestCase):
    def test_real_pipeline_tracking_and_read_only_audits(self):
        if 'FINAL_TEST_SYNTHETIC_ROOT' not in os.environ:
            with tempfile.TemporaryDirectory() as root:
                env = {**os.environ, 'FINAL_TEST_SYNTHETIC_ROOT': root}
                subprocess.run([sys.executable, '-m', 'unittest',
                                'project_tools.tests.test_final_test_integration.RealSyntheticIntegrationTests.test_real_pipeline_tracking_and_read_only_audits'],
                               env=env, check=True)
            return
        self.root = Path(os.environ['FINAL_TEST_SYNTHETIC_ROOT'])
        self.out = self.root / 'artifacts/final_test/runs' / ('a' * 32)
        self.out.mkdir(parents=True)
        self.protocol = synthetic_protocol(fixtures.ROOT)
        self.context = {'root': self.root,
                        'configurations': json.loads((fixtures.ROOT / 'configs/training.json').read_text()),
                        'provenance': {'source': self.protocol['data']['source_sha256'],
                                       'index': self.protocol['data']['split_index_sha256']}}
        features = self.protocol['data']['features']
        rng = np.random.default_rng(42)
        self.data = pd.DataFrame(rng.normal(size=(30, 30)), columns=features)
        self.data['Class'] = [i % 2 for i in range(30)]
        self.indices = pd.DataFrame({'row_index': range(30), 'partition': ['development'] * 20 + ['test'] * 10})
        self.context.update(data=self.data, indices=self.indices)
        self.protocol['data']['counts'] = {'development': {'rows': 20, 'frauds': 10}, 'test': {'rows': 10, 'frauds': 5}}
        eid, nonce = self.out.name, 'owner'
        receipt = ReceiptStore(self.root)
        receipt.claim(self.protocol, eid, nonce)
        bundle = fit_models(self.context, self.protocol, self.out)
        _write_atomic(self.out / 'fit_bundle.json', bundle)
        bundle = json.loads((self.out / 'fit_bundle.json').read_text(encoding='utf-8'))
        receipt.mark_fitted(self.protocol, eid, nonce, {k: v['model_path'] for k, v in bundle['models'].items()})
        receipt.mark_consumed(self.protocol, eid, nonce)
        calls = []
        predict = Pipeline.predict

        def counted(pipeline, x, **kwargs):
            calls.append(len(x))
            return predict(pipeline, x, **kwargs)

        with patch.object(Pipeline, 'predict', counted):
            result = evaluate_models(self.context, self.protocol, bundle, self.out, receipt, eid, nonce)
        self.assertEqual(calls, [10, 10, 10])
        _csv(self.out / 'summary.csv', result['summary'])
        _csv(self.out / 'confusion.csv', result['confusion'])
        db = self.out / 'mlflow/mlflow.db'
        before = _sha(db)
        with patch.object(Pipeline, 'fit', side_effect=AssertionError), \
             patch.object(Pipeline, 'predict', side_effect=AssertionError), \
             patch.object(Pipeline, 'predict_proba', side_effect=AssertionError), \
             patch.object(StandardScaler, 'transform', side_effect=AssertionError):
            for _ in range(2):
                self.assertEqual(len(verify_predictions(self.root, self.protocol, result, self.context)['metrics']), 3)
                audit = verify_models_tracking(self.root, self.protocol, result, bundle, self.context)
                self.assertEqual((audit['model_count'], audit['run_count']), (3, 3))
        self.assertEqual(before, _sha(db))

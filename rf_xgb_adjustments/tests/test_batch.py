import json
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from rf_xgb_adjustments.configurations import resolve_configurations
from rf_xgb_adjustments.tests.test_tracking import fixture
from rf_xgb_adjustments.training import fit_development_folds
from scripts.mlflow_tracking import LocalTracking

ROOT = Path(__file__).resolve().parents[2]


class BatchTests(unittest.TestCase):
    def test_six_configurations_audit_and_publication_guard(self):
        from rf_xgb_adjustments.production import run_adjustments, audit_saved_results, publish_latest
        data, indices, _ = fixture()
        source = json.loads((ROOT / 'configs/training.json').read_text(encoding='utf-8'))
        source['random_forest_001']['params']['n_estimators'] = 2
        source['xgboost_001']['params']['n_estimators'] = 2
        configs = resolve_configurations(source)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        references = {}
        for family, name in [('random_forest_001', 'rf_original_001'), ('xgboost_001', 'xgb_original_001')]:
            path = root / (family + '.csv')
            fit_development_folds(data, indices, configs[name])['oof'].to_csv(path, index=False)
            references[family] = str(path)
        tracker = LocalTracking(root / 'tracker')
        self.addCleanup(tracker.client._tracking_client.store.engine.dispose)
        bundle = {'data': data, 'indices': indices, 'configurations': configs, 'references': references,
                  'provenance': {}, 'source_snapshot': {}, 'reference_runs': {}, 'versions': {},
                  'source_batch_id': 'b' * 32}
        manifest = run_adjustments(bundle, output_root=root / 'output', tracker=tracker)
        self.assertEqual(manifest['source_batch_id'], bundle['source_batch_id'])
        self.assertEqual(json.loads((Path(manifest['batch_dir']) / 'metadata.json').read_text())['source_batch_id'], bundle['source_batch_id'])
        for run in tracker.client.search_runs([tracker.experiment_id]):
            self.assertEqual(run.data.tags['source_batch_id'], bundle['source_batch_id'])
        with self.assertRaises(ValueError):
            audit_saved_results(dict(bundle, source_batch_id='c' * 32), manifest, tracker.client)
        self.assertEqual(len(manifest['run_ids']), 6)
        self.assertEqual(sum(len(item['children']) for item in manifest['run_ids'].values()), 30)
        self.assertEqual(len(list(Path(manifest['batch_dir']).glob('*/fold_*/pipeline.pkl'))), 30)
        with patch('sklearn.pipeline.Pipeline.fit', side_effect=AssertionError('audit fitted')):
            audit_saved_results(bundle, manifest, tracker.client)
        pointer = root / 'output/latest_comparison.json'
        publish_latest(bundle, manifest, tracker.client, pointer)
        original = pointer.read_bytes()
        bad = dict(manifest)
        bad['run_ids'] = dict(manifest['run_ids'])
        bad['run_ids']['rf_original_001'] = {'parent': 'missing', 'children': []}
        with self.assertRaises(Exception):
            publish_latest(bundle, bad, tracker.client, pointer)
        self.assertEqual(pointer.read_bytes(), original)
        ref = Path(references['random_forest_001'])
        modified = pd.read_csv(ref)
        modified.loc[0, 'y_pred'] = 1 - modified.loc[0, 'y_pred']
        modified.to_csv(ref, index=False)
        with self.assertRaises(ValueError):
            audit_saved_results(bundle, manifest, tracker.client)


if __name__ == '__main__':
    unittest.main()

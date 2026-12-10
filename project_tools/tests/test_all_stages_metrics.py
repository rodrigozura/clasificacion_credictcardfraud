"""Synthetic CSV evidence; no estimator fitting or model loading."""
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from project_tools.all_stages.audit_metrics import validate_metrics
from rf_xgb_adjustments.production import resolve_configurations
from rf_xgb_adjustments.training import score_predictions, summarize_folds
from stage3_comparison.registry import resolve_configurations as resolve_stage3


PROJECT = Path(__file__).resolve().parents[2]


class MetricEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='metric evidence ')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.configs = json.loads((PROJECT / 'configs/training.json').read_text(encoding='utf-8'))
        self.data = pd.DataFrame({**{f'feature_{i}': range(11) for i in range(30)},
                                  'Class': [0, 1] * 5 + [1]})
        self.indices = pd.DataFrame({'row_index': range(11),
                                     'partition': ['development'] * 10 + ['test'],
                                     'validation_fold': [i // 2 for i in range(10)] + [-1]})

    def fixture(self, stage):
        configs = {'001': self.configs, '002': resolve_configurations(self.configs),
                   '003': resolve_stage3(PROJECT)}[stage]
        batch = self.root / stage
        batch.mkdir(exist_ok=True)
        comparison = []
        oof = pd.DataFrame({'row_index': range(10), 'fold': [i // 2 for i in range(10)],
                            'y_true': [0, 1] * 5, 'y_pred': [0, 1, 0, 0, 1, 1, 0, 1, 0, 0]})
        for name, config in configs.items():
            folds = []
            for fold in range(5):
                part = oof[oof.fold == fold]
                score = score_predictions(part.y_true, part.y_pred)
                folds.append({'fold': fold, 'train_rows': 8, 'validation_rows': 2,
                              'train_frauds': 4, 'validation_frauds': 1, 'scaler_samples': 8, **score})
                model = batch / name / f'fold_{fold}' / 'pipeline.pkl'
                model.parent.mkdir(parents=True, exist_ok=True)
                model.write_bytes(b'not a model; never load')
            oof.to_csv(batch / f'{name}_oof.csv', index=False)
            pd.DataFrame(folds).to_csv(batch / f'{name}_folds.csv', index=False)
            comparison.append({'config_id': name, 'algorithm': config['algorithm'], **summarize_folds(folds)})
        pd.DataFrame(comparison).to_csv(batch / 'comparison.csv', index=False)
        context = {'data': self.data, 'indices': self.indices, 'configurations': self.configs}
        return {'stage': stage, 'batch_id': stage, 'batch_dir': batch,
                'comparison_path': batch / 'comparison.csv', 'context': context,
                'bundle': {'configurations': configs}, 'manifest': {'configurations': configs},
                'display_config_ids': ({n: n.removesuffix('_001') + '_002' for n in configs}
                                       if stage == '002' else {})}

    def test_three_stage_metrics_and_model_paths(self):
        counts = []
        for stage in ('001', '002', '003'):
            result = validate_metrics(self.fixture(stage))
            counts.append(len(result['rows']))
            self.assertEqual(sum(len(x['models']) for x in result['configurations'].values()),
                             len(result['rows']) * 5)
            row = result['rows'][0]
            self.assertEqual(row['Stage'], stage)
            self.assertAlmostEqual(row['F1'], 8 / 15)
            if stage == '002':
                self.assertTrue(row['DisplayConfigID'].endswith('_002'))
                self.assertTrue(row['CanonicalConfigID'].endswith('_001'))
        self.assertEqual(counts, [9, 6, 7])

    def test_rejects_mutated_evidence(self):
        for mutation in ('metric', 'test_row', 'duplicate', 'fold', 'truth', 'nonbinary',
                         'summary', 'model', 'matrix', 'flag', 'count'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                self.root = Path(directory)
                result = self.fixture('001')
                batch = result['batch_dir']
                name = next(iter(self.configs))
                oof = batch / f'{name}_oof.csv'
                folds = batch / f'{name}_folds.csv'
                if mutation in ('test_row', 'duplicate', 'fold', 'truth', 'nonbinary'):
                    frame = pd.read_csv(oof)
                    if mutation == 'test_row':
                        frame.loc[0, 'row_index'] = 10
                    elif mutation == 'duplicate':
                        frame.loc[0, 'row_index'] = frame.loc[1, 'row_index']
                    elif mutation == 'fold':
                        frame.loc[0, 'fold'] = 1
                    elif mutation == 'truth':
                        frame.loc[0, 'y_true'] = 1
                    else:
                        frame.loc[0, 'y_pred'] = 2
                    frame.to_csv(oof, index=False)
                elif mutation in ('metric', 'matrix', 'flag', 'count'):
                    frame = pd.read_csv(folds)
                    if mutation == 'metric':
                        frame.loc[0, 'recall'] = 0.123
                    elif mutation == 'matrix':
                        frame.loc[0, 'confusion_matrix'] = '[[0, 0], [0, 0]]'
                    elif mutation == 'flag':
                        frame.loc[0, 'precision_undefined'] = True
                    else:
                        frame.loc[0, 'scaler_samples'] = 9
                    frame.to_csv(folds, index=False)
                elif mutation == 'summary':
                    frame = pd.read_csv(result['comparison_path'])
                    frame.loc[0, 'cv_f1_std'] = 0.123
                    frame.to_csv(result['comparison_path'], index=False)
                else:
                    (batch / name / 'fold_0/pipeline.pkl').unlink()
                with self.assertRaises(ValueError):
                    validate_metrics(result)

"""Synthetic final-test protocol built solely from published configuration."""
import json
from pathlib import Path

from rf_xgb_adjustments.configurations import resolve_configurations as adjustments
from stage3_comparison.registry import resolve_configurations as stage3


def synthetic_protocol(root):
    root = Path(root)
    original = json.loads((root / 'configs/training.json').read_text(encoding='utf-8'))
    registries = [adjustments(original), stage3(root), stage3(root)]
    identifiers = ['xgb_300_lr005_depth4_001', 'rf_depth20_003', 'knn_k3_003']
    models = []
    for i, (identifier, registry) in enumerate(zip(identifiers, registries)):
        config = registry[identifier]
        models.append({'role': 'primary' if i == 0 else 'secondary', 'config_id': identifier,
                       'algorithm': config['algorithm'], 'params': dict(config['params']),
                       'selection_evidence': {'batch_id': str(i + 1) * 32,
                                              'parent_id': str(i + 4) * 32,
                                              'csv_sha256': str(i + 7) * 64,
                                              'cv_mean': {'accuracy': 0.9, 'precision': 0.8,
                                                          'recall': 0.7, 'f1': 0.75}}})
    return {'models': models,
            'data': {'features': ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount'],
                     'target': 'Class', 'scaler': {'name': 'StandardScaler', 'with_mean': True, 'with_std': True},
                     'source_sha256': 'a' * 64, 'split_index_sha256': 'b' * 64,
                     'counts': {'development': {'rows': 227845, 'frauds': 393},
                                'test': {'rows': 56962, 'frauds': 99}}},
            'prediction_rule': 'existing pipeline.predict; no threshold tuning',
            'fit_rule': 'fit all three on full development before test prediction',
            'metrics': {'positive_class': 1, 'names': ['precision', 'recall', 'f1', 'accuracy'],
                        'confusion_labels': [0, 1]}}

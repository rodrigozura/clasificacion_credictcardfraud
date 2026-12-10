"""Resolve the fixed final-test definition without loading data or estimators."""
import csv
import hashlib
import json
from pathlib import Path

from rf_xgb_adjustments.configurations import resolve_configurations as resolve_adjustments
from stage3_comparison.registry import resolve_configurations as resolve_stage3


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def protocol_digest(definition):
    return _sha(json.dumps(definition, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8'))


def notebook_digest(notebook):
    cells = []
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code' or 'predeclared_protocol' in cell.get('metadata', {}).get('tags', []):
            source = cell['source']
            cells.append({'cell_type': cell['cell_type'], 'source': ''.join(source) if isinstance(source, list) else source})
    return protocol_digest(cells)


def resolve_protocol(root):
    root = Path(root)
    def load(path):
        return json.loads((root / path).read_text(encoding='utf-8'))

    original = load('configs/training.json')
    variants = load('rf_xgb_adjustments/configurations.json')
    adjustment = resolve_adjustments(original, variants)
    stage3 = resolve_stage3(root)
    prep = load('artifacts/preparation/preparation_manifest.json')
    split = load('artifacts/splits/academic_manifest.json')
    if (prep['source_sha256'] != split['source_sha256'] or
            prep['split_index_sha256'] != split['index_sha256'] or
            prep['features'] != ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount'] or prep['target'] != 'Class'):
        raise ValueError('Preparation and split definitions do not agree')
    counts = {name: {key: split['outer'][name][key] for key in ('rows', 'frauds')} for name in ('development', 'test')}
    if counts != {'development': {'rows': 227845, 'frauds': 393}, 'test': {'rows': 56962, 'frauds': 99}}:
        raise ValueError('Unexpected split counts')

    specs = [
        ('primary', 'xgb_300_lr005_depth4_001', 'rf_xgb_adjustments', 'b78542cd6a424e7480d9bd536c6bbed0', '06da85f33644486b97d899fe051d7fde', adjustment),
        ('secondary', 'rf_depth20_003', 'stage3_comparison', 'b86784ff6af0415d92cc13deea7825a2', 'e6f8c33ace5841d2ab21a5462d2c3d43', stage3),
        ('secondary', 'knn_k3_003', 'stage3_comparison', 'b86784ff6af0415d92cc13deea7825a2', '9fe07ef4632e464394e635615ef6590b', stage3),
    ]
    models = []
    for role, config_id, group, batch, parent, registry in specs:
        path = Path('artifacts') / group / 'batches' / batch
        manifest = load(path / 'manifest.json')
        config = registry[config_id]
        if manifest['batch_id'] != batch or manifest['run_ids'][config_id]['parent'] != parent or manifest['configurations'][config_id] != config:
            raise ValueError(f'Historical configuration mismatch: {config_id}')
        csv_bytes = (root / path / 'comparison.csv').read_bytes()
        if group == 'rf_xgb_adjustments' and _sha(csv_bytes) != '3df0e98bc625684266966fa7d510172d9659dad5c6eb039ec5a3360c6c3c9f12':
            raise ValueError('Historical adjustment comparison changed')
        rows = [r for r in csv.DictReader(csv_bytes.decode('utf-8-sig').splitlines()) if r['config_id'] == config_id]
        if len(rows) != 1 or rows[0]['algorithm'] != config['algorithm']:
            raise ValueError(f'Comparison evidence mismatch: {config_id}')
        means = {metric: float(rows[0]['cv_' + metric + '_mean']) for metric in ('accuracy', 'precision', 'recall', 'f1')}
        if group == 'stage3_comparison' and any(means[k] != manifest['results'][config_id]['summary']['cv_' + k + '_mean'] for k in means):
            raise ValueError(f'Comparison metrics mismatch: {config_id}')
        models.append({'role': role, 'config_id': config_id, 'algorithm': config['algorithm'], 'params': config['params'],
                       'selection_evidence': {'batch_id': batch, 'parent_id': parent, 'cv_mean': means, 'csv_sha256': _sha(csv_bytes)}})
    expected = [{'n_estimators': 300, 'learning_rate': 0.05, 'max_depth': 4, 'random_state': 42},
                {'n_estimators': 100, 'max_depth': 20, 'random_state': 42},
                {'n_neighbors': 3, 'weights': 'uniform', 'p': 2}]
    if any(any(model['params'].get(k) != v for k, v in rules.items()) for model, rules in zip(models, expected)):
        raise ValueError('Fixed model parameters changed')
    return {'models': models, 'data': {'features': prep['features'], 'target': prep['target'], 'scaler': prep['scaler'],
             'source_sha256': prep['source_sha256'], 'split_index_sha256': prep['split_index_sha256'], 'counts': counts},
            'prediction_rule': 'existing pipeline.predict; no threshold tuning',
            'fit_rule': 'fit all three on full development before test prediction',
            'metrics': {'positive_class': 1, 'names': ['precision', 'recall', 'f1', 'accuracy'], 'confusion_labels': [0, 1]}}

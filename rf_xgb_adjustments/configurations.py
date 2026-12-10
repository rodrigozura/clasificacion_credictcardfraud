"""Resolve the six predeclared variants without mutating their sources."""
import copy
import json
from pathlib import Path


PREDECLARED = {
    'rf_original_001': ('random_forest_001', {}),
    'rf_300_001': ('random_forest_001', {'n_estimators': 300}),
    'rf_300_depth20_leaf2_001': ('random_forest_001', {'n_estimators': 300, 'max_depth': 20, 'min_samples_leaf': 2}),
    'xgb_original_001': ('xgboost_001', {}),
    'xgb_300_lr005_001': ('xgboost_001', {'n_estimators': 300, 'learning_rate': 0.05}),
    'xgb_300_lr005_depth4_001': ('xgboost_001', {'n_estimators': 300, 'learning_rate': 0.05, 'max_depth': 4}),
}


def resolve_configurations(original, variants=None):
    if variants is None:
        variants = json.loads(Path(__file__).with_suffix('.json').read_text(encoding='utf-8'))
    expected = {name: {'source_config_id': source, 'overrides': changes}
                for name, (source, changes) in PREDECLARED.items()}
    if variants != expected:
        raise ValueError('Adjustment configurations do not match the predeclared variants')
    resolved = {}
    for name, variant in variants.items():
        source = variant['source_config_id']
        spec = copy.deepcopy(original[source])
        if spec['algorithm'] != ('random_forest' if source == 'random_forest_001' else 'xgboost'):
            raise ValueError(f'Unexpected source algorithm: {source}')
        if not set(variant['overrides']).issubset(spec['params']):
            raise ValueError(f'Unknown override in {name}')
        spec['params'].update(copy.deepcopy(variant['overrides']))
        resolved[name] = {**spec, **copy.deepcopy(variant)}
    return resolved

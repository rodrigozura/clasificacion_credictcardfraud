"""Fixed, declarative Stage 3 variants resolved against historical inputs."""

import hashlib
import json
from pathlib import Path
from types import MappingProxyType


# Values are immutable tuples: reference identifier, parameter, replacement.
DECLARATIONS = MappingProxyType({
    'rf_depth20_003': ('random_forest_001', 'max_depth', 20),
    'rf_leaf2_003': ('random_forest_001', 'min_samples_leaf', 2),
    'knn_k3_003': ('knn_001', 'n_neighbors', 3),
    'knn_distance_003': ('knn_001', 'weights', 'distance'),
    'logistic_c01_003': ('logistic_001', 'C', 0.1),
    'tree_depth10_003': ('tree_001', 'max_depth', 10),
    'xgb_300_lr005_depth2_003': ('xgb_300_lr005_001', 'max_depth', 2),
})


def resolve_configurations(root):
    """Return independent resolved configurations, with input byte hashes."""
    root = Path(root)
    original_bytes = (root / 'configs' / 'training.json').read_bytes()
    adjustments_bytes = (root / 'rf_xgb_adjustments' / 'configurations.json').read_bytes()
    original = json.loads(original_bytes)
    adjustments = json.loads(adjustments_bytes)
    hashes = {'training_sha256': hashlib.sha256(original_bytes).hexdigest(),
              'adjustments_sha256': hashlib.sha256(adjustments_bytes).hexdigest()}
    result = {}
    for name, (reference, parameter, value) in DECLARATIONS.items():
        if reference in adjustments:
            adjustment = adjustments[reference]
            source = adjustment['source_config_id']
            config = original[source]
            params = dict(config['params'])
            if not set(adjustment['overrides']).issubset(params):
                raise ValueError('Adjustment contains an unrelated parameter')
            params.update(adjustment['overrides'])
        else:
            source = reference
            config = original[source]
            params = dict(config['params'])
        if parameter not in params or params[parameter] == value:
            raise ValueError(f'Invalid Stage 3 change for {name}')
        params[parameter] = value
        result[name] = {'algorithm': config['algorithm'], 'params': params,
                        'reference': reference, 'source': source,
                        'source_hashes': dict(hashes)}
    return result

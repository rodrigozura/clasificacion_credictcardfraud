"""Deterministic ranking of already verified development-CV records.

This module does not verify evidence or authorize access to the holdout set.
Callers must independently authenticate records and freeze their provenance.
"""

import json
import math


def rank_configurations(records):
    """Return finite, unique configurations ordered by descending F1 and ID."""
    groups = {}
    for record in records:
        identifier = record['config_id']
        algorithm = record['algorithm']
        params = record['params']
        if not isinstance(identifier, str) or not identifier or not isinstance(algorithm, str) or not algorithm:
            raise ValueError('Configuration ID and algorithm must be nonempty strings')
        if not isinstance(params, dict):
            raise ValueError('Configuration parameters must be a dictionary')
        try:
            canonical = json.dumps(params, sort_keys=True, separators=(',', ':'),
                                   ensure_ascii=False, allow_nan=False)
            score = float(record['cv_f1_mean'])
        except (TypeError, ValueError) as exc:
            raise ValueError('Invalid configuration parameters or F1 score') from exc
        if not math.isfinite(score):
            continue
        key = (algorithm, canonical)
        previous = groups.get(key)
        if previous is None or (-score, identifier) < (-previous[0], previous[1]):
            groups[key] = (score, identifier, record)
    ranked = sorted(groups.values(), key=lambda item: (-item[0], item[1]))
    if len(ranked) < 3:
        raise ValueError('At least three unique configurations with finite CV F1 are required')
    return [item[2] for item in ranked]

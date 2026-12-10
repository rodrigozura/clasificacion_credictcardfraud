"""Emit live configuration boundaries, not audit or publication evidence."""
from contextlib import contextmanager


@contextmanager
def configuration(callback, config_id, algorithm, index, total):
    base = {'config_id': config_id, 'algorithm': algorithm, 'total': total}
    if callback is not None:
        callback({**base, 'event': 'configuration_started', 'completed': index - 1})
    try:
        yield
    except BaseException:
        if callback is not None:
            callback({**base, 'event': 'configuration_failed', 'completed': index - 1})
        raise
    else:
        if callback is not None:
            callback({**base, 'event': 'configuration_completed', 'completed': index})

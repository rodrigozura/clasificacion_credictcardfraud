"""Path and private tracking boundaries for a manual full invocation."""

import re
from pathlib import Path


_ID = re.compile(r'[0-9a-f]{32}\Z')
_STAGES = frozenset(('001', '002', '003'))


class InvocationPaths:
    """Resolve owned paths without creating directories or tracking clients."""

    def __init__(self, full_pipeline_root, invocation_id):
        if not isinstance(invocation_id, str) or not _ID.fullmatch(invocation_id):
            raise ValueError('Invalid invocation ID')
        self.full_pipeline_root = Path(full_pipeline_root).resolve()
        self.invocation_id = invocation_id
        self.root = (self.full_pipeline_root / invocation_id).resolve()
        if self.root.parent != self.full_pipeline_root:
            raise ValueError('Invocation root escapes its parent')

    def stage_root(self, stage):
        if stage not in _STAGES:
            raise ValueError('Invalid stage')
        result = (self.root / f'stage{stage}').resolve()
        if result.parent != self.root:
            raise ValueError('Stage root escapes invocation')
        return result

    def validate_batch(self, stage, batch_id, batch_dir):
        if not isinstance(batch_id, str) or not _ID.fullmatch(batch_id):
            raise ValueError('Invalid batch ID')
        batches = (self.stage_root(stage) / 'batches').resolve()
        if batches.parent != self.stage_root(stage):
            raise ValueError('Batch root escapes stage')
        batch = Path(batch_dir).resolve()
        if batch != batches / batch_id:
            raise ValueError('Batch is not owned by this stage')
        return batch

    def validate_tracker(self, tracker):
        root = (self.stage_root('001') / 'mlflow').resolve()
        if root.parent != self.stage_root('001'):
            raise ValueError('Tracking root escapes invocation')
        expected_uri = 'sqlite:///' + (root / 'mlflow.db').as_posix()
        if (getattr(tracker, 'uri', None) != expected_uri or
                Path(getattr(tracker, 'artifact_root', '')).resolve() != root / 'artifacts'):
            raise ValueError('Tracker is not the invocation private store')

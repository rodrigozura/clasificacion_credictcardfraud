"""One-shot holdout ownership; completion is reserved for the supervising guard."""
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from project_tools.final_test.protocol import protocol_digest


class ReceiptStore:
    def __init__(self, root):
        self.path = Path(root) / 'artifacts' / 'final_test' / 'holdout_receipt.json'

    @staticmethod
    def _identity(protocol):
        try:
            models = protocol['models']
            ids = [m['config_id'] for m in models]
            if (len(ids) != 3 or len(set(ids)) != 3 or
                    [m['role'] for m in models].count('primary') != 1 or
                    [m['role'] for m in models].count('secondary') != 2 or
                    not all(isinstance(m['params'], dict) for m in models) or
                    not all(isinstance(v, str) and v for v in ids) or
                    not all(re.fullmatch(r'[0-9a-f]{64}', protocol['data'][k]) for k in ('source_sha256', 'split_index_sha256')) or
                    not isinstance(protocol['prediction_rule'], str) or not protocol['prediction_rule']):
                raise ValueError
            return {'protocol_digest': protocol_digest(protocol), 'protocol': protocol}
        except (KeyError, TypeError, ValueError):
            raise ValueError('Invalid protocol; human review required') from None

    @staticmethod
    def _owner(evaluation_id, owner_nonce):
        if not isinstance(evaluation_id, str) or not re.fullmatch(r'[0-9a-f]{32}', evaluation_id) or not isinstance(owner_nonce, str) or not owner_nonce:
            raise ValueError('Invalid evaluation identity; human review required')

    def read(self):
        try:
            with self.path.open(encoding='utf-8') as handle:
                value = json.load(handle)
            if not isinstance(value, dict):
                raise ValueError
            return value
        except FileNotFoundError:
            return None
        except (ValueError, UnicodeError, OSError):
            raise ValueError('Malformed receipt; human review required') from None

    def claim(self, protocol, evaluation_id, owner_nonce):
        identity = self._identity(protocol)
        self._owner(evaluation_id, owner_nonce)
        now = datetime.now(timezone.utc).isoformat()
        receipt = {**identity, 'evaluation_id': evaluation_id, 'owner_nonce': owner_nonce,
                   'status': 'claimed', 'test_consumed': False, 'created_at': now, 'updated_at': now}
        encoded = json.dumps(receipt, sort_keys=True, allow_nan=False)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self.path.open('x', encoding='utf-8') as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
        except FileExistsError:
            raise ValueError('Receipt already exists; human review or read completed results') from None
        return receipt

    def _validate(self, protocol, evaluation_id=None, owner_nonce=None):
        identity = self._identity(protocol)
        receipt = self.read()
        if not receipt or any(receipt.get(k) != v for k, v in identity.items()):
            raise ValueError('Missing or incompatible receipt; human review required')
        try:
            self._owner(receipt['evaluation_id'], receipt['owner_nonce'])
            if (not isinstance(receipt['test_consumed'], bool) or not isinstance(receipt['created_at'], str) or
                    not isinstance(receipt['updated_at'], str) or receipt['status'] not in
                    ('claimed', 'fitted', 'consumed', 'evaluated', 'completed', 'failed_before_test', 'failed_after_test')):
                raise ValueError
            status = receipt['status']
            if receipt['test_consumed'] != (status in ('consumed', 'evaluated', 'completed', 'failed_after_test')):
                raise ValueError
            if status in ('fitted', 'consumed', 'evaluated', 'completed'):
                self._paths(receipt['models'], receipt)
            if status in ('evaluated', 'completed'):
                self._paths(receipt['predictions'], receipt)
                self._paths(receipt['results'], receipt)
            if status == 'completed':
                self._paths(receipt['notebook_evidence'], receipt, False)
                self._paths(receipt['audit_evidence'], receipt, False)
        except (KeyError, TypeError, ValueError):
            raise ValueError('Malformed receipt; human review required') from None
        if evaluation_id is not None and (receipt['evaluation_id'], receipt['owner_nonce']) != (evaluation_id, owner_nonce):
            raise ValueError('Receipt owner mismatch; human review required')
        return receipt

    @staticmethod
    def _paths(paths, receipt, model_map=True):
        ids = {m['config_id'] for m in receipt['protocol']['models']}
        if model_map and (not isinstance(paths, dict) or set(paths) != ids):
            raise ValueError('Expected paths for exactly three declared models')
        values = paths.values() if model_map else [paths]
        prefix = ('artifacts', 'final_test', 'runs', receipt['evaluation_id'])
        for value in values:
            if not isinstance(value, str) or '\\' in value or ':' in value:
                raise ValueError('Invalid owned artifact path')
            path = PurePosixPath(value)
            if path.is_absolute() or path.parts[:4] != prefix or len(path.parts) < 5 or '..' in path.parts:
                raise ValueError('Invalid owned artifact path')

    def _transition(self, protocol, evaluation_id, owner_nonce, expected, status, **fields):
        self._owner(evaluation_id, owner_nonce)
        receipt = self._validate(protocol, evaluation_id, owner_nonce)
        if receipt['status'] not in expected or receipt['test_consumed'] != (receipt['status'] in ('consumed', 'evaluated')):
            raise ValueError('Invalid receipt transition; human review required')
        for key in ('models', 'predictions', 'results'):
            if key in fields:
                self._paths(fields[key], receipt)
        for key in ('notebook_evidence', 'audit_evidence'):
            if key in fields:
                self._paths(fields[key], receipt, False)
        receipt.update(fields, status=status, updated_at=datetime.now(timezone.utc).isoformat())
        encoded = json.dumps(receipt, sort_keys=True, allow_nan=False)
        name = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent, delete=False) as handle:
                name = handle.name
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(name, self.path)
        finally:
            if name and os.path.exists(name):
                os.unlink(name)
        return receipt

    def mark_fitted(self, protocol, evaluation_id, owner_nonce, models):
        return self._transition(protocol, evaluation_id, owner_nonce, ('claimed',), 'fitted', models=models)

    def mark_consumed(self, protocol, evaluation_id, owner_nonce):
        return self._transition(protocol, evaluation_id, owner_nonce, ('fitted',), 'consumed', test_consumed=True)

    def mark_evaluated(self, protocol, evaluation_id, owner_nonce, predictions, results):
        return self._transition(protocol, evaluation_id, owner_nonce, ('consumed',), 'evaluated', predictions=predictions, results=results)

    def complete_by_guard(self, protocol, evaluation_id, owner_nonce, notebook_evidence, audit_evidence):
        """Call only after the parent verifies clean notebook execution and read-only audit."""
        return self._transition(protocol, evaluation_id, owner_nonce, ('evaluated',), 'completed', notebook_evidence=notebook_evidence, audit_evidence=audit_evidence)

    def fail(self, protocol, evaluation_id, owner_nonce):
        receipt = self._validate(protocol, evaluation_id, owner_nonce)
        status = 'failed_after_test' if receipt['test_consumed'] else 'failed_before_test'
        return self._transition(protocol, evaluation_id, owner_nonce, ('claimed', 'fitted', 'consumed', 'evaluated'), status)

    def load_completed(self, protocol):
        receipt = self._validate(protocol)
        if receipt['status'] != 'completed' or not receipt['test_consumed']:
            raise ValueError('Receipt not completed; human review required')
        try:
            for key in ('models', 'predictions', 'results'):
                self._paths(receipt[key], receipt)
            for key in ('notebook_evidence', 'audit_evidence'):
                self._paths(receipt[key], receipt, False)
        except (KeyError, TypeError, ValueError):
            raise ValueError('Malformed completed receipt; human review required') from None
        return receipt

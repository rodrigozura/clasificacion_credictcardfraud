import hashlib
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from project_tools.final_test.receipt import ReceiptStore


PROTOCOL = {'data': {'source_sha256': 'a' * 64, 'split_index_sha256': 'b' * 64},
            'models': [{'config_id': str(i), 'role': 'primary' if i == 0 else 'secondary', 'params': {}} for i in range(3)],
            'prediction_rule': 'predict'}
EID = 'a' * 32
OWNER = 'owner'


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = ReceiptStore(self.root)
        self.paths = {str(i): f'artifacts/final_test/runs/{EID}/{i}.json' for i in range(3)}

    def claim(self):
        return self.store.claim(PROTOCOL, EID, OWNER)

    def digest(self):
        return hashlib.sha256(self.store.path.read_bytes()).hexdigest()

    def test_missing_read_is_pure(self):
        self.assertIsNone(self.store.read())
        self.assertFalse((self.root / 'artifacts').exists())

    def test_transitions_and_completed_read(self):
        self.claim()
        self.store.mark_fitted(PROTOCOL, EID, OWNER, self.paths)
        self.store.mark_consumed(PROTOCOL, EID, OWNER)
        self.store.mark_evaluated(PROTOCOL, EID, OWNER, self.paths, self.paths)
        self.store.complete_by_guard(PROTOCOL, EID, OWNER, self.paths['0'], self.paths['1'])
        self.assertEqual(self.store.load_completed(PROTOCOL)['results'], self.paths)
        with self.assertRaises(ValueError):
            self.claim()

    def test_two_claims_and_wrong_owner(self):
        def attempt(_):
            try:
                self.claim()
                return True
            except ValueError:
                return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sorted(pool.map(attempt, range(2))), [False, True])
        before = self.digest()
        with self.assertRaises(ValueError):
            self.store.mark_fitted(PROTOCOL, EID, 'wrong', self.paths)
        self.assertEqual(before, self.digest())

    def test_invalid_transitions_and_identity_do_not_write(self):
        self.claim()
        before = self.digest()
        for action in (lambda: self.store.mark_consumed(PROTOCOL, EID, OWNER),
                       lambda: self.store.load_completed(PROTOCOL),
                       lambda: self.store.mark_fitted({**PROTOCOL, 'prediction_rule': 'changed'}, EID, OWNER, self.paths),
                       lambda: self.store.mark_fitted(PROTOCOL, EID, OWNER, {'0': self.paths['0']})):
            with self.assertRaises(ValueError):
                action()
            self.assertEqual(before, self.digest())

    def test_failure_preserves_consumption_and_refuses_retry(self):
        self.claim()
        self.store.mark_fitted(PROTOCOL, EID, OWNER, self.paths)
        self.store.mark_consumed(PROTOCOL, EID, OWNER)
        self.store.fail(PROTOCOL, EID, OWNER)
        self.assertTrue(self.store.read()['test_consumed'])
        self.assertEqual(self.store.read()['status'], 'failed_after_test')
        with self.assertRaises(ValueError):
            self.claim()
        with self.assertRaises(ValueError):
            self.store.load_completed(PROTOCOL)

    def test_failure_before_test_and_path_traversal(self):
        self.claim()
        before = self.digest()
        with self.assertRaises(ValueError):
            self.store.mark_fitted(PROTOCOL, EID, OWNER, {**self.paths, '0': f'artifacts/final_test/runs/{EID}/../escape'})
        self.assertEqual(before, self.digest())
        self.store.fail(PROTOCOL, EID, OWNER)
        self.assertFalse(self.store.read()['test_consumed'])
        with self.assertRaises(ValueError):
            self.claim()

    def test_malformed_receipt_and_invalid_id_fail_closed(self):
        with self.assertRaises(ValueError):
            self.store.claim(PROTOCOL, '../escape', OWNER)
        self.assertFalse((self.root / 'artifacts').exists())
        self.claim()
        self.store.path.write_text('{', encoding='utf-8')
        before = self.digest()
        with self.assertRaises(ValueError):
            self.store.load_completed(PROTOCOL)
        with self.assertRaises(ValueError):
            self.claim()
        self.assertEqual(before, self.digest())

    def test_completion_and_evaluation_cannot_skip_states(self):
        self.claim()
        before = self.digest()
        for action in (lambda: self.store.mark_evaluated(PROTOCOL, EID, OWNER, self.paths, self.paths),
                       lambda: self.store.complete_by_guard(PROTOCOL, EID, OWNER, self.paths['0'], self.paths['1'])):
            with self.assertRaises(ValueError):
                action()
            self.assertEqual(before, self.digest())

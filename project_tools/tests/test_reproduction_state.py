import tempfile
import unittest
from pathlib import Path

from project_tools.reproduction.state import complete_run, create_run, load_run, run_lock


class StateTests(unittest.TestCase):
    def test_id_and_exclusive_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for invalid in ('../escape', '', 'a/b', '.hidden', 'CON'):
                with self.assertRaises(ValueError):
                    create_run(root, invalid, {})
            create_run(root, 'profesor', {'source': 'a' * 64})
            with run_lock(root, 'profesor'):
                with self.assertRaises(FileExistsError):
                    with run_lock(root, 'profesor'):
                        pass
            self.assertEqual(load_run(root, 'profesor')['phase'], 'preparing')

    def test_tampered_state_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            create_run(root, 'profesor', {'source': 'a' * 64})
            path = root / 'artifacts/reproduction/profesor/state.json'
            path.write_text(path.read_text().replace('preparing', 'prepared'))
            with self.assertRaises(ValueError):
                load_run(root, 'profesor')

    def test_prepared_run_cannot_be_completed_twice(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            create_run(root, 'profesor', {'source': 'a' * 64})
            complete_run(root, 'profesor', {'index': 'b' * 64})
            self.assertEqual(load_run(root, 'profesor')['phase'], 'prepared')
            with self.assertRaises(ValueError):
                complete_run(root, 'profesor', {'index': 'b' * 64})

"""Source fingerprint checks using only temporary inputs."""
import tempfile
import unittest
from pathlib import Path

from project_tools.all_stages.fingerprints import capture_sources, fingerprint_files, verify_sources


class SourceFingerprintTests(unittest.TestCase):
    def test_detects_changes_and_rejects_empty_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input'
            path.write_bytes(b'original')
            snapshot = fingerprint_files([path])
            verify_sources(snapshot)
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                verify_sources(snapshot)
            with self.assertRaises(ValueError):
                verify_sources({})

    def test_missing_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises((ValueError, OSError)):
                fingerprint_files([Path(directory) / 'missing'])

    def test_capture_requires_real_inputs_and_includes_functional_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'project'
            root.mkdir()
            files = [Path(directory) / 'creditcard.csv', root / 'configs/training.json',
                     root / 'rf_xgb_adjustments/configurations.json',
                     root / 'artifacts/splits/academic_indices.csv',
                     root / 'artifacts/splits/academic_manifest.json',
                     root / 'artifacts/preparation/preparation_manifest.json',
                     root / 'requirements.txt']
            files += [root / name / 'module.py' for name in
                      ('scripts', 'rf_xgb_adjustments', 'stage3_comparison',
                       'project_tools/all_stages')]
            with self.assertRaises((ValueError, OSError)):
                capture_sources(root)
            for path in files:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'input')
            snapshot = capture_sources(root)
            self.assertEqual(set(snapshot), {str(path.resolve()) for path in files})
            verify_sources(snapshot)

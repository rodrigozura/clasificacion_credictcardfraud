"""Focused tests for the independent Stage 3 input boundary."""
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from stage3_comparison.inputs import (
    _current_versions, _provenance_differences, _validate_reference,
)


class InputTests(unittest.TestCase):
    def test_provenance_union_distinguishes_historical_only(self):
        self.assertEqual(_provenance_differences(
            {'script': 'old', 'runner': 'old-runner', 'same': 'x'},
            {'script': 'new', 'same': 'x'}),
            {'runner': {'historical': 'old-runner', 'current': None},
             'script': {'historical': 'old', 'current': 'new'}})

    def test_versions_are_current(self):
        with patch('stage3_comparison.inputs.importlib.metadata.version', return_value='current'):
            versions = _current_versions()
        self.assertEqual(versions['numpy'], 'current')
        self.assertIn('python', versions)
        self.assertIn('threadpoolctl', versions)

    def test_reference_rejects_changed_parameters_and_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rows = pd.DataFrame({'row_index': range(5), 'fold': range(5),
                                 'y_true': [0, 1, 0, 1, 0], 'y_pred': [0, 1, 0, 1, 0]})
            rows.to_csv(folder / 'ref_oof.csv', index=False)
            pd.DataFrame({'fold': range(5), 'accuracy': [1.] * 5, 'precision': [0., 1., 0., 1., 0.],
                          'recall': [0., 1., 0., 1., 0.], 'f1': [0., 1., 0., 1., 0.]}).to_csv(folder / 'ref_folds.csv', index=False)
            dev = pd.DataFrame({'row_index': range(5), 'validation_fold': range(5)})
            truth = pd.Series([0, 1, 0, 1, 0])
            manifest = {'run_ids': {'ref': {'parent': 'p', 'children': list('abcde')}},
                        'configurations': {'ref': {'params': {'depth': 3}}}}
            connection = sqlite3.connect(':memory:')
            self.addCleanup(connection.close)
            connection.executescript('CREATE TABLE runs (run_uuid TEXT, status TEXT);'
                                     'CREATE TABLE params (run_uuid TEXT, key TEXT, value TEXT);'
                                     'CREATE TABLE latest_metrics (run_uuid TEXT, key TEXT, value REAL);')
            for run in 'pabcde':
                connection.execute('INSERT INTO runs VALUES (?, ?)', (run, 'FINISHED'))
                connection.execute('INSERT INTO params VALUES (?, ?, ?)', (run, 'classifier__depth', '3'))
            for fold, run in enumerate('abcde'):
                for metric, value in {'accuracy': 1., 'precision': float(fold % 2),
                                      'recall': float(fold % 2), 'f1': float(fold % 2)}.items():
                    connection.execute('INSERT INTO latest_metrics VALUES (?, ?, ?)', (run, 'val_' + metric, value))
            _validate_reference(folder, 'ref', manifest, {'depth': 3}, dev, truth, connection)
            with self.assertRaisesRegex(ValueError, 'parameter'):
                _validate_reference(folder, 'ref', manifest, {'depth': 4}, dev, truth, connection)
            connection.execute("UPDATE params SET value = '4' WHERE run_uuid = 'b'")
            with self.assertRaisesRegex(ValueError, 'parameter'):
                _validate_reference(folder, 'ref', manifest, {'depth': 3}, dev, truth, connection)
            connection.execute("UPDATE params SET value = '3' WHERE run_uuid = 'b'")
            rows.loc[0, 'y_true'] = 1
            rows.to_csv(folder / 'ref_oof.csv', index=False)
            with self.assertRaisesRegex(ValueError, 'truth'):
                _validate_reference(folder, 'ref', manifest, {'depth': 3}, dev, truth, connection)

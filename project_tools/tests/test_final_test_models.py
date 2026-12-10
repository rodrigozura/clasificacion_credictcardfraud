import copy
import shutil
import sqlite3
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from project_tools.final_test.audit_models import verify_models_tracking
from project_tools.final_test.fitting import fit_models, _sha
from project_tools.final_test.protocol import protocol_digest
from project_tools.tests.test_final_test_fitting import FittingTests


class ModelAuditTests(unittest.TestCase):
    def setUp(self):
        FittingTests.setUp(self)
        features = self.protocol['data']['features']
        self.data = pd.DataFrame(np.arange(900).reshape(30, 30), columns=features)
        self.data['Class'] = [i % 2 for i in range(30)]
        self.indices = pd.DataFrame({'row_index': range(30), 'partition': ['development'] * 20 + ['test'] * 10})
        self.context.update(data=self.data, indices=self.indices)
        self.protocol['data']['counts'] = {'development': {'rows': 20, 'frauds': 10}, 'test': {'rows': 10, 'frauds': 5}}
        self.bundle = fit_models(self.context, self.protocol, self.out)
        self.eid = self.out.name
        self.result = {'status': 'evaluated', 'evaluation_id': self.eid, 'protocol_digest': protocol_digest(self.protocol),
                       'models': {}, 'summary': [], 'confusion': []}
        db = self.out / 'mlflow/mlflow.db'
        db.parent.mkdir()
        con = sqlite3.connect(db)
        con.executescript('CREATE TABLE experiments (experiment_id INTEGER, name TEXT);'
                          'CREATE TABLE runs (run_uuid TEXT, experiment_id INTEGER, status TEXT, artifact_uri TEXT);'
                          'CREATE TABLE tags (run_uuid TEXT, key TEXT, value TEXT);'
                          'CREATE TABLE params (run_uuid TEXT, key TEXT, value TEXT);'
                          'CREATE TABLE metrics (run_uuid TEXT, key TEXT, value REAL);')
        con.execute('INSERT INTO experiments VALUES (1, ?)', ('creditcardfraud_final_test',))
        for i, spec in enumerate(self.protocol['models']):
            config = spec['config_id']
            info = self.bundle['models'][config]
            rid = str(i + 1) * 32
            artifact = self.out / 'mlflow/artifacts' / rid / 'artifacts'
            (artifact / 'model').mkdir(parents=True)
            shutil.copyfile(self.root / info['model_path'], artifact / 'model/pipeline.pkl')
            con.execute('INSERT INTO runs VALUES (?, 1, ?, ?)', (rid, 'FINISHED', artifact.as_uri()))
            evidence = spec['selection_evidence']
            tags = {'batch_id': self.eid, 'config_id': config, 'algorithm': spec['algorithm'], 'stage': 'final_test',
                    'role': spec['role'], 'fit_scope': 'all_development', 'evaluation_id': self.eid,
                    'protocol_sha256': protocol_digest(self.protocol), 'source_cv_batch_id': evidence['batch_id'],
                    'source_cv_parent_id': evidence['parent_id']}
            params = {**spec['params'], 'training_scope': 'all_development', 'n_features': 30, 'development_rows': 20, 'test_rows': 10}
            summary = {'config_id': config, 'test_accuracy': .9, 'test_precision': .8, 'test_recall': .7,
                       'test_f1': .75, 'fit_seconds': info['fit_seconds'], 'prediction_seconds': .1}
            matrix = {'config_id': config, 'tn': 4, 'fp': 1, 'fn': 2, 'tp': 3}
            for table, values in (('tags', tags), ('params', params), ('metrics', {**summary, **matrix})):
                for key, value in values.items():
                    if key != 'config_id' or table == 'tags':
                        con.execute(f'INSERT INTO {table} VALUES (?, ?, ?)', (rid, key, value if table == 'metrics' else str(value)))
            self.result['models'][config] = {'run_id': rid, 'model_path': info['model_path'], 'model_sha256': info['model_sha256']}
            self.result['summary'].append(summary)
            self.result['confusion'].append(matrix)
        con.commit()
        con.close()

    def verify(self):
        return verify_models_tracking(self.root, self.protocol, self.result, self.bundle, self.context)

    def test_read_only_nan_and_no_inference(self):
        db = self.out / 'mlflow/mlflow.db'
        before = _sha(db)
        with patch.object(Pipeline, 'fit', side_effect=AssertionError), patch.object(Pipeline, 'predict', side_effect=AssertionError), patch.object(StandardScaler, 'transform', side_effect=AssertionError):
            self.assertEqual(self.verify()['model_count'], 3)
            self.assertEqual(self.verify()['run_count'], 3)
        self.assertEqual(before, _sha(db))
        self.assertEqual(self.bundle['models'][self.protocol['models'][0]['config_id']]['classifier_params']['missing'], {'__nonfinite_float__': 'nan'})

    def test_reject_tampering(self):
        config = self.protocol['models'][0]['config_id']
        missing = self.bundle['models'][config]['classifier_params']['missing']
        self.bundle['models'][config]['classifier_params']['missing'] = {'__nonfinite_float__': '+inf'}
        with self.assertRaises(ValueError):
            self.verify()
        self.bundle['models'][config]['classifier_params']['missing'] = missing
        for field, value in [('model_sha256', 'bad'), ('scaler_mean', [0] * 30), ('classifier_params', {})]:
            original = copy.deepcopy(self.bundle['models'][config][field])
            self.bundle['models'][config][field] = value
            with self.assertRaises(ValueError):
                self.verify()
            self.bundle['models'][config][field] = original
        db = self.out / 'mlflow/mlflow.db'
        original_db = db.read_bytes()
        for statement in ("UPDATE tags SET value='wrong' WHERE key='role' AND run_uuid='" + '1' * 32 + "'",
                          "UPDATE runs SET status='FAILED' WHERE run_uuid='" + '1' * 32 + "'",
                          "UPDATE metrics SET value=999 WHERE key='test_f1' AND run_uuid='" + '1' * 32 + "'"):
            con = sqlite3.connect(db)
            con.execute('BEGIN')
            con.execute(statement)
            con.commit()
            con.close()
            with self.assertRaises(ValueError):
                self.verify()
            db.write_bytes(original_db)
        artifact = self.out / 'mlflow/artifacts' / ('1' * 32) / 'artifacts/model/pipeline.pkl'
        artifact.write_bytes(b'tampered')
        with self.assertRaises(ValueError):
            self.verify()

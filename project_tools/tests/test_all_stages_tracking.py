"""Read-only private tracking audit tests."""
import hashlib
import json
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest

from project_tools.all_stages.audit_tracking import validate_tracking
from project_tools.all_stages.contracts import InvocationPaths


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.paths = InvocationPaths(self.tmp.name, 'a' * 32)
        root = self.paths.stage_root('001') / 'mlflow'
        root.mkdir(parents=True)
        self.database = root / 'mlflow.db'
        self.tracker = SimpleNamespace(uri='sqlite:///' + self.database.as_posix(),
                                       artifact_root=root / 'artifacts')
        with closing(sqlite3.connect(self.database)) as db, db:
            db.executescript('CREATE TABLE runs(run_uuid TEXT, status TEXT, experiment_id INTEGER, name TEXT);'
                             'CREATE TABLE experiments(experiment_id INTEGER, name TEXT);'
                             'CREATE TABLE tags(run_uuid TEXT, key TEXT, value TEXT);'
                             'CREATE TABLE params(run_uuid TEXT, key TEXT, value TEXT);'
                             'CREATE TABLE latest_metrics(run_uuid TEXT, key TEXT, value REAL);'
                             "INSERT INTO experiments VALUES (1, 'creditcardfraud');")
        root_project = Path(__file__).resolve().parents[2]
        self.configs = json.loads((root_project / 'configs/training.json').read_text())

    def append(self, stage):
        configs = dict(list(self.configs.items())[:9 if stage == '001' else 6])
        batch = stage[0] * 32 if stage[0] != '0' else ('b' if stage == '001' else 'c') * 32
        runs, evidence = {}, {}
        displays = {n: n.removesuffix('_001') + '_002' for n in configs} if stage == '002' else {}
        with closing(sqlite3.connect(self.database)) as db, db:
            for index, (name, config) in enumerate(configs.items()):
                ids = [f'{(0 if stage == "001" else 1000) + index * 6 + i + 1:032x}' for i in range(6)]
                runs[name] = {'parent': ids[0], 'children': ids[1:]}
                folds = [{'fold': i, **{m: 0.5 for m in ('accuracy', 'precision', 'recall', 'f1')}} for i in range(5)]
                evidence[name] = {'configuration': config, 'folds': folds}
                for i, run_id in enumerate(ids):
                    db.execute('INSERT INTO runs VALUES (?, ?, 1, ?)', (run_id, 'FINISHED', name))
                    tags = {'batch_id': batch, 'config_id': name, 'algorithm': config['algorithm'],
                            'stage': 'cv', 'logical_stage': stage, 'pipeline_invocation_id': self.paths.invocation_id,
                            'role': 'cv_summary' if i == 0 else 'cv_fold'}
                    if displays:
                        tags['display_alias'] = displays[name]
                    if i:
                        tags.update({'fold': str(i - 1), 'mlflow.parentRunId': ids[0]})
                    db.executemany('INSERT INTO tags VALUES (?, ?, ?)', [(run_id, k, v) for k, v in tags.items()])
                    db.executemany('INSERT INTO params VALUES (?, ?, ?)',
                                   [(run_id, 'classifier__' + k, str(v)) for k, v in config['params'].items()])
                    values = ({f'val_{m}': 0.5 for m in ('accuracy', 'precision', 'recall', 'f1')} if i else
                              {f'cv_{m}_{suffix}': value for m in ('accuracy', 'precision', 'recall', 'f1')
                               for suffix, value in [('mean', 0.5), ('std', 0.0)]})
                    db.executemany('INSERT INTO latest_metrics VALUES (?, ?, ?)',
                                   [(run_id, k, v) for k, v in values.items()])
        manifest = {'batch_id': batch, 'configurations': configs, 'run_ids': runs, 'tracking_uri': self.tracker.uri}
        result = {'stage': stage, 'invocation_id': self.paths.invocation_id, 'batch_id': batch,
                  'batch_dir': self.paths.stage_root(stage) / 'batches' / batch, 'manifest': manifest,
                  'run_ids': runs, 'tracking': self.tracker, 'tracking_uri': self.tracker.uri,
                  'display_config_ids': displays}
        return result, {'configurations': evidence}

    def digest(self):
        return hashlib.sha256(self.database.read_bytes()).hexdigest()

    def test_append_and_read_only(self):
        first, metrics = self.append('001')
        before = self.digest()
        snapshot = validate_tracking(self.paths, first, metrics)
        self.assertEqual(self.digest(), before)
        self.assertEqual(snapshot['run_count'], 54)
        second, metrics2 = self.append('002')
        before = self.digest()
        result = validate_tracking(self.paths, second, metrics2, snapshot['run_snapshot'])
        self.assertEqual((result['run_count'], len(result['run_snapshot']['run_ids'])), (36, 90))
        self.assertEqual(self.digest(), before)

    def test_reject_mutations_and_unbound_runs(self):
        first, metrics = self.append('001')
        snapshot = validate_tracking(self.paths, first, metrics)['run_snapshot']
        second, metrics2 = self.append('002')
        for table in ('params', 'tags', 'latest_metrics'):
            with self.subTest(table=table):
                with closing(sqlite3.connect(self.database)) as db, db:
                    db.execute(f'UPDATE {table} SET value=? WHERE rowid=(SELECT min(rowid) FROM {table})', ('bad',))
                with self.assertRaises(ValueError):
                    validate_tracking(self.paths, second, metrics2, snapshot)
                with closing(sqlite3.connect(self.database)) as db, db:
                    db.execute(f'DELETE FROM {table} WHERE rowid=(SELECT min(rowid) FROM {table})')
                    columns = snapshot['tables'][table]['columns']
                    # Restore all prior rows to their exact baseline.
                    db.execute(f'DELETE FROM {table} WHERE run_uuid IN ({",".join("?" for _ in snapshot["run_ids"])})', snapshot['run_ids'])
                    db.executemany(f'INSERT INTO {table} VALUES ({",".join("?" for _ in columns)})',
                                   [json.loads(item) for item in snapshot['tables'][table]['rows']])
        new_id = next(iter(second['run_ids'].values()))['parent']
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute('UPDATE runs SET status=? WHERE run_uuid=?', ('FAILED', new_id))
        with self.assertRaises(ValueError):
            validate_tracking(self.paths, second, metrics2, snapshot)
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute('UPDATE runs SET status=? WHERE run_uuid=?', ('FINISHED', new_id))
            db.execute('INSERT INTO runs VALUES (?, ?, 1, ?)', ('f' * 32, 'FINISHED', 'foreign'))
        with self.assertRaises(ValueError):
            validate_tracking(self.paths, second, metrics2, snapshot)

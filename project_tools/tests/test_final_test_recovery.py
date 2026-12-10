import unittest
import csv
import hashlib
import json
import tempfile
import io
import os
import subprocess
import sys
from contextlib import ExitStack
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from project_tools.recover_final_test import _project_provenance
from project_tools import recover_final_test as recovery
from project_tools.final_test.protocol import notebook_digest, protocol_digest
from project_tools.tests.final_test_fixtures import synthetic_protocol


class RecoveryProvenanceTests(unittest.TestCase):
    def test_full_identity_is_checked_before_projection(self):
        full = {'source': 'source-hash', 'index': 'index-hash',
                **{f'extra_{i}': i for i in range(12)}}
        protocol = {'data': {'source_sha256': 'source-hash', 'split_index_sha256': 'index-hash'}}
        context = {'provenance': full, 'data': object()}
        result = {'dataset_identity': dict(full)}
        bundle = {'provenance': dict(full)}
        projected = _project_provenance(protocol, context, result, bundle)
        self.assertEqual(projected[0]['provenance'], {'source': 'source-hash', 'index': 'index-hash'})
        self.assertEqual(projected[1]['dataset_identity'], projected[0]['provenance'])
        self.assertEqual(projected[2]['provenance'], projected[0]['provenance'])
        self.assertIs(projected[0]['data'], context['data'])
        self.assertEqual(context['provenance'], full)
        self.assertEqual(result['dataset_identity'], full)
        self.assertEqual(bundle['provenance'], full)
        bundle['provenance']['extra_11'] = -1
        with self.assertRaisesRegex(ValueError, 'provenance'):
            _project_provenance(protocol, context, result, bundle)

    def test_each_extra_field_and_protocol_binding_is_checked(self):
        full = {'source': 's', 'index': 'i', **{f'extra_{i}': i for i in range(12)}}
        protocol = {'data': {'source_sha256': 's', 'split_index_sha256': 'i'}}
        for key in full:
            for target in ('result', 'bundle'):
                with self.subTest(key=key, target=target):
                    result = {'dataset_identity': dict(full)}
                    bundle = {'provenance': dict(full)}
                    (result['dataset_identity'] if target == 'result' else bundle['provenance'])[key] = 'changed'
                    with self.assertRaisesRegex(ValueError, 'provenance'):
                        _project_provenance(protocol, {'provenance': full}, result, bundle)
        for key in ('source_sha256', 'split_index_sha256'):
            bad = {'data': dict(protocol['data'])}
            bad['data'][key] = 'changed'
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'provenance'):
                _project_provenance(bad, {'provenance': full}, {'dataset_identity': full}, {'provenance': full})


class RecoveryCompositionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.eid = 'a' * 32
        self.run = self.root / 'artifacts/final_test/runs' / self.eid
        self.run.mkdir(parents=True)
        self.ids = ['xgb_300_lr005_depth4_001', 'rf_depth20_003', 'knn_k3_003']
        self.models = [{'config_id': k, 'role': 'primary' if i == 0 else 'secondary',
                        'selection_evidence': {'cv': i}} for i, k in enumerate(self.ids)]
        self.protocol = {'data': {'source_sha256': 's', 'split_index_sha256': 'i'},
                         'models': self.models, 'prediction_rule': 'fixed'}
        self.full = {'source': 's', 'index': 'i', **{f'extra_{i}': i for i in range(12)}}
        self.context = {'provenance': dict(self.full), 'data': object()}
        self.rows = [{'config_id': m['config_id'], 'role': m['role'], 'tn': 2, 'fp': 0, 'fn': 1, 'tp': 1} for m in self.models]
        self.paths = {k: f'artifacts/final_test/runs/{self.eid}/results/{k}/predictions.csv' for k in self.ids}
        self.results = {k: f'artifacts/final_test/runs/{self.eid}/results/{k}/metrics.json' for k in self.ids}
        self.modelpaths = {k: f'artifacts/final_test/runs/{self.eid}/models/{k}/pipeline.pkl' for k in self.ids}
        self.result = {'evaluation_id': self.eid, 'protocol_digest': protocol_digest(self.protocol),
                       'dataset_identity': dict(self.full), 'summary': [], 'confusion': self.rows,
                       'paths': {'result': f'artifacts/final_test/runs/{self.eid}/result.json',
                                 'predictions': self.paths, 'results': self.results}}
        self.bundle = {'provenance': dict(self.full), 'models': {k: {'model_path': v} for k, v in self.modelpaths.items()}}
        self.receipt = {'evaluation_id': self.eid, 'status': 'failed_after_test', 'test_consumed': True,
                        'protocol': self.protocol, 'protocol_digest': protocol_digest(self.protocol),
                        'models': self.modelpaths, 'predictions': self.paths, 'results': self.results}
        sources = {}
        for i in range(79):
            p = self.root / f'source{i}.py'
            p.write_text(str(i))
            sources[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        self.notebook = {'cells': [], 'metadata': {}, 'nbformat': 4, 'nbformat_minor': 5}
        self.put(self.root / '06_evaluacion_final_test.ipynb', self.notebook)
        manifest = {'evaluation_id': self.eid, 'protocol_sha256': protocol_digest(self.protocol),
                    'notebook_digest': notebook_digest(self.notebook), 'source_sha256': sources,
                    'data_identity': self.protocol['data'], 'roles': {m['config_id']: m['role'] for m in self.models},
                    'selected_cv_evidence': {m['config_id']: m['selection_evidence'] for m in self.models},
                    'prediction_rule': 'fixed', 'versions': {'python': 'synthetic'}}
        for name, value in [('protocol.json', self.protocol), ('execution_manifest.json', manifest),
                            ('result.json', self.result), ('fit_bundle.json', self.bundle)]:
            self.put(self.run / name, value)
        self.receipt_path = self.root / 'artifacts/final_test/holdout_receipt.json'
        self.put(self.receipt_path, self.receipt)
        with (self.run / 'confusion.csv').open('w', newline='', encoding='utf8') as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0])); writer.writeheader(); writer.writerows(self.rows)
        self.pred = {'summary': [], 'confusion': {r['config_id']: r for r in self.rows}, 'metrics': {}, 'prediction_sha256': {}, 'verified_counts': {}}
        self.track = {'model_count': 3, 'run_count': 3, 'model_sha256': {}, 'max_scaler_errors': {}, 'artifact_uris': {}}
        for name, value in [('resolve_protocol', self.protocol), ('load_current_inputs', self.context),
                            ('verify_predictions', self.pred), ('verify_models_tracking', self.track)]:
            p = patch.object(recovery, name, return_value=value)
            setattr(self, name, p.start()); self.addCleanup(p.stop)

    def put(self, path, value):
        path.write_text(json.dumps(value), encoding='utf8')

    def call(self):
        return recovery.recover_saved_evaluation(self.root, self.eid)

    def test_composes_checks_and_preserves_input(self):
        before = self.receipt_path.read_bytes()
        proof = self.call()
        self.assertEqual(proof['status'], 'recovered_evidence_verified')
        self.assertTrue(proof['original_inventory']['match'])
        self.assertEqual(self.receipt_path.read_bytes(), before)
        self.assertEqual(self.context['provenance'], self.full)
        self.assertEqual(self.verify_predictions.call_count, 1)
        self.assertEqual(self.verify_models_tracking.call_count, 1)
        self.assertEqual(self.verify_predictions.call_args.args[3]['provenance'], {'source': 's', 'index': 'i'})
        json.dumps(proof, allow_nan=False)

    def test_tampering_rejected_before_components(self):
        for case in ('provenance', 'source', 'protocol_source', 'receipt', 'confusion'):
            with self.subTest(case=case):
                if case == 'provenance':
                    bad = dict(self.bundle); bad['provenance'] = {**self.full, 'extra_11': -1}; self.put(self.run / 'fit_bundle.json', bad)
                elif case == 'source': (self.root / 'source0.py').write_text('changed')
                elif case == 'protocol_source':
                    bad = json.loads(json.dumps(self.protocol)); bad['data']['source_sha256'] = 'changed'
                    self.put(self.run / 'protocol.json', bad)
                elif case == 'receipt': self.put(self.receipt_path, {**self.receipt, 'test_consumed': False})
                else: (self.run / 'confusion.csv').write_text('bad\n')
                with self.assertRaises((ValueError, KeyError)):
                    self.call()
                self.put(self.run / 'fit_bundle.json', self.bundle)
                self.put(self.run / 'protocol.json', self.protocol)
                (self.root / 'source0.py').write_text('0')
                self.put(self.receipt_path, self.receipt)
                with (self.run / 'confusion.csv').open('w', newline='', encoding='utf8') as f:
                    w = csv.DictWriter(f, fieldnames=list(self.rows[0])); w.writeheader(); w.writerows(self.rows)

    def test_detects_mutation_even_when_checker_fails(self):
        def mutate(*args):
            (self.run / 'new-file').write_text('changed')
            raise ValueError('checker failed')
        self.verify_predictions.side_effect = mutate
        with self.assertRaisesRegex(ValueError, 'inventory'):
            self.call()

    def test_checker_failure_is_not_success(self):
        self.verify_models_tracking.side_effect = ValueError('tracking failed')
        with self.assertRaisesRegex(ValueError, 'tracking failed'):
            self.call()

    def test_cli_proof_only_after_success(self):
        output = io.StringIO()
        with redirect_stdout(output):
            recovery.main(['--evaluation-id', self.eid], root=self.root)
        self.assertEqual(json.loads(output.getvalue())['status'], 'recovered_evidence_verified')
        destination = self.root / 'artifacts/final_test/recovery'
        self.assertFalse(destination.exists())
        with patch.object(recovery, 'recover_saved_evaluation', side_effect=ValueError('blocked')):
            with self.assertRaisesRegex(ValueError, 'blocked'):
                recovery.main(['--evaluation-id', self.eid, '--write-proof'], root=self.root)
        self.assertFalse(destination.exists())
        with redirect_stdout(io.StringIO()):
            recovery.main(['--evaluation-id', self.eid, '--write-proof'], root=self.root)
        proofs = list(destination.rglob('audit.json'))
        self.assertEqual(len(proofs), 1)
        self.assertEqual(json.loads(proofs[0].read_text(encoding='utf8'))['evaluation_id'], self.eid)
        first = proofs[0].read_bytes()
        with redirect_stdout(io.StringIO()):
            recovery.main(['--evaluation-id', self.eid, '--write-proof'], root=self.root)
        self.assertEqual(len(list(destination.rglob('audit.json'))), 2)
        self.assertEqual(proofs[0].read_bytes(), first)
        with patch.object(recovery, 'recover_saved_evaluation', side_effect=ValueError('blocked')):
            with self.assertRaisesRegex(ValueError, 'blocked'):
                recovery.main(['--evaluation-id', self.eid, '--write-proof'], root=self.root)
        self.assertEqual(len(list(destination.rglob('audit.json'))), 2)


class RecoveryRealComponentsTests(unittest.TestCase):
    def test_synthetic_full_recovery_without_inference(self):
        if 'RECOVERY_SYNTHETIC_ROOT' not in os.environ:
            with tempfile.TemporaryDirectory() as root:
                subprocess.run([sys.executable, '-m', 'unittest',
                                'project_tools.tests.test_final_test_recovery.RecoveryRealComponentsTests.test_synthetic_full_recovery_without_inference'],
                               env={**os.environ, 'RECOVERY_SYNTHETIC_ROOT': root}, check=True)
            return
        import numpy as np
        import pandas as pd
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.neighbors import KNeighborsClassifier
        from xgboost import XGBClassifier
        from stage3_comparison.training import BoundedPredictionPipeline
        from project_tools.final_test.api import _csv, _write_atomic
        from project_tools.final_test.fitting import fit_models
        from project_tools.final_test.scoring import evaluate_models
        from project_tools.final_test.receipt import ReceiptStore
        from project_tools.tests import test_final_test_fitting as fixture

        root = Path(os.environ['RECOVERY_SYNTHETIC_ROOT']).resolve()
        eid = 'a' * 32
        run = root / 'artifacts/final_test/runs' / eid
        run.mkdir(parents=True)
        protocol = synthetic_protocol(fixture.ROOT)
        protocol['data']['counts'] = {'development': {'rows': 20, 'frauds': 10}, 'test': {'rows': 10, 'frauds': 5}}
        provenance = {'source': protocol['data']['source_sha256'], 'index': protocol['data']['split_index_sha256'],
                      **{f'extra_{i}': i for i in range(12)}}
        data = pd.DataFrame(np.random.default_rng(42).normal(size=(30, 30)), columns=protocol['data']['features'])
        data['Class'] = [i % 2 for i in range(30)]
        context = {'root': root, 'data': data, 'indices': pd.DataFrame({'row_index': range(30),
                   'partition': ['development'] * 20 + ['test'] * 10}),
                   'configurations': json.loads((fixture.ROOT / 'configs/training.json').read_text()),
                   'provenance': provenance}
        receipt = ReceiptStore(root)
        receipt.claim(protocol, eid, 'synthetic-owner')
        bundle = fit_models(context, protocol, run)
        _write_atomic(run / 'fit_bundle.json', bundle)
        bundle = json.loads((run / 'fit_bundle.json').read_text(encoding='utf8'))
        receipt.mark_fitted(protocol, eid, 'synthetic-owner', {k: v['model_path'] for k, v in bundle['models'].items()})
        receipt.mark_consumed(protocol, eid, 'synthetic-owner')
        result = evaluate_models(context, protocol, bundle, run, receipt, eid, 'synthetic-owner')
        _csv(run / 'summary.csv', result['summary'])
        _csv(run / 'confusion.csv', result['confusion'])
        receipt.mark_evaluated(protocol, eid, 'synthetic-owner', result['paths']['predictions'], result['paths']['results'])
        receipt.fail(protocol, eid, 'synthetic-owner')
        sources = {}
        for i in range(79):
            path = root / f'source{i}.py'; path.write_text(str(i))
            sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        notebook = {'cells': [], 'metadata': {}, 'nbformat': 4, 'nbformat_minor': 5}
        (root / '06_evaluacion_final_test.ipynb').write_text(json.dumps(notebook), encoding='utf8')
        manifest = {'evaluation_id': eid, 'protocol_sha256': protocol_digest(protocol),
                    'notebook_digest': notebook_digest(notebook), 'source_sha256': sources,
                    'data_identity': protocol['data'], 'roles': {m['config_id']: m['role'] for m in protocol['models']},
                    'selected_cv_evidence': {m['config_id']: m['selection_evidence'] for m in protocol['models']},
                    'prediction_rule': protocol['prediction_rule'], 'versions': {'synthetic': 'yes'}}
        _write_atomic(run / 'protocol.json', protocol)
        _write_atomic(run / 'execution_manifest.json', manifest)
        before = recovery._inventory(root, sources)
        original_provenance = dict(provenance)
        with ExitStack() as stack:
            stack.enter_context(patch.object(recovery, 'resolve_protocol', return_value=protocol))
            stack.enter_context(patch.object(recovery, 'load_current_inputs', return_value=context))
            for cls in (Pipeline, BoundedPredictionPipeline, StandardScaler, RandomForestClassifier, KNeighborsClassifier, XGBClassifier):
                for name in ('fit', 'predict', 'predict_proba', 'transform'):
                    if hasattr(cls, name):
                        stack.enter_context(patch.object(cls, name, side_effect=AssertionError('inference forbidden')))
            for _ in range(2):
                proof = recovery.recover_saved_evaluation(root, eid)
                self.assertEqual((proof['model_count'], proof['run_count']), (3, 3))
                self.assertEqual(proof['prediction_check']['verified_counts']['test'], 10)
                json.dumps(proof, allow_nan=False)
                self.assertEqual(before, recovery._inventory(root, sources))
                self.assertEqual(provenance, original_provenance)

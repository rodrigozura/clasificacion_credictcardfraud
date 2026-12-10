"""Synthetic checks for the dynamic reproduction final stage."""
import tempfile
import unittest
import json
from pathlib import Path
from unittest.mock import patch

from project_tools.reproduction import final, state


class FinalTests(unittest.TestCase):
    def test_requires_completed_development(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state.create_run(root, 'profesor', {'source': 'a' * 64})
            record = state.complete_run(root, 'profesor', {'index': 'b' * 64})
            with self.assertRaises(ValueError):
                final.run_final(root, record, lambda event: None)

    def test_all_original_factories_accept_declared_parameters(self):
        from project_tools.all_stages.stages import _training_engine
        root = Path(__file__).resolve().parents[2]
        configs = _training_engine(root).CONFIGURATIONS
        for name, config in configs.items():
            with self.subTest(name=name):
                pipeline = final.build_pipeline(config)
                actual = pipeline.named_steps['classifier'].get_params()
                for key, value in config['params'].items():
                    self.assertEqual(actual[key], value)

    def test_existing_receipt_refused_before_development_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state.create_run(root, 'profesor', {'source': 'a' * 64})
            record = state.complete_run(root, 'profesor', {'index': 'b' * 64})
            record['development'] = {'status': 'complete', 'stages': [{'stage': name} for name in ('001', '002', '003')]}
            state._write(state._directory(root, 'profesor') / 'state.json', record)
            receipt = root / 'artifacts/final_test/holdout_receipt.json'
            receipt.parent.mkdir(parents=True)
            receipt.write_text('{"status":"claimed"}', encoding='utf-8')
            with patch.object(final.development, 'run_development') as audit:
                with self.assertRaisesRegex(ValueError, 'receipt exists'):
                    final.run_final(root, record, lambda event: None)
                audit.assert_not_called()

    def test_ranking_is_reconstructed_from_all_audited_rows(self):
        from project_tools.all_stages.contracts import InvocationPaths
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            invocation = 'a' * 32
            paths = InvocationPaths(root / 'artifacts/full_pipeline', invocation)
            entries, rows = [], []
            for stage, count in (('001', 9), ('002', 6), ('003', 7)):
                batch_id = stage[-1] * 32
                batch = paths.stage_root(stage) / 'batches' / batch_id
                batch.mkdir(parents=True)
                configs, runs = {}, {}
                for index in range(count):
                    name = f'{stage}_{index}'
                    params = {'constant': 0 if index < 2 and stage == '001' else name}
                    configs[name] = {'algorithm': 'dummy', 'params': params}
                    runs[name] = {'parent': f'{index + 1:032x}'}
                    rows.append({'Stage': stage, 'CanonicalConfigID': name, 'DisplayConfigID': name,
                                 'BatchID': batch_id, 'Algorithm': 'dummy', 'F1': .8 if index < 2 else .5})
                (batch / 'manifest.json').write_text(json.dumps({'batch_id': batch_id,
                    'configurations': configs, 'run_ids': runs}), encoding='utf-8')
                entries.append({'stage': stage, 'batch_id': batch_id})
            verified = {'stages': entries, 'cumulative_rows': rows}
            with patch.object(final, 'build_pipeline'):
                ranking = final._ranking(root, {'invocation_id': invocation}, verified)
                self.assertEqual(len(ranking), 21)
                self.assertEqual(ranking[0]['config_id'], '001_0')
                rows[0]['F1'] = float('nan')
                with self.assertRaisesRegex(ValueError, 'ranking'):
                    final._ranking(root, {'invocation_id': invocation}, verified)

    def test_prediction_failure_records_consumption_and_never_retries(self):
        import pandas as pd
        from project_tools.final_test.receipt import ReceiptStore

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            state.create_run(root, 'profesor', {'source': 'a' * 64})
            record = state.complete_run(root, 'profesor', {'index': 'b' * 64})
            entries = [{'stage': stage, 'batch_id': str(i) * 32, 'proof_sha256': str(i) * 64}
                       for i, stage in enumerate(('001', '002', '003'), 1)]
            record['development'] = {'status': 'complete', 'stages': entries, 'source_snapshot': {'fixture': 'x'}}
            state._write(state._directory(root, 'profesor') / 'state.json', record)
            features = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
            data = pd.DataFrame({name: [float(i) for i in range(30)] for name in features})
            data['Class'] = [i % 2 for i in range(30)]
            context = {'root': root, 'data': data, 'indices': pd.DataFrame({'row_index': range(30),
                       'partition': ['development'] * 20 + ['test'] * 10}),
                       'provenance': {'source': 'a' * 64, 'index': 'b' * 64}}
            ranking = [{'config_id': f'model{i}', 'algorithm': 'dummy',
                        'params': {'strategy': 'constant', 'constant': i % 2},
                        'cv_f1_mean': .9 - i / 10} for i in range(3)]
            original = final._predict
            count = []

            def fail_second(pipeline, algorithm, x):
                count.append(1)
                if len(count) == 2:
                    raise RuntimeError('synthetic prediction failure')
                return original(pipeline, algorithm, x)

            with patch.object(final.development, 'run_development', return_value={'stages': entries, 'cumulative_rows': []}), \
                 patch.object(final.development, 'source_snapshot', return_value=record['sources']), \
                 patch.object(final.development, 'capture_sources', return_value={'fixture': 'x'}), \
                 patch.object(final, '_ranking', return_value=ranking), \
                 patch('project_tools.all_stages.stages.load_current_inputs', return_value=context), \
                 patch.object(final, '_predict', side_effect=fail_second):
                with self.assertRaisesRegex(RuntimeError, 'synthetic prediction failure'):
                    final.run_final(root, state.load_run(root, 'profesor'), lambda event: None)
                receipt = ReceiptStore(root).read()
                self.assertEqual((receipt['status'], receipt['test_consumed']), ('failed_after_test', True))
                failure = state.load_run(root, 'profesor')['development']['final']
                self.assertEqual(failure['prediction_started_ids'], ['model0', 'model1'])
                self.assertEqual(failure['predicted_ids'], ['model0'])
                with self.assertRaises(ValueError):
                    final.run_final(root, state.load_run(root, 'profesor'), lambda event: None)
                self.assertEqual(len(count), 2)

    def test_receipt_claim_race_refuses_before_fit(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            state.create_run(root, 'profesor', {'source': 'a' * 64})
            record = state.complete_run(root, 'profesor', {'index': 'b' * 64})
            entries = [{'stage': name, 'batch_id': name[-1] * 32, 'proof_sha256': name[-1] * 64}
                       for name in ('001', '002', '003')]
            record['development'] = {'status': 'complete', 'stages': entries, 'source_snapshot': {'fixture': 'x'}}
            state._write(state._directory(root, 'profesor') / 'state.json', record)
            context = {'data': pd.DataFrame({'Class': [0, 1]}),
                       'indices': pd.DataFrame({'row_index': [0, 1], 'partition': ['development', 'test']}),
                       'provenance': {'source': 'a' * 64, 'index': 'b' * 64}}
            ranking = [{'config_id': f'model{i}', 'algorithm': 'dummy', 'params': {}, 'cv_f1_mean': .5}
                       for i in range(3)]
            with patch.object(final.development, 'run_development', return_value={'stages': entries, 'cumulative_rows': []}), \
                 patch.object(final, '_ranking', return_value=ranking), \
                 patch('project_tools.all_stages.stages.load_current_inputs', return_value=context), \
                 patch.object(final.ReceiptStore, 'claim', side_effect=ValueError('raced receipt')), \
                 patch.object(final, 'build_pipeline') as factory:
                with self.assertRaisesRegex(ValueError, 'raced receipt'):
                    final.run_final(root, state.load_run(root, 'profesor'), lambda event: None)
                factory.assert_not_called()

    def test_synthetic_execution_consumption_and_completed_reuse(self):
        import pandas as pd
        from sklearn.pipeline import Pipeline
        from project_tools.final_test.receipt import ReceiptStore

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            state.create_run(root, 'profesor', {'source': 'a' * 64})
            record = state.complete_run(root, 'profesor', {'index': 'b' * 64})
            entries = [{'stage': stage, 'batch_id': str(i) * 32, 'proof_sha256': str(i) * 64}
                       for i, stage in enumerate(('001', '002', '003'), 1)]
            record['development'] = {'status': 'complete', 'stages': entries, 'source_snapshot': {'fixture': 'x'}}
            state._write(state._directory(root, 'profesor') / 'state.json', record)
            features = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
            data = pd.DataFrame({name: [float(i + j) for i in range(30)] for j, name in enumerate(features)})
            data['Class'] = [i % 2 for i in range(30)]
            indices = pd.DataFrame({'row_index': range(30),
                                    'partition': ['development'] * 20 + ['test'] * 10})
            context = {'root': root, 'data': data, 'indices': indices,
                       'provenance': {'source': 'a' * 64, 'index': 'b' * 64}}
            ranking = [{'config_id': f'model{i}', 'canonical_config_id': f'model{i}', 'stage': '001',
                        'algorithm': 'dummy', 'params': params, 'cv_f1_mean': .9 - i / 10,
                        'batch_id': '1' * 32, 'parent_id': str(i + 1) * 32}
                       for i, params in enumerate(({'strategy': 'constant', 'constant': 0},
                                                   {'strategy': 'constant', 'constant': 1},
                                                   {'strategy': 'most_frequent'}))]
            calls, predictions = [], []
            original_fit, original_predict = Pipeline.fit, final._predict

            def fit(pipeline, x, y, **kwargs):
                self.assertEqual(len(x), 20)
                self.assertTrue((state._directory(root, 'profesor') / 'selection.json').is_file())
                self.assertEqual(ReceiptStore(root).read()['status'], 'claimed')
                calls.append(len(x))
                return original_fit(pipeline, x, y, **kwargs)

            def predict(pipeline, algorithm, x):
                self.assertEqual(ReceiptStore(root).read()['status'], 'consumed')
                predictions.append(len(x))
                return original_predict(pipeline, algorithm, x)

            with patch.object(final.development, 'run_development', return_value={'stages': entries, 'cumulative_rows': []}), \
                 patch.object(final.development, 'source_snapshot', return_value=record['sources']), \
                 patch.object(final.development, 'capture_sources', return_value={'fixture': 'x'}), \
                 patch.object(final, '_ranking', return_value=ranking), \
                 patch('project_tools.all_stages.stages.load_current_inputs', return_value=context), \
                 patch.object(Pipeline, 'fit', new=fit), patch.object(final, '_predict', side_effect=predict):
                result = final.run_final(root, state.load_run(root, 'profesor'), lambda event: None)
                self.assertEqual(result['status'], 'evaluated')
                self.assertEqual(calls, [20, 20, 20])
                self.assertEqual(predictions, [10, 10, 10])
                audit = final.audit_final(root, state.load_run(root, 'profesor'), lambda event: None)
                self.assertEqual(audit['status'], 'verified')
                self.assertEqual((len(calls), len(predictions)), (3, 3))
                receipt = ReceiptStore(root)
                output = root / 'artifacts/final_test/runs' / result['evaluation_id']
                evidence = output / 'dynamic_audit.json'
                evidence.write_text(json.dumps({'status': 'verified'}), encoding='utf-8')
                rel = evidence.relative_to(root).as_posix()
                receipt.complete_by_guard(result['selection']['protocol'], result['evaluation_id'],
                                          result['owner_nonce'], rel, rel)
                reused = final.run_final(root, state.load_run(root, 'profesor'), lambda event: None)
                self.assertEqual(reused['status'], 'reused')
                self.assertEqual((len(calls), len(predictions)), (3, 3))
                prediction_path = output / 'results/model0/predictions.csv'
                original_prediction_bytes = prediction_path.read_bytes()
                altered = pd.read_csv(prediction_path)
                altered.loc[0, 'y_pred'] = 1 - altered.loc[0, 'y_pred']
                altered.to_csv(prediction_path, index=False)
                modified = state.load_run(root, 'profesor')
                modified['development']['final']['hashes'][prediction_path.relative_to(root).as_posix()] = final._sha(prediction_path)
                state._write(state._directory(root, 'profesor') / 'state.json', modified)
                with self.assertRaisesRegex(ValueError, 'predictions differ'):
                    final.audit_final(root, state.load_run(root, 'profesor'), lambda event: None)
                prediction_path.write_bytes(original_prediction_bytes)
                modified['development']['final']['hashes'][prediction_path.relative_to(root).as_posix()] = final._sha(prediction_path)
                state._write(state._directory(root, 'profesor') / 'state.json', modified)
                metric_path = output / 'results/model0/metrics.json'
                metric_path.write_text('{}', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'hash'):
                    final.run_final(root, state.load_run(root, 'profesor'), lambda event: None)

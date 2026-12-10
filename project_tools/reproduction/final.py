"""Dynamic final-test engine for a fresh audited development invocation.

The caller holds the reproduction run lock and supplies process/resource guards.
The historical notebook evaluator and its fixed protocol are intentionally separate.
"""
import hashlib
import json
import math
import re
import uuid
from pathlib import Path

from project_tools.all_stages.stages import _training_engine
from project_tools.reproduction import development, state
from project_tools.reproduction.ranking import rank_configurations
from project_tools.final_test.receipt import ReceiptStore
from project_tools.final_test.protocol import protocol_digest
from project_tools.final_test.api import _write_atomic
from project_tools.final_test.fitting import _sha


def _ranking(root, record, validated):
    """Reconstruct candidates only from revalidated proof rows and manifests."""
    from project_tools.all_stages.contracts import InvocationPaths
    paths = InvocationPaths(root / 'artifacts/full_pipeline', record['invocation_id'])
    entries = validated['stages']
    if [entry['stage'] for entry in entries] != ['001', '002', '003']:
        raise ValueError('All development stages are required')
    by_stage = {}
    for entry in entries:
        batch = paths.validate_batch(entry['stage'], entry['batch_id'],
                                     paths.stage_root(entry['stage']) / 'batches' / entry['batch_id'])
        by_stage[entry['stage']] = json.loads((batch / 'manifest.json').read_text(encoding='utf-8'))
    candidates, seen, pairs = [], set(), set()
    rows = validated['cumulative_rows']
    if len(rows) != 22:
        raise ValueError('Expected 22 audited development rows')
    for row in rows:
        stage, name = row['Stage'], row['CanonicalConfigID']
        manifest = by_stage[stage]
        config = manifest['configurations'][name]
        identifier = row['DisplayConfigID']
        if (not isinstance(identifier, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}', identifier) or identifier in seen or
                (stage, name) in pairs or
                row['BatchID'] != manifest['batch_id'] or row['Algorithm'] != config['algorithm'] or
                not isinstance(config['params'], dict) or not math.isfinite(float(row['F1']))):
            raise ValueError('Invalid audited ranking evidence')
        seen.add(identifier)
        pairs.add((stage, name))
        build_pipeline(config)
        candidates.append({'config_id': identifier, 'canonical_config_id': name, 'stage': stage,
                           'algorithm': config['algorithm'], 'params': config['params'],
                           'cv_f1_mean': float(row['F1']), 'batch_id': row['BatchID'],
                           'parent_id': manifest['run_ids'][name]['parent']})
    if pairs != {(stage, name) for stage, manifest in by_stage.items() for name in manifest['configurations']}:
        raise ValueError('Incomplete audited configurations')
    return rank_configurations(candidates)


def _partition(context):
    import numpy as np
    indices = context['indices']
    if indices['row_index'].duplicated().any() or not indices['partition'].isin(['development', 'test']).all():
        raise ValueError('Invalid partition indices')
    result = {}
    for name in ('development', 'test'):
        rows = indices.loc[indices['partition'] == name, 'row_index'].sort_values().to_numpy()
        if (not np.issubdtype(rows.dtype, np.integer) or not len(rows) or
                rows.min() < 0 or rows.max() >= len(context['data'])):
            raise ValueError('Invalid partition positions')
        result[name] = rows
    if np.intersect1d(result['development'], result['test']).size:
        raise ValueError('Overlapping partitions')
    return result


def _row_hash(rows):
    import numpy as np
    return hashlib.sha256(np.asarray(rows, dtype='<i8').tobytes()).hexdigest()


def _receipt_path(root, path):
    return path.relative_to(root).as_posix()


def _predict(pipeline, algorithm, features):
    import numpy as np
    if algorithm in ('knn', 'bart'):
        return np.concatenate([pipeline.predict(features.iloc[start:start + 256])
                               for start in range(0, len(features), 256)])
    return pipeline.predict(features)


def _replay_saved(pipeline, algorithm, features):
    """Independently replay saved models on the already-consumed test partition."""
    import numpy as np
    if algorithm in ('knn', 'bart'):
        return np.concatenate([pipeline.predict(features.iloc[start:start + 256])
                               for start in range(0, len(features), 256)])
    return pipeline.predict(features)


def _verify_model(path, model, features, x):
    import joblib
    import numpy as np
    from project_tools.final_test.fitting import _json
    pipeline = joblib.load(path)
    if list(pipeline.named_steps) != ['scaler', 'classifier']:
        raise ValueError('Saved pipeline structure mismatch')
    scaler, classifier = pipeline.named_steps['scaler'], pipeline.named_steps['classifier']
    fresh = build_pipeline(model)
    params = _json(classifier.get_params())
    if (type(scaler) is not type(fresh.named_steps['scaler']) or
            type(classifier) is not type(fresh.named_steps['classifier']) or
            any(key not in params or params[key] != _json(value) for key, value in model['params'].items()) or
            not scaler.with_mean or not scaler.with_std or int(scaler.n_features_in_) != len(features) or
            int(scaler.n_samples_seen_) != len(x) or list(scaler.feature_names_in_) != features or
            not np.allclose(scaler.mean_, x.to_numpy().mean(axis=0)) or
            not np.allclose(scaler.var_, x.to_numpy().var(axis=0))):
        raise ValueError('Saved model parameters or scaler mismatch')
    return pipeline


def _check_saved(root, output, context, selection, receipt, hashes):
    """Audit saved bytes and metrics without fitting or predicting again."""
    import numpy as np
    import pandas as pd
    from rf_xgb_adjustments.training import score_predictions

    parts = _partition(context)
    features = selection['protocol']['data']['features']
    dev, test = parts['development'], parts['test']
    x = context['data'].iloc[dev].loc[:, features]
    truth = context['data'].iloc[test]['Class'].to_numpy()
    if not np.isin(truth, [0, 1]).all():
        raise ValueError('Invalid test labels')
    rows = []
    for model in selection['protocol']['models']:
        name = model['config_id']
        model_path = output / 'models' / name / 'pipeline.pkl'
        pred_path = output / 'results' / name / 'predictions.csv'
        metrics_path = output / 'results' / name / 'metrics.json'
        for path in (model_path, pred_path, metrics_path):
            if (path.resolve() != path or not path.is_file() or
                    hashes.get(_receipt_path(root, path)) != _sha(path)):
                raise ValueError('Final evidence hash or path mismatch')
        if (receipt['models'][name] != _receipt_path(root, model_path) or
                receipt['predictions'][name] != _receipt_path(root, pred_path) or
                receipt['results'][name] != _receipt_path(root, metrics_path)):
            raise ValueError('Receipt path mismatch')
        pipeline = _verify_model(model_path, model, features, x)
        saved = pd.read_csv(pred_path)
        if (list(saved.columns) != ['row_index', 'y_true', 'y_pred'] or
                not np.array_equal(saved['row_index'].to_numpy(), test) or
                not np.array_equal(saved['y_true'].to_numpy(), truth)):
            raise ValueError('Saved prediction identity mismatch')
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=2):
            replay = _replay_saved(pipeline, model['algorithm'], context['data'].iloc[test].loc[:, features])
        if not np.array_equal(replay, saved['y_pred'].to_numpy()):
            raise ValueError('Saved model predictions differ from prediction evidence')
        metrics = score_predictions(saved['y_true'], saved['y_pred'])
        if json.loads(metrics_path.read_text(encoding='utf-8')) != metrics:
            raise ValueError('Saved metrics mismatch')
        rows.append({'config_id': name, 'role': model['role'], 'algorithm': model['algorithm'],
                     'cv_f1_mean': model['cv_f1_mean'], **metrics})
    return rows


def audit_final(root, run_state, emit):
    """Read-only dynamic evidence audit for the future supervising guard."""
    from project_tools.all_stages.stages import load_current_inputs

    root = Path(root).resolve()
    record = state.load_run(root, run_state['run_id'])
    if record != run_state:
        raise ValueError('Stale run state')
    saved = record['development']['final']
    if saved['status'] != 'evaluated':
        raise ValueError('Final evaluation is not audited')
    receipt = ReceiptStore(root).read()
    if not receipt or receipt.get('status') not in ('evaluated', 'completed'):
        raise ValueError('Receipt is not evaluated')
    validated = development.run_development(root, record, '05', emit)
    ranking = _ranking(root, record, validated)
    selection_path = state._directory(root, record['run_id']) / 'selection.json'
    if selection_path.is_symlink() or _sha(selection_path) != saved['selection_sha256']:
        raise ValueError('Selection evidence changed')
    selection = json.loads(selection_path.read_text(encoding='utf-8'))
    context = load_current_inputs(root)
    parts = _partition(context)
    expected_models = [{**item, 'role': 'primary' if i == 0 else 'secondary'}
                       for i, item in enumerate(ranking[:3])]
    protocol = selection['protocol']
    if (selection['schema'] != 'reproduction-selection-v1' or
            selection['invocation_id'] != record['invocation_id'] or
            selection['ranking'] != ranking or selection['audited_rows'] != validated['cumulative_rows'] or
            selection['source_snapshot'] != record['development']['source_snapshot'] or
            selection['stage_proofs'] != [{'stage': entry['stage'], 'batch_id': entry['batch_id'],
                                           'proof_sha256': entry['proof_sha256']} for entry in validated['stages']] or
            protocol['schema'] != 'reproduction-dynamic-final-v1' or protocol['models'] != expected_models or
            protocol['data']['source_sha256'] != context['provenance']['source'] or
            protocol['data']['split_index_sha256'] != context['provenance']['index'] or
            protocol['data']['development_rows_sha256'] != _row_hash(parts['development']) or
            protocol['data']['test_rows_sha256'] != _row_hash(parts['test']) or
            protocol_digest(protocol) != saved['protocol_sha256']):
        raise ValueError('Selection or protocol binding mismatch')
    store = ReceiptStore(root)
    receipt = store._validate(protocol, saved['evaluation_id'], saved['owner_nonce'])
    if receipt['status'] not in ('evaluated', 'completed') or not receipt['test_consumed']:
        raise ValueError('Final receipt is not evaluated')
    output = root / 'artifacts/final_test/runs' / saved['evaluation_id']
    if output.resolve() != output:
        raise ValueError('Invalid final evaluation directory')
    rows = _check_saved(root, output, context, selection, receipt, saved['hashes'])
    return {'status': 'verified', 'evaluation_id': saved['evaluation_id'], 'rows': rows,
            'protocol_sha256': saved['protocol_sha256'], 'selection_sha256': saved['selection_sha256']}


def build_pipeline(config):
    """Construct the same scaler and estimator classes as the original comparison."""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    engine = _training_engine(Path(__file__).resolve().parents[2])
    constructors = {'dummy': engine.DummyClassifier, 'logistic': engine.LogisticRegression,
                    'tree': engine.DecisionTreeClassifier, 'random_forest': engine.RandomForestClassifier,
                    'knn': engine.KNeighborsClassifier, 'adaboost': engine.AdaBoostClassifier,
                    'gradient_boosting': engine.GradientBoostingClassifier, 'xgboost': engine.XGBClassifier,
                    'bart': engine.StochTreeBARTBinaryClassifier}
    if config['algorithm'] not in constructors:
        raise ValueError('Unsupported algorithm')
    classifier = constructors[config['algorithm']](**config['params'])
    return Pipeline([('scaler', StandardScaler()), ('classifier', classifier)])


def run_final(root, run_state, emit):
    """Execute one dynamic evaluation; guard must seal an evaluated receipt."""
    import joblib
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits
    from project_tools.all_stages.stages import load_current_inputs
    from rf_xgb_adjustments.training import score_predictions

    root = Path(root).resolve()
    record = state.load_run(root, run_state['run_id'])
    if (record != run_state or record.get('development', {}).get('status') != 'complete' or
            [entry['stage'] for entry in record['development'].get('stages', [])] != ['001', '002', '003']):
        raise ValueError('Completed development is required')
    store = ReceiptStore(root)
    existing = store.read()
    final_state = record['development'].get('final')
    if existing is not None and (not final_state or final_state.get('status') != 'evaluated' or
                                 existing.get('status') != 'completed'):
        raise ValueError('Global holdout receipt exists; human review required')
    if final_state and (final_state.get('status') != 'evaluated' or existing is None):
        raise ValueError('Incomplete final evaluation; automatic retry refused')
    verified = development.run_development(root, record, '05', emit)
    ranking = _ranking(root, record, verified)
    context = load_current_inputs(root)
    parts = _partition(context)
    features = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
    models = [{**candidate, 'role': 'primary' if index == 0 else 'secondary'}
              for index, candidate in enumerate(ranking[:3])]
    protocol = {'schema': 'reproduction-dynamic-final-v1', 'models': models,
                'data': {'source_sha256': context['provenance']['source'],
                         'split_index_sha256': context['provenance']['index'],
                         'features': features, 'target': 'Class',
                         'development_rows_sha256': _row_hash(parts['development']),
                         'test_rows_sha256': _row_hash(parts['test'])},
                'prediction_rule': 'existing pipeline.predict; no threshold tuning',
                'fit_rule': 'all development rows before test prediction',
                'metrics': {'positive_class': 1, 'confusion_labels': [0, 1]}}
    selection = {'schema': 'reproduction-selection-v1', 'invocation_id': record['invocation_id'],
                 'ranking': ranking, 'audited_rows': verified['cumulative_rows'], 'protocol': protocol,
                 'source_snapshot': record['development']['source_snapshot'],
                 'stage_proofs': [{'stage': entry['stage'], 'batch_id': entry['batch_id'],
                                   'proof_sha256': entry['proof_sha256']} for entry in verified['stages']]}
    selection_path = state._directory(root, record['run_id']) / 'selection.json'
    if existing is not None:
        receipt = store.load_completed(protocol)
        if (receipt['evaluation_id'] != final_state['evaluation_id'] or
                receipt['owner_nonce'] != final_state['owner_nonce'] or
                selection_path.is_symlink() or _sha(selection_path) != final_state['selection_sha256'] or
                json.loads(selection_path.read_text(encoding='utf-8')) != selection):
            raise ValueError('Completed selection or receipt mismatch')
        output = root / 'artifacts/final_test/runs' / receipt['evaluation_id']
        rows = _check_saved(root, output, context, selection, receipt, final_state['hashes'])
        return {'status': 'reused', 'selection': selection, 'rows': rows}
    _write_atomic(selection_path, selection)
    eid, nonce = uuid.uuid4().hex, uuid.uuid4().hex
    output = root / 'artifacts/final_test/runs' / eid
    if output.resolve() != output:
        raise ValueError('Invalid final run directory')
    output.mkdir(parents=True, exist_ok=False)
    record['development']['final'] = {'status': 'running', 'evaluation_id': eid,
                                      'owner_nonce': nonce, 'selection_sha256': _sha(selection_path),
                                      'fitted_ids': [], 'prediction_started_ids': [], 'predicted_ids': []}
    state._write(state._directory(root, record['run_id']) / 'state.json', record)
    claimed = False
    try:
        store.claim(protocol, eid, nonce)
        claimed = True
        dev = parts['development']
        x = context['data'].iloc[dev].loc[:, features]
        y = context['data'].iloc[dev]['Class']
        if not np.isin(y, [0, 1]).all() or len(set(y)) != 2:
            raise ValueError('Invalid development labels')
        paths, hashes = {}, {}
        for index, model in enumerate(models):
            event = {'config_id': model['config_id'], 'algorithm': model['algorithm'], 'total': len(models)}
            emit({**event, 'event': 'final_fit_started', 'completed': index})
            pipeline = build_pipeline(model)
            try:
                with threadpool_limits(limits=2):
                    pipeline.fit(x, y)
            except BaseException:
                emit({**event, 'event': 'final_fit_failed', 'completed': index})
                raise
            path = output / 'models' / model['config_id'] / 'pipeline.pkl'
            if not path.resolve().is_relative_to(output):
                raise ValueError('Invalid model path')
            path.parent.mkdir(parents=True, exist_ok=False)
            with path.open('xb') as stream:
                joblib.dump(pipeline, stream)
            _verify_model(path, model, features, x)
            paths[model['config_id']] = _receipt_path(root, path)
            hashes[paths[model['config_id']]] = _sha(path)
            record['development']['final']['fitted_ids'].append(model['config_id'])
            state._write(state._directory(root, record['run_id']) / 'state.json', record)
            emit({**event, 'event': 'final_fit_completed', 'completed': index + 1})
        if (_sha(selection_path) != record['development']['final']['selection_sha256'] or
                development.source_snapshot(root) != record['sources'] or
                development.capture_sources(root) != record['development']['source_snapshot']):
            raise ValueError('Selection or sources changed during fitting')
        development.run_development(root, record, '05', emit)
        store.mark_fitted(protocol, eid, nonce, paths)
        store.mark_consumed(protocol, eid, nonce)
        test = parts['test']
        test_data = context['data'].iloc[test]
        truth = test_data['Class'].to_numpy()
        predictions, results = {}, {}
        for model in models:
            name = model['config_id']
            if (_sha(selection_path) != record['development']['final']['selection_sha256'] or
                    _sha(root / paths[name]) != hashes[paths[name]]):
                raise ValueError('Selection or fitted model changed before prediction')
            pipeline = joblib.load(root / paths[name])
            record['development']['final']['prediction_started_ids'].append(name)
            state._write(state._directory(root, record['run_id']) / 'state.json', record)
            with threadpool_limits(limits=2):
                predicted = _predict(pipeline, model['algorithm'], test_data.loc[:, features])
            record['development']['final']['predicted_ids'].append(name)
            state._write(state._directory(root, record['run_id']) / 'state.json', record)
            metrics = score_predictions(truth, predicted)
            folder = output / 'results' / name
            folder.mkdir(parents=True, exist_ok=False)
            prediction_path, metrics_path = folder / 'predictions.csv', folder / 'metrics.json'
            pd.DataFrame({'row_index': test, 'y_true': truth, 'y_pred': predicted}).to_csv(prediction_path, index=False)
            _write_atomic(metrics_path, metrics)
            predictions[name], results[name] = _receipt_path(root, prediction_path), _receipt_path(root, metrics_path)
            hashes[predictions[name]], hashes[results[name]] = _sha(prediction_path), _sha(metrics_path)
            emit({'event': 'final_prediction_completed', 'config_id': name})
        if (_sha(selection_path) != record['development']['final']['selection_sha256'] or
                development.source_snapshot(root) != record['sources'] or
                development.capture_sources(root) != record['development']['source_snapshot']):
            raise ValueError('Selection or sources changed during prediction')
        receipt = store.mark_evaluated(protocol, eid, nonce, predictions, results)
        rows = _check_saved(root, output, context, selection, receipt, hashes)
        record['development']['final'].update(status='evaluated', hashes=hashes,
                                              protocol_sha256=protocol_digest(protocol))
        state._write(state._directory(root, record['run_id']) / 'state.json', record)
        return {'status': 'evaluated', 'selection': selection, 'rows': rows,
                'evaluation_id': eid, 'owner_nonce': nonce}
    except BaseException as error:
        if claimed:
            try:
                store.fail(protocol, eid, nonce)
            except Exception as failure:
                error.add_note(f'Could not record receipt failure: {failure}; human review required')
        try:
            record['development']['final'].update(status='failed', error_type=type(error).__name__,
                                                  error_message=str(error))
            state._write(state._directory(root, record['run_id']) / 'state.json', record)
        except Exception:
            pass
        raise

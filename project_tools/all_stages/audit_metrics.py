"""Validate saved development-fold CSV metrics without loading models."""
import ast
import json
import math
from pathlib import Path


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _close(actual, expected, label):
    try:
        actual, expected = float(actual), float(expected)
    except (TypeError, ValueError):
        raise ValueError(f'Invalid numeric value: {label}') from None
    _require(math.isfinite(actual) and math.isfinite(expected)
             and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12), label)


def _boolean(value):
    text = str(value).lower()
    _require(text in ('true', 'false'), 'Invalid precision flag')
    return text == 'true'


def validate_metrics(stage_result):
    """Return verified CSV evidence, not a complete records or model audit."""
    import pandas as pd
    from rf_xgb_adjustments.training import METRICS, score_predictions, summarize_folds, validate_oof

    stage = stage_result['stage']
    _require(stage in ('001', '002', '003'), 'Unknown stage')
    context = stage_result['context']
    configs = (context['configurations'] if stage == '001' else
               stage_result['bundle']['configurations'] if stage == '002' else
               stage_result['manifest']['configurations'])
    _require(len(configs) == {'001': 9, '002': 6, '003': 7}[stage], 'Configuration count mismatch')
    _require(configs == stage_result['manifest']['configurations'], 'Manifest configuration mismatch')
    batch = Path(stage_result['batch_dir']).resolve()
    _require(Path(stage_result['comparison_path']).resolve() == batch / 'comparison.csv',
             'Comparison path mismatch')
    data, indices = context['data'], context['indices']
    _require(data.index.equals(pd.RangeIndex(len(data))), 'Data index is not positional')
    _require(not indices.row_index.duplicated().any() and not indices.row_index.isna().any()
             and set(indices.row_index) == set(range(len(data)))
             and indices.partition.isin(['development', 'test']).all(), 'Invalid split indices')
    dev = indices.loc[indices.partition == 'development', ['row_index', 'validation_fold']].copy()
    _require(not dev.validation_fold.isna().any() and set(dev.validation_fold) == set(range(5)),
             'Invalid development folds')
    comparison = pd.read_csv(batch / 'comparison.csv')
    _require(not comparison.config_id.duplicated().any() and len(comparison) == len(configs)
             and set(comparison.config_id) == set(configs), 'Comparison configuration mismatch')
    comparison = comparison.set_index('config_id')
    displays = stage_result.get('display_config_ids', {})
    if displays:
        _require(stage == '002' and set(displays) == set(configs)
                 and all(displays[name] == name.removesuffix('_001') + '_002' for name in configs),
                 'Invalid display mapping')
    rows, verified = [], {}
    for name, config in configs.items():
        _require(isinstance(name, str) and Path(name).name == name and name not in ('.', '..'),
                 'Invalid configuration ID')
        oof_path, fold_path = batch / f'{name}_oof.csv', batch / f'{name}_folds.csv'
        _require(oof_path.resolve().parent == batch and fold_path.resolve().parent == batch,
                 'Evidence path escapes batch')
        oof = pd.read_csv(oof_path)
        _require(list(oof.columns) == ['row_index', 'fold', 'y_true', 'y_pred'], 'Invalid OOF columns')
        validate_oof(oof, dev, data['Class'])
        folds = pd.read_csv(fold_path)
        _require(len(folds) == 5 and not folds.fold.duplicated().any()
                 and set(folds.fold) == set(range(5)), 'Invalid fold rows')
        folds = folds.set_index('fold', drop=False)
        _require(comparison.loc[name, 'algorithm'] == config['algorithm'], 'Algorithm mismatch')
        scores, models = [], []
        for fold in range(5):
            record = folds.loc[fold]
            part = oof[oof.fold == fold]
            score = score_predictions(part.y_true, part.y_pred)
            scores.append(score)
            for metric in METRICS:
                _close(record[metric], score[metric], f'{name} fold {fold} {metric}')
            _require(_boolean(record['precision_undefined']) == score['precision_undefined'],
                     'Precision flag mismatch')
            if 'confusion_matrix' in folds.columns:
                try:
                    matrix = ast.literal_eval(record['confusion_matrix'])
                except (ValueError, SyntaxError, TypeError):
                    raise ValueError('Invalid confusion matrix') from None
                _require(matrix == score['confusion_matrix'], 'Confusion matrix mismatch')
            train_ids = dev.loc[dev.validation_fold != fold, 'row_index']
            val_ids = dev.loc[dev.validation_fold == fold, 'row_index']
            counts = {'train_rows': len(train_ids), 'validation_rows': len(val_ids),
                      'train_frauds': int(data.iloc[train_ids]['Class'].sum()),
                      'validation_frauds': int(data.iloc[val_ids]['Class'].sum()),
                      'scaler_samples': len(train_ids)}
            for key, value in counts.items():
                _close(record[key], value, f'{name} fold {fold} {key}')
            model = (batch / name / f'fold_{fold}' / 'pipeline.pkl').resolve()
            _require(model == batch / name / f'fold_{fold}' / 'pipeline.pkl' and model.is_file(),
                     'Missing or foreign fold model')
            models.append(str(model))
        summary = summarize_folds(scores)
        for key, value in summary.items():
            _close(comparison.loc[name, key], value, f'{name} {key}')
        rows.append({'Stage': stage, 'Algorithm': config['algorithm'], 'CanonicalConfigID': name,
                     'DisplayConfigID': displays.get(name, name), 'Recall': summary['cv_recall_mean'],
                     'Precision': summary['cv_precision_mean'], 'F1': summary['cv_f1_mean'],
                     'Accuracy': summary['cv_accuracy_mean'], 'BatchID': stage_result['batch_id']})
        # pandas handles nested CSV strings and missing optional detail as JSON values.
        verified[name] = {'configuration': config,
                          'folds': json.loads(folds.to_json(orient='records', double_precision=15)),
                          'oof': json.loads(oof.to_json(orient='records', double_precision=15)),
                          'models': models}
    return {'rows': rows, 'configurations': verified}

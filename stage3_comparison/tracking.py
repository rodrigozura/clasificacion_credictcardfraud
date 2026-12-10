"""Persist a single Stage 3 configuration; callers own provenance and audit."""

import json
from pathlib import Path

import joblib
import pandas as pd

from rf_xgb_adjustments.training import FEATURES, METRICS
from rf_xgb_adjustments.tracking import _matrix_plot
from .training import build_pipeline, fit_development_folds


def record_configuration(data, indices, config_id, configuration, batch_dir, tracker, metadata):
    """Fit five development folds and log each fitted pipeline under a child run.

    This is a low-level primitive, not an audited or publishable batch runner.
    """
    batch_dir = Path(batch_dir)
    batch_dir.mkdir(parents=True, exist_ok=True)
    batch_id = batch_dir.name
    algorithm = configuration['algorithm']
    tags = {'comparison_scope': 'stage3_comparison', 'logical_stage': '003',
            'source_batch_id': metadata['source_batch_id'],
            'source_config_id': configuration['source'],
            'reference_config_id': configuration['reference']}
    params = {key: str(value) for key, value in build_pipeline(configuration).get_params(deep=True).items()
              if key.startswith(('classifier__', 'scaler__'))}
    children = []

    def child_context(fold):
        return tracker.child(batch_id, config_id, algorithm, fold, tags)

    def persist(pipeline, info, _oof_part, run):
        run_id = run.info.run_id
        children.append(run_id)
        info['child_run_id'] = run_id
        info['get_params'] = {key: str(value) for key, value in pipeline.get_params(deep=True).items()}
        info['features'] = FEATURES
        tracker.log_params(params)
        tracker.log_metrics({**{f'val_{key}': info[key] for key in METRICS},
                             'fit_seconds': info['fit_seconds'],
                             'prediction_seconds': info['prediction_seconds']})
        directory = batch_dir / config_id / f"fold_{info['fold']}"
        directory.mkdir(parents=True, exist_ok=True)
        model = directory / 'pipeline.pkl'
        matrix = directory / 'confusion_matrix.png'
        joblib.dump(pipeline, model)
        _matrix_plot(info['confusion_matrix'], matrix, f"{config_id} fold {info['fold']}")
        (directory / 'fold_evidence.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
        tracker.log_dict(info, 'fold_evidence.json')
        tracker.log_artifact(model, 'model')
        tracker.log_artifact(matrix)

    with tracker.parent(batch_id, config_id, algorithm, tags) as parent:
        parent_id = parent.info.run_id
        tracker.log_params(params)
        tracker.log_dict(configuration, 'configuration.json')
        tracker.log_dict(metadata, 'metadata.json')
        result = fit_development_folds(data, indices, configuration, fold_context=child_context,
                                       fold_sink=persist, retain_pipelines=False)
        folds = batch_dir / f'{config_id}_folds.csv'
        oof = batch_dir / f'{config_id}_oof.csv'
        matrix = batch_dir / f'{config_id}_oof_confusion.png'
        pd.DataFrame(result['folds']).to_csv(folds, index=False)
        result['oof'].to_csv(oof, index=False)
        _matrix_plot(result['oof_score']['confusion_matrix'], matrix, f'{config_id} OOF')
        tracker.log_metrics(result['summary'])
        tracker.log_dict(result['oof_score'], 'oof_score.json')
        for path in (folds, oof, matrix):
            tracker.log_artifact(path)
    return {'summary': result['summary'], 'runs': {'parent': parent_id, 'children': children},
            'oof': result['oof'], 'evidence': result['folds']}

"""Record one development-CV configuration in nested local tracking runs."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .training import FEATURES, METRICS, build_pipeline, fit_development_folds


SOURCE_BATCH_ID = '28e3a0623b1e48d6b258e16a8f877c50'  # Legacy identifier, not the default source.


def _matrix_plot(matrix, path, title):
    fig, ax = plt.subplots(figsize=(4, 4))
    image = ax.imshow(matrix, cmap='Blues')
    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(matrix[row][col]), ha='center', va='center',
                    color='white' if matrix[row][col] > np.max(matrix) / 2 else 'black')
    ax.set(xticks=[0, 1], yticks=[0, 1], xlabel='Predicted class', ylabel='Actual class', title=title)
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def record_configuration(data, indices, config_id, configuration, batch_dir, tracker, tags, metadata):
    """Fit and persist five folds under one actual parent and five child runs.

    Caller owns input provenance validation, batch creation and publication.
    """
    batch_dir = Path(batch_dir)
    batch_dir.mkdir(parents=True, exist_ok=True)
    batch_id = batch_dir.name
    algorithm = configuration['algorithm']
    # Reserved tags belong to LocalTracking; callers cannot change run roles.
    reserved = {'batch_id', 'config_id', 'algorithm', 'stage', 'role', 'fold'}
    safe_tags = {key: value for key, value in (tags or {}).items() if key not in reserved}
    safe_tags.update({'comparison_scope': 'rf_xgb_adjustments', 'source_batch_id': metadata['source_batch_id'],
                      'source_config_id': configuration['source_config_id']})
    params = {key: str(value) for key, value in build_pipeline(configuration).get_params(deep=True).items()
              if key.startswith(('classifier__', 'scaler__'))}
    children, fold_paths = [], []
    requirements = {'versions': metadata.get('versions', {}), 'input_features': FEATURES,
                    'load': 'joblib.load(model/pipeline.pkl)', 'role': 'cv_fold_not_final_model'}

    # El contexto vincula cada fold a un run hijo del resumen padre.
    def child_context(fold):
        return tracker.child(batch_id, config_id, algorithm, fold, safe_tags)

    # El callback guarda métricas, advertencias, matriz y pipeline de cada fold.
    def persist(pipeline, info, oof_part, run):
        run_id = run.info.run_id
        children.append(run_id)
        info['child_run_id'] = run_id
        info['get_params'] = {key: str(value) for key, value in pipeline.get_params(deep=True).items()}
        tracker.log_params(params)
        tracker.log_metrics({**{f'val_{key}': info[key] for key in METRICS},
                             'fit_seconds': info['fit_seconds'], 'prediction_seconds': info['prediction_seconds']})
        tracker.log_dict(info, 'fold_evidence.json')
        fold_dir = batch_dir / config_id / f"fold_{info['fold']}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        # Ruta local batch/configuración/fold/pipeline.pkl; también se copia a MLflow.
        model = fold_dir / 'pipeline.pkl'
        matrix = fold_dir / 'confusion_matrix.png'
        requirement_path = fold_dir / 'requirements.json'
        joblib.dump(pipeline, model)
        requirement_path.write_text(json.dumps(requirements, indent=2), encoding='utf-8')
        _matrix_plot(info['confusion_matrix'], matrix, f"{config_id} fold {info['fold']}")
        tracker.log_artifact(matrix)
        tracker.log_artifact(model, 'model')
        tracker.log_dict(requirements, 'model/requirements.json')
        fold_paths.append({'pipeline': str(model), 'confusion_matrix': str(matrix),
                           'requirements': str(requirement_path)})

    # El padre agrupa los cinco hijos y registra el resumen, no un modelo final.
    with tracker.parent(batch_id, config_id, algorithm, safe_tags) as parent:
        parent_id = parent.info.run_id
        tracker.log_params(params)
        tracker.log_dict(metadata, 'metadata.json')
        tracker.log_dict(configuration, 'configuration.json')
        # Delegación real del entrenamiento, no solo escritura de archivos.
        result = fit_development_folds(data, indices, configuration, fold_context=child_context,
                                       fold_sink=persist, retain_pipelines=False)
        paths = {'folds': str(batch_dir / f'{config_id}_folds.csv'),
                 'oof': str(batch_dir / f'{config_id}_oof.csv'),
                 'oof_confusion': str(batch_dir / f'{config_id}_oof_confusion.png'),
                 'fold_artifacts': fold_paths}
        pd.DataFrame(result['folds']).to_csv(paths['folds'], index=False)
        result['oof'].to_csv(paths['oof'], index=False)
        _matrix_plot(result['oof_score']['confusion_matrix'], paths['oof_confusion'], f'{config_id} OOF')
        tracker.log_metrics(result['summary'])
        tracker.log_dict(result['oof_score'], 'oof_score.json')
        for name in ('folds', 'oof', 'oof_confusion'):
            tracker.log_artifact(paths[name])
    return {'summary': result['summary'], 'runs': {'parent': parent_id, 'children': children},
            'artifact_paths': paths, 'oof': result['oof'], 'oof_score': result['oof_score'],
            'evidence': result['folds']}

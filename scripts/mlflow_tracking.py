"""Explicitly local, nested MLflow tracking for development CV only."""
from pathlib import Path
import os

import mlflow
from mlflow import MlflowClient


class LocalTracking:
    """Own one SQLite database and artifact directory beneath ``root``."""

    def __init__(self, root, experiment_name='creditcardfraud'):
        if mlflow.active_run() is not None or os.environ.get('MLFLOW_RUN_ID'):
            raise RuntimeError('Refusing to attach to an ambient MLflow run or run ID')
        root = Path(root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        self.artifact_root = root / 'artifacts'
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        # SQLAlchemy's SQLite URL uses an absolute filesystem path, not a file URI.
        self.uri = 'sqlite:///' + (root / 'mlflow.db').as_posix()
        mlflow.set_tracking_uri(self.uri)
        self.client = MlflowClient(tracking_uri=self.uri)
        experiment = self.client.get_experiment_by_name(experiment_name)
        location = self.artifact_root.as_uri()
        if experiment is None:
            self.experiment_id = self.client.create_experiment(experiment_name, artifact_location=location)
        else:
            if experiment.artifact_location.rstrip('/') != location.rstrip('/'):
                raise ValueError('Existing experiment has an unexpected artifact location')
            self.experiment_id = experiment.experiment_id

    def parent(self, batch, config, algorithm, tags=None):
        if os.environ.get('MLFLOW_RUN_ID') or mlflow.active_run() is not None:
            raise RuntimeError('Refusing an ambient MLflow run or run ID')
        mlflow.set_tracking_uri(self.uri)
        values = {'batch_id': batch, 'config_id': config, 'algorithm': algorithm,
                  'stage': 'cv', 'role': 'cv_summary', **(tags or {})}
        return mlflow.start_run(experiment_id=self.experiment_id, run_name=config, tags=values)

    def child(self, batch, config, algorithm, fold, tags=None):
        if os.environ.get('MLFLOW_RUN_ID') or mlflow.active_run() is None:
            raise RuntimeError('A fresh local parent run is required')
        values = {'batch_id': batch, 'config_id': config, 'algorithm': algorithm,
                  'fold': str(fold), 'stage': 'cv', 'role': 'cv_fold', **(tags or {})}
        return mlflow.start_run(experiment_id=self.experiment_id, run_name=f'{config}_fold_{fold}',
                                nested=True, tags=values)

    @staticmethod
    def log_params(values):
        mlflow.log_params(values)

    @staticmethod
    def log_metrics(values):
        mlflow.log_metrics(values)

    @staticmethod
    def log_dict(values, path):
        mlflow.log_dict(values, path)

    @staticmethod
    def log_artifact(path, artifact_path=None):
        mlflow.log_artifact(str(path), artifact_path=artifact_path)

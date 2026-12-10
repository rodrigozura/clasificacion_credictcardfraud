"""Development-fold training primitives; no tracking or production orchestration."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from rf_xgb_adjustments.training import fit_development_folds as _fit_development_folds


class BoundedPredictionPipeline(Pipeline):
    """Preserve row order while limiting kNN prediction batches to 256 rows."""

    def predict(self, X, **params):
        if not isinstance(self.named_steps['classifier'], KNeighborsClassifier):
            return super().predict(X, **params)
        predictions = []
        for start in range(0, len(X), 256):
            block = X.iloc[start:start + 256] if hasattr(X, 'iloc') else X[start:start + 256]
            predictions.append(super().predict(block, **params))
        if not predictions:
            raise ValueError('Cannot predict an empty validation set')
        return np.concatenate(predictions)


def build_pipeline(config):
    """Build a fresh scaler and classifier from one resolved configuration."""
    constructors = {'random_forest': RandomForestClassifier, 'knn': KNeighborsClassifier,
                    'logistic': LogisticRegression, 'tree': DecisionTreeClassifier,
                    'xgboost': XGBClassifier}
    if config['algorithm'] not in constructors:
        raise ValueError(f"Unsupported algorithm: {config['algorithm']}")
    classifier = constructors[config['algorithm']](**config['params'])
    return BoundedPredictionPipeline([('scaler', StandardScaler()), ('classifier', classifier)])


def fit_development_folds(data, indices, config, *, fold_context=None, fold_sink=None,
                          retain_pipelines=True):
    """Fit only development folds and return fold, OOF, summary and pipeline evidence."""
    with threadpool_limits(limits=2):
        return _fit_development_folds(data, indices, config, pipeline_factory=build_pipeline,
                                      fold_context=fold_context, fold_sink=fold_sink,
                                      retain_pipelines=retain_pipelines)

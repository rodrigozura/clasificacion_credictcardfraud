"""Isolated subprocess fixture; patches only copies and a test-only Python startup hook."""
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = '76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89'

HOOK = r'''
import os
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from stochtree import StochTreeBARTBinaryClassifier

class SyntheticForest:
    num_trees = 200

class SyntheticBart:
    num_gfr, num_burnin, num_mcmc, num_chains, keep_every, num_samples = 0, 250, 250, 4, 1, 16
    forest_container_mean = SyntheticForest()
    def predict(self, x, **kwargs):
        return np.tile(np.arange(16, dtype=float), (len(x), 1))

def fit(self, x, y, **kwargs):
    with open(os.environ['REPRO_TEST_FITS'], 'a', encoding='utf-8') as stream:
        stream.write(type(self).__name__ + '\n')
    if not isinstance(self, XGBClassifier):
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = x.shape[1]
    if isinstance(self, KNeighborsClassifier):
        self._fit_method, self.effective_metric_ = 'brute', 'euclidean'
    if isinstance(self, (RandomForestClassifier, AdaBoostClassifier)):
        self.estimators_ = [DecisionTreeClassifier()]
    if isinstance(self, AdaBoostClassifier):
        self.estimator_ = DecisionTreeClassifier()
    if isinstance(self, GradientBoostingClassifier):
        self.estimators_ = np.array([[DecisionTreeClassifier()]])
        self.n_estimators_ = 1
    if isinstance(self, StochTreeBARTBinaryClassifier):
        self.model_ = SyntheticBart()
    return self

def predict(self, x, **kwargs):
    return np.zeros(len(x), dtype=int)

DecisionTreeClassifier.get_depth = lambda self: 1
DecisionTreeClassifier.get_n_leaves = lambda self: 2
XGBClassifier.__sklearn_is_fitted__ = lambda self: True
StochTreeBARTBinaryClassifier.__getstate__ = lambda self: dict(self.__dict__)
StochTreeBARTBinaryClassifier.__setstate__ = lambda self, state: self.__dict__.update(state)
for cls in (DummyClassifier, AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier,
            LogisticRegression, KNeighborsClassifier, DecisionTreeClassifier, XGBClassifier,
            StochTreeBARTBinaryClassifier):
    cls.fit, cls.predict = fit, predict
'''


def make_fixture(directory):
    base = Path(directory).resolve()
    root = base / 'creditcardfraud'
    root.mkdir()
    for name in ('scripts', 'configs', 'rf_xgb_adjustments', 'stage3_comparison', 'project_tools'):
        shutil.copytree(ROOT / name, root / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'tests'))
    for name in ('requirements.txt', '04_entrenamiento_comparacion.ipynb'):
        shutil.copy2(ROOT / name, root / name)
    source = base / 'creditcard.csv'
    with source.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['Time', *[f'V{i}' for i in range(1, 29)], 'Amount', 'Class'])
        for row in range(200):
            writer.writerow([row, *[row + i for i in range(1, 29)], row + 100, row % 2])
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    for name in ('scripts/train_comparison.py', 'project_tools/reproduction/preflight.py'):
        path = root / name
        path.write_text(path.read_text(encoding='utf-8').replace(ORIGINAL, digest), encoding='utf-8')
    hook = base / 'hook'
    hook.mkdir()
    (hook / 'sitecustomize.py').write_text(HOOK, encoding='utf-8')
    env = dict(os.environ, PYTHONPATH=str(hook), REPRO_TEST_FITS=str(base / 'fits.txt'),
               PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    return root, env


def run(root, env, *args):
    return subprocess.run([sys.executable, '-m', 'project_tools.reproduce', *args], cwd=root,
                          env=env, capture_output=True, text=True, timeout=600)

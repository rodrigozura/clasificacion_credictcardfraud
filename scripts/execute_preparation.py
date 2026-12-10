"""Execute and check the fold-local preparation notebook."""
import hashlib
import json
import os
from pathlib import Path
import sys

import nbformat
import numpy as np
import pandas as pd
from jupyter_client import KernelManager
from nbclient import NotebookClient

from execute_eda import LocalKernelSpecs, digest
from academic_split import validate_split
from prepare_features import FEATURES, TARGET

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / '03_preparacion_variables.ipynb'
SOURCE = ROOT.parent / 'creditcard.csv'
INDEX = ROOT / 'artifacts/splits/academic_indices.csv'
SPLIT_MANIFEST = ROOT / 'artifacts/splits/academic_manifest.json'
PREP_MANIFEST = ROOT / 'artifacts/preparation/preparation_manifest.json'
HELPERS = ['scripts/prepare_features.py', 'scripts/academic_split.py',
           'scripts/execute_eda.py', 'scripts/execute_preparation.py']
EXPECTED_SOURCE = '76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89'


def snapshot():
    return {'source': digest(SOURCE), 'index': digest(INDEX), 'split_manifest': digest(SPLIT_MANIFEST),
            'helpers': {name: digest(ROOT / name) for name in HELPERS}}


def fingerprint(notebook):
    code = [cell.source for cell in notebook.cells if cell.cell_type == 'code']
    return hashlib.sha256(json.dumps(code, ensure_ascii=False).encode('utf-8')).hexdigest()


def validate(notebook, inputs):
    nbformat.validate(notebook)
    cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
    if not cells or any(cell.execution_count is None for cell in cells):
        raise ValueError('Notebook contains unexecuted cells')
    outputs = [output for cell in cells for output in cell.outputs]
    if any(output.output_type == 'error' for output in outputs):
        raise ValueError('Notebook contains error outputs')
    images = sum('image/png' in output.get('data', {}) for output in outputs)
    if not images:
        raise ValueError('Notebook has no rendered figure')
    meta = notebook.metadata.get('preparation_execution', {})
    if meta.get('inputs') != inputs or meta.get('code_sha256') != fingerprint(notebook):
        raise ValueError('Notebook code or preparation inputs changed since execution')
    if Path(meta.get('python', '')).resolve() != Path(sys.executable).resolve():
        raise ValueError('Notebook interpreter does not match current interpreter')
    if meta.get('manifest_sha256') != digest(PREP_MANIFEST):
        raise ValueError('Preparation manifest changed since execution')
    manifest = json.loads(PREP_MANIFEST.read_text(encoding='utf-8'))
    if (manifest['source_sha256'] != inputs['source'] or manifest['split_index_sha256'] != inputs['index']
            or manifest['split_manifest_sha256'] != inputs['split_manifest'] or manifest['helper_sha256'] != inputs['helpers']):
        raise ValueError('Manifest input fingerprints do not match')
    if manifest['features'] != FEATURES or manifest['target'] != TARGET or manifest['test_transformed'] is not False:
        raise ValueError('Manifest preparation policy mismatch')
    if manifest['scaler'] != {'name': 'StandardScaler', 'with_mean': True, 'with_std': True}:
        raise ValueError('Unexpected scaler policy')
    split = json.loads(SPLIT_MANIFEST.read_text(encoding='utf-8'))
    if split['source_sha256'] != inputs['source'] or split['index_sha256'] != inputs['index']:
        raise ValueError('Split provenance mismatch')
    data = pd.read_csv(SOURCE)
    indices = pd.read_csv(INDEX)
    validate_split(data, indices)
    folds = manifest['folds']
    if len(folds) != 5 or [item['fold'] for item in folds] != list(range(5)):
        raise ValueError('Invalid preparation fold summaries')
    for fold, item in enumerate(folds):
        dev = indices.partition == 'development'
        train = indices.loc[dev & (indices.validation_fold != fold), 'row_index'].to_numpy()
        val = indices.loc[dev & (indices.validation_fold == fold), 'row_index'].to_numpy()
        row_hash = hashlib.sha256(train.astype('<i8').tobytes()).hexdigest()
        if (item['training_rows_sha256'] != row_hash or item['train_rows'] != len(train)
                or item['validation_rows'] != len(val) or item['scaler_samples'] != len(train)
                or item['train_frauds'] != int(data.iloc[train]['Class'].sum())
                or item['validation_frauds'] != int(data.iloc[val]['Class'].sum())
                or not np.isfinite(item['max_media_train']) or item['max_media_train'] > 1e-8):
            raise ValueError(f'Inconsistent preparation evidence for fold {fold}')
    print(f'Validated: {len(cells)} code cells, {images} figures, 5 development folds; test untransformed')
    print(f'Source SHA-256: {inputs["source"]}; split index SHA-256: {inputs["index"]}')


def main():
    if sys.argv[1:] not in ([], ['--check-only']):
        raise SystemExit('Usage: execute_preparation.py [--check-only]')
    before = snapshot()
    if before['source'] != EXPECTED_SOURCE:
        raise ValueError('Unexpected source CSV checksum')
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    if not sys.argv[1:]:
        os.environ['PREP_EXPECTED_PYTHON'] = str(Path(sys.executable).resolve())
        manager = KernelManager(kernel_name='python3', kernel_spec_manager=LocalKernelSpecs())
        client = NotebookClient(notebook, timeout=1800, kernel_name='python3',
                                resources={'metadata': {'path': str(ROOT)}}, km=manager)
        try:
            client.execute()
        finally:
            if client.kc is not None:
                client.kc.stop_channels()
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
        after = snapshot()
        print(f'Input fingerprints before: {before}\nInput fingerprints after: {after}')
        if before != after:
            raise ValueError('Input or helper changed during execution; notebook not saved')
        notebook.metadata['preparation_execution'] = {'inputs': before, 'code_sha256': fingerprint(notebook),
            'python': str(Path(sys.executable).resolve()), 'manifest_sha256': digest(PREP_MANIFEST)}
        validate(notebook, after)
        nbformat.write(notebook, NOTEBOOK)
        print('Executed notebook saved.')
    else:
        validate(notebook, before)
        print('Check-only validates saved outputs and fingerprints; it does not execute the notebook.')


if __name__ == '__main__':
    main()

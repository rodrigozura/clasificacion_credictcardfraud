"""Execute or audit the saved development-only training notebook."""
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path

import mlflow
import nbformat
import numpy as np
import pandas as pd
from jupyter_client import KernelManager
from nbclient import NotebookClient
from mlflow import MlflowClient

from execute_eda import LocalKernelSpecs
from train_comparison import load_inputs, score_predictions, sha256

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / '04_entrenamiento_comparacion.ipynb'
TRAINING = ROOT / 'artifacts/training'
INPUTS = [ROOT.parent / 'creditcard.csv', ROOT / 'artifacts/splits/academic_indices.csv',
          ROOT / 'artifacts/splits/academic_manifest.json',
          ROOT / 'artifacts/preparation/preparation_manifest.json', ROOT / 'configs/training.json']
METRICS = ('accuracy', 'precision', 'recall', 'f1')


def code_hash(notebook):
    code = [cell.source for cell in notebook.cells if cell.cell_type == 'code']
    return hashlib.sha256(json.dumps(code, ensure_ascii=False).encode('utf-8')).hexdigest()


def snapshot():
    paths = INPUTS + [ROOT / name for name in ('eda_fraude.ipynb', '02_separacion_validacion.ipynb',
             '03_preparacion_variables.ipynb', 'scripts/execute_training.py',
             'scripts/train_comparison.py', 'scripts/mlflow_tracking.py')]
    paths += list((ROOT / 'artifacts/splits').glob('*')) + list((ROOT / 'artifacts/preparation').glob('*'))
    paths += [p for p in (ROOT / 'scripts').glob('*.py') if p.name not in
              {'execute_training.py', 'train_comparison.py', 'mlflow_tracking.py'}]
    paths += [p for p in (ROOT / 'tests').glob('*.py') if p.name not in
              {'test_training_comparison.py', 'test_mlflow_tracking.py'}]
    return {str(path.resolve()): sha256(path) for path in sorted(set(paths)) if path.is_file()}


def equal(actual, expected, label):
    if not np.isclose(float(actual), float(expected), rtol=1e-10, atol=1e-12):
        raise ValueError(f'{label} mismatch: {actual} != {expected}')


def audit(notebook, manifest, before, saved_hashes=None):
    nbformat.validate(notebook)
    cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
    if not cells or any(cell.execution_count is None for cell in cells):
        raise ValueError('Unexecuted notebook cells')
    outputs = [out for cell in cells for out in cell.outputs]
    if any(out.output_type == 'error' for out in outputs):
        raise ValueError('Notebook has error output')
    figures = sum('image/png' in out.get('data', {}) for out in outputs)
    data, indices, configurations, hashes = load_inputs(*INPUTS)
    if figures < len(configurations):
        raise ValueError('Missing OOF matrix figures')
    hashes.update({'notebook_code': code_hash(notebook), 'runner': sha256(__file__)})
    if manifest['provenance'] != hashes or manifest['configurations'] != configurations:
        raise ValueError('Training provenance or configuration changed')
    if manifest['seed'] != 42 or manifest['std_ddof'] != 0 or manifest['n_splits'] != 5:
        raise ValueError('Unexpected CV policy')
    batch_dir = (TRAINING / 'batches' / manifest['batch_id']).resolve()
    if Path(manifest['batch_dir']).resolve() != batch_dir:
        raise ValueError('Batch path mismatch')
    if json.loads((batch_dir / 'manifest.json').read_text(encoding='utf-8')) != manifest:
        raise ValueError('Batch manifest differs from candidate')
    expected_uri = 'sqlite:///' + (TRAINING / 'mlflow/mlflow.db').resolve().as_posix()
    if manifest['tracking_uri'] != expected_uri or manifest['artifact_root'] != (TRAINING / 'mlflow/artifacts').resolve().as_uri():
        raise ValueError('Tracking store is not the owned local store')
    mlflow.set_tracking_uri(expected_uri)
    client = MlflowClient(tracking_uri=expected_uri)
    experiment = client.get_experiment(manifest['experiment_id'])
    if experiment.name != 'creditcardfraud' or experiment.artifact_location.rstrip('/') != manifest['artifact_root'].rstrip('/'):
        raise ValueError('Unexpected experiment or artifact root')
    dev = indices[indices.partition == 'development'].sort_values('row_index')
    reference = dev[['row_index', 'validation_fold']].reset_index(drop=True)
    comparison = pd.read_csv(batch_dir / 'comparison.csv').set_index('config_id')
    artifacts = {}
    for path in sorted(batch_dir.rglob('*')):
        if path.is_file():
            artifacts[str(path.relative_to(batch_dir))] = sha256(path)
    if saved_hashes is not None and artifacts != saved_hashes:
        raise ValueError('Saved batch artifact checksum mismatch')
    for config_id in configurations:
        record = manifest['run_ids'][config_id]
        parent = client.get_run(record['parent'])
        if parent.info.status != 'FINISHED' or parent.info.experiment_id != manifest['experiment_id']:
            raise ValueError('Invalid parent status or experiment')
        if parent.data.tags.get('role') != 'cv_summary' or parent.data.tags.get('batch_id') != manifest['batch_id']:
            raise ValueError('Invalid parent tags')
        if len(record['children']) != 5 or len(set(record['children'])) != 5:
            raise ValueError('Expected five unique children')
        oof = pd.read_csv(batch_dir / f'{config_id}_oof.csv').sort_values('row_index').reset_index(drop=True)
        if oof.row_index.duplicated().any() or not oof[['row_index', 'fold']].equals(reference.rename(columns={'validation_fold': 'fold'})):
            raise ValueError('OOF coverage or saved folds differ')
        if not np.array_equal(oof.y_true.to_numpy(), data.iloc[oof.row_index.to_numpy()].Class.to_numpy()):
            raise ValueError('OOF labels differ from source')
        fold_table = pd.read_csv(batch_dir / f'{config_id}_folds.csv').set_index('fold')
        matrices = []
        for run_id in record['children']:
            child = client.get_run(run_id)
            fold = int(child.data.tags['fold'])
            if (child.info.status != 'FINISHED' or child.info.experiment_id != manifest['experiment_id']
                    or child.data.tags.get('role') != 'cv_fold' or child.data.tags.get('config_id') != config_id
                    or child.data.tags.get('batch_id') != manifest['batch_id']
                    or child.data.tags.get('mlflow.parentRunId') != record['parent']):
                raise ValueError('Invalid child hierarchy or tags')
            subset = oof[oof.fold == fold]
            scores = score_predictions(subset.y_true, subset.y_pred)
            for metric in METRICS:
                equal(child.data.metrics[f'val_{metric}'], scores[metric], f'{config_id} fold {fold} {metric}')
                equal(fold_table.loc[fold, metric], scores[metric], 'fold CSV metric')
            evidence = json.loads(Path(client.download_artifacts(run_id, 'fold_evidence.json')).read_text(encoding='utf-8'))
            if evidence['confusion_matrix'] != scores['confusion_matrix'] or evidence['precision_undefined'] != scores['precision_undefined']:
                raise ValueError('Fold evidence disagrees with predictions')
            train = dev[dev.validation_fold != fold].row_index.to_numpy()
            if (evidence['training_rows_sha256'] != hashlib.sha256(train.astype('<i8').tobytes()).hexdigest()
                    or evidence['scaler_samples'] != len(train) or evidence['validation_rows'] != len(subset)):
                raise ValueError('Fold training provenance mismatch')
            if child.data.params.get('seed') != '42' or child.data.params.get('scaler__with_mean') != 'True':
                raise ValueError('Missing seed or scaler parameters')
            for file in ('pipeline.pkl', 'confusion_matrix.png'):
                remote = f'model/{file}' if file == 'pipeline.pkl' else file
                local = batch_dir / config_id / f'fold_{fold}' / file
                if sha256(client.download_artifacts(run_id, remote)) != sha256(local):
                    raise ValueError('Logged artifact differs from batch artifact')
            client.download_artifacts(run_id, 'model/requirements.json')
            matrices.append(np.array(scores['confusion_matrix']))
        for metric in METRICS:
            for suffix, value in [('mean', fold_table[metric].mean()), ('std', fold_table[metric].std(ddof=0))]:
                key = f'cv_{metric}_{suffix}'
                equal(parent.data.metrics[key], value, key)
                equal(comparison.loc[config_id, key], value, key)
        pooled = score_predictions(oof.y_true, oof.y_pred)['confusion_matrix']
        logged = json.loads(Path(client.download_artifacts(record['parent'], 'oof_confusion.json')).read_text(encoding='utf-8'))
        if logged['confusion_matrix'] != pooled or not np.array_equal(np.sum(matrices, axis=0), pooled):
            raise ValueError('OOF confusion matrices do not agree')
        if sha256(client.download_artifacts(record['parent'], f'{config_id}_oof_confusion.png')) != sha256(batch_dir / f'{config_id}_oof_confusion.png'):
            raise ValueError('Parent matrix figure mismatch')
    print(f'Validated {len(cells)} code cells, {figures} figures, {len(configurations)} parents, {5 * len(configurations)} children and {5 * len(configurations)} fold pipelines.')
    print(f'OOF coverage: {len(dev)} development rows per configuration; test excluded.')
    return artifacts


def main():
    if sys.argv[1:] not in ([], ['--check-only']):
        raise SystemExit('Usage: execute_training.py [--check-only]')
    start = time.perf_counter()
    before = snapshot()
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    if sys.argv[1:]:
        metadata = notebook.metadata.get('training_execution', {})
        if metadata.get('snapshot') != before or metadata.get('code_sha256') != code_hash(notebook):
            raise ValueError('Notebook code or input fingerprints changed')
        if metadata.get('python') != str(Path(sys.executable).resolve()):
            raise ValueError('Notebook interpreter changed')
        manifest = json.loads((TRAINING / 'latest_comparison.json').read_text(encoding='utf-8'))
        if metadata.get('batch_id') != manifest['batch_id']:
            raise ValueError('Notebook and latest batch differ')
        audit(notebook, manifest, before, metadata['artifact_sha256'])
        print('Check-only read saved records; no notebook execution or training occurred.')
    else:
        TRAINING.mkdir(parents=True, exist_ok=True)
        candidate = TRAINING / f'.candidate_{uuid.uuid4().hex}.json'
        os.environ['TRAIN_CODE_SHA256'] = code_hash(notebook)
        os.environ['TRAIN_CANDIDATE'] = str(candidate)
        manager = KernelManager(kernel_name='python3', kernel_spec_manager=LocalKernelSpecs())
        client = NotebookClient(notebook, timeout=21600, kernel_name='python3',
                                resources={'metadata': {'path': str(ROOT)}}, km=manager)
        try:
            client.execute()
        finally:
            if client.kc is not None:
                client.kc.stop_channels()
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
        after = snapshot()
        if before != after:
            raise ValueError('Immutable input changed during execution; notebook not saved')
        manifest = json.loads(candidate.read_text(encoding='utf-8'))
        checksums = audit(notebook, manifest, after)
        notebook.metadata['training_execution'] = {'snapshot': after, 'code_sha256': code_hash(notebook),
            'python': str(Path(sys.executable).resolve()), 'batch_id': manifest['batch_id'], 'artifact_sha256': checksums}
        nbformat.write(notebook, NOTEBOOK)
        candidate.replace(TRAINING / 'latest_comparison.json')
        print('Executed notebook saved and latest batch published after validation.')
    print(f'Elapsed: {time.perf_counter() - start:.2f} seconds')


if __name__ == '__main__':
    main()

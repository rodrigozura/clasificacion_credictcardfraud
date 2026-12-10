"""Execute the adjustment notebook under an owned resource guard, or audit it read-only."""
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import nbformat
import psutil
from jupyter_client import KernelManager
from nbclient import NotebookClient
from mlflow import MlflowClient

from .production import _batch_hashes, audit_saved_results, load_production_inputs, publish_latest

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'artifacts/rf_xgb_adjustments'
NOTEBOOK = ROOT / '05_ajuste_random_forest_xgboost.ipynb'
PYTHON = Path(sys.executable).resolve()
LIMIT = 7200


def code_hash(notebook):
    sources = [cell.source for cell in notebook.cells if cell.cell_type == 'code']
    return hashlib.sha256(json.dumps(sources, ensure_ascii=False).encode('utf-8')).hexdigest()


def validate_notebook(notebook):
    nbformat.validate(notebook)
    cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
    if not cells or any(cell.execution_count is None for cell in cells):
        raise ValueError('Notebook contains unexecuted code cells')
    outputs = [out for cell in cells for out in cell.outputs]
    if any(out.output_type == 'error' for out in outputs):
        raise ValueError('Notebook contains errors')
    if sum('image/png' in out.get('data', {}) for out in outputs) < 6:
        raise ValueError('Notebook must contain six matrix figures')


def client_for(manifest):
    expected = 'sqlite:///' + (ROOT / 'artifacts/training/mlflow/mlflow.db').resolve().as_posix()
    if manifest['tracking_uri'] != expected or not (ROOT / 'artifacts/training/mlflow/mlflow.db').is_file():
        raise ValueError('Unexpected or missing tracking store')
    return MlflowClient(tracking_uri=expected)


def check_only():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    validate_notebook(notebook)
    manifest = json.loads((OUTPUT / 'latest_comparison.json').read_text(encoding='utf-8'))
    if not isinstance(manifest.get('source_batch_id'), str):
        raise ValueError('Saved adjustment manifest has no source batch ID')
    proof = json.loads((Path(manifest['batch_dir']) / 'notebook_proof.json').read_text(encoding='utf-8'))
    bundle = load_production_inputs(ROOT, source_batch_id=manifest['source_batch_id'])
    if proof != {'code_sha256': code_hash(notebook), 'source_snapshot': bundle['source_snapshot'],
                 'python': str(PYTHON), 'batch_id': manifest['batch_id']}:
        raise ValueError('Notebook execution proof differs from current sources')
    if notebook.metadata.get('adjustment_batch_id') != manifest['batch_id']:
        raise ValueError('Notebook and published batch differ')
    result = audit_saved_results(bundle, manifest, client_for(manifest))
    print(f'Read-only audit passed: {result}')


def worker():
    from scripts.execute_eda import LocalKernelSpecs
    if Path(sys.executable).resolve() != PYTHON:
        raise ValueError(f'Use the project interpreter: {PYTHON}')
    bundle = load_production_inputs(ROOT)
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    before_hash = code_hash(notebook)
    batches = OUTPUT / 'batches'
    before = {p.name for p in batches.iterdir() if p.is_dir()} if batches.exists() else set()
    manager = KernelManager(kernel_name='python3', kernel_spec_manager=LocalKernelSpecs())
    client = NotebookClient(notebook, timeout=LIMIT, kernel_name='python3',
                            resources={'metadata': {'path': str(ROOT)}}, km=manager)
    try:
        client.execute()
    finally:
        if client.kc is not None:
            client.kc.stop_channels()
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    validate_notebook(notebook)
    current = nbformat.read(NOTEBOOK, as_version=4)
    after = load_production_inputs(ROOT)
    if code_hash(current) != before_hash or code_hash(notebook) != before_hash or after['source_snapshot'] != bundle['source_snapshot']:
        raise ValueError('Source or notebook code changed during execution')
    created = {p.name for p in batches.iterdir() if p.is_dir()} - before
    if len(created) != 1:
        raise ValueError('Expected exactly one new batch')
    batch = batches / created.pop()
    manifest_path = batch / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if Path(manifest['batch_dir']).resolve() != batch.resolve():
        raise ValueError('Batch path mismatch')
    tracking = client_for(manifest)
    audit_saved_results(after, manifest, tracking)
    proof = {'code_sha256': before_hash, 'source_snapshot': after['source_snapshot'],
             'python': str(PYTHON), 'batch_id': manifest['batch_id']}
    (batch / 'notebook_proof.json').write_text(json.dumps(proof, indent=2), encoding='utf-8')
    manifest['artifact_sha256'] = _batch_hashes(batch)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    audit_saved_results(after, manifest, tracking)
    notebook.metadata['adjustment_batch_id'] = manifest['batch_id']
    nbformat.write(notebook, NOTEBOOK)
    publish_latest(after, manifest, tracking, OUTPUT / 'latest_comparison.json')
    print('Notebook audited and batch published.')


def guarded():
    if Path(sys.executable).resolve() != PYTHON:
        raise ValueError(f'Use the project interpreter: {PYTHON}')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    log = OUTPUT / f'guard_{token}.log'
    record = OUTPUT / f'guard_{token}.json'
    started = time.time()
    reason = None
    with log.open('w', encoding='utf-8') as stream:
        process = subprocess.Popen([str(PYTHON), '-m', 'rf_xgb_adjustments.execute', '--worker'],
                                   cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        root = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                owned = [root, *root.children(recursive=True)]
                rss = sum(p.memory_info().rss for p in owned if p.is_running())
                if rss > 10 * 1024**3:
                    reason = 'owned RSS exceeds 10 GiB'
                elif psutil.virtual_memory().available < 3 * 1024**3:
                    reason = 'system available memory below 3 GiB'
                elif psutil.disk_usage(str(OUTPUT)).free < 20 * 1024**3:
                    reason = 'free disk below 20 GiB'
                elif time.time() - started > LIMIT:
                    reason = 'wall time exceeds 7200 seconds'
                if reason:
                    for child in reversed(owned):
                        try:
                            child.terminate()
                        except psutil.NoSuchProcess:
                            pass
                    _, alive = psutil.wait_procs(owned, timeout=5)
                    for child in alive:
                        try:
                            child.kill()
                        except psutil.NoSuchProcess:
                            pass
                    process.wait()
                    break
            except psutil.NoSuchProcess:
                pass
            time.sleep(1)
    tail = log.read_bytes()[-8192:].decode('utf-8', errors='replace')
    record.write_text(json.dumps({'root_pid': process.pid, 'start': started, 'exit': process.returncode,
                                  'reason': reason, 'stdout_tail': tail}, indent=2), encoding='utf-8')
    print(tail)
    if reason or process.returncode:
        raise SystemExit(process.returncode or 1)


def main():
    if sys.argv[1:] == ['--check-only']:
        check_only()
    elif sys.argv[1:] == ['--worker']:
        worker()
    elif not sys.argv[1:]:
        guarded()
    else:
        raise SystemExit('Usage: python -m rf_xgb_adjustments.execute [--check-only]')


if __name__ == '__main__':
    main()

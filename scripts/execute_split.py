"""Execute and verify the academic split notebook with the current Python."""
import hashlib
import json
import os
from pathlib import Path
import sys

import nbformat
import pandas as pd
from nbclient import NotebookClient
from jupyter_client import KernelManager

from execute_eda import LocalKernelSpecs, digest
from academic_split import GROUP_COLUMNS, SEED, FOLDS, split_statistics, validate_split

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / 'creditcard.csv'
NOTEBOOK = ROOT / '02_separacion_validacion.ipynb'
INDICES = ROOT / 'artifacts/splits/academic_indices.csv'
MANIFEST = ROOT / 'artifacts/splits/academic_manifest.json'
EXPECTED_HASH = '76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89'


def fingerprint(notebook):
    sources = [cell.source for cell in notebook.cells if cell.cell_type == 'code']
    return hashlib.sha256(json.dumps(sources, ensure_ascii=False).encode('utf-8')).hexdigest()


def validate(notebook, source_hash):
    nbformat.validate(notebook)
    cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
    if not cells or any(cell.execution_count is None for cell in cells):
        raise ValueError('Notebook contains unexecuted code cells')
    outputs = [output for cell in cells for output in cell.outputs]
    if any(output.output_type == 'error' for output in outputs):
        raise ValueError('Notebook contains error outputs')
    images = sum('image/png' in output.get('data', {}) for output in outputs)
    if not images:
        raise ValueError('Notebook has no rendered figure')
    execution = notebook.metadata.get('split_execution', {})
    if execution.get('source_sha256') != source_hash or execution.get('code_sha256') != fingerprint(notebook):
        raise ValueError('Notebook source or input differs from the executed version')
    if Path(execution.get('python', '')).resolve() != Path(sys.executable).resolve():
        raise ValueError('Notebook was run with a different interpreter')
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if manifest['source_sha256'] != source_hash or manifest['index_sha256'] != digest(INDICES):
        raise ValueError('Source or index checksum mismatch')
    if manifest['group_columns'] != GROUP_COLUMNS or manifest['seed'] != SEED or manifest['fold_count'] != FOLDS:
        raise ValueError('Manifest policy mismatch')
    data = pd.read_csv(SOURCE)
    indices = pd.read_csv(INDICES)
    validate_split(data, indices)
    outer, folds = split_statistics(data, indices)
    if manifest['outer'] != outer or manifest['folds'] != folds:
        raise ValueError('Manifest statistics do not match index assignments')
    print(f'Validated: {len(cells)} code cells, {images} figures, {len(indices):,} index rows')
    print(f'Source SHA-256: {source_hash}; index SHA-256: {manifest["index_sha256"]}')


def main():
    if sys.argv[1:] not in ([], ['--check-only']):
        raise SystemExit('Usage: execute_split.py [--check-only]')
    before = digest(SOURCE)
    if before != EXPECTED_HASH:
        raise ValueError('Unexpected source CSV checksum')
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    if not sys.argv[1:]:
        os.environ['SPLIT_EXPECTED_PYTHON'] = str(Path(sys.executable).resolve())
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
        after = digest(SOURCE)
        print(f'CSV SHA-256 before: {before}\nCSV SHA-256 after:  {after}')
        if before != after:
            raise ValueError('Source changed during execution; notebook not saved')
        notebook.metadata['split_execution'] = {'source_sha256': before, 'code_sha256': fingerprint(notebook),
                                                'python': str(Path(sys.executable).resolve())}
        validate(notebook, after)
        nbformat.write(notebook, NOTEBOOK)
        print('Executed notebook saved.')
    else:
        validate(notebook, before)
        print('Check-only validates saved artifacts; it does not re-execute the notebook.')


if __name__ == '__main__':
    main()

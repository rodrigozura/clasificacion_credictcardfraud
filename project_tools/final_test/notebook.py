"""Execute the predeclared notebook only inside an already owned run."""
import hashlib
import json
import os
from pathlib import Path

from project_tools.final_test.protocol import notebook_digest, protocol_digest, resolve_protocol
from project_tools.final_test.receipt import ReceiptStore


def _redact_output_tokens(document, token):
    def redact(value):
        if isinstance(value, str):
            return value.replace(token, '[REDACTED]')
        if isinstance(value, list):
            return [redact(item) for item in value]
        if isinstance(value, dict):
            for key in value:
                value[key] = redact(value[key])
        return value

    for cell in document.cells:
        if cell.cell_type == 'code':
            cell.outputs = redact(cell.outputs)


def _execute_document(document, root):
    # Heavy kernel dependencies are deliberately imported only in the worker.
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    from scripts.execute_eda import LocalKernelSpecs

    manager = KernelManager(kernel_name='python3', kernel_spec_manager=LocalKernelSpecs())
    client = NotebookClient(document, timeout=3600, kernel_name='python3',
                            resources={'metadata': {'path': str(root)}}, km=manager)
    try:
        client.execute()
    finally:
        if client.kc is not None:
            client.kc.stop_channels()
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    return document


def execute_notebook(root, evaluation_id, owner_nonce):
    """Execute in a parent-owned run; receipt completion belongs to the parent."""
    root = Path(root).resolve()
    ReceiptStore._owner(evaluation_id, owner_nonce)
    if (os.environ.get('FINAL_TEST_EVALUATION_ID') != evaluation_id or
            os.environ.get('FINAL_TEST_OWNER_NONCE') != owner_nonce):
        raise ValueError('Worker environment does not match owner')
    runs = root / 'artifacts/final_test/runs'
    output = runs / evaluation_id
    if runs.resolve() != runs or output.resolve() != output or not output.is_dir():
        raise ValueError('Invalid owned run directory')
    owner = json.loads((output / 'owner.json').read_text(encoding='utf-8'))
    if (owner.get('root') != str(root) or owner.get('evaluation_id') != evaluation_id or
            owner.get('owner_nonce') != owner_nonce or not isinstance(owner.get('pid'), int) or
            isinstance(owner.get('pid'), bool) or owner['pid'] <= 0):
        raise ValueError('Owner binding mismatch')

    import nbformat
    from project_tools.final_test.audit import verify_evaluation
    from project_tools.final_test.interpretation import make_interpretation

    path = root / '06_evaluacion_final_test.ipynb'
    original = path.read_bytes()
    document = nbformat.reads(original.decode('utf-8'), as_version=4)
    before = notebook_digest(document)
    protocol = resolve_protocol(root)
    frozen = protocol_digest(protocol)
    with (output / 'initial_notebook.ipynb').open('xb') as snapshot:
        snapshot.write(original)
    executed = output / 'executed_notebook.ipynb'
    try:
        _execute_document(document, root)
        if owner_nonce in nbformat.writes(document):
            raise ValueError('Notebook execution exposed the owner token')
        if notebook_digest(document) != before or protocol_digest(resolve_protocol(root)) != frozen:
            raise ValueError('Notebook or protocol changed during execution')
        cells = [cell for cell in document.cells if cell.cell_type == 'code']
        if not cells or any(cell.execution_count is None or any(o.output_type == 'error' for o in cell.outputs) for cell in cells):
            raise ValueError('Notebook execution incomplete or contains errors')
        state = ReceiptStore(root).read()
        if not state or state.get('evaluation_id') != evaluation_id or state.get('status') != 'evaluated' or state.get('test_consumed') is not True:
            raise ValueError('Receipt is not evaluated and consumed')
        audit = verify_evaluation(root, evaluation_id)
        if audit.get('status') != 'verified':
            raise ValueError('Read-only audit did not verify')
        result_path = output / 'result.json'
        result = json.loads(result_path.read_text(encoding='utf-8'))
        saved_protocol = json.loads((output / 'protocol.json').read_text(encoding='utf-8'))
        if protocol_digest(saved_protocol) != frozen:
            raise ValueError('Saved protocol mismatch')
        tagged = [cell for cell in document.cells if cell.cell_type == 'markdown' and
                  'final_test_interpretation' in cell.get('metadata', {}).get('tags', [])]
        if len(tagged) != 1:
            raise ValueError('Expected one interpretation cell')
        tagged[0].source = make_interpretation(result, saved_protocol)
        if notebook_digest(document) != before:
            raise ValueError('Interpretation changed functional notebook')
        nbformat.write(document, executed)
        if notebook_digest(json.loads(path.read_text(encoding='utf-8'))) != before:
            raise ValueError('Root notebook changed; executed copy preserved')
        path.write_bytes(executed.read_bytes())
        return {'evaluation_id': evaluation_id, 'notebook_path': str(executed),
                'notebook_sha256': hashlib.sha256(executed.read_bytes()).hexdigest(),
                'code_digest': before, 'audit': audit, 'result_path': str(result_path)}
    except Exception:
        if not executed.exists():
            _redact_output_tokens(document, owner_nonce)
            nbformat.write(document, executed)
        raise

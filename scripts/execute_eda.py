"""Execute and validate the EDA using the invoking Python interpreter."""
import hashlib
import os
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpec, KernelSpecManager

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "eda_fraude.ipynb"
DATA = ROOT.parent / "creditcard.csv"


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


class LocalKernelSpecs(KernelSpecManager):
    def get_kernel_spec(self, kernel_name):
        return KernelSpec(argv=[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                          display_name="Current Python", language="python")


def validate(notebook, checksum):
    nbformat.validate(notebook)
    cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    if not cells or any(cell.execution_count is None for cell in cells):
        raise ValueError("Notebook contains unexecuted code cells")
    outputs = [output for cell in cells for output in cell.outputs]
    if any(output.output_type == "error" for output in outputs):
        raise ValueError("Notebook contains error outputs")
    images = sum("image/png" in output.get("data", {}) for output in outputs)
    if not images:
        raise ValueError("Notebook has no rendered figures")
    metadata = notebook.metadata.get("eda_execution", {})
    if metadata.get("csv_sha256") != checksum:
        raise ValueError("Stored input checksum does not match the current CSV")
    if Path(metadata.get("python", "")).resolve() != Path(sys.executable).resolve():
        raise ValueError("Stored notebook interpreter does not match this interpreter")
    print(f"Validated: {len(cells)} code cells, {images} figures; CSV SHA-256: {checksum}")


def main():
    if sys.argv[1:] not in ([], ["--check-only"]):
        raise SystemExit("Usage: execute_eda.py [--check-only]")
    if not DATA.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA}")
    before = digest(DATA)
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    if not sys.argv[1:]:
        os.environ["EDA_EXPECTED_PYTHON"] = str(Path(sys.executable).resolve())
        manager = KernelManager(kernel_name="python3", kernel_spec_manager=LocalKernelSpecs())
        client = NotebookClient(notebook, timeout=600, kernel_name="python3",
                                resources={"metadata": {"path": str(ROOT)}}, km=manager)
        try:
            client.execute()
        finally:
            if client.kc is not None:
                client.kc.stop_channels()
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
        after = digest(DATA)
        print(f"CSV SHA-256 before: {before}\nCSV SHA-256 after:  {after}")
        if before != after:
            raise ValueError("Dataset changed during execution; notebook not saved")
        notebook.metadata["eda_execution"] = {"csv_sha256": before, "python": str(Path(sys.executable).resolve())}
        validate(notebook, after)
        nbformat.write(notebook, NOTEBOOK)
        print("Executed notebook saved.")
    else:
        validate(notebook, before)
        print("Check-only compares the stored execution digest with the current CSV; it does not rerun analysis.")


if __name__ == "__main__":
    main()

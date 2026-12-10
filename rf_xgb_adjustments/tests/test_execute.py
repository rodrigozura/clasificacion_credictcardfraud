import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import nbformat

from rf_xgb_adjustments.execute import code_hash, validate_notebook
from rf_xgb_adjustments import execute


class NotebookChecks(unittest.TestCase):
    def test_interpreter_follows_invoker_on_other_platforms(self):
        self.assertEqual(execute.PYTHON, Path(sys.executable).resolve())
        hypothetical = '/opt/example/bin/python'
        spec = importlib.util.spec_from_file_location('rf_xgb_adjustments._portable_test', execute.__file__)
        module = importlib.util.module_from_spec(spec)
        with patch.object(sys, 'executable', hypothetical):
            spec.loader.exec_module(module)
        self.assertEqual(module.PYTHON, Path(hypothetical).resolve())

    def notebook(self):
        return nbformat.from_dict({'nbformat': 4, 'nbformat_minor': 5, 'metadata': {}, 'cells': [
            {'id': 'text', 'cell_type': 'markdown', 'metadata': {}, 'source': 'text'},
            {'id': 'code', 'cell_type': 'code', 'metadata': {}, 'source': 'print(1)',
             'execution_count': 1, 'outputs': [
                 {'output_type': 'display_data', 'metadata': {}, 'data': {'image/png': 'AA=='}}
                 for _ in range(6)]}]})

    def test_code_hash_excludes_markdown_and_outputs(self):
        nb = self.notebook()
        original = code_hash(nb)
        nb.cells[0].source = 'changed'
        nb.cells[1].outputs = []
        self.assertEqual(original, code_hash(nb))
        nb.cells[1].source = 'print(2)'
        self.assertNotEqual(original, code_hash(nb))

    def test_unexecuted_or_missing_figures_rejected(self):
        nb = self.notebook()
        validate_notebook(nb)
        nb.cells[1].execution_count = None
        with self.assertRaises(ValueError):
            validate_notebook(nb)
        nb.cells[1].execution_count = 1
        nb.cells[1].outputs.pop()
        with self.assertRaises(ValueError):
            validate_notebook(nb)

    def test_errors_rejected(self):
        nb = self.notebook()
        nb.cells[1].outputs.append(nbformat.from_dict({'output_type': 'error', 'ename': 'E', 'evalue': '', 'traceback': []}))
        with self.assertRaises(ValueError):
            validate_notebook(nb)

    def test_check_only_rejects_unexecuted_without_training_or_publication(self):
        nb = self.notebook()
        nb.cells[1].execution_count = None
        with patch.object(execute.nbformat, 'read', return_value=nb), \
             patch.object(execute, 'publish_latest') as publish, \
             patch.object(execute, 'load_production_inputs') as inputs, \
             patch.object(execute.subprocess, 'Popen') as spawn:
            with self.assertRaises(ValueError):
                execute.check_only()
            publish.assert_not_called()
            inputs.assert_not_called()
            spawn.assert_not_called()

    def test_failed_notebook_cannot_publish(self):
        nb = self.notebook()
        nb.cells[1].outputs.pop()
        with patch.object(execute.nbformat, 'read', return_value=nb), \
             patch.object(execute, 'publish_latest') as publish:
            with self.assertRaises(ValueError):
                execute.check_only()
            publish.assert_not_called()

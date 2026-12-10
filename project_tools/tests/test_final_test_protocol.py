import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from project_tools.final_test.protocol import notebook_digest, protocol_digest, resolve_protocol

ROOT = Path(__file__).resolve().parents[2]
HISTORICAL_PATHS = [
    'artifacts/preparation/preparation_manifest.json',
    'artifacts/splits/academic_manifest.json',
    *[f'artifacts/{group}/batches/{batch}/{name}'
      for group, batch in [('rf_xgb_adjustments', 'b78542cd6a424e7480d9bd536c6bbed0'),
                           ('stage3_comparison', 'b86784ff6af0415d92cc13deea7825a2')]
      for name in ('manifest.json', 'comparison.csv')],
]
SOURCE_PATHS = ['configs/training.json', 'rf_xgb_adjustments/configurations.json']


class ProtocolTests(unittest.TestCase):
    def require_historical_files(self):
        for path in SOURCE_PATHS:
            self.assertTrue((ROOT / path).is_file(), f'Missing source configuration: {path}')
        missing = [path for path in HISTORICAL_PATHS if not (ROOT / path).is_file()]
        if missing:
            self.skipTest('Historical artifacts unavailable: ' + ', '.join(missing))

    def test_fixed_models_and_parameters(self):
        self.require_historical_files()
        from rf_xgb_adjustments.configurations import resolve_configurations as adjustments
        from stage3_comparison.registry import resolve_configurations as stage3
        protocol = resolve_protocol(ROOT)
        models = protocol['models']
        self.assertEqual([m['role'] for m in models], ['primary', 'secondary', 'secondary'])
        self.assertEqual([m['config_id'] for m in models], ['xgb_300_lr005_depth4_001', 'rf_depth20_003', 'knn_k3_003'])
        self.assertEqual([m['params'].get('n_estimators') for m in models[:2]], [300, 100])
        self.assertEqual(models[2]['params']['n_neighbors'], 3)
        original = json.loads((ROOT / 'configs/training.json').read_text(encoding='utf-8'))
        self.assertEqual(models[0]['params'], adjustments(original)[models[0]['config_id']]['params'])
        for model in models[1:]:
            self.assertEqual(model['params'], stage3(ROOT)[model['config_id']]['params'])
        self.assertEqual(len(protocol['data']['features']), 30)
        self.assertEqual(protocol_digest(protocol), protocol_digest(copy.deepcopy(protocol)))
        changed = copy.deepcopy(protocol)
        changed['models'][0]['role'] = 'secondary'
        self.assertNotEqual(protocol_digest(protocol), protocol_digest(changed))

    def test_source_and_registry_tampering_rejected(self):
        self.require_historical_files()
        paths = SOURCE_PATHS + HISTORICAL_PATHS
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for path in paths:
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / path, root / path)
            resolve_protocol(root)
            training = root / 'configs/training.json'
            original = training.read_text(encoding='utf-8')
            config = json.loads(original)
            config['knn_001']['params']['leaf_size'] = 31
            training.write_text(json.dumps(config), encoding='utf-8')
            with self.assertRaises(ValueError):
                resolve_protocol(root)
            training.write_text(original, encoding='utf-8')
            variants = root / 'rf_xgb_adjustments/configurations.json'
            config = json.loads(variants.read_text(encoding='utf-8'))
            config['xgb_300_lr005_depth4_001']['overrides']['max_depth'] = 5
            variants.write_text(json.dumps(config), encoding='utf-8')
            with self.assertRaises(ValueError):
                resolve_protocol(root)

    def test_notebook_digest_scope(self):
        notebook = json.loads((ROOT / '06_evaluacion_final_test.ipynb').read_text(encoding='utf-8'))
        digest = notebook_digest(notebook)
        changed = copy.deepcopy(notebook)
        code = next(cell for cell in changed['cells'] if cell['cell_type'] == 'code')
        code['outputs'] = [{'arbitrary': 'output'}]
        code['execution_count'] = 7
        interpretation = next(cell for cell in changed['cells'] if 'final_test_interpretation' in cell.get('metadata', {}).get('tags', []))
        interpretation['source'] = ['measured interpretation']
        notes = next(cell for cell in changed['cells'] if cell['cell_type'] == 'markdown' and not cell.get('metadata', {}).get('tags', []))
        notes['source'] = ['ordinary notes']
        self.assertEqual(digest, notebook_digest(changed))
        code['source'] = ['# changed code']
        self.assertNotEqual(digest, notebook_digest(changed))
        changed = copy.deepcopy(notebook)
        protocol = next(cell for cell in changed['cells'] if 'predeclared_protocol' in cell.get('metadata', {}).get('tags', []))
        protocol['source'] = ['changed protocol']
        self.assertNotEqual(digest, notebook_digest(changed))

    def test_notebook_structure(self):
        import nbformat
        nb = nbformat.read(ROOT / '06_evaluacion_final_test.ipynb', as_version=4)
        nbformat.validate(nb)
        for cell in nb.cells:
            if cell.cell_type == 'code':
                self.assertEqual(cell.outputs, [])
                self.assertIsNone(cell.execution_count)


if __name__ == '__main__':
    unittest.main()

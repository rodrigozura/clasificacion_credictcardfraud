import unittest

from project_tools.final_test.interpretation import make_interpretation


class InterpretationTests(unittest.TestCase):
    def test_secondary_larger_does_not_replace_primary(self):
        ids = ['xgb_300_lr005_depth4_001', 'rf_depth20_003', 'knn_k3_003']
        protocol = {'models': [{'config_id': key, 'role': 'primary' if i == 0 else 'secondary',
                                'selection_evidence': {'cv_mean': {'f1': .7}}}
                               for i, key in enumerate(ids)]}
        result = {'summary': [{'config_id': key, 'test_precision': .8, 'test_recall': .6,
                               'test_f1': value, 'test_accuracy': .9}
                              for key, value in zip(ids, [.6, .8, .5])],
                  'confusion': [{'config_id': key, 'tp': 60, 'fn': 39, 'fp': 15} for key in ids]}
        text = make_interpretation(result, protocol)
        self.assertIn('secundario', text.lower())
        self.assertIn('principal', text.lower())
        self.assertIn('0.8000', text)
        self.assertIn('99', text)
        self.assertIn('60.00%', text)
        self.assertIn('verdaderos positivos 60', text)
        self.assertIn('falsos negativos 39', text)
        self.assertIn('falsos positivos 15', text)
        self.assertIn('no reemplaza', text)
        self.assertIn('no una media de pliegues', text)
        self.assertNotIn('sobreajuste', text.lower())
        result['summary'][0]['test_f1'] = float('nan')
        with self.assertRaises(ValueError):
            make_interpretation(result, protocol)
        del result['summary'][0]['test_f1']
        with self.assertRaises((ValueError, KeyError)):
            make_interpretation(result, protocol)


if __name__ == '__main__':
    unittest.main()

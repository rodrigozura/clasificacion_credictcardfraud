"""Render a descriptive interpretation of already saved evaluation results."""
import math


def make_interpretation(result, protocol):
    """Return deterministic Spanish Markdown without fitting or predicting."""
    ids = ['xgb_300_lr005_depth4_001', 'rf_depth20_003', 'knn_k3_003']
    models = protocol['models']
    if ([item['config_id'] for item in models] != ids or
            [item['role'] for item in models] != ['primary', 'secondary', 'secondary']):
        raise ValueError('Unexpected predeclared models or roles')
    summary = {item['config_id']: item for item in result['summary']}
    confusion = {item['config_id']: item for item in result['confusion']}
    if len(result['summary']) != 3 or len(result['confusion']) != 3 or set(summary) != set(ids) or set(confusion) != set(ids):
        raise ValueError('Expected results for exactly three models')
    lines = ['## Interpretación de la evaluación final', '']
    scores = []
    for model in models:
        key = model['config_id']
        row, matrix = summary[key], confusion[key]
        metrics = [row['test_' + name] for name in ('precision', 'recall', 'f1', 'accuracy')]
        cv = model['selection_evidence']['cv_mean']['f1']
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in metrics + [cv]):
            raise ValueError('Metrics must be finite values between zero and one')
        if any(isinstance(matrix[k], bool) or not isinstance(matrix[k], int) or matrix[k] < 0 for k in ('tp', 'fn', 'fp')):
            raise ValueError('Invalid confusion counts')
        scores.append(metrics[2])
        role = 'principal' if model['role'] == 'primary' else 'secundario'
        lines.append(f"- **{key} ({role})**: precisión {metrics[0]:.4f}, sensibilidad {metrics[1]:.4f} ({100 * metrics[1]:.2f}%), F1 {metrics[2]:.4f} y exactitud {metrics[3]:.4f}; verdaderos positivos {matrix['tp']}, falsos negativos {matrix['fn']} y falsos positivos {matrix['fp']}. F1 medio histórico de validación cruzada: {cv:.4f}.")
        if row.get('precision_undefined') or row.get('undefined_precision'):
            lines.append('  La precisión no estaba definida y se registró como cero por convención operativa.')
    if any(score > scores[0] for score in scores[1:]):
        lines.extend(['', 'Se observó un F1 mayor en al menos un modelo secundario; esto no reemplaza al modelo principal predeclarado ni justifica nuevos ajustes.'])
    lines.extend(['', 'La comparación con la media histórica de validación cruzada es descriptiva: el F1 de test es una única medición reservada, no una media de pliegues.',
                  'La muestra de test contiene 99 fraudes. El análisis exploratorio previo utilizó el conjunto completo antes de la partición; test se reservó de la selección y evaluación de modelos, pero no estuvo completamente inobservado.',
                  'Estos resultados no incorporan costes de negocio y no justifican ajustar umbrales ni extraer conclusiones de superioridad estadística.'])
    return '\n'.join(lines) + '\n'

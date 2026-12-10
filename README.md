# Detección de fraude con tarjetas

Proyecto académico para comparar clasificadores de fraude mediante validación de desarrollo y una evaluación final en test. Ejecute los comandos desde la raíz `creditcardfraud`.

## Preparación y reproducción completa

1. Instale Python 3.12. En Windows PowerShell, cree y active el entorno e instale las dependencias:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Si el entorno ya existe, actívelo en cada nueva terminal:

```powershell
.\.venv\Scripts\Activate.ps1
```

2. Obtenga el conjunto original [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) y coloque `creditcard.csv` un nivel por encima del proyecto, en `../creditcard.csv`. El CSV no está incluido en el repositorio.
3. Ejecute la reproducción completa:

```powershell
python -m project_tools.reproduce
```

El comando genera un identificador y ejecuta preparación, 04, 05 y 06. Opcionalmente, antes de comenzar compruebe los requisitos y el recibo de test sin escribir ni entrenar:

```powershell
python -m project_tools.reproduce --preflight
```

### Alternativa: etapas individuales

Use el mismo identificador y respete el orden:

```powershell
python -m project_tools.reproduce --stage prepare --run-id profesor
python -m project_tools.reproduce --stage 04 --run-id profesor
python -m project_tools.reproduce --stage 05 --run-id profesor
python -m project_tools.reproduce --stage 06 --run-id profesor
```

El programa informa el inicio y la finalización de cada configuración. La etapa 05 incluye siete variantes adicionales. Antes de acceder a test, 06 selecciona tres configuraciones únicas por algoritmo y parámetros completos, según el F1 medio de fraude de la nueva validación cruzada; los empates se resuelven por identificador. Se presentan tablas separadas de **CV** (22 configuraciones) y **TEST** (tres configuraciones), con CSV en `artifacts/reproduction/<run-id>/`. MLflow es opcional para inspección; no es necesario para ejecutar ni para consultar estas tablas.

Las etapas completadas se verifican y pueden reutilizarse sin nuevos ajustes. Un recibo global de test existente impide repetir una evaluación consumida; no lo borre ni reinicie. Una ejecución completa nueva se bloquea si existe un recibo global, incluso fallido. En los resultados históricos, la ejecución original falló después de predecir y su recibo sigue fallido; una recuperación separada verificó la evidencia guardada, sin convertirla en completada.

La reproducción requiere recursos considerables: BART puede tardar horas. Se controlan límites de tiempo y recursos, pero no garantizan que termine. La integración se verificó con datos sintéticos; no se verificó una ejecución completa nativa con los modelos y datos reales.

## Interpretación

El criterio de selección es la media del F1 de fraude (`Class = 1`) en los cinco folds de desarrollo; el conjunto de test no participa en esa selección. El EDA exploró el conjunto completo antes de separarlo, los grupos de entradas idénticas no eliminan toda posible fuga, la división mezcla tiempos y se desconoce cómo se ajustó el PCA original. Por ello, el test no es completamente desconocido para la exploración ni necesariamente estima el rendimiento futuro.

Consulte la [guía de reproducción](docs/ejecutar_todas_las_etapas.md) y el [notebook de evaluación final](06_evaluacion_final_test.ipynb) para más contexto. Los notebooks conservan notas de ejecuciones anteriores.

## Limpieza opcional

**El borrado es irreversible**: elimina resultados y modelos generados, incluidos archivos de evaluación de test; con `--include-backups`, también elimina los respaldos existentes. No crea respaldos. Conserva el código, los datos de entrada y el recibo global de test: borrar resultados no habilita una nueva evaluación.

Detenga primero todos los entrenamientos, interfaces y demás procesos que escriban archivos. Revise el plan sin modificar archivos:

```powershell
python -m project_tools.clean_runs --include-backups
```

Solo si acepta la pérdida, ejecute el borrado. `--stopped` declara que detuvo los procesos; la herramienta no los detiene por usted:

```powershell
python -m project_tools.clean_runs --confirm DELETE_GENERATED_RUNS --stopped --include-backups
```

Para conservar los respaldos, omita `--include-backups` en ambos comandos. Un error de permisos puede dejar un borrado parcial.

<details>
<summary>Preparación opcional en macOS</summary>

macOS no fue probado. Desde la raíz del proyecto, con Python 3.12 instalado:

```bash
python3.12 --version
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Si el entorno ya existe, active `source .venv/bin/activate` en cada terminal. Los comandos de reproducción y etapas individuales anteriores también se utilizan después de activar el entorno.

</details>

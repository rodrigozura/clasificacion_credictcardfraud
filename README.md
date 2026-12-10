# Detección de fraude con tarjetas

Este proyecto académico compara clasificadores mediante validación de desarrollo y seguimiento local en MLflow. Anoto que el test ya fue consumido: la evidencia guardada de tres modelos fue verificada mediante una recuperación separada, aunque la ejecución original falló después de predecir y su recibo sigue fallido.

El criterio académico adoptado después de observar la validación de desarrollo y antes de test es la mayor media aritmética del F1 de fraude (`Class = 1`) en los cinco folds agrupados comunes. F1 equilibra precisión y recall; accuracy y matriz de confusión también ayudan a interpretar. No es F1 macro, ponderado ni calculado sobre OOF agregado. Para repasar las métricas consulto el material de clase local, no incluido: `../../Teoria/Parte 2/utn_frt_ieyd_clase_X_classification - utn_frt_ieyd_clase_X_classification (1).pdf`, páginas físicas 41–45. En la página 45 la definición textual de recall repite por error la de precision: uso `recall = TP / (TP + FN)` y `precision = TP / (TP + FP)`.

Al clonar obtengo código, notebooks con notas históricas y la [guía pública de las tres etapas](docs/ejecutar_todas_las_etapas.md), no los informes suplementarios locales. No versiono datos, modelos, bases locales ni artefactos generados: cada usuario descarga el CSV, prepara el entorno y genera los propios. Las imágenes externas y referencias a artefactos de los notebooks históricos pueden requerir archivos locales; sus identificadores describen corridas anteriores, no las nuevas. Algunas comprobaciones históricas opcionales requieren archivos históricos locales y pueden omitirse si faltan; no doy por corregido el fallo del ejecutor original ni por lista una evaluación final desde cero.

## Empezar

| Objetivo | Ir a |
|---|---|
| Leer resultados ya guardados, sin entrenar | [Resultados y comprobaciones](#resultados-y-comprobaciones) |
| Consultar la evaluación final y sus limitaciones | [Notebook 06](06_evaluacion_final_test.ipynb); informe local no incluido: `docs/informe_evaluacion_final_test.md` |
| Ejecutar las tres etapas en una base privada nueva | [Guía de ejecución de las tres etapas](docs/ejecutar_todas_las_etapas.md) |
| Preparar el entorno y ejecutar una comparación nueva | [Instalación](#instalación) y [Ejecución completa](#ejecución-completa) |
| Inspeccionar o eliminar todos los datos locales de MLflow | [MLflow](#mlflow) y [Limpieza completa](#limpieza-completa) |
| Entender carpetas y archivos | [Estructura](#estructura) |

Los comandos parten de la raíz `creditcardfraud` y las rutas de ejemplo entre comillas se reemplazan por la ubicación real. El archivo [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) no está incluido: la ruta esperada para `creditcard.csv` es **un nivel por encima** del proyecto, `../creditcard.csv`. El conjunto contiene 284.807 transacciones y 492 fraudes.

## Instalación

Se usa Python 3.12 nativo de la arquitectura del equipo. Las versiones directas de `requirements.txt` son las observadas en Windows, no un bloqueo de dependencias transitivas. Su publicación en PyPI fue comprobada, pero no se probó una instalación limpia ni la resolución en otras plataformas.

En Windows x86-64 puede ser necesario el [Visual C++ Redistributable para XGBoost](https://github.com/dmlc/xgboost/blob/v3.4.1/doc/install.rst). Para StochTree 0.4.5 se publicaron ruedas CPython 3.12 para Windows x86-64, macOS 14+ Apple Silicon y macOS 15+ Intel; consulte los [archivos publicados](https://pypi.org/project/stochtree/0.4.5/#files). Versiones anteriores de macOS no quedan cubiertas por estas instrucciones. La disponibilidad de ruedas no demuestra que se haya instalado o ejecutado en macOS: **no se probó macOS**.

### Windows PowerShell

```powershell
cd 'C:\ruta con espacios\creditcardfraud'
python --version
python -m venv .venv
$PY = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $PY -m pip install -r requirements.txt
```

Compruebe que la versión mostrada sea 3.12 antes de crear el entorno.

### macOS bash o zsh

```bash
cd '/ruta con espacios/creditcardfraud'
python3.12 --version
python3.12 -m venv .venv
PY='./.venv/bin/python'
"$PY" -m pip install -r requirements.txt
```

No es necesario activar `.venv`: los ejemplos usan su intérprete directamente y no requieren cambiar la política de ejecución de PowerShell. En cada terminal nueva, vuelva a definir `PY` desde la raíz. No instale paquetes en el Python global.

### Ver notebooks sin entrenar

Opcionalmente instale JupyterLab en el entorno local y abra los notebooks con sus salidas guardadas, **sin ejecutar Run All**. Seleccione el kernel del entorno `.venv` si Jupyter solicita uno.

```powershell
& $PY -m pip install jupyterlab
& $PY -m jupyterlab
```

```bash
"$PY" -m pip install jupyterlab
"$PY" -m jupyterlab
```

JupyterLab no es necesario para los ejecutores. El notebook 04 necesita variables como `TRAIN_CODE_SHA256` y `TRAIN_CANDIDATE` preparadas por el ejecutor; Run All en la interfaz no es una vía de ejecución compatible.

## Resultados y comprobaciones

**Documentación local:** `odd/` y los archivos de `docs/` están excluidos mediante `.gitignore`, salvo la guía pública `docs/ejecutar_todas_las_etapas.md`. Los demás se conservan en esta computadora y quedan fuera de los nuevos commits por defecto. El README permanece en la raíz.

Si un archivo ya estaba versionado, quitar su seguimiento solo se refleja en el remoto después de confirmar y publicar ese cambio; no borra versiones de commits anteriores. En una versión publicada sin estas carpetas, los enlaces a `docs/` requieren copias locales y no estarán disponibles en GitHub si los documentos no se publican por separado.

Para consultar resultados sin entrenar uso estos archivos locales no incluidos: `docs/informe_comparacion_modelos.md`, `docs/informe_ajustes_rf_xgboost.md`, `docs/informe_etapa3.md`, `docs/explicacion.md` y `docs/algoritmos_y_configuraciones.md`. Hay nueve configuraciones iniciales, cuatro variantes históricas posteriores y siete nuevas: 20 configuraciones únicas.

Según el criterio adoptado, `xgb_300_lr005_depth4_001` lidera las 20 configuraciones en validación con F1 medio 0,855947; véase `docs/informe_etapa3.md` (local, no incluido). Fue predeclarado principal y reajustado para test: F1 0,888889 según la evidencia recuperada. Los notebooks anteriores reflejan su momento histórico.

**No ejecute Run All en el notebook 06 ni el comando predeterminado de evaluación:** el test ya está consumido y el recibo original permanece `failed_after_test`. El auditor original conserva el error que produjo el fallo; la recuperación separada verificó la evidencia guardada como `recovered_evidence_verified`, sin convertir la ejecución original en completada. `docs/informe_evaluacion_final_test.md` (local, no incluido) detalla el alcance y los límites.

Para consultar esa evidencia guardada sin volver a ajustar ni predecir, desde la raíz y con el intérprete del entorno:

```powershell
& $PY -m project_tools.recover_final_test --evaluation-id 3ca8656a5702476dae65c19073e65917
```

La guía local no incluida `docs/artifacts_y_scripts.md` explica qué contiene cada carpeta y dónde buscar el código y sus resultados.

La captura histórica local contiene 260 registros, 258 `FINISHED` y dos `RUNNING` antiguos de un intento interrumpido; esa etiqueta no demuestra que haya trabajos activos. Este número no es permanente. Las advertencias de convergencia de BART permanecen abiertas.

Las siguientes comprobaciones inspeccionan evidencias guardadas, sin reentrenar. Actualmente las comprobaciones históricas de 04 y 05 rechazan las huellas: sus fuentes anotadas cambiaron y la evidencia histórica conserva los bytes anteriores. Las anotaciones y los cambios funcionales recientes de portabilidad no deben confundirse. No modifique pruebas históricas ni ignore el error: una nueva ejecución 04 seguida de 05 generará nuevas pruebas para el código actual, sin garantizar que los resultados sean idénticos.

```powershell
& $PY scripts/execute_eda.py --check-only
& $PY scripts/execute_split.py --check-only
& $PY scripts/execute_preparation.py --check-only
& $PY scripts/execute_training.py --check-only
& $PY -m rf_xgb_adjustments.execute --check-only
```

```bash
"$PY" scripts/execute_eda.py --check-only
"$PY" scripts/execute_split.py --check-only
"$PY" scripts/execute_preparation.py --check-only
"$PY" scripts/execute_training.py --check-only
"$PY" -m rf_xgb_adjustments.execute --check-only
```

## Ejecución completa

**Estos comandos sí ejecutan notebooks y entrenan modelos nuevos.** Los pasos 04 y 05 crean nuevos lotes y registros; pueden consumir mucho tiempo, memoria y disco. BART puede tardar horas. Ejecute en orden, desde la raíz:

```powershell
& $PY scripts/execute_eda.py
& $PY scripts/execute_split.py
& $PY scripts/execute_preparation.py
& $PY scripts/execute_training.py
& $PY -m rf_xgb_adjustments.execute
```

```bash
"$PY" scripts/execute_eda.py
"$PY" scripts/execute_split.py
"$PY" scripts/execute_preparation.py
"$PY" scripts/execute_training.py
"$PY" -m rf_xgb_adjustments.execute
```

Uso cinco folds de desarrollo y 30 variables, con un escalador ajustado por separado en cada fold de entrenamiento; test no participa en la selección. La idea general de K-fold se repasa en el material de clase local no incluido `../../Teoria/Parte 1/utn_frt_ieyd_clase_x_metodo_muestreo - utn_frt_ieyd_clase_x_metodo_muestreo (1).pdf`, páginas físicas 19–20; los grupos y la cantidad de folds son decisiones del proyecto. El límite predeterminado de 04 es seis horas. En 05 el límite es dos horas y se controlan 10 GiB de RSS propio, 3 GiB de memoria disponible y 20 GiB de espacio libre. Los límites no aseguran que el proceso termine. El ejecutor de 05 usa el intérprete invocador y selecciona el último lote original validado; la auditoría de un ajuste guardado conserva la referencia a su lote original.

El EDA exploró el conjunto completo antes de separar test. Los grupos de entradas idénticas reducen cruces, pero no prueban identidad de transacción ni eliminan toda fuga; la separación mezcla tiempos y se desconoce cómo se ajustó el PCA original. Por tanto, test no es completamente desconocido para la exploración ni estima necesariamente rendimiento futuro. La exactitud (*accuracy*) sola no basta ante el fuerte desbalance y los resultados no prueban superioridad estadística.

## MLflow

Compruebe primero el estado. Si aún no existe la base, ejecute 04 antes de abrir la interfaz; no cree una base vacía solo para verla. Si ya hay una interfaz local disponible, reutilícela en lugar de iniciar otra.

```powershell
& $PY -m project_tools.mlflow_data status
$DB = (& $PY -c "from pathlib import Path; print('sqlite:///' + Path('artifacts/training/mlflow/mlflow.db').resolve().as_posix())")
& $PY -m mlflow ui --backend-store-uri $DB --host 127.0.0.1 --port 5000 --workers 1
```

```bash
"$PY" -m project_tools.mlflow_data status
DB=$("$PY" -c "from pathlib import Path; print('sqlite:///' + Path('artifacts/training/mlflow/mlflow.db').resolve().as_posix())")
"$PY" -m mlflow ui --backend-store-uri "$DB" --host 127.0.0.1 --port 5000 --workers 1
```

Abra `http://127.0.0.1:5000/#/experiments/1`. Filtre por `tags.role = 'cv_summary'` y el `batch_id` del manifiesto; para ajustes considere también `comparison_scope`. Los padres resumen la validación y los hijos representan folds. En la interfaz, el estado de ciclo de vida Active significa que el registro no fue eliminado, no que esté ejecutándose. Detenga solamente la interfaz que inició con Ctrl+C en su terminal.

## Limpieza completa

> **PELIGRO: la confirmación elimina físicamente** `artifacts/training` y `artifacts/rf_xgb_adjustments`, incluidos base MLflow, modelos, OOF, manifiestos, pruebas y punteros. No es la eliminación lógica de la interfaz. La herramienta se probó con carpetas temporales y tuvo revisión independiente; **no se ejecutó ningún respaldo ni borrado de tus corridas reales**. No copie el comando de borrado si solo quiere consultar el estado o ver el plan.

1. Detenga sus entrenamientos, interfaz y cualquier otro escritor de esos archivos. La herramienta no detiene procesos ni bloquea globalmente los escritores.
2. Consulte `status` y el plan `reset` sin opciones. Un token incorrecto o una confirmación incompleta no borra datos.
3. Si desea un respaldo separado, use `backup --stopped`: requiere espacio y puede tardar mucho. El reset confirmado **siempre crea su propio ZIP** en `backups/mlflow/` y verifica inventario y contenido antes de borrar. Ante un fallo de validación o respaldo se aborta antes de borrar.
4. Solo si acepta perder los datos actuales, ejecute el último comando. Un fallo de permisos o una modificación concurrente durante el borrado puede dejar una limpieza parcial: no es atómica. Las protecciones rechazan enlaces y puntos de reanálisis, pero no eliminan todas las carreras de archivos.

```powershell
& $PY -m project_tools.mlflow_data status
& $PY -m project_tools.mlflow_data reset
```

```bash
"$PY" -m project_tools.mlflow_data status
"$PY" -m project_tools.mlflow_data reset
```

**Respaldo opcional sin borrar:** después de detener todos los escritores, elija únicamente el bloque de su sistema. El reset confirmado creará otro respaldo propio aunque ya exista uno.

```powershell
& $PY -m project_tools.mlflow_data backup --stopped
```

```bash
"$PY" -m project_tools.mlflow_data backup --stopped
```

**Borrado definitivo:** ejecute únicamente el bloque de su sistema si realmente quiere eliminar los dos árboles de resultados. `--stopped` declara que ya detuvo los escritores; no los detiene por usted. `DELETE_MLFLOW_DATA` es la confirmación explícita de borrado.

```powershell
& $PY -m project_tools.mlflow_data reset --confirm DELETE_MLFLOW_DATA --stopped
```

```bash
"$PY" -m project_tools.mlflow_data reset --confirm DELETE_MLFLOW_DATA --stopped
```

El CSV externo, código, notebooks, configuraciones, separación y preparación no son objetivos del reset. Los informes, salidas de notebooks e inventarios conservados pasan a ser historia posiblemente desactualizada, no resultados nuevos, y no se limpian automáticamente. No borre solo SQLite ni use un borrado general de `artifacts`: quedaría información sin eliminar o se perderían otros archivos.

Los ZIP permanecen fuera de los árboles borrados. Para restaurar, con todos los escritores detenidos, identifique el respaldo correcto e inspeccione sus rutas antes de extraerlo manualmente en la raíz; no sobrescriba ejecuciones nuevas. No existe aquí un restaurador automático verificado. Tras un reset, ejecute primero 04 y luego 05: el segundo utilizará el nuevo lote original, no el UUID antiguo. Regenere EDA, separación y preparación si faltan o cambiaron sus entradas.

## Estructura

```text
creditcardfraud/
├── README.md                      esta guía de uso
├── requirements.txt               versiones directas de dependencias
├── .gitignore                     archivos locales que no se versionan
├── docs/                          documentación local, ignorada por Git
│   ├── explicacion.md                 runs, folds e inventario histórico
│   ├── artifacts_y_scripts.md         guía de archivos y resultados
│   ├── algoritmos_y_configuraciones.md parámetros de cada algoritmo
│   ├── informe_comparacion_modelos.md  resultados del notebook 04
│   └── informe_ajustes_rf_xgboost.md   resultados del notebook 05
├── .venv/                         entorno local generado
├── eda_fraude.ipynb               exploración
├── 02_separacion_validacion.ipynb
├── 03_preparacion_variables.ipynb
├── 04_entrenamiento_comparacion.ipynb
├── 05_ajuste_random_forest_xgboost.ipynb
├── configs/training.json
├── scripts/                       ejecutores y lógica compartida
├── rf_xgb_adjustments/            ajustes, seguimiento y pruebas
├── project_tools/                 mantenimiento local y pruebas
├── tests/                         pruebas generales
├── odd/                           seguimiento interno local, ignorado por Git
│   └── tasks/                     tareas, decisiones y comprobaciones
├── artifacts/
│   ├── splits/                    índices y manifiesto
│   ├── preparation/               manifiesto de preparación
│   ├── training/mlflow/           base local de seguimiento
│   ├── training/batches/          lotes originales y modelos
│   ├── rf_xgb_adjustments/batches/ lotes de ajustes
│   ├── code_annotations/          evidencia de anotaciones
│   └── portable_setup/            evidencia de portabilidad
└── backups/mlflow/                ZIP generados al respaldar
```

`.venv/` y `backups/mlflow/` aparecen al crearlos. En `scripts/`, `execute_eda.py`, `execute_split.py`, `execute_preparation.py` y `execute_training.py` ejecutan cada etapa; `academic_split.py`, `prepare_features.py`, `train_comparison.py`, `bart_diagnostics.py` y `mlflow_tracking.py` contienen lógica compartida. En `rf_xgb_adjustments/`, `execute.py`, `production.py`, `training.py`, `tracking.py`, `configurations.py` y `configurations.json` implementan y configuran los ajustes.

### Dónde buscar cada parte del código

| Archivo o carpeta | Responsabilidad |
|---|---|
| `scripts/execute_eda.py` | Ejecuta y comprueba el notebook exploratorio. |
| `scripts/execute_split.py` y `scripts/academic_split.py` | Ejecutan la separación y generan o verifican sus índices, grupos y folds. |
| `scripts/execute_preparation.py` y `scripts/prepare_features.py` | Ejecutan la preparación y definen las entradas y la receta de escalado por fold. |
| `scripts/execute_training.py` | Ejecuta el notebook 04 con el contexto y las comprobaciones necesarios. |
| `scripts/train_comparison.py` | Selecciona los algoritmos originales, los entrena por fold y calcula sus resultados. |
| `scripts/mlflow_tracking.py` | Registra parámetros, métricas, artefactos y relaciones padre/hijo en MLflow. |
| `scripts/bart_diagnostics.py` | Calcula los diagnósticos limitados del experimento BART; no certifica convergencia. |
| `configs/training.json` | Declara los parámetros originales del baseline y los ocho candidatos. |
| `rf_xgb_adjustments/configurations.json` y `configurations.py` | Declaran las seis configuraciones de ajustes y aplican sus diferencias respecto de las originales. |
| `rf_xgb_adjustments/execute.py` | Ejecuta el notebook 05 con el intérprete invocador y controla sus límites de recursos. |
| `rf_xgb_adjustments/production.py` | Valida las referencias originales y coordina las seis configuraciones y sus auditorías. |
| `rf_xgb_adjustments/training.py` | Crea Random Forest o XGBoost y realiza el entrenamiento y la validación de cada fold. |
| `rf_xgb_adjustments/tracking.py` | Vincula esos entrenamientos con los runs y guarda sus modelos y métricas. |
| `project_tools/mlflow_data.py` | Consulta el estado, respalda o reinicia los datos locales de MLflow con controles de seguridad. |
| `tests/`, `rf_xgb_adjustments/tests/` y `project_tools/tests/` | Verifican el flujo general, los ajustes y la limpieza, respectivamente. Las pruebas de borrado usan carpetas temporales. |
| `docs/` | Contiene guías e informes locales; no se incluye al clonar el repositorio. |
| `odd/tasks/` | Registra alcance, tareas, comprobaciones y pendientes locales; no contiene modelos entrenados ni se publica con Git. |

Los índices de separación identifican filas del CSV exacto; los manifiestos registran entradas, configuración y huellas. Los lotes contienen métricas, predicciones OOF y modelos por fold. Una ruta típica sigue el patrón `artifacts/training/batches/<batch_id>/<config_id>/fold_<n>/pipeline.pkl`; son modelos de fold, no un modelo final. SQLite guarda metadatos y referencias de seguimiento; no sustituye los archivos de modelos.

## Pruebas y problemas frecuentes

La mayoría de las pruebas siguientes utilizan fixtures sintéticos independientes de los artefactos locales y no ajustan modelos con el CSV real. Dos comprobaciones de selección histórica se omiten explícitamente si faltan sus archivos históricos. La prueba histórica congelada `rf_xgb_adjustments/tests/test_runner_integration.py::RunnerIntegration.test_synthetic_worker_publishes_then_readonly_audits` necesita además `artifacts/training/latest_comparison.json`, generado por la etapa 04; en una descarga sin ese archivo no puede ejecutarse y conservo la prueba sin modificar. En Windows una prueba de enlace real puede omitirse por permisos; macOS no fue probado.

```powershell
& $PY -m unittest discover -s project_tools/tests -v
& $PY -m unittest discover -s rf_xgb_adjustments/tests -v
```

```bash
"$PY" -m unittest discover -s project_tools/tests -v
"$PY" -m unittest discover -s rf_xgb_adjustments/tests -v
```

| Problema | Comprobar |
|---|---|
| Falta el CSV | Está en `../creditcard.csv` respecto de la raíz y no dentro del proyecto. |
| No encuentra módulos o archivos | La terminal está en `creditcardfraud` y `PY` apunta al Python 3.12 del entorno. |
| No hay pip o fallan paquetes nativos | Revise la instalación de Python, arquitectura y requisitos oficiales; no se ha validado la instalación limpia. |
| Puerto 5000 ocupado | Reutilice la interfaz existente o elija otro puerto local. |
| Faltan variables en notebook 04 | Use el ejecutor, no Run All desde Jupyter. |
| Memoria, disco o tiempo insuficiente | Libere recursos o revise los límites antes de ejecutar; no elimine evidencias para ocultar errores. |
| Error de huella histórica | Consulte [Resultados y comprobaciones](#resultados-y-comprobaciones); no altere pruebas ni haga reset para silenciarlo. |

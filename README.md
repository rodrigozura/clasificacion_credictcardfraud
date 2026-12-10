# Detección de fraude con tarjetas

Este proyecto académico compara clasificadores mediante validación de desarrollo y seguimiento local en MLflow. Anoto que el test ya fue consumido: la evidencia guardada de tres modelos fue verificada mediante una recuperación separada, aunque la ejecución original falló después de predecir y su recibo sigue fallido.

## Inicio rápido: reproducción completa

Con Python 3.12, el entorno activado, las dependencias instaladas y el CSV original en `../creditcard.csv` (no incluido en el repositorio), ejecute desde la raíz del proyecto:

```powershell
python -m project_tools.reproduce
```

El comando genera un identificador de ejecución y ejecuta los motores equivalentes a los notebooks, no los notebooks mismos. Hace 110 ajustes de validación y tres ajustes finales; BART puede tardar horas. Una copia nueva no convierte el conjunto en estadísticamente independiente. Si existe un recibo global de test, incluso uno fallido o malformado, la ejecución completa se bloquea: esto ocurre en la computadora de los resultados históricos. No borre ni reinicie el recibo.

Para etapas individuales, use el mismo identificador en orden:

```powershell
python -m project_tools.reproduce --stage prepare --run-id profesor
python -m project_tools.reproduce --stage 04 --run-id profesor
python -m project_tools.reproduce --stage 05 --run-id profesor
python -m project_tools.reproduce --stage 06 --run-id profesor
```

La etapa 05 incluye las variantes adicionales. Antes de acceder a test, 06 selecciona las tres mejores configuraciones únicas por algoritmo y parámetros completos, ordenadas por el F1 medio finito de fraude de la **nueva** validación; los empates se resuelven por identificador. Las tablas de **CV** y **TEST** se imprimen por separado y sus CSV se guardan bajo `artifacts/reproduction/<run-id>/`. Para comprobar requisitos sin escribir ni entrenar, use `python -m project_tools.reproduce --preflight`.

La implementación se ha comprobado con pruebas sintéticas; los 110 ajustes reales y los tres ajustes finales no se ejecutaron durante esta verificación. Véase la [guía de reproducción](docs/ejecutar_todas_las_etapas.md).

El criterio académico adoptado después de observar la validación de desarrollo y antes de test es la mayor media aritmética del F1 de fraude (`Class = 1`) en los cinco folds agrupados comunes. F1 equilibra precisión y recall; accuracy y matriz de confusión también ayudan a interpretar. No es F1 macro, ponderado ni calculado sobre OOF agregado. Para repasar las métricas consulto el material de clase local, no incluido: `../../Teoria/Parte 2/utn_frt_ieyd_clase_X_classification - utn_frt_ieyd_clase_X_classification (1).pdf`, páginas físicas 41–45. En la página 45 la definición textual de recall repite por error la de precision: uso `recall = TP / (TP + FN)` y `precision = TP / (TP + FP)`.

Al clonar obtengo código, notebooks con notas históricas y la [guía pública](docs/ejecutar_todas_las_etapas.md), no los informes suplementarios locales. No versiono datos, modelos, bases locales ni artefactos generados: cada usuario descarga el CSV, prepara el entorno y genera los propios. Las imágenes externas y referencias a artefactos de los notebooks históricos pueden requerir archivos locales; sus identificadores describen corridas anteriores, no las nuevas. Algunas comprobaciones históricas opcionales requieren archivos históricos locales y pueden omitirse si faltan; el fallo histórico del ejecutor original no queda corregido por la nueva reproducción.

## Empezar

| Objetivo | Ir a |
|---|---|
| Leer resultados ya guardados, sin entrenar | [Resultados y comprobaciones](#resultados-y-comprobaciones) |
| Consultar la evaluación final y sus limitaciones | [Notebook 06](06_evaluacion_final_test.ipynb); informe local no incluido: `docs/informe_evaluacion_final_test.md` |
| Ejecutar las tres etapas en una base privada nueva | [Guía de ejecución de las tres etapas](docs/ejecutar_todas_las_etapas.md) |
| Preparar el entorno y ejecutar una comparación nueva | [Instalación](#instalación) y [Ejecución completa](#ejecución-completa) |
| Inspeccionar o eliminar todos los datos locales de MLflow | [MLflow](#mlflow) y [Limpieza completa](#limpieza-completa) |
| Entender carpetas y archivos | [Estructura](#estructura) |

Todos los comandos parten de la raíz `creditcardfraud`: copio solo el bloque correspondiente a la acción deseada, no todo el README consecutivamente. El archivo [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) no está incluido: la ruta esperada para `creditcard.csv` es **un nivel por encima** del proyecto, `../creditcard.csv`. El conjunto contiene 284.807 transacciones y 492 fraudes.

## Instalación

Se usa Python 3.12 nativo de la arquitectura del equipo. Las versiones directas de `requirements.txt` son las observadas en Windows, no un bloqueo de dependencias transitivas. Su publicación en PyPI fue comprobada, pero no se probó una instalación limpia ni la resolución en otras plataformas.

En Windows x86-64 puede ser necesario el [Visual C++ Redistributable para XGBoost](https://github.com/dmlc/xgboost/blob/v3.4.1/doc/install.rst). Para StochTree 0.4.5 se publicaron ruedas CPython 3.12 para Windows x86-64, macOS 14+ Apple Silicon y macOS 15+ Intel; consulte los [archivos publicados](https://pypi.org/project/stochtree/0.4.5/#files). Versiones anteriores de macOS no quedan cubiertas por estas instrucciones. La disponibilidad de ruedas no demuestra que se haya instalado o ejecutado en macOS: **no se probó macOS**.

### Windows PowerShell

**Primera vez: crear y activar el entorno.** Compruebo que la versión sea 3.12 antes de continuar con los demás comandos:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Si el entorno ya existe**, omito la creación y la instalación de dependencias y activo el entorno local:

```powershell
.\.venv\Scripts\Activate.ps1
```

<details>
<summary>Entorno existente de esta computadora</summary>

Como alternativa al entorno local, activo el entorno compartido existente:

```powershell
..\..\Parcial\.venv\Scripts\Activate.ps1
```

</details>

Activo solo uno de los dos entornos, una vez por terminal, y ejecuto los comandos con `python` en esa misma terminal.

### Ver notebooks sin entrenar

Opcionalmente instalo JupyterLab en el entorno y abro los notebooks con sus salidas guardadas, **sin ejecutar Run All**. Selecciono el kernel del entorno utilizado si Jupyter solicita uno.

```powershell
python -m pip install jupyterlab
python -m jupyterlab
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
python -m project_tools.recover_final_test --evaluation-id 3ca8656a5702476dae65c19073e65917
```

La guía local no incluida `docs/artifacts_y_scripts.md` explica qué contiene cada carpeta y dónde buscar el código y sus resultados.

La captura histórica local contiene 260 registros, 258 `FINISHED` y dos `RUNNING` antiguos de un intento interrumpido; esa etiqueta no demuestra que haya trabajos activos. Este número no es permanente. Las advertencias de convergencia de BART permanecen abiertas.

Las siguientes comprobaciones inspeccionan evidencias guardadas, sin reentrenar. Actualmente las comprobaciones históricas de 04 y 05 rechazan las huellas: sus fuentes anotadas cambiaron y la evidencia histórica conserva los bytes anteriores. Las anotaciones y los cambios funcionales recientes de portabilidad no deben confundirse. No modifique pruebas históricas ni ignore el error: una nueva ejecución 04 seguida de 05 generará nuevas pruebas para el código actual, sin garantizar que los resultados sean idénticos.

```powershell
python scripts/execute_eda.py --check-only
python scripts/execute_split.py --check-only
python scripts/execute_preparation.py --check-only
python scripts/execute_training.py --check-only
python -m rf_xgb_adjustments.execute --check-only
```

## Ejecución completa

Para una reproducción nueva de preparación, 04, 05 y 06 use el comando de [inicio rápido](#inicio-rápido-reproducción-completa). Los ejecutores históricos de notebooks son independientes y no constituyen esa reproducción completa.

Uso cinco folds de desarrollo y 30 variables, con un escalador ajustado por separado en cada fold de entrenamiento; test no participa en la selección. La idea general de K-fold se repasa en el material de clase local no incluido `../../Teoria/Parte 1/utn_frt_ieyd_clase_x_metodo_muestreo - utn_frt_ieyd_clase_x_metodo_muestreo (1).pdf`, páginas físicas 19–20; los grupos y la cantidad de folds son decisiones del proyecto. El límite predeterminado de 04 es seis horas. En 05 el límite es dos horas y se controlan 10 GiB de RSS propio, 3 GiB de memoria disponible y 20 GiB de espacio libre. Los límites no aseguran que el proceso termine. El ejecutor de 05 usa el intérprete invocador y selecciona el último lote original validado; la auditoría de un ajuste guardado conserva la referencia a su lote original.

El EDA exploró el conjunto completo antes de separar test. Los grupos de entradas idénticas reducen cruces, pero no prueban identidad de transacción ni eliminan toda fuga; la separación mezcla tiempos y se desconoce cómo se ajustó el PCA original. Por tanto, test no es completamente desconocido para la exploración ni estima necesariamente rendimiento futuro. La exactitud (*accuracy*) sola no basta ante el fuerte desbalance y los resultados no prueban superioridad estadística.

## MLflow

Compruebo primero el estado. Si la base todavía no existe o se eliminó el historial, ejecuto 04 antes de abrir la interfaz; una base nueva no recupera los runs anteriores. Si ya hay una interfaz local disponible, la reutilizo en lugar de iniciar otra. La guía de las tres etapas usa una base privada distinta y no muestra este mismo historial.

```powershell
python -m project_tools.mlflow_data status
```

```powershell
python -m mlflow ui --backend-store-uri sqlite:///artifacts/training/mlflow/mlflow.db --workers 1
```

Abro `http://127.0.0.1:5000` y dejo abierta la terminal del servidor; uso otra terminal para entrenar. Filtro por `tags.role = 'cv_summary'` y el `batch_id` del manifiesto; para ajustes considero también `comparison_scope`. Los padres resumen la validación y los hijos representan folds. En la interfaz, el estado de ciclo de vida Active significa que el registro no fue eliminado, no que esté ejecutándose. Detengo solamente la interfaz que inicié con Ctrl+C en su terminal.

## Limpieza completa

> **PELIGRO: borrado irreversible.** Esta limpieza elimina físicamente resultados, modelos y archivos de evaluación final. No genera ningún ZIP ni otro respaldo automático. Con `--include-backups` también **elimina los respaldos existentes** en `backups/mlflow`.

Los seis destinos son `artifacts/training`, `artifacts/rf_xgb_adjustments`, `artifacts/stage3_comparison`, `artifacts/full_pipeline`, `artifacts/final_test/runs` y `artifacts/final_test/recovery`. El séptimo destino, solo con `--include-backups`, es `backups/mlflow`.

Conservo el código, notebooks, configuraciones, CSV de entrada, entorno, `artifacts/splits`, `artifacts/preparation` y los bytes de `artifacts/final_test/holdout_receipt.json`, si existe. Aunque se eliminen los archivos de resultados de test, un recibo consumido permanece consumido: esto no habilita otra evaluación por defecto ni vuelve independiente una repetición. Esta herramienta solo limpia; no entrena ni inicia el pipeline.

1. Detengo manualmente MLflow, los entrenamientos y cualquier otro escritor. `--stopped` es mi declaración de que están detenidos; la herramienta no busca ni detiene procesos. La operación no es atómica frente a escrituras concurrentes y un error de permisos puede dejar un borrado parcial.
2. Reviso el plan sin modificar archivos:

```powershell
python -m project_tools.clean_runs --include-backups
```

3. Solo si acepto la pérdida irreversible, ejecuto el siguiente comando, que incluye los respaldos existentes:

```powershell
python -m project_tools.clean_runs --confirm DELETE_GENERATED_RUNS --stopped --include-backups
```

Para conservar los respaldos, omito `--include-backups` tanto en el plan como en el borrado. El módulo anterior `project_tools.mlflow_data` sigue disponible para sus operaciones originales, pero no es la limpieza completa descrita aquí.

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
| `project_tools/clean_runs.py` | Planifica y elimina los resultados generados explícitamente seleccionados. |
| `project_tools/mlflow_data.py` | Consulta el estado, respalda o reinicia los datos locales de MLflow con controles de seguridad. |
| `tests/`, `rf_xgb_adjustments/tests/` y `project_tools/tests/` | Verifican el flujo general, los ajustes y la limpieza, respectivamente. Las pruebas de borrado usan carpetas temporales. |
| `docs/` | Contiene guías e informes locales; no se incluye al clonar el repositorio. |
| `odd/tasks/` | Registra alcance, tareas, comprobaciones y pendientes locales; no contiene modelos entrenados ni se publica con Git. |

Los índices de separación identifican filas del CSV exacto; los manifiestos registran entradas, configuración y huellas. Los lotes contienen métricas, predicciones OOF y modelos por fold. Una ruta típica sigue el patrón `artifacts/training/batches/<batch_id>/<config_id>/fold_<n>/pipeline.pkl`; son modelos de fold, no un modelo final. SQLite guarda metadatos y referencias de seguimiento; no sustituye los archivos de modelos.

## Pruebas y problemas frecuentes

La mayoría de las pruebas siguientes utilizan fixtures sintéticos independientes de los artefactos locales y no ajustan modelos con el CSV real. Dos comprobaciones de selección histórica se omiten explícitamente si faltan sus archivos históricos. La prueba histórica congelada `rf_xgb_adjustments/tests/test_runner_integration.py::RunnerIntegration.test_synthetic_worker_publishes_then_readonly_audits` necesita además `artifacts/training/latest_comparison.json`, generado por la etapa 04; en una descarga sin ese archivo no puede ejecutarse y conservo la prueba sin modificar. En Windows una prueba de enlace real puede omitirse por permisos; macOS no fue probado.

```powershell
python -m unittest discover -s project_tools/tests -v
python -m unittest discover -s rf_xgb_adjustments/tests -v
```

| Problema | Comprobar |
|---|---|
| Falta el CSV | Está en `../creditcard.csv` respecto de la raíz y no dentro del proyecto. |
| No encuentra módulos o archivos | La terminal está en `creditcardfraud` y el entorno de Python 3.12 está activado. |
| No hay pip o fallan paquetes nativos | Revise la instalación de Python, arquitectura y requisitos oficiales; no se ha validado la instalación limpia. |
| Puerto 5000 ocupado | Reutilice la interfaz existente o elija otro puerto local. |
| Faltan variables en notebook 04 | Use el ejecutor, no Run All desde Jupyter. |
| Memoria, disco o tiempo insuficiente | Libere recursos o revise los límites antes de ejecutar; no elimine evidencias para ocultar errores. |
| Error de huella histórica | Consulte [Resultados y comprobaciones](#resultados-y-comprobaciones); no altere pruebas ni haga reset para silenciarlo. |

<details>
<summary>Comandos para macOS con bash o zsh (no usar en PowerShell)</summary>

macOS no fue probado. Desde la raíz `creditcardfraud`, compruebo Python 3.12 antes de crear el entorno:

```bash
python3.12 --version
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Si el entorno local ya existe, omito su creación y la instalación; activo con `source .venv/bin/activate` una vez por terminal y uso esa misma terminal para los comandos siguientes.

Notebooks sin entrenar:

```bash
python -m pip install jupyterlab
python -m jupyterlab
```

Recuperación de evidencia guardada:

```bash
python -m project_tools.recover_final_test --evaluation-id 3ca8656a5702476dae65c19073e65917
```

Comprobaciones sin reentrenar:

```bash
python scripts/execute_eda.py --check-only
python scripts/execute_split.py --check-only
python scripts/execute_preparation.py --check-only
python scripts/execute_training.py --check-only
python -m rf_xgb_adjustments.execute --check-only
```

Ejecución completa: entrena modelos nuevos y requiere los recursos indicados arriba.

```bash
python scripts/execute_eda.py
python scripts/execute_split.py
python scripts/execute_preparation.py
python scripts/execute_training.py
python -m rf_xgb_adjustments.execute
```

MLflow: compruebo el estado antes de abrir la interfaz, según las condiciones indicadas arriba.

```bash
python -m project_tools.mlflow_data status
```

```bash
python -m mlflow ui --backend-store-uri sqlite:///artifacts/training/mlflow/mlflow.db --workers 1
```

Limpieza: primero detengo los escritores y reviso el plan; el segundo comando borra irreversiblemente también los respaldos. Para conservarlos, omito `--include-backups` en ambos.

```bash
python -m project_tools.clean_runs --include-backups
```

```bash
python -m project_tools.clean_runs --confirm DELETE_GENERATED_RUNS --stopped --include-backups
```

Pruebas:

```bash
python -m unittest discover -s project_tools/tests -v
python -m unittest discover -s rf_xgb_adjustments/tests -v
```

</details>

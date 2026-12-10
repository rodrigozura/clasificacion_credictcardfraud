# Reproducir preparación, desarrollo y evaluación final

Con Python 3.12, dependencias instaladas y el CSV original en `../creditcard.csv`, desde la raíz del proyecto:

```powershell
python -m project_tools.reproduce
```

El comando ejecuta motores equivalentes a los notebooks, no los notebooks. El proceso incluye 110 ajustes de CV y tres finales; BART puede tardar horas. Una copia nueva no hace que test sea estadísticamente independiente. Un recibo global de test existente o malformado bloquea la reproducción completa; no lo borre ni reinicie. El recorrido real completo aún no se ejecutó en esta verificación.

Para ejecutar etapas por separado, conserve el mismo identificador:

```powershell
python -m project_tools.reproduce --stage prepare --run-id profesor
python -m project_tools.reproduce --stage 04 --run-id profesor
python -m project_tools.reproduce --stage 05 --run-id profesor
python -m project_tools.reproduce --stage 06 --run-id profesor
```

05 incluye las variantes adicionales. 06 selecciona las tres configuraciones únicas con mejor F1 medio finito de fraude en el CV nuevo, con desempate por identificador, antes de predecir test. CV y TEST se presentan en tablas separadas; los CSV quedan en `artifacts/reproduction/<run-id>/`. La comprobación sin entrenamiento es `python -m project_tools.reproduce --preflight`.

<details>
<summary>Ejecutor histórico de tres etapas de CV (no incluye test)</summary>

Anoto que este comando de PowerShell, desde la raíz `creditcardfraud`, inicia **entrenamiento real**:

```powershell
python -m project_tools.run_all_stages
```

Puede tardar más de dos horas y consumir varios gigabytes; incluye BART sin reducir sus parámetros. Para consultar el plan sin iniciarlo uso el mismo intérprete:

```powershell
python -m project_tools.run_all_stages --preflight
```

`--preflight` comprueba rutas, metadatos JSON y recursos disponibles; no entrena ni crea la carpeta de ejecución. `ready: true` no vuelve a calcular las huellas de los datos ni garantiza que el trabajo termine. Para consultar las opciones disponibles, use:

```powershell
python -m project_tools.run_all_stages --help
```

Use el entorno activado. No hace falta abrir un servidor MLflow, kernel o navegador: el comando usa directamente los motores del proyecto y muestra su progreso en la consola.

## Qué se ejecuta

| Etapa | Configuraciones | Ajustes de fold | Runs nuevos |
|---|---:|---:|---:|
| 001: comparación original, baseline y BART | 9 | 45 | 54 |
| 002: ajustes RF/XGBoost, incluidas dos referencias nuevas | 6 | 30 | 36 |
| 003: variantes nuevas | 7 | 35 | 42 |
| **Total** | **22 etiquetas, 20 conjuntos de parámetros únicos** | **110** | **132** |

Cada configuración usa los cinco folds agrupados de desarrollo ya guardados y las 30 variables. El escalador se ajusta dentro de cada fold de entrenamiento; se conservan los parámetros y semillas definidos. No se repiten EDA, separación ni preparación, y no se reentrena un modelo final ni se evalúa test. Los parámetros están detallados en [algoritmos y configuraciones](algoritmos_y_configuraciones.md).

Cada ejecución predeterminada vuelve a realizar **todas** las etapas y crea una base privada nueva. Para consultar resultados anteriores no hace falta iniciarla otra vez. No hay reanudación, omisión ni reintento automáticos.

## Tiempo y recursos

El ajuste histórico de BART tardó unos 7.069 segundos, más 175 segundos de predicción. El límite predeterminado es de cuatro horas **por etapa**, y puede detener una ejecución legítimamente lenta. Para dar hasta seis horas por etapa:

```powershell
python -m project_tools.run_all_stages --timeout-hours 6
```

El supervisor muestrea el RSS del árbol propio con un límite de 10 GiB, exige al menos 3 GiB de memoria disponible y 20 GiB de disco libre. Son controles periódicos, no límites absolutos impuestos por el sistema operativo. El mínimo de disco no garantiza que todo el trabajo quepa: se guardan modelos de lote y copias en artifacts de MLflow, sin ajustes adicionales por esas copias. Los resultados anteriores no se limpian automáticamente.

## Progreso y resultados

La consola muestra etapas completadas de `0/3` a `3/3`, etapa activa y tiempo transcurrido; en terminal interactiva también muestra un indicador giratorio. No hay porcentaje real por fold ni tiempo estimado: un indicador que gira durante BART no demuestra que esté bloqueado. En salida redirigida se imprimen líneas legibles sin controles ANSI. Que aparezca `3/3` auditado aún no implica éxito general: el proceso principal debe validar las pruebas y la salida limpia antes de publicar el marcador final.

Al terminar correctamente se imprime una tabla de las 22 filas de **esa ejecución**, con `Stage`, `Algorithm`, `CanonicalConfigID`, `DisplayConfigID`, `Recall`, `Precision`, `F1` y `Accuracy`. Interpreto las métricas como medias aritméticas de los cinco folds; el criterio principal es F1 de la clase de fraude (`Class = 1`), no F1 ponderado ni calculado sobre OOF agregado. Accuracy es global. No son resultados de test. La noción general de validación cruzada está en [muestreo, páginas físicas 19–20](<../../../Teoria/Parte 1/utn_frt_ieyd_clase_x_metodo_muestreo - utn_frt_ieyd_clase_x_metodo_muestreo (1).pdf#page=19>); las cinco particiones agrupadas son propias de este proyecto.

En la etapa 002 algunos identificadores canónicos conservan el sufijo `_001` por los registros existentes. Los metadatos privados `logical_stage` y el alias de visualización con sufijo `_002` distinguen la etapa sin cambiar registros históricos ni afirmar que se renombraron los runs. Las etapas 001 y 003 conservan sus identidades correspondientes.

La auditoría vuelve a predecir todas las filas de validación para los demás modelos; para BART comprueba como máximo 128 filas por fold, hasta 640 entre los cinco modelos. Esta muestra no demuestra convergencia posterior de BART.

## Dónde quedan los archivos

Solo al iniciar el trabajo se crea un identificador propio bajo `artifacts/full_pipeline/<invocation-id>/`. Las rutas principales son:

```text
artifacts/full_pipeline/<invocation-id>/
├── stage001/mlflow/mlflow.db   base privada compartida por las tres etapas
├── stage001/                   lote de la primera etapa
├── stage002/                   lote de la segunda etapa
├── stage003/                   lote de la tercera etapa
├── logs/worker.log             salida del proceso de trabajo
├── worker_result.json          resultado auditado del proceso de trabajo
├── results.csv                 tabla final validada
├── guard.json                  registro del supervisor
└── complete.json               marcador final, publicado al último
```

La ejecución también conserva pruebas y metadatos vinculados a sus lotes. Distingo la salida cero del proceso de trabajo de la validación final: por sí sola no autoriza filas sin vinculación. `results.csv` y `complete.json` corresponden al éxito completo; en una interrupción puede haber archivos parciales y `guard.json` de fallo. La tabla parcial, si aparece, contiene solo etapas auditadas y no significa que el trabajo completo haya terminado.

La consola informa la URI de SQLite privada y la ruta del CSV cuando termina. El experimento nuevo `creditcardfraud` está en esa base, **no** en la base histórica del proyecto; la interfaz configurada para la base histórica no muestra automáticamente estos resultados. Los [informes históricos](informe_etapa3.md) son una referencia anterior, no la salida del nuevo trabajo. El [punto de entrada](../project_tools/run_all_stages.py) contiene la interfaz usada aquí.

## Si falla o se cancela

Ante un error, límite o Ctrl+C se intenta detener únicamente el árbol de procesos propio y se conservan los archivos parciales. Si el sistema impide enumerar procesos, puede quedar algún descendiente no descubierto; revise el mensaje y los procesos antes de actuar. No se reintenta automáticamente: revise el error y el log antes de decidir si inicia otra ejecución completa, que tendrá otro identificador y otra base.

La implementación pasó 53 pruebas sintéticas y simuladas, además de ayuda y preflight reales. Una revisión independiente contrastó los adaptadores con los motores originales y examinó el aislamiento, los eventos, las auditorías y la publicación final; no estableció un bloqueo determinista en el código revisado. **No se ejecutaron los 110 ajustes reales** como parte de esa verificación: el recorrido completo con los modelos nativos, incluido BART, queda pendiente de la ejecución manual del usuario. Las advertencias históricas de convergencia de BART y el problema histórico TRAIN-15 siguen abiertos; esta herramienta no reescribe sus pruebas.

</details>

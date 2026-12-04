# Credit card fraud EDA

## Objective and scope

Create and execute a descriptive EDA notebook for `../creditcard.csv`, following the Spanish explanatory style of `../../Parcial/eda_intermedio_inmobiliario.ipynb` and the course EDA/cleaning slides. This is analysis, not model training or feature selection.

## Authorized surfaces

- `eda_fraude.ipynb`: new notebook with professional Spanish explanations and saved outputs.
- `scripts/execute_eda.py`: small reproducible execution and validation helper.
- `README.md`: document notebook, dataset location and execution.
- `odd/tasks/eda-creditcard.md`: this progress document.

The CSV, existing examples, theory, environment, sibling `todo.md`, and cloned reference repository are read-only. Do not install dependencies, move data, remove observations, fit models, or create misleading MLflow model runs.

## Task checklist

- [x] EDA-01: implement and execute descriptive EDA, document reproduction, verify outputs and close with a local work-unit commit.

Route: delegated direct. Trigger: notebook preparation requires reading examples, code and explanatory cells; execution helper adds a second non-trivial file. One writer owns all implementation.

## Acceptance criteria

- Valid, executed notebook with no error outputs and nonempty tables and plots.
- Load the source CSV read-only; validate its schema, row count and binary target; report environment versions.
- Describe dimensions, types, descriptive statistics, missing/non-finite values, duplicates and target imbalance.
- Analyze Amount and Time overall and by class; inspect PCA component distributions, outliers and correlations without assigning original meanings to components.
- Explain findings using actual computed outputs; distinguish descriptive evidence from assumptions and future decisions.
- Do not drop duplicates/outliers or transform the source CSV; do not train or rank models.
- State that full-dataset EDA has occurred and does not constitute an untouched future test evaluation.
- Keep plots bounded; no full-data pairplots or computationally expensive full-data density plots.
- Include a runnable execution helper using the selected Python interpreter and validate all code cells were executed.

## Verification

Interpreter: `../../Parcial/.venv/Scripts/python.exe` (Python 3.12.7; required imports verified).

1. Execute `scripts/execute_eda.py` with that interpreter in the repository root.
2. Validate notebook schema, code-cell execution counts, absence of error outputs, and presence of rendered figures.
3. Verify source CSV SHA-256 before/after execution; it must remain unchanged.
4. Inspect source-only changes and repository status; parent reruns one reported verification command.

Writer execution evidence from the repository root with `PYTHONDONTWRITEBYTECODE=1`:

- `& '..\..\Parcial\.venv\Scripts\python.exe' scripts/execute_eda.py`: passed; 7 code cells, 5 rendered figures, schema and interpreter validated. Input SHA-256 before and after: `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`.
- `& '..\..\Parcial\.venv\Scripts\python.exe' scripts/execute_eda.py --check-only`: passed; saved outputs and stored digest match the current source. This check does not re-execute the notebook.
- Observed data: 284,807 rows, 492 positives, 0 nulls and non-finite values, 1,081 duplicate rows after their first occurrence (1,062 class 0 and 19 class 1). No records removed.
- Jupyter emitted a local kernel TCP transport encryption warning. Kernel shutdown completed after execution.

Parent spot check: the documented `--check-only` command passed again with 7 code cells, 5 figures, and the same source digest.

Independent verification: no blocking correctness or immutability defect found. A separate read-only calculation confirmed row/class counts, null/non-finite counts, duplicates by class, Amount medians/zeros and Time range; source SHA-256 was unchanged before/after. Figure source and dimensions were inspected, not a visual screenshot review. Full notebook execution was performed by the writer, not repeated by the independent verifier.

Check-only limitation: stored execution counts, outputs, interpreter and CSV checksum do not prove that outputs correspond to cell source edited after execution. Rerun the full execution command after changing notebook code. The current candidate was executed before verification; no notebook source changes followed.

TDD: no repository-specific mode configured was established; do not infer one. This analysis notebook has no meaningful behavioral RED test. Use executable data assertions, successful execution and structural checks instead; report failures honestly.

## Delivery and progress

- Branch: `feat/eda-creditcard` (repository was unborn at task start; existing README is from the preceding authorized setup).
- Delivery strategy: `ask-on-risk`. Forecast: approximately 350 authored source/documentation lines; serialized notebook metadata and generated outputs are excluded. The approximately 400-line boundary is a planning heuristic, not a reason to omit analysis, tests, whitespace or explanation.
- Receipt-driven development: off, decided by global preference. Do not enable or start native review.
- Native risk assessment: high/unassessable because the initial candidate consists of untracked files. No review lifecycle was started because RDD is off. Writer self-verification, parent spot check and independent verification were completed instead.
- Engram mirror: pending; memory writes previously failed due ambiguous workspace binding. Do not select unrelated projects or claim the mirror was saved.
- Work-unit commit: `3fbb3e5` (`feat(eda): add executed credit card fraud analysis`), created after observed execution, parent spot check and independent verification. No push, PR or remote publication authorized.
- Authored/source size: 326 lines across notebook cell source, helper, README and the task document at writer delivery; generated notebook outputs and metadata excluded. Subsequent verification notes add a small documentation-only delta, remaining under the planning forecast boundary.
- Next step: review the executed notebook with the user; decide duplicate handling and evaluation design before later modeling. No additional implementation is started automatically.

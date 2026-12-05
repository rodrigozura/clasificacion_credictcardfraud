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
- [x] EDA-02: document the decision to retain duplicates in the sibling todo and explain every EDA table and figure in detailed, plain Spanish, preserving executed code and outputs.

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

- Branch: `main`. The user explicitly requested direct work on the principal branch without additional branches; the existing feature branch was renamed non-destructively, preserving its commits.
- Delivery strategy: `exception-ok`, explicitly selected by the user for local direct-to-main work, without chained branches or remote publication. Initial forecast was approximately 350 authored source/documentation lines; serialized notebook metadata and generated outputs are excluded. The approximately 400-line boundary is a planning heuristic, not a reason to omit analysis, tests, whitespace or explanation.
- Receipt-driven development: off, decided by global preference. Do not enable or start native review.
- Native risk assessment: high/unassessable because the initial candidate consists of untracked files. No review lifecycle was started because RDD is off. Writer self-verification, parent spot check and independent verification were completed instead.
- Engram mirror: pending; memory writes previously failed due ambiguous workspace binding. Do not select unrelated projects or claim the mirror was saved.
- Work-unit commit: `3fbb3e5` (`feat(eda): add executed credit card fraud analysis`), created after observed execution, parent spot check and independent verification. No push, PR or remote publication authorized.
- Authored/source size: 326 lines across notebook cell source, helper, README and the task document at writer delivery; generated notebook outputs and metadata excluded. Subsequent verification notes add a small documentation-only delta, remaining under the planning forecast boundary.
- Next step: review the executed notebook with the user; decide duplicate handling and evaluation design before later modeling. No additional implementation is started automatically.

## EDA-02: accepted explanation and duplicate-policy update

The user explicitly requested this follow-up. The dataset has no transaction ID. Retain the 1,081 additional duplicate rows because their identity cannot be established from an identifier; this does not prove that equal rows are distinct events or that duplicates are harmless. Explain possible evaluation leakage and defer any split implementation.

Additional authorized workspace-relative surface: `Parcial 2/todo.md`. Its earlier read-only restriction is superseded only for the requested duplicate note and directly affected duplicate-handling checklist. Notebook edits are explanatory Markdown only; all seven executed code cells, their outputs and execution counts must remain unchanged. The execution helper and README remain read-only for this task.

Route: delegated direct, mandatory preparation and multi-file writing. Use the same single writer thread. Add detailed professional Spanish explanations to every existing table and plot, distinguishing observations, interpretation and limitations. Define statistical and plotting terms simply, including density versus counts, log display, PCA, elapsed hours, IQR and correlation. Do not invent findings from graphs that are not supported by actual outputs.

Verification: run `scripts/execute_eda.py --check-only`; compare complete code-cell dictionaries with `git show HEAD:eda_fraude.ipynb` to prove source, outputs and execution counts unchanged; validate the new note and notebook structure. No meaningful RED test applies to passive narrative changes. No fresh execution or model training is needed if code and outputs are unchanged.

Forecast: approximately 100–180 additional authored explanation/documentation lines, subject to actual content needed; generated notebook serialization is excluded. Preserve full explanations without minification. Recalculate cumulative authored changes before the next commit and apply the recorded delivery strategy if the approximate delivery boundary is exceeded. Local implementation can proceed; no remote publication is authorized. Engram mirror remains pending.

Parent verification completed: `--check-only` passed with 7 code cells, 5 figures and unchanged CSV digest; comparison against HEAD proved that all complete executed code-cell dictionaries remain identical. The expanded Markdown and external duplicate note were read back. Native assessment returned medium (`executable_change` for the notebook container); RDD remains off, writer self-verification and the parent spot check are the applicable checks. No extra kernel execution was needed for narrative-only edits.

EDA-02 changes measured by the writer: notebook source +63/-3, external todo +9/-1, and task document +21/-0 at handoff. The advisory cumulative estimate is approximately 430 authored lines before closing notes, excluding generated output. The user declined branch chaining and explicitly instructed direct-to-main work instead; this resolves the delivery decision as `exception-ok`. Implementation and verification are complete; work-unit commit `c597270` (`docs(eda): explain findings and retain duplicate records`) records the repository changes on `main`. The external todo is saved outside the repository and is not included in that commit; its location was not changed.

User workflow preference: continue this project directly on `main`; do not create additional branches unless the user changes this instruction. No push, pull request or remote publication is authorized.

Writer verification from the repository root with `PYTHONDONTWRITEBYTECODE=1`:

- `& '..\..\Parcial\.venv\Scripts\python.exe' scripts/execute_eda.py --check-only`: passed; 7 code cells, 5 figures and input SHA-256 `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`. This does not execute the notebook.
- `& '..\..\Parcial\.venv\Scripts\python.exe' -c "import json,subprocess; from pathlib import Path; old=json.loads(subprocess.check_output(['git','show','HEAD:eda_fraude.ipynb'])); new=json.loads(Path('eda_fraude.ipynb').read_text(encoding='utf-8')); a=[c for c in old['cells'] if c['cell_type']=='code']; b=[c for c in new['cells'] if c['cell_type']=='code']; assert a==b, 'Executed code cells changed'; print('All code cells, outputs and execution counts unchanged:',len(b))"`: passed for all 7 cells.
- Notebook Markdown cells: 9 before and 9 after; source diff against HEAD: 63 added and 3 removed lines. The sibling todo adds 9 and removes 1 line. Task-document diff against HEAD: 21 added and 0 removed lines, including parent and writer notes. The approximate prior 333 lines plus these 97 added/removed lines total approximately 430, above the advisory 400-line boundary; parent owns the delivery decision.
- Structural inspection found explanations adjacent to each output block. There is no class bar chart or boxplot in the existing notebook; the prose explicitly distinguishes those absent plots from the actual figures. No plot was visually re-rendered or executed.
- Runtime/model tests and a behavioral RED are not applicable to this passive narrative change. EDA-02 remains unchecked until the parent verifies and records a work-unit commit; no staging or commit was performed by the writer.

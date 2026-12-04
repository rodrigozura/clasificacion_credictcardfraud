# Credit Card Fraud Detection

Academic project to compare classification algorithms for detecting fraudulent credit card transactions, select the best-performing model, and report its evaluation metrics. Experiments will be tracked with MLflow.

## Dataset

[Credit Card Fraud Detection — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The dataset contains 284,807 transactions made by European cardholders over two days in September 2013, including 492 fraudulent transactions (approximately 0.173%).

| Column | Description |
|---|---|
| `Time` | Seconds elapsed since the first transaction in the dataset. |
| `V1`–`V28` | Principal components obtained through PCA; the original features are confidential. |
| `Amount` | Transaction amount. |
| `Class` | Target: `0` for legitimate transactions and `1` for fraud. |

The dataset is not included in this repository. Obtain `creditcard.csv` from the Kaggle link above and place it at `../creditcard.csv` relative to this repository.

## Exploratory analysis

`eda_fraude.ipynb` contains the executed Spanish-language descriptive analysis, including data quality, imbalance, amount, elapsed time, anonymized components and correlations. It retains all rows and does not train a model. The full dataset has already been explored, so a future test set will not be wholly unseen for exploration; choose and freeze the split and model selection procedure before evaluation.

From the repository root in PowerShell, using the existing course environment:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
& '..\..\Parcial\.venv\Scripts\python.exe' scripts/execute_eda.py
& '..\..\Parcial\.venv\Scripts\python.exe' scripts/execute_eda.py --check-only
```

Execution validates the notebook, uses the invoking interpreter for the kernel, checks the CSV hash before and after, and saves outputs only on success. Check-only validates saved outputs and compares the stored input hash to the current CSV; it does not re-execute the notebook. The observed environment uses Python 3.12.7, pandas 3.0.6, NumPy 2.5.3, Matplotlib 3.11.2, seaborn 0.13.2, nbclient 0.10.2, nbformat 5.10.4 and ipykernel 7.4.0. These are observed versions, not an installation specification.

## Evaluation

Models will be evaluated using:

- Confusion matrix.
- Accuracy.
- Precision.
- Recall.
- F1 score.

Fraud (`Class = 1`) is the positive class for precision, recall, and F1. Because the dataset is highly imbalanced, accuracy alone is insufficient to assess performance. The rule for selecting the winning model remains to be defined.

## Experiment tracking

MLflow will record model configurations, parameters, metrics, and relevant artifacts so that experiments can be compared and reproduced.

## Project status

Descriptive EDA is implemented. No training pipeline, model results, or dependency configuration has been implemented yet.

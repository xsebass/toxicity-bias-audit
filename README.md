# Toxicity bias audit

Run from the repository root in PowerShell with Python 3.14. Download all_data.csv from the [Jigsaw competition](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/data) to data/raw/all_data.csv.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Reproduce the experiments

These commands regenerate files in data/processed and results. Full training and bootstrapping can take considerable time. Skip to the demo if the trained models are already present.

```powershell
python -m src.data
foreach ($model in 'lr','nb','xgb','mlp','stack','xgb_sparse','mlp_sparse') { python -m src.train $model }
foreach ($model in 'lr','mlp_sparse') {
    foreach ($method in 'balance','swap','both') { python -m src.train $model $method }
}
python -m src.train lr mask
foreach ($strength in '0.25','0.5','0.75','1.5') { python -m src.train lr balance $strength }
python -m src.stats bootstrap
python -m src.analysis weights
python -m src.analysis clusters
python -m src.analysis tradeoff
python -m src.analysis final
python -m src.evaluate
```

See results/cv for fold summaries, results/stats for the ten Holm-adjusted comparisons and 36 bootstrap intervals, and results/test for held-out metrics. The following exploratory test uses saved fold scores and reports an unadjusted p-value. It does not change the original comparison family.

```powershell
python -c "from src.stats import corrected_t_test, load_fold_aucs as auc; print(corrected_t_test(auc('lr_balance_0.5'), auc('lr')))"
```

## Tests and local demo

The demo needs lr.joblib and lr_balance_0.5.joblib in results/models. Use only trusted model files.

```powershell
python -m pytest -q
python -m streamlit run app_demo/demo.py
```

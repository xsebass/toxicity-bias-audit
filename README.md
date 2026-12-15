# Measuring and Reducing Bias in Toxic Comment Classification

Machine Learning group project (Humber Polytechnic, 2026).

Toxicity classifiers often flag harmless comments just because they mention an identity, such as "I am a gay man". This project measures that bias on the [Jigsaw Unintended Bias](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/data) dataset and tests ways to reduce it. It also includes a web demo where anyone can try the models.

## Main results

Held-out test set (`results/test/test_summary.csv`):

| Model | Cut-off | AUC | Bias score | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Baseline: TF-IDF + Logistic Regression (`lr`) | 0.25 | 0.936 | 0.873 | 0.621 | 0.640 | 0.630 |
| Final: same model + identity balancing 0.5 (`lr_balance_0.5`) | 0.24 | 0.933 | 0.874 | 0.627 | 0.632 | 0.629 |

- Bigger models (XGBoost, a neural network, stacking) did not beat Logistic Regression in cross-validation (Holm-adjusted tests in `results/stats/stats_cv_tests.csv`).
- Balancing identity comments gave a small bias improvement for a small AUC cost. The full trade-off is in `results/figures/balance_tradeoff.png`.
- Both models still flag some harmless identity statements, counter-speech and negations. You can see this in the demo's stress tests.

## Project structure

```
src/             data prep, features, models, training, bias metrics, statistics, analysis
app_demo/        Streamlit demo (demo.py), its helpers and the 23 stress-test cases
test/            pytest tests (bias metrics and demo helpers)
Dockers_Setup/   Dockerfile, docker-compose.yml and demo requirements
notebooks/       exploration notebook
results/         cv folds, stats, test metrics, analysis tables, figures, models
```

Not in git: `data/` (download it from Kaggle), `results/models/` (trained models, created by training), `Doc/` and `DemoVideo/`.

## Setup

Run everything from the repository root in PowerShell with Python 3.14.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download `all_data.csv` from the [Jigsaw competition](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/data) and save it as `data/raw/all_data.csv`.

## Reproduce the experiments

These commands rebuild `data/processed` and `results`. Full training and bootstrapping take a long time.

```powershell
# 1. Clean and split the data
python -m src.data

# 2. Train and cross-validate the candidate models
foreach ($model in 'lr','nb','xgb','mlp','stack','xgb_sparse','mlp_sparse') { python -m src.train $model }

# 3. Bias mitigation: balancing, identity swap, both, and masking
foreach ($model in 'lr','mlp_sparse') {
    foreach ($method in 'balance','swap','both') { python -m src.train $model $method }
}
python -m src.train lr mask

# 4. Balancing strength sweep (0.5 is the final model)
foreach ($strength in '0.25','0.5','0.75','1.5') { python -m src.train lr balance $strength }

# 5. Statistics, analysis and final test-set evaluation
python -m src.stats bootstrap
python -m src.analysis weights
python -m src.analysis clusters
python -m src.analysis tradeoff
python -m src.analysis final
python -m src.evaluate
```

Where to find the results:

- `results/cv`: cross-validation fold summaries
- `results/stats`: the ten Holm-adjusted comparisons and 36 bootstrap intervals
- `results/test`: held-out test metrics and bias reports
- `results/analysis` and `results/figures`: word weights, false-positive clusters and the balancing trade-off

Optional exploratory check: this compares the final model with the baseline on the saved fold scores. It prints an unadjusted p-value and is not part of the main comparison family.

```powershell
python -c "from src.stats import corrected_t_test, load_fold_aucs as auc; print(corrected_t_test(auc('lr_balance_0.5'), auc('lr')))"
```

## Tests

```powershell
python -m pytest -q
```

## Demo app

The demo has two tabs:

- **Try a comment**: type up to 100 characters to see each model's score, its decision, and which words raised the score.
- **Stress tests**: run 23 tricky cases (identity statements, counter-speech, negation, sarcasm, typos and more) on both models.

Nothing typed into the demo is saved. It needs `results/models/lr.joblib` and `results/models/lr_balance_0.5.joblib`, which are created by step 2 and step 4 above. Only load model files you trust: joblib files can run code when loaded.

### Run it on your computer

```powershell
python -m streamlit run app_demo/demo.py
```

Then open http://localhost:8501.

### Run it with Docker (used for the class demo)

The demo runs on an Ubuntu server with Docker Compose and two containers:

- `toxicity-demo` runs the Streamlit app. It uses a non-root user, a 1 GB memory limit and a health check, and its port is open only on the server itself.
- `toxicity-tunnel` runs a Cloudflare quick tunnel, which gives the app a public HTTPS link with no open firewall ports.

Copy the two model files into `results/models/` on the server, then run from the repository root:

```bash
docker compose -f Dockers_Setup/docker-compose.yml up -d --build
docker compose -f Dockers_Setup/docker-compose.yml logs tunnel | grep trycloudflare.com
```

The second command prints the public link. The link stays the same while the tunnel container runs, and changes if that container restarts.

Useful commands:

```bash
docker compose -f Dockers_Setup/docker-compose.yml ps                                   # status
docker compose -f Dockers_Setup/docker-compose.yml exec demo python -m pytest -q test   # tests inside the container
docker compose -f Dockers_Setup/docker-compose.yml down                                 # stop
```

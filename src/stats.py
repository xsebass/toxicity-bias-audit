# src/stats.py
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

from src.data import MAIN_IDENTITIES
from src.metrics import bpsn_auc
from src.paths import CV_PREDICTIONS, CV_SUMMARIES, STATS


def load_fold_aucs(run_name):
    path = CV_SUMMARIES + "/summary_" + run_name + ".json"
    with open(path) as f:
        summary = json.load(f)
    return np.array(summary["fold_aucs"])


def corrected_t_test(aucs_a, aucs_b, test_train_ratio=0.25):
    diffs = aucs_a - aucs_b
    k = len(diffs)
    mean_diff = diffs.mean()
    variance = diffs.var(ddof=1)

    corrected_variance = (1 / k + test_train_ratio) * variance
    t_value = mean_diff / np.sqrt(corrected_variance)
    p_value = 2 * (1 - stats.t.cdf(abs(t_value), df=k - 1))
    return mean_diff, t_value, p_value


def holm_correction(p_values):
    p_values = np.array(p_values)
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m)
    running_max = 0.0

    for rank in range(m):
        i = order[rank]
        value = p_values[i] * (m - rank)
        if value > 1:
            value = 1.0
        if value < running_max:
            value = running_max
        running_max = value
        adjusted[i] = value

    return adjusted


COMPARISONS = [
    ("lr", "nb", "baseline vs baseline"),
    ("xgb_sparse", "lr", "boosting vs LR"),
    ("mlp_sparse", "lr", "neural net vs LR"),
    ("stack", "lr", "stacking vs LR"),
    ("xgb_sparse", "xgb", "ablation: sparse vs SVD (XGB)"),
    ("mlp_sparse", "mlp", "ablation: sparse vs SVD (MLP)"),
    ("lr_balance", "lr", "fix: balance (LR)"),
    ("lr_swap", "lr", "fix: swap (LR)"),
    ("lr_both", "lr", "fix: both (LR)"),
    ("mlp_sparse_balance", "mlp_sparse", "fix: balance (MLP)"),
]


def load_predictions(run_name):
    train = pd.read_parquet("data/processed/train.parquet")
    oof = pd.read_parquet(CV_PREDICTIONS + "/oof_" + run_name + ".parquet")
    oof = oof.rename(columns={"pred": "pred_" + run_name})
    merged = train.merge(oof[["id", "pred_" + run_name]], on="id")
    annotated = merged[merged["identity_annotated"]]
    return annotated


def bootstrap_bpsn_diff(run_a, run_b, identity, n_boot=1000, seed=42):
    data_a = load_predictions(run_a)
    data_b = load_predictions(run_b)
    data = data_a.merge(data_b[["id", "pred_" + run_b]], on="id")

    rng = np.random.default_rng(seed)
    diffs = []
    for i in range(n_boot):
        rows = rng.integers(0, len(data), len(data))
        sample = data.iloc[rows]
        bpsn_a = bpsn_auc(sample, identity, pred_col="pred_" + run_a)
        bpsn_b = bpsn_auc(sample, identity, pred_col="pred_" + run_b)
        diffs.append(bpsn_a - bpsn_b)

    diffs = np.array(diffs)
    low = np.percentile(diffs, 2.5)
    high = np.percentile(diffs, 97.5)
    return diffs.mean(), low, high


def bootstrap_bpsn_table(run_a, run_b, identities, n_boot=1000, seed=42):
    data_a = load_predictions(run_a)
    data_b = load_predictions(run_b)
    data = data_a.merge(data_b[["id", "pred_" + run_b]], on="id")

    rng = np.random.default_rng(seed)
    all_diffs = {}
    for identity in identities:
        all_diffs[identity] = []

    for i in range(n_boot):
        rows = rng.integers(0, len(data), len(data))
        sample = data.iloc[rows]
        for identity in identities:
            bpsn_a = bpsn_auc(sample, identity, pred_col="pred_" + run_a)
            bpsn_b = bpsn_auc(sample, identity, pred_col="pred_" + run_b)
            all_diffs[identity].append(bpsn_a - bpsn_b)

    rows_out = []
    for identity in identities:
        diffs = np.array(all_diffs[identity])
        low = np.percentile(diffs, 2.5)
        high = np.percentile(diffs, 97.5)
        rows_out.append({
            "A": run_a,
            "B": run_b,
            "subgroup": identity,
            "bpsn_change": round(diffs.mean(), 4),
            "ci_low": round(low, 4),
            "ci_high": round(high, 4),
            "real_change": low > 0 or high < 0,
        })
    return pd.DataFrame(rows_out)


BOOTSTRAP_COMPARISONS = [
    ("lr_balance", "lr"),
    ("lr_swap", "lr"),
    ("lr_both", "lr"),
    ("mlp_sparse_balance", "mlp_sparse"),
]


# ---------- Run ----------

if __name__ == "__main__":
    rows = []
    for model_a, model_b, description in COMPARISONS:
        aucs_a = load_fold_aucs(model_a)
        aucs_b = load_fold_aucs(model_b)
        mean_diff, t_value, p_value = corrected_t_test(aucs_a, aucs_b)
        rows.append({
            "comparison": description,
            "A": model_a,
            "B": model_b,
            "auc_diff": round(mean_diff, 4),
            "t": round(t_value, 2),
            "p": p_value,
        })

    table = pd.DataFrame(rows)
    table["p_holm"] = holm_correction(table["p"])
    table["significant"] = table["p_holm"] < 0.05
    os.makedirs(STATS, exist_ok=True)
    table.to_csv(STATS + "/stats_cv_tests.csv", index=False)
    print(table.to_string(index=False))

    if len(sys.argv) > 1 and sys.argv[1] == "bootstrap":
        tables = []
        for run_a, run_b in BOOTSTRAP_COMPARISONS:
            print("bootstrapping", run_a, "vs", run_b, "...")
            boot_table = bootstrap_bpsn_table(run_a, run_b, MAIN_IDENTITIES)
            tables.append(boot_table)
        result = pd.concat(tables)
        result.to_csv(STATS + "/stats_bootstrap_bpsn.csv", index=False)
        print(result.to_string(index=False))
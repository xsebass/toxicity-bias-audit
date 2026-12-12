import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from src.data import MAIN_IDENTITIES
from src.metrics import bias_report, final_bias_score
from src.paths import MODELS, TEST


FINAL_MODELS = ["lr", "lr_balance_0.5"]


def choose_threshold(y_true, scores):
    best_threshold = 0.5
    best_f1 = 0.0
    for threshold in np.arange(0.05, 0.95, 0.01):
        predictions = (scores >= threshold).astype(int)
        f1 = f1_score(y_true, predictions)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    return round(float(best_threshold), 2)


def evaluate_model(model_name, val, test):
    model = joblib.load(MODELS + "/" + model_name + ".joblib")

    val_scores = model.predict_proba(val["comment_text"])[:, 1]
    threshold = choose_threshold(val["y"], val_scores)

    test = test.copy()
    test["pred"] = model.predict_proba(test["comment_text"])[:, 1]
    test_predictions = (test["pred"] >= threshold).astype(int)

    annotated = test[test["identity_annotated"]]
    report = bias_report(annotated, MAIN_IDENTITIES, threshold=threshold)
    os.makedirs(TEST, exist_ok=True)
    report.to_csv(TEST + "/test_bias_report_" + model_name + ".csv", index=False)

    summary = {
        "model": model_name,
        "threshold": threshold,
        "test_auc": round(roc_auc_score(test["y"], test["pred"]), 4),
        "final_bias_score": round(final_bias_score(test, report), 4),
        "precision": round(precision_score(test["y"], test_predictions), 4),
        "recall": round(recall_score(test["y"], test_predictions), 4),
        "f1": round(f1_score(test["y"], test_predictions), 4),
    }
    return summary, report


if __name__ == "__main__":
    val = pd.read_parquet("data/processed/val.parquet")
    test = pd.read_parquet("data/processed/test.parquet")

    summaries = []
    for model_name in FINAL_MODELS:
        print("evaluating", model_name, "...")
        summary, report = evaluate_model(model_name, val, test)
        summaries.append(summary)
        print(report.round(3).to_string(index=False))
        print()

    table = pd.DataFrame(summaries)
    table.to_csv(TEST + "/test_summary.csv", index=False)
    print(table.to_string(index=False))
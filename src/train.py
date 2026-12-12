import numpy as np
from sklearn.metrics import roc_auc_score
from src.models import build_model
import json
import os
import sys
import pandas as pd
from src.data import MAIN_IDENTITIES
from src.metrics import bias_report, final_bias_score
from src.mitigation import balance, augment_with_swaps, mask_dataframe
from src.paths import CV_BIAS_REPORTS, CV_PREDICTIONS, CV_SUMMARIES


def run_cv(df, model_name, balance_data=False, swap_data=False, mask_data=False, strength=1.0):
    oof = np.zeros(len(df))
    fold_aucs = []

    for k in range(5):
        is_val = (df["fold"] == k).to_numpy()
        train_part = df[~is_val]
        val_part = df[is_val]

        if balance_data:
            train_part = balance(train_part, MAIN_IDENTITIES, strength)
        if swap_data:
            train_part = augment_with_swaps(train_part)

        if mask_data:
            train_part = mask_dataframe(train_part)
            val_part = mask_dataframe(val_part)

        model = build_model(model_name)
        model.fit(train_part["comment_text"], train_part["y"])
        preds = model.predict_proba(val_part["comment_text"])[:, 1]

        oof[is_val] = preds
        auc = roc_auc_score(val_part["y"], preds)
        fold_aucs.append(auc)
        print(f"fold {k}: AUC = {auc:.4f}  (trained on {len(train_part)} rows)")

    return oof, fold_aucs

def evaluate_and_save(df, oof, fold_aucs, model_name):
    df = df.copy()
    df["pred"] = oof

    annotated = df[df["identity_annotated"]]         
    report = bias_report(annotated, MAIN_IDENTITIES)
    final = final_bias_score(df, report)

    os.makedirs(CV_PREDICTIONS, exist_ok=True)
    os.makedirs(CV_BIAS_REPORTS, exist_ok=True)
    os.makedirs(CV_SUMMARIES, exist_ok=True)
    df[["id", "y", "pred"]].to_parquet(CV_PREDICTIONS + "/oof_" + model_name + ".parquet", index=False)
    report.to_csv(CV_BIAS_REPORTS + "/bias_report_" + model_name + ".csv", index=False)
    summary = {"model": model_name,
               "fold_aucs": fold_aucs,
               "final_bias_score": final}
    with open(CV_SUMMARIES + "/summary_" + model_name + ".json", "w") as f:
        json.dump(summary, f, indent=2)

    print(report.round(3))
    print("mean AUC:", round(np.mean(fold_aucs), 4), "| final score:", round(final, 4))

if __name__ == "__main__":
    model_name = sys.argv[1]
    condition = "none"
    if len(sys.argv) > 2:
        condition = sys.argv[2]
    strength = 1.0
    if len(sys.argv) > 3:
        strength = float(sys.argv[3])

    if condition not in ["none", "balance", "swap", "both", "mask"]:
        raise ValueError("Unknown condition: " + condition)

    balance_data = False
    swap_data = False
    mask_data = False
    if condition == "balance":
        balance_data = True
    if condition == "swap":
        swap_data = True
    if condition == "both":
        balance_data = True
        swap_data = True
    if condition == "mask":
        mask_data = True

    run_name = model_name
    if condition != "none":
        run_name = model_name + "_" + condition
    if strength != 1.0:
        run_name = run_name + "_" + str(strength)

    train = pd.read_parquet("data/processed/train.parquet")
    oof, fold_aucs = run_cv(train, model_name, balance_data, swap_data, mask_data, strength)
    evaluate_and_save(train, oof, fold_aucs, run_name)
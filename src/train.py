import numpy as np
from sklearn.metrics import roc_auc_score
from src.models import build_model
import json
import sys
import pandas as pd
from src.data import MAIN_IDENTITIES
from src.metrics import bias_report, final_bias_score
from src.mitigation import balance, augment_with_swaps

def run_cv(df, model_name, balance_data=False, swap_data=False):
    oof = np.zeros(len(df))
    fold_aucs = []

    for k in range(5):
        is_val = (df["fold"] == k).to_numpy()
        train_part = df[~is_val]
        val_part = df[is_val]

        if balance_data:
            train_part = balance(train_part, MAIN_IDENTITIES)
        if swap_data:
            train_part = augment_with_swaps(train_part)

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

    df[["id", "y", "pred"]].to_parquet(f"results/oof_{model_name}.parquet", index=False)
    report.to_csv(f"results/bias_report_{model_name}.csv", index=False)
    summary = {"model": model_name,
               "fold_aucs": fold_aucs,
               "final_bias_score": final}
    with open(f"results/summary_{model_name}.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(report.round(3))
    print("mean AUC:", round(np.mean(fold_aucs), 4), "| final score:", round(final, 4))

import numpy as np
from sklearn.metrics import roc_auc_score
from src.models import build_model
import json
import sys
import pandas as pd
from src.data import MAIN_IDENTITIES
from src.metrics import bias_report, final_bias_score
from src.mitigation import balance, augment_with_swaps

def run_cv(df, model_name, balance_data=False, swap_data=False):
    oof = np.zeros(len(df))
    fold_aucs = []

    for k in range(5):
        is_val = (df["fold"] == k).to_numpy()
        train_part = df[~is_val]
        val_part = df[is_val]

        if balance_data:
            train_part = balance(train_part, MAIN_IDENTITIES)
        if swap_data:
            train_part = augment_with_swaps(train_part)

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

    df[["id", "y", "pred"]].to_parquet(f"results/oof_{model_name}.parquet", index=False)
    report.to_csv(f"results/bias_report_{model_name}.csv", index=False)
    summary = {"model": model_name,
               "fold_aucs": fold_aucs,
               "final_bias_score": final}
    with open(f"results/summary_{model_name}.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(report.round(3))
    print("mean AUC:", round(np.mean(fold_aucs), 4), "| final score:", round(final, 4))

if __name__ == "__main__":
    model_name = sys.argv[1]
    condition = "none"
    if len(sys.argv) > 2:
        condition = sys.argv[2]

    balance_data = False
    swap_data = False
    if condition == "balance":
        balance_data = True
    if condition == "swap":
        swap_data = True
    if condition == "both":
        balance_data = True
        swap_data = True

    run_name = model_name
    if condition != "none":
        run_name = model_name + "_" + condition

    train = pd.read_parquet("data/processed/train.parquet")
    oof, fold_aucs = run_cv(train, model_name, balance_data, swap_data)
    evaluate_and_save(train, oof, fold_aucs, run_name)
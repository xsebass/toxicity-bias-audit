import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.data import MAIN_IDENTITIES

def _safe_auc(labels, scores):
    if labels.nunique() < 2:
        return np.nan
    return roc_auc_score(labels, scores)


def subgroup_auc(df, subgroup, label_col="y", pred_col="pred"):
    rows = df[df[subgroup]]
    return _safe_auc(rows[label_col], rows[pred_col])


def bpsn_auc(df, subgroup, label_col="y", pred_col="pred"):
    mask = (df[subgroup] & (df[label_col] == 0)) | (~df[subgroup] & (df[label_col] == 1))
    rows = df[mask]
    return _safe_auc(rows[label_col], rows[pred_col])


def bnsp_auc(df, subgroup, label_col="y", pred_col="pred"):
    mask = (df[subgroup] & (df[label_col] == 1)) | (~df[subgroup] & (df[label_col] == 0))
    rows = df[mask]
    return _safe_auc(rows[label_col], rows[pred_col])


def bias_report(df, identities, label_col="y", pred_col="pred"):
    rows = []
    for identity in identities:
        rows.append({
            "subgroup": identity,
            "n": int(df[identity].sum()),
            "subgroup_auc": subgroup_auc(df, identity, label_col, pred_col),
            "bpsn_auc": bpsn_auc(df, identity, label_col, pred_col),
            "bnsp_auc": bnsp_auc(df, identity, label_col, pred_col),
        })
    return pd.DataFrame(rows).sort_values("bpsn_auc").reset_index(drop=True)


def power_mean(values, p=-5):
    values = np.asarray(values, dtype=float)
    return np.nanmean(values ** p) ** (1 / p)


def final_bias_score(df, report, label_col="y", pred_col="pred"):
    overall = _safe_auc(df[label_col], df[pred_col])
    bias = (power_mean(report["subgroup_auc"])
            + power_mean(report["bpsn_auc"])
            + power_mean(report["bnsp_auc"]))
    return 0.25 * overall + 0.25 * bias


def fpr(labels, scores, threshold=0.5):
    harmless = scores[labels == 0]
    if len(harmless) == 0:
        return np.nan
    return float((harmless >= threshold).mean())


def bias_report(df, identities, label_col="y", pred_col="pred", threshold=0.5):
    background_fpr_rows = []
    rows = []
    for identity in identities:
        sub = df[df[identity]]
        bg = df[~df[identity]]
        fpr_sub = fpr(sub[label_col], sub[pred_col], threshold)
        fpr_bg = fpr(bg[label_col], bg[pred_col], threshold)
        rows.append({
            "subgroup": identity,
            "n": int(df[identity].sum()),
            "subgroup_auc": subgroup_auc(df, identity, label_col, pred_col),
            "bpsn_auc": bpsn_auc(df, identity, label_col, pred_col),
            "bnsp_auc": bnsp_auc(df, identity, label_col, pred_col),
            "fpr_subgroup": fpr_sub,
            "fpr_gap": fpr_sub - fpr_bg,
        })
    return pd.DataFrame(rows).sort_values("bpsn_auc").reset_index(drop=True)
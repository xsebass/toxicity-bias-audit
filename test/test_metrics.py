# tests/test_metrics.py
import numpy as np
import pandas as pd
import pytest

from src.metrics import (
    subgroup_auc, bpsn_auc, bnsp_auc,
    power_mean, final_bias_score, fpr, bias_report,
)


@pytest.fixture
def toy():
    return pd.DataFrame({
        "muslim":    [True, True, True, True, False, False, False, False],
        "christian": [False, False, False, False, True, True, True, True],
        "y":         [1,    1,    0,    0,    1,     1,     0,     0],
        "pred":      [0.95, 0.90, 0.80, 0.70, 0.60,  0.55,  0.10,  0.05],
    })


def test_subgroup_auc(toy):
    assert subgroup_auc(toy, "muslim") == 1.0


def test_bpsn_detects_bias(toy):
    assert bpsn_auc(toy, "muslim") == 0.0


def test_bnsp(toy):
    assert bnsp_auc(toy, "muslim") == 1.0


def test_auc_nan_when_one_class(toy):
    only_toxic = toy[toy["y"] == 1]
    assert np.isnan(subgroup_auc(only_toxic, "muslim"))


def test_power_mean_equal_values():
    assert power_mean([0.8, 0.8, 0.8]) == pytest.approx(0.8)


def test_power_mean_punishes_worst_group():
    assert power_mean([0.95, 0.95, 0.95, 0.60]) == pytest.approx(0.751, abs=1e-3)
    assert power_mean([0.95, 0.95, 0.95, 0.60]) < np.mean([0.95, 0.95, 0.95, 0.60])


def test_fpr():
    labels = pd.Series([0, 0, 0, 0, 1])
    scores = pd.Series([0.9, 0.6, 0.2, 0.1, 0.99])
    assert fpr(labels, scores) == 0.5    

def test_bias_report(toy):
    report = bias_report(toy, ["muslim", "christian"]).set_index("subgroup")
    assert report.loc["muslim", "fpr_gap"] == 1.0
    assert report.loc["christian", "fpr_gap"] == -1.0
    assert report.index[0] == "muslim"     


def test_final_bias_score(toy):
    report = bias_report(toy, ["muslim", "christian"])
    with np.errstate(divide="ignore"):   
        assert final_bias_score(toy, report) == pytest.approx(0.4375)
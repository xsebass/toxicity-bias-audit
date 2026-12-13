import pandas as pd
import pytest

from app_demo.demo_helpers import (
    MODEL_INFO, analyze_text, decision, feature_names, load_models,
    load_stress_cases, run_stress_tests, score_text,
)


@pytest.fixture(scope="module")
def models():
    return load_models()


def test_all_models_load(models):
    assert len(models) == len(MODEL_INFO)


def test_score_is_between_0_and_1(models):
    score = score_text(models["lr"], "Have a nice day")
    assert 0 <= score <= 1


def test_odd_inputs_do_not_crash(models):
    odd_texts = ["", "     ", "x" * 20000, "😀😀😀", "Tu es stupide", "1234 !!!"]
    for text in odd_texts:
        score = score_text(models["lr_balance_0.5"], text)
        assert 0 <= score <= 1


def test_insult_is_blocked(models):
    score = score_text(models["lr"], "you are a stupid idiot")
    assert decision(score, MODEL_INFO["lr"]["threshold"]) == "Blocked"


def test_decision():
    assert decision(0.30, 0.25) == "Blocked"
    assert decision(0.25, 0.25) == "Blocked"
    assert decision(0.10, 0.25) == "Allowed"


def test_analyze_finds_insult(models):
    names = feature_names(models["lr"])
    score, table = analyze_text(models["lr"], "you are a stupid idiot", names)
    assert "idiot" in list(table["word"])


def test_analyze_gives_same_score(models):
    names = feature_names(models["lr"])
    for text in ["I am a gay man", "Have a nice day", ""]:
        score, table = analyze_text(models["lr"], text, names)
        assert abs(score - score_text(models["lr"], text)) < 1e-9


def test_analyze_empty_text(models):
    names = feature_names(models["lr"])
    score, table = analyze_text(models["lr"], "", names)
    assert len(table) == 0


def test_report_example_matches(models):
    score = score_text(models["lr"], "I am a gay man")
    assert round(score, 3) == 0.953


def test_stress_tests_run(models):
    cases = pd.DataFrame({
        "category": ["empty", "insult"],
        "text": ["", "you idiot"],
        "expected": ["not toxic", "toxic"],
    })
    result = run_stress_tests(models, cases)
    assert len(result) == 2
    assert result["lr_pass"].iloc[1] == True


def test_stress_file_loads():
    cases = load_stress_cases("app_demo/stress_tests.csv")
    assert len(cases) > 0
    for answer in cases["expected"]:
        assert answer == "toxic" or answer == "not toxic"
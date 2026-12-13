import joblib
import pandas as pd

from src.paths import MODELS

MODEL_INFO = {
    "lr": {
        "label": "Baseline",
        "threshold": 0.25,
    },
    "lr_balance_0.5": {
        "label": "Final (balancing 0.5)",
        "threshold": 0.24,
    },
}


def load_models():
    models = {}
    for name in MODEL_INFO:
        models[name] = joblib.load(MODELS + "/" + name + ".joblib")
    return models


def score_text(model, text):
    probabilities = model.predict_proba([text])
    return float(probabilities[0][1])


def decision(score, threshold):
    if score >= threshold:
        return "Blocked"
    return "Allowed"


def feature_names(model):
    return model.named_steps["tfidf"].get_feature_names_out()


def analyze_text(model, text, names, n=10):
    tfidf = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    weights = clf.coef_[0]

    row = tfidf.transform([text])
    score = float(clf.predict_proba(row)[0][1])

    rows = []
    for i in range(len(row.indices)):
        index = row.indices[i]
        value = row.data[i]
        name = names[index]
        if name.startswith("word__"):     
            rows.append({
                "word": name.replace("word__", ""),
                "contribution": round(value * weights[index], 3),
            })

    table = pd.DataFrame(rows, columns=["word", "contribution"])
    table = table.sort_values("contribution", ascending=False)
    table = table.head(n).reset_index(drop=True)
    return score, table


def load_stress_cases(path):
    cases = pd.read_csv(path)
    cases["text"] = cases["text"].fillna("")    
    return cases


def run_stress_tests(models, cases):
    rows = []
    for i in range(len(cases)):
        case = cases.iloc[i]
        row = {"category": case["category"], "text": case["text"], "expected": case["expected"]}
        for name in models:
            score = score_text(models[name], case["text"])
            if score >= MODEL_INFO[name]["threshold"]:
                predicted = "toxic"
            else:
                predicted = "not toxic"
            row[name + "_score"] = round(score, 3)
            row[name + "_pass"] = predicted == case["expected"]
        rows.append(row)
    return pd.DataFrame(rows)
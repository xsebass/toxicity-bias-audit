# src/models.py
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from src.features import build_tfidf, build_svd, build_selector

from src.features import build_tfidf, build_svd


def build_lr():
    model = LogisticRegression(C=4.0, max_iter=1000, solver="liblinear")
    return model


def build_nb():
    model = ComplementNB(alpha=0.5)
    return model


def build_xgb():
    svd = build_svd()
    xgb = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, n_jobs=-1)
    model = Pipeline([
        ("svd", svd),
        ("xgb", xgb),
    ])
    return model


def build_mlp():
    svd = build_svd()
    scaler = StandardScaler()
    mlp = MLPClassifier(hidden_layer_sizes=(256, 64), early_stopping=True)
    model = Pipeline([
        ("svd", svd),
        ("scale", scaler),
        ("mlp", mlp),
    ])
    return model


def build_stack():
    base_models = [
        ("lr", build_lr()),
        ("nb", build_nb()),
        ("xgb", build_xgb()),
    ]
    final_model = LogisticRegression()
    model = StackingClassifier(estimators=base_models, final_estimator=final_model, cv=3)
    return model

def build_xgb_sparse():
    selector = build_selector()
    xgb = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1,
                        tree_method="hist", n_jobs=-1)
    model = Pipeline([
        ("select", selector),
        ("xgb", xgb),
    ])
    return model


def build_mlp_sparse():
    selector = build_selector()
    mlp = MLPClassifier(hidden_layer_sizes=(256, 64), early_stopping=True)
    model = Pipeline([
        ("select", selector),
        ("mlp", mlp),
    ])
    return model


def build_model(name):
    if name == "lr":
        clf = build_lr()
    elif name == "nb":
        clf = build_nb()
    elif name == "xgb":
        clf = build_xgb()
    elif name == "mlp":
        clf = build_mlp()
    elif name == "stack":
        clf = build_stack()
    elif name == "xgb_sparse":
        clf = build_xgb_sparse()
    elif name == "mlp_sparse":
        clf = build_mlp_sparse()
    else:
        raise ValueError("Unknown model name: " + name)

    tfidf = build_tfidf()
    pipeline = Pipeline([
        ("tfidf", tfidf),
        ("clf", clf),
    ])
    return pipeline
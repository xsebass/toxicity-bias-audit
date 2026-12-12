import os
import sys
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from src.data import MAIN_IDENTITIES
from src.mitigation import balance
from src.models import build_model
from src.paths import ANALYSIS, CV_BIAS_REPORTS, CV_PREDICTIONS, CV_SUMMARIES, FIGURES, MODELS

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize


IDENTITY_WORDS = [
    "black", "white", "blacks", "whites",
    "gay", "gays", "lesbian", "homosexual",
    "muslim", "muslims", "islam",
    "jewish", "jews", "christian", "christians",
    "women", "men", "woman", "man",
    "transgender", "mentally",
]


def train_full_model(model_name, balance_data=False, strength=1.0):
    train = pd.read_parquet("data/processed/train.parquet")
    if balance_data:
        train = balance(train, MAIN_IDENTITIES, strength)

    model = build_model(model_name)
    model.fit(train["comment_text"], train["y"])

    name = model_name
    if balance_data:
        name = model_name + "_balance"
        if strength != 1.0:
            name = name + "_" + str(strength)

    os.makedirs(MODELS, exist_ok=True)
    joblib.dump(model, MODELS + "/" + name + ".joblib")
    print("saved " + MODELS + "/" + name + ".joblib")
    return model


def get_weights(model):
    tfidf = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    names = tfidf.get_feature_names_out()
    weights = clf.coef_[0]
    table = pd.DataFrame({"feature": names, "weight": weights})
    return table


def identity_word_table(weights_before, weights_after):
    rows = []
    for word in IDENTITY_WORDS:
        feature = "word__" + word
        before = weights_before[weights_before["feature"] == feature]
        after = weights_after[weights_after["feature"] == feature]
        if len(before) == 0 or len(after) == 0:
            continue    # word not in the vocabulary
        rows.append({
            "word": word,
            "weight_before": round(before["weight"].iloc[0], 3),
            "weight_after": round(after["weight"].iloc[0], 3),
        })
    return pd.DataFrame(rows)


def plot_identity_weights(table, path):
    table = table.sort_values("weight_before")
    positions = range(len(table))

    plt.figure(figsize=(8, 7))
    plt.barh([p - 0.2 for p in positions], table["weight_before"], height=0.4, label="baseline LR")
    plt.barh([p + 0.2 for p in positions], table["weight_after"], height=0.4, label="LR + balancing")
    plt.yticks(list(positions), table["word"])
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("LR weight (positive = pushes toward 'toxic')")
    plt.title("Identity-word weights before and after balancing")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def run_weights_analysis():
    print("training baseline LR on all training data...")
    lr = train_full_model("lr")
    print("training balanced LR on all training data...")
    lr_balance = train_full_model("lr", balance_data=True)

    weights_before = get_weights(lr)
    weights_after = get_weights(lr_balance)

    words_only = weights_before[weights_before["feature"].str.startswith("word__")]
    top_toxic = words_only.sort_values("weight", ascending=False).head(30)
    os.makedirs(ANALYSIS, exist_ok=True)
    top_toxic.to_csv(ANALYSIS + "/top_toxic_words_lr.csv", index=False)

    table = identity_word_table(weights_before, weights_after)
    table.to_csv(ANALYSIS + "/identity_word_weights.csv", index=False)

    os.makedirs(FIGURES, exist_ok=True)
    plot_identity_weights(table, FIGURES + "/identity_word_weights.png")

    print("\nTop 15 toxic words:")
    print(top_toxic.head(15).to_string(index=False))
    print("\nIdentity words before vs after balancing:")
    print(table.to_string(index=False))


def load_false_positives(run_name):
    train = pd.read_parquet("data/processed/train.parquet")
    oof = pd.read_parquet(CV_PREDICTIONS + "/oof_" + run_name + ".parquet")
    data = train.merge(oof[["id", "pred"]], on="id")

    is_identity = data["identity_annotated"] & data["has_identity"]
    is_harmless = data["y"] == 0
    is_flagged = data["pred"] >= 0.5
    false_positives = data[is_identity & is_harmless & is_flagged]
    return false_positives.reset_index(drop=True)


def cluster_texts(texts, k_values, seed=42):
    vectorizer = TfidfVectorizer(stop_words="english", min_df=3, max_features=5000)
    X = vectorizer.fit_transform(texts)
    svd = TruncatedSVD(n_components=50, random_state=seed)
    X_small = normalize(svd.fit_transform(X))

    best_k = None
    best_score = -1
    best_labels = None
    for k in k_values:
        kmeans = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = kmeans.fit_predict(X_small)
        score = silhouette_score(X_small, labels)
        print("k =", k, "silhouette =", round(score, 3))
        if score > best_score:
            best_k = k
            best_score = score
            best_labels = labels

    return best_k, best_labels, X, vectorizer


def describe_clusters(fp, labels, X, vectorizer, n_words=10, n_examples=3):
    words = vectorizer.get_feature_names_out()
    summary_rows = []
    example_rows = []

    for c in sorted(set(labels)):
        in_cluster = labels == c
        cluster = fp[in_cluster]

        mean_tfidf = np.asarray(X[in_cluster].mean(axis=0)).ravel()
        top_ids = mean_tfidf.argsort()[::-1][:n_words]
        top_words = []
        for i in top_ids:
            top_words.append(words[i])

        group_counts = cluster[MAIN_IDENTITIES].sum().sort_values(ascending=False)

        summary_rows.append({
            "cluster": c,
            "size": len(cluster),
            "share": round(len(cluster) / len(fp), 3),
            "mean_target": round(cluster["target"].mean(), 3),
            "mean_pred": round(cluster["pred"].mean(), 3),
            "main_group": group_counts.index[0],
            "top_words": ", ".join(top_words),
        })

        examples = cluster.sort_values("pred", ascending=False).head(n_examples)
        for i in range(len(examples)):
            row = examples.iloc[i]
            example_rows.append({
                "cluster": c,
                "pred": round(row["pred"], 3),
                "target": round(row["target"], 3),
                "text": row["comment_text"][:300],
            })

    return pd.DataFrame(summary_rows), pd.DataFrame(example_rows)


def run_cluster_analysis(run_name="lr"):
    fp = load_false_positives(run_name)
    print("false positives:", len(fp))

    best_k, labels, X, vectorizer = cluster_texts(fp["comment_text"], range(3, 9))
    print("best k:", best_k)

    summary, examples = describe_clusters(fp, labels, X, vectorizer)
    os.makedirs(ANALYSIS, exist_ok=True)
    summary.to_csv(ANALYSIS + "/fp_clusters_" + run_name + ".csv", index=False)
    examples.to_csv(ANALYSIS + "/fp_cluster_examples_" + run_name + ".csv", index=False)

    pd.set_option("display.max_colwidth", 120)
    print(summary.to_string(index=False))


def run_tradeoff_analysis():
    groups = ["black", "white", "homosexual_gay_or_lesbian", "muslim"]
    runs = [
        ("lr", 0.0),
        ("lr_balance_0.25", 0.25),
        ("lr_balance_0.5", 0.5),
        ("lr_balance_0.75", 0.75),
        ("lr_balance", 1.0),
        ("lr_balance_1.5", 1.5),
    ]

    rows = []
    for run_name, strength in runs:
        report = pd.read_csv(CV_BIAS_REPORTS + "/bias_report_" + run_name + ".csv")
        report = report[report["subgroup"].isin(groups)]
        with open(CV_SUMMARIES + "/summary_" + run_name + ".json") as f:
            summary = json.load(f)
        rows.append({
            "strength": strength,
            "mean_auc": round(np.mean(summary["fold_aucs"]), 4),
            "mean_bpsn": round(report["bpsn_auc"].mean(), 4),
            "mean_bnsp": round(report["bnsp_auc"].mean(), 4),
            "mean_fpr_gap": round(report["fpr_gap"].mean(), 4),
        })
    table = pd.DataFrame(rows)
    os.makedirs(ANALYSIS, exist_ok=True)
    table.to_csv(ANALYSIS + "/balance_tradeoff.csv", index=False)
    print(table.to_string(index=False))

    plt.figure(figsize=(6, 5))
    plt.plot(table["mean_bnsp"], table["mean_bpsn"], marker="o")
    for i in range(len(table)):
        plt.annotate(str(table["strength"].iloc[i]),
                     (table["mean_bnsp"].iloc[i], table["mean_bpsn"].iloc[i]),
                     textcoords="offset points", xytext=(6, 4))
    plt.xlabel("Mean BNSP AUC (higher = less missed abuse)")
    plt.ylabel("Mean BPSN AUC (higher = fewer false flags)")
    plt.title("Balancing strength trade-off (black, white, gay, muslim)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    os.makedirs(FIGURES, exist_ok=True)
    plt.savefig(FIGURES + "/balance_tradeoff.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    if sys.argv[1] == "weights":
        run_weights_analysis()
    if sys.argv[1] == "clusters":
        run_cluster_analysis("lr")
    if sys.argv[1] == "tradeoff":
        run_tradeoff_analysis()
    if sys.argv[1] == "final":
        train_full_model("lr", balance_data=True, strength=0.5)
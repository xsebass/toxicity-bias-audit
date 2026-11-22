import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
import os

IDENTITY_COLUMNS = [
    "male", "female", "transgender", "other_gender",
    "heterosexual", "homosexual_gay_or_lesbian", "bisexual", "other_sexual_orientation",
    "christian", "jewish", "muslim", "hindu", "buddhist", "atheist", "other_religion",
    "black", "white", "asian", "latino", "other_race_or_ethnicity",
    "physical_disability", "intellectual_or_learning_disability",
    "psychiatric_or_mental_illness", "other_disability",
]

MAIN_IDENTITIES = [
    "male", "female", "homosexual_gay_or_lesbian", "christian", "jewish",
    "muslim", "black", "white", "psychiatric_or_mental_illness",
]

BASE_COLUMNS = ["id", "comment_text", "split", "toxicity", "identity_annotator_count"]

COLUMNS_TO_LOAD = BASE_COLUMNS + IDENTITY_COLUMNS

def load_df(path: str) -> pd.DataFrame:


    dtypes = {col: "float32" for col in IDENTITY_COLUMNS}
    dtypes.update({
        "toxicity": "float32",
        "identity_annotator_count": "int32",
        "split": "category",
        "comment_text": "string",
    })
    df = pd.read_csv(path, usecols=COLUMNS_TO_LOAD, dtype=dtypes)
    df = df.rename(columns={"toxicity": "target"})
    return df


#Add binary label, identity flags, and clean text.
def add_labels(df):
    df["y"] = (df["target"] >= 0.5).astype(int)
    df["identity_annotated"] = (df["identity_annotator_count"] > 0)
    df[IDENTITY_COLUMNS] = (df[IDENTITY_COLUMNS] >= 0.5)
    df["has_identity"] = df[IDENTITY_COLUMNS].any(axis=1)
    df["comment_text"] = df["comment_text"].fillna("")
    return df

def split_val_test(test_df, seed=42):
    key = test_df["y"].astype(str) + "_" + test_df["has_identity"].astype(str)
    val_df, final_test_df = train_test_split(test_df, test_size=0.5, random_state=seed, stratify=key)
    return val_df, final_test_df

def subsample(train_df, n=300_000, seed=42):
    key = train_df["y"].astype(str) + "_" + train_df["has_identity"].astype(str)
    train_small, _ = train_test_split(train_df, train_size=n, random_state=seed, stratify=key)
    return train_small

def make_folds(train_df, k=5, seed=42):
    df = train_df.reset_index(drop=True)
    key = df["y"].astype(str) + "_" + df["has_identity"].astype(str)
    df["fold"] = -1

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for fold, (_, val_idx) in enumerate(skf.split(df, key)):
        df.loc[val_idx, "fold"] = fold

    return df

def prepare_data(raw_path, out_dir, n=300_000, seed=42):
    df = load_df(raw_path)
    df = add_labels(df)
    train_df = df[df["split"] == "train"].copy()
    test_df = df[df["split"] == "test"].copy()
    val_df, final_test_df = split_val_test(test_df, seed=seed)
    train_small = subsample(train_df, n=n, seed=seed)
    train_small = make_folds(train_small, seed=seed)
    os.makedirs(out_dir, exist_ok=True)
    train_small.to_parquet(os.path.join(out_dir, "train.parquet"), index=False)
    val_df.to_parquet(os.path.join(out_dir, "val.parquet"), index=False)
    final_test_df.to_parquet(os.path.join(out_dir, "test.parquet"), index=False)
    print(f"Saved train={len(train_small)}, val={len(val_df)}, test={len(final_test_df)} to {out_dir}")  







if __name__ == "__main__":
   prepare_data("data/raw/all_data.csv", "data/processed")  
    


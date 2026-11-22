import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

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


if __name__ == "__main__":
    df = load_df("data/raw/all_data.csv")
    print(df.shape)
    print(df["split"].value_counts())
    print(round(df.memory_usage(deep=True).sum() / 1e9, 2), "GB")


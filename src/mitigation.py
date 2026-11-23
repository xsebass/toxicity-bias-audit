import pandas as pd



def balance(train_df, identities):
    overall_rate = train_df["y"].mean()
    extra_parts = []

    for identity in identities:
        group = train_df[train_df[identity]]
        group_rate = group["y"].mean()

        if group_rate > overall_rate:
            weight = (group_rate * (1 - overall_rate)) / (overall_rate * (1 - group_rate))
            copies = round(weight) - 1
            harmless = group[group["y"] == 0]
            for i in range(copies):
                extra_parts.append(harmless)

    balanced = pd.concat([train_df] + extra_parts)
    return balanced



SWAPS = {
    "black": "white", "white": "black",
    "muslim": "christian", "christian": "muslim",
    "jewish": "christian", "jew": "christian",
    "gay": "straight", "straight": "gay",
    "homosexual": "heterosexual", "heterosexual": "homosexual",
    "man": "woman", "woman": "man",
    "men": "women", "women": "men",
    "male": "female", "female": "male",
}


def swap_words(text):
    words = text.lower().split(" ")
    new_words = []
    for word in words:
        clean = word.strip(".,!?;:\"'()")
        if clean in SWAPS:
            word = word.replace(clean, SWAPS[clean])
        new_words.append(word)
    return " ".join(new_words)


def augment_with_swaps(train_df):
    identity_rows = train_df[train_df["has_identity"]].copy()
    identity_rows["comment_text"] = identity_rows["comment_text"].apply(swap_words)
    combined = pd.concat([train_df, identity_rows])
    return combined
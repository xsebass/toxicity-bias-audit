import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_selection import SelectKBest, chi2


def build_tfidf(max_word_features=100_000, max_char_features=100_000, min_df=3):
    word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=min_df,
        max_features=max_word_features,
        sublinear_tf=True,
        strip_accents="unicode",
        dtype=np.float32,
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=min_df,
        max_features=max_char_features,
        sublinear_tf=True,
        strip_accents="unicode",
        dtype=np.float32,
    )
    return FeatureUnion([("word", word), ("char", char)])

def build_svd(n_components=300, seed=42):
    return TruncatedSVD(n_components=n_components, random_state=seed)

def build_selector(k=20000):
    selector = SelectKBest(chi2, k=k)
    return selector
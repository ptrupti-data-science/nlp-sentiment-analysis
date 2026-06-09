"""
Text preprocessing: cleaning, tokenization, vectorization.
"""

import re
import nltk
import pandas as pd
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """Lowercase, remove HTML tags, punctuation, and stopwords."""
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)          # remove HTML
    text = re.sub(r"[^a-z\s]", " ", text)          # keep only letters
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in text.split() if w not in STOP_WORDS and len(w) > 2]
    return " ".join(tokens)


def load_data(filepath: str):
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} reviews")
    df["clean_review"] = df["review"].apply(clean_text)
    df["label"] = df["sentiment"].map({"positive": 1, "negative": 0})
    return df


def build_vectorizer(max_features: int = 20000, ngram_range=(1, 2)):
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,
    )

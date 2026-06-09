"""
Inference: predict sentiment for new text inputs.
"""

import joblib
from preprocess import clean_text

MODEL_PATH = "../models/sentiment_model.pkl"
_model = None


def load_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_sentiment(text: str) -> str:
    """
    Predict sentiment of a given text string.

    Returns:
        'positive' or 'negative'
    """
    model = load_model()
    cleaned = clean_text(text)
    label = model.predict([cleaned])[0]
    return "positive" if label == 1 else "negative"


if __name__ == "__main__":
    samples = [
        "This movie was absolutely fantastic, loved every minute!",
        "Terrible film. Waste of time and money.",
        "It was okay, nothing special but not bad either.",
    ]
    for s in samples:
        print(f"  '{s[:60]}...' => {predict_sentiment(s)}")

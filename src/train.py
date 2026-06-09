"""
Train sentiment classifier and save the pipeline.
"""

import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

from preprocess import load_data, build_vectorizer


DATA_PATH = "../data/reviews.csv"
MODEL_DIR = "../models"
os.makedirs(MODEL_DIR, exist_ok=True)


def train():
    df = load_data(DATA_PATH)
    X = df["clean_review"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = build_vectorizer()

    models = {
        "LogisticRegression": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        "LinearSVC": LinearSVC(C=1.0, max_iter=2000, random_state=42),
    }

    best_name, best_pipe, best_acc = None, None, 0

    for name, model in models.items():
        pipe = Pipeline([("tfidf", vectorizer), ("model", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"\n--- {name} ---")
        print(classification_report(y_test, preds, target_names=["negative", "positive"]))

        if acc > best_acc:
            best_acc = acc
            best_name = name
            best_pipe = pipe

    print(f"\nBest model: {best_name} (Accuracy: {best_acc:.4f})")
    joblib.dump(best_pipe, os.path.join(MODEL_DIR, "sentiment_model.pkl"))
    print("Model saved to models/sentiment_model.pkl")


if __name__ == "__main__":
    train()

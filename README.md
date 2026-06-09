# NLP Sentiment Analysis

![Python](https://img.shields.io/badge/Python-3.10-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange)
![NLTK](https://img.shields.io/badge/NLTK-3.8-yellow)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

## Overview

Sentiment classification on movie reviews (IMDb) using both classical ML (TF-IDF + Logistic Regression) and a fine-tuned transformer approach.

## Results

| Model | Accuracy | F1-Score |
|---|---|---|
| TF-IDF + Logistic Regression | 0.88 | 0.88 |
| TF-IDF + SVM | 0.90 | 0.90 |

## Project Structure

```
nlp-sentiment-analysis/
├── data/
│   └── reviews.csv          # IMDb or custom reviews CSV
├── notebooks/
│   └── sentiment_analysis.ipynb
├── src/
│   ├── preprocess.py        # Text cleaning and vectorization
│   ├── train.py             # Model training
│   └── predict.py           # Inference on new text
├── models/
│   └── sentiment_model.pkl
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

## Train

```bash
python src/train.py
```

## Predict

```python
from src.predict import predict_sentiment
print(predict_sentiment("This movie was absolutely fantastic!"))
# Output: positive
```

## Dataset

Uses the [IMDb Movie Reviews dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews). Place as `data/reviews.csv` with columns `review` and `sentiment`.

## Tech Stack

- Python 3.10
- scikit-learn, NLTK
- Pandas, NumPy
- Joblib

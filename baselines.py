import pandas as pd

from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from prepare import create_split


def majority_baseline(train_df, valid_df):
    majority_label = train_df["label"].value_counts().idxmax()

    predictions = [majority_label] * len(valid_df)

    accuracy = accuracy_score(
        valid_df["label"],
        predictions,
    )

    return accuracy


def tfidf_baseline(train_df, valid_df):
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )

    model.fit(
        train_df["text"],
        train_df["label"],
    )

    predictions = model.predict(
        valid_df["text"]
    )

    accuracy = accuracy_score(
        valid_df["label"],
        predictions,
    )

    return accuracy


if __name__ == "__main__":
    train_df, valid_df, test_df = create_split()

    majority_acc = majority_baseline(
        train_df,
        valid_df,
    )

    tfidf_acc = tfidf_baseline(
        train_df,
        valid_df,
    )

    print("\nMajority Baseline Accuracy:")
    print(round(majority_acc, 4))

    print("\nTF-IDF Baseline Accuracy:")
    print(round(tfidf_acc, 4))
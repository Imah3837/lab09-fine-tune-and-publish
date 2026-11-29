import pandas as pd
import torch

from sklearn.preprocessing import LabelEncoder
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

MODEL_NAME = "distilbert-base-uncased"


def load_model(num_labels):
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
    )

    return tokenizer, model


if __name__ == "__main__":
    labels = [
        "billing",
        "bike_fault",
        "station",
        "account",
    ]

    tokenizer, model = load_model(
        len(labels)
    )

    print(model.config.num_labels)
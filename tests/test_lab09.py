import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parent.parent)
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

from prepare import create_split, sample_train_data
from baselines import majority_baseline, tfidf_baseline
from finetune import TicketDataset


def test_create_split_sizes():
    train_df, valid_df, test_df = create_split()

    assert len(train_df) == 720
    assert len(valid_df) == 240
    assert len(test_df) == 240


def test_split_total_rows():
    train_df, valid_df, test_df = create_split()

    total = (
        len(train_df)
        + len(valid_df)
        + len(test_df)
    )

    assert total == 1200


def test_sample_train_data_50():
    train_df, _, _ = create_split()

    sample = sample_train_data(
        train_df,
        n=50,
        seed=42,
    )

    assert len(sample) == 50


def test_sample_train_data_100():
    train_df, _, _ = create_split()

    sample = sample_train_data(
        train_df,
        n=100,
        seed=42,
    )

    assert len(sample) == 100


def test_tfidf_beats_majority():
    train_df, valid_df, _ = create_split()

    majority_acc = majority_baseline(
        train_df,
        valid_df,
    )

    tfidf_acc = tfidf_baseline(
        train_df,
        valid_df,
    )

    assert tfidf_acc > majority_acc


def test_tokenizer_works():
    tokenizer = AutoTokenizer.from_pretrained(
        "distilbert-base-uncased"
    )

    tokens = tokenizer(
        "The bike has a flat tire"
    )

    assert "input_ids" in tokens


def test_dataset_length():
    tokenizer = AutoTokenizer.from_pretrained(
        "distilbert-base-uncased"
    )

    texts = [
        "billing issue",
        "station issue",
    ]

    labels = [0, 1]

    dataset = TicketDataset(
        texts,
        labels,
        tokenizer,
    )

    assert len(dataset) == 2


def test_model_has_four_labels():
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=4,
    )

    assert model.config.num_labels == 4
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "distilbert-base-uncased"


class TicketDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=128,
        )

        self.labels = labels

    def __getitem__(self, idx):
        item = {
            key: torch.tensor(val[idx])
            for key, val in self.encodings.items()
        }

        item["labels"] = torch.tensor(self.labels[idx])

        return item

    def __len__(self):
        return len(self.labels)


def prepare_data():
    df = pd.read_csv("data/tickets.csv")

    le = LabelEncoder()

    df["label_id"] = le.fit_transform(df["label"])

    train_df, temp_df = train_test_split(
        df,
        test_size=0.4,
        stratify=df["label"],
        random_state=42,
    )

    valid_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        stratify=temp_df["label"],
        random_state=42,
    )

    return train_df, valid_df, test_df, le


def train_head_only():
    train_df, valid_df, _test_df, le = prepare_data()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(le.classes_),
    )

    # Freeze DistilBERT body
    for param in model.distilbert.parameters():
        param.requires_grad = False

    train_dataset = TicketDataset(
        train_df["text"],
        train_df["label_id"].tolist(),
        tokenizer,
    )

    valid_dataset = TicketDataset(
        valid_df["text"],
        valid_df["label_id"].tolist(),
        tokenizer,
    )

    training_args = TrainingArguments(
        output_dir="./results_head",
        num_train_epochs=1,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=20,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
    )

    trainer.train()

    results = trainer.evaluate()

    print("\nHEAD ONLY RESULTS")
    print(results)

    trainer.save_model("./results_head")
    tokenizer.save_pretrained("./results_head")

    print("\nSaved model to results_head/")


def train_full_finetune():
    train_df, valid_df, _test_df, le = prepare_data()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(le.classes_),
    )

    # DO NOT FREEZE ANY LAYERS

    train_dataset = TicketDataset(
        train_df["text"],
        train_df["label_id"].tolist(),
        tokenizer,
    )

    valid_dataset = TicketDataset(
        valid_df["text"],
        valid_df["label_id"].tolist(),
        tokenizer,
    )

    training_args = TrainingArguments(
        output_dir="./results_full",
        num_train_epochs=1,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=20,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
    )

    trainer.train()

    results = trainer.evaluate()

    print("\nFULL FINETUNE RESULTS")
    print(results)

    trainer.save_model("./results_full")
    tokenizer.save_pretrained("./results_full")

    print("\nSaved model to results_full/")


if __name__ == "__main__":
    print("=" * 50)
    print("HEAD ONLY FINE-TUNING")
    print("=" * 50)

    train_head_only()

    print("\n")
    print("=" * 50)
    print("FULL FINE-TUNING")
    print("=" * 50)

    train_full_finetune()
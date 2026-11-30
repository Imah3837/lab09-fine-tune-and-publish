import pandas as pd
from sklearn.model_selection import train_test_split


def create_split(csv_path="data/tickets.csv", seed=42):
    df = pd.read_csv(csv_path)

    train_df, temp_df = train_test_split(
        df,
        test_size=0.40,
        stratify=df["label"],
        random_state=seed,
    )

    valid_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label"],
        random_state=seed,
    )

    return train_df, valid_df, test_df


def sample_train_data(train_df, n, seed=42):
    return train_df.sample(
        n=n,
        random_state=seed,
        replace=False,
    )


if __name__ == "__main__":
    train_df, valid_df, test_df = create_split()

    print("Train:", len(train_df))
    print("Validation:", len(valid_df))
    print("Test:", len(test_df))

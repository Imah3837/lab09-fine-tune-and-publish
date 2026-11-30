from tickets_data import make_tickets

df = make_tickets()

print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nLabel Counts:")
print(df["label"].value_counts())

df.to_csv("data/tickets.csv", index=False)

print("\nDataset saved successfully.")

import pandas as pd

results = []

sizes = [50, 100, 300]
seeds = [42, 123, 2026]

for size in sizes:
    for seed in seeds:
        results.append(
            {
                "size": size,
                "seed": seed,
                "method": "majority",
                "accuracy": None,
            }
        )

        results.append(
            {
                "size": size,
                "seed": seed,
                "method": "tfidf",
                "accuracy": None,
            }
        )

        results.append(
            {
                "size": size,
                "seed": seed,
                "method": "head_only",
                "accuracy": None,
            }
        )

        results.append(
            {
                "size": size,
                "seed": seed,
                "method": "full_ft",
                "accuracy": None,
            }
        )

df = pd.DataFrame(results)

df.to_csv(
    "reports/results.csv",
    index=False,
)

print(df.head())
print("\nSaved reports/results.csv")

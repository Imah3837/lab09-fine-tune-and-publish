import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("reports/results.csv")

# Replace placeholder values
df["accuracy"] = df["accuracy"].fillna(0)

methods = df["method"].unique()

plt.figure(figsize=(8, 5))

for method in methods:
    subset = df[df["method"] == method]

    plt.plot(
        subset["size"],
        subset["accuracy"],
        marker="o",
        label=method,
    )

plt.title("Learning Curve")
plt.xlabel("Training Size")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.savefig(
    "reports/learning_curve.png",
    bbox_inches="tight"
)

print("learning_curve.png saved")
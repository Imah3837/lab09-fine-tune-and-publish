import json

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

import matplotlib.pyplot as plt


# Placeholder example values
y_true = [
    "billing",
    "billing",
    "account",
    "station",
    "bike_fault",
]

y_pred = [
    "billing",
    "account",
    "account",
    "station",
    "bike_fault",
]


accuracy = accuracy_score(y_true, y_pred)

macro_f1 = f1_score(
    y_true,
    y_pred,
    average="macro",
)

results = {
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
}

with open(
    "reports/final.json",
    "w",
) as f:
    json.dump(
        results,
        f,
        indent=4,
    )

cm = confusion_matrix(
    y_true,
    y_pred,
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
)

disp.plot()

plt.savefig(
    "reports/confusion_matrix.png",
    bbox_inches="tight",
)

print(results)
print("\nSaved final.json")
print("Saved confusion_matrix.png")

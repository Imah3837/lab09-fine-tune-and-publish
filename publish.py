from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

MODEL_PATH = "./results_full"
REPO_ID = "imah3837/lab09-ticket-sorter"

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH
)

model.push_to_hub(REPO_ID)
tokenizer.push_to_hub(REPO_ID)

print("Model published")
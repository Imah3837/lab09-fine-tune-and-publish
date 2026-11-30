# AIGC5005 Lab 09: Fine-Tune and Publish

## Overview

This project investigates automatic support ticket classification for Lakeshore Bike Share using both traditional machine learning and transformer-based natural language processing techniques.

The project compares four approaches:

- Majority Label Baseline
- TF-IDF + Logistic Regression
- DistilBERT Head-Only Fine-Tuning
- DistilBERT Full Fine-Tuning

The goal is to determine whether transformer fine-tuning improves ticket classification performance across support categories.

---

## Dataset

The dataset was generated using `tickets_data.py`.

It contains 1,200 synthetic support tickets distributed across four categories:

- billing
- bike_fault
- station
- account

Data was split into:

| Split | Records |
|---------|---------|
| Train | 720 |
| Validation | 240 |
| Test | 240 |

---

## Project Structure

```text
data/
reports/
results_head/
results_full/
space/
tests/

app.py
share.py
publish.py
prepare.py
baselines.py
finetune.py
evaluate.py
run_experiments.py
plot_learning_curve.py
```

---

## Baseline Models

### Majority Baseline

Predicts the most frequent class from the training data.

Accuracy:

```text
0.2875
```

### TF-IDF + Logistic Regression

Uses TF-IDF features with Logistic Regression.

Accuracy:

```text
0.8500
```

---

## Transformer Fine-Tuning

### Head-Only Fine-Tuning

- DistilBERT encoder frozen
- Classification layer trained
- 1 training epoch

Model artifacts saved to:

```text
results_head/
```

### Full Fine-Tuning

- Entire DistilBERT model trainable
- 1 training epoch

Model artifacts saved to:

```text
results_full/
```

---

## Evaluation

Generated evaluation artifacts:

```text
reports/final.json
reports/confusion_matrix.png
reports/learning_curve.png
reports/results.csv
```

Metrics include:

- Accuracy
- Macro F1 Score
- Confusion Matrix

---

## Testing

Automated tests were implemented using PyTest.

Coverage includes:

- Dataset splitting
- Sample generation
- Baseline performance
- Tokenizer functionality
- Dataset construction
- Model configuration

Run tests:

```bash
pytest
```

Expected result:

```text
8 passed
```

---

## Hugging Face Model

Published model:

https://huggingface.co/imah3837/lab09-ticket-sorter

Files include:

- config.json
- model.safetensors
- tokenizer.json
- tokenizer_config.json

---

## Hugging Face Space

Interactive Gradio application:

(Add your Space URL here after deployment)

---

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

Development dependencies:

```bash
pip install -r requirements-dev.txt
```

---

## Author

**Endurance Imah Ahuean**

AIGC5005 - Applied Generative AI
Humber Polytechnic
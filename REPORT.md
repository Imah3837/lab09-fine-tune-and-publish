# Lab 09 Report

## Objective

The objective of this lab was to build and evaluate text-classification models for support ticket routing using both traditional machine learning and transformer-based approaches.

## Dataset Description

The dataset contains support tickets from four categories:

- billing
- bike_fault
- station
- account

Data was generated using the provided tickets_data.py script.

A separate file containing 40 manually written messages was also created for independent evaluation.

## Experimental Setup

The dataset was divided using a 60/20/20 train-validation-test split.

Models evaluated:

1. Majority-label baseline
2. TF-IDF + Logistic Regression
3. DistilBERT Head-Only Fine-Tuning
4. DistilBERT Full Fine-Tuning

## Baseline Results

Majority-label baseline accuracy:

0.2875

TF-IDF baseline accuracy:

0.85

## DistilBERT Results

Head-only fine-tuning completed successfully using DistilBERT.

Full fine-tuning completed successfully and produced a lower validation loss than the head-only model.

## Learning Curve Analysis

Learning curve results are provided in learning_curve.png.

The graph illustrates model performance as training size increases.

## Test Set Evaluation

Evaluation results are stored in final.json.

Accuracy and Macro-F1 were calculated.

## Own Messages Evaluation

Forty custom support tickets were written and categorized across the four supported classes.

These messages were reserved for independent model evaluation.

## Limitations

The dataset is synthetic and may not fully represent real-world customer support requests.

## Conclusion

DistilBERT demonstrated stronger performance than traditional baselines and provides an effective approach for support ticket classification.
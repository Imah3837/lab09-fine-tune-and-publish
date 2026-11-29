# AIGC5005 Lab 09

## Overview

This project investigates support ticket classification for Lakeshore Bike Share using machine learning and transformer-based natural language processing models.

The project compares:

- Majority-label baseline
- TF-IDF + Logistic Regression
- DistilBERT Head-Only Fine-Tuning
- DistilBERT Full Fine-Tuning

## Dataset

The dataset was generated using tickets_data.py and contains support tickets classified into:

- billing
- bike_fault
- station
- account

A total of 1,200 generated tickets were used for experimentation.

## Project Structure

data/
reports/
tests/
space/

## Results

Baseline Results:

- Majority Baseline Accuracy: 0.2875
- TF-IDF Baseline Accuracy: 0.85

DistilBERT models were evaluated using validation and test datasets.

## Author

Endurance Imah Ahuean
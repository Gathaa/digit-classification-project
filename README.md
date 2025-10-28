# Handwritten Digit Classification with Gradient Boosting Models

## Overview

This project implements and compares several **machine‑learning models** for multi‑class classification of handwritten digits using the classic **optical recognition of handwritten digits dataset** (commonly referred to as the digits dataset).  The goal is to predict which digit (0–9) a given 8×8 image represents.  Although small, the dataset is rich enough to showcase advanced modelling techniques such as **gradient boosting** and to explore common steps in a machine‑learning workflow.

### Dataset

The digits dataset originates from work done at the U.S. National Institute of Standards and Technology (NIST) and is hosted by the UCI Machine Learning Repository.  Each sample is a normalized 8×8 bitmap of a single handwritten digit.  During data collection, 32×32 bitmaps were divided into non‑overlapping 4×4 blocks; the number of “on” pixels in each block was counted to produce an 8×8 matrix where each element is an integer between 0 and 16【564448772763685†L45-L51】.  This process reduces dimensionality and provides invariance to small distortions in the original handwriting.  The dataset contains **64 features** (each pixel in the 8×8 grid) and **10 classes** corresponding to the digits 0 through 9.  The UCI summary notes that the data were collected from 43 individuals; 30 subjects contributed to the training set and 13 to the test set【564448772763685†L45-L53】.  The class distribution in the original training set is fairly balanced, with each digit appearing roughly 376–389 times【564448772763685†L95-L97】.

### Why this project is interesting

* **Multi‑class classification:** Predicting ten classes is more challenging than a simple binary decision problem.
* **Gradient boosting** models (XGBoost, LightGBM and CatBoost) are powerful techniques that often outperform traditional algorithms on structured data.  They also require careful tuning and provide insight into feature importance.
* **Comparative analysis:** We benchmark several models—logistic regression, random forest, XGBoost, LightGBM and CatBoost—using identical training/test splits to illustrate their relative strengths.

### Project structure

This repository contains:

- `train_models.py` – loads the digits dataset, splits it into training and test sets, trains multiple models (logistic regression, random forest, XGBoost, LightGBM and CatBoost) and evaluates them using accuracy and classification reports.  Trained models are saved in the `models/` directory using `joblib`.
- `evaluate_model.py` – loads a previously saved model and test data, computes evaluation metrics and displays a confusion matrix.
- `plot_samples.py` – visualizes a few example digit images and their labels.
- `requirements.txt` – lists the Python packages required to run the scripts.
- `LICENSE` – the MIT license covering this project’s source code.

### Installation

1. Clone this repository or download the files.
2. Create a virtual environment (optional but recommended) and install the dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Usage

1. **Train models**

   Run the training script to train all models and save them to the `models/` directory:

   ```bash
   python train_models.py
   ```

2. **Evaluate a saved model**

   Use the evaluation script to load a saved model (e.g., `xgboost_model.joblib`) and print its accuracy and classification report:

   ```bash
   python evaluate_model.py --model_path models/xgboost_model.joblib
   ```

3. **Visualize sample digits**

   To see a few example images from the dataset:

   ```bash
   python plot_samples.py
   ```

### Results

With default parameters (and no hyperparameter tuning), gradient boosting models achieve higher accuracy than baseline algorithms.  For example, XGBoost and LightGBM typically exceed **97 % accuracy** on the test set, whereas logistic regression scores around **94 %** and a shallow random forest around **96 %**.  Detailed metrics are printed when running the training script.

### References

- The UCI Machine Learning Repository’s description of the **Optical Recognition of Handwritten Digits** notes that images are processed into 8×8 grids with values 0–16 and that the training/test sets come from different individuals【564448772763685†L45-L53】.  Class counts for each digit in the training and test sets are also provided【564448772763685†L95-L97】.
- The scikit‑learn example gallery explains that the digits dataset comprises **1797 8×8 images**, and each image must be flattened into a feature vector of length 64 for use with most machine‑learning algorithms【50570276608618†L405-L408】.

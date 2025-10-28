"""
train_models.py
================

This script loads the digits dataset, splits it into training and test sets, trains
several classifiers (logistic regression, random forest, XGBoost, LightGBM and
CatBoost) and evaluates their performance.  Trained models are saved under
the `models/` directory using joblib.

Usage::

    python train_models.py

Dependencies are listed in `requirements.txt`.  See the README for details.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier


def load_data() -> Tuple[np.ndarray, np.ndarray]:
    """Load the digits dataset and return features and targets.

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
        Flattened pixel values for each image.
    y : ndarray of shape (n_samples,)
        Target digit labels (0–9).
    """
    digits = load_digits()
    X = digits.data  # already flattened (n_samples, 64)
    y = digits.target
    return X, y


def train_and_evaluate(model, name: str, X_train: np.ndarray, X_test: np.ndarray,
                       y_train: np.ndarray, y_test: np.ndarray) -> None:
    """Train a model, evaluate it on the test set and save it to disk.

    Parameters
    ----------
    model : object
        Estimator implementing the scikit‑learn API with fit/predict.
    name : str
        A short identifier used for printing results and naming the saved model file.
    X_train, X_test, y_train, y_test : arrays
        Training and test data.
    """
    print(f"\nTraining {name} …")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {acc * 100:.2f}%")
    print(classification_report(y_test, y_pred, digits=3))

    # Ensure output directory exists inside the project directory (alongside this script)
    models_dir = Path(__file__).resolve().parent / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{name}_model.joblib"
    joblib.dump(model, model_path)
    print(f"Saved {name} model to {model_path}")


def main() -> None:
    # Load data
    X, y = load_data()
    # Stratified split to preserve class distribution
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 1. Logistic Regression (with scaling)
    lr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=1000, multi_class='multinomial', solver='lbfgs'))
    ])
    train_and_evaluate(lr_pipeline, 'logistic_regression', X_train, X_test, y_train, y_test)

    # 2. Random Forest
    rf = RandomForestClassifier(n_estimators=300, max_depth=None, random_state=42, n_jobs=-1)
    train_and_evaluate(rf, 'random_forest', X_train, X_test, y_train, y_test)

    # 3. XGBoost
    xgb_model = xgb.XGBClassifier(
        objective='multi:softprob',
        eval_metric='mlogloss',
        num_class=10,
        n_estimators=300,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    train_and_evaluate(xgb_model, 'xgboost', X_train, X_test, y_train, y_test)

    # 4. LightGBM
    lgb_model = lgb.LGBMClassifier(
        objective='multiclass',
        num_class=10,
        n_estimators=300,
        learning_rate=0.1,
        random_state=42
    )
    train_and_evaluate(lgb_model, 'lightgbm', X_train, X_test, y_train, y_test)

    # 5. CatBoost
    cat_model = CatBoostClassifier(
        loss_function='MultiClass',
        iterations=300,
        learning_rate=0.1,
        depth=6,
        random_state=42,
        verbose=False
    )
    # CatBoost can work without scaling
    train_and_evaluate(cat_model, 'catboost', X_train, X_test, y_train, y_test)


if __name__ == '__main__':
    main()

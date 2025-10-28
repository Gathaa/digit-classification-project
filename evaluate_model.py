"""
evaluate_model.py
=================

Load a saved model from the `models/` directory, evaluate it on a fresh test set
and display its performance metrics.  The test set is created using the same
stratified split as in the training script (20 % of the data with random_state=42)
to ensure comparability.  A confusion matrix is also plotted to visualise how
the model performs across the ten digit classes.

Usage::

    python evaluate_model.py --model_path models/xgboost_model.joblib

"""

from __future__ import annotations

import argparse
import pathlib
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_test_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load the digits dataset and perform a stratified train/test split.

    Returns
    -------
    X_train, X_test, y_train, y_test : arrays
        The same split used during training.  Scaling is not applied here; if
        the loaded model incorporates scaling (e.g., via a pipeline), it will
        handle feature transformation internally.
    """
    X, y = load_digits(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


def main(model_path: pathlib.Path) -> None:
    if not model_path.exists():
        sys.exit(f"Model file not found: {model_path}")
    # Load test data
    _, X_test, _, y_test = load_test_data()
    # Load the saved model
    model = joblib.load(model_path)
    # If the model is not a pipeline and expects scaled input, attempt to scale.
    try:
        y_pred = model.predict(X_test)
    except Exception:
        # Fall back to standard scaling
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_test)
        y_pred = model.predict(X_scaled)

    acc = accuracy_score(y_test, y_pred)
    print(f"\nEvaluating model: {model_path.name}")
    print(f"Accuracy: {acc * 100:.2f}%\n")
    print("Classification report:\n")
    print(classification_report(y_test, y_pred, digits=3))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=list(range(10)), yticklabels=list(range(10)))
    plt.title(f'Confusion Matrix for {model_path.stem}')
    plt.xlabel('Predicted label')
    plt.ylabel('True label')
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate a saved digit classifier')
    parser.add_argument('--model_path', type=pathlib.Path, required=True,
                        help='Path to the saved model (.joblib file)')
    args = parser.parse_args()
    main(args.model_path)

"""
Predictive maintenance model for manufacturing sensor data.

Dataset: 100,000 synthetic sensor readings with 0.5% failure rate (highly imbalanced).
Goal: detect machine failures before they happen.

Approach:
- Generate imbalanced dataset using sklearn
- Build a pipeline with scaling and model training
- Handle class imbalance using SMOTE
- Train two models: Logistic Regression and Random Forest
- Save both models for evaluation
"""

import os
import pickle
import warnings

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


# ── Config ────────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SAMPLES = 100_000
FAILURE_RATE = 0.005  # 0.5% failure rate


def generate_dataset():
    """
    Generate a synthetic imbalanced sensor dataset.
    weights=[0.995, 0.005] gives us ~500 failure cases out of 100k samples.
    """
    print("Generating dataset...")

    X, y = make_classification(
        n_samples=N_SAMPLES,
        n_features=20,
        n_informative=10,
        n_redundant=5,
        weights=[1 - FAILURE_RATE, FAILURE_RATE],
        flip_y=0.01,
        random_state=RANDOM_STATE,
    )

    print(f"Dataset shape: {X.shape}")
    print(f"Class distribution: {np.bincount(y)} (normal, failure)")
    print(f"Failure rate: {y.mean() * 100:.2f}%")

    return X, y


def build_pipeline(model):
    """
    Build an imbalanced-learn pipeline with:
    - StandardScaler for feature scaling
    - SMOTE for oversampling the minority class
    - A classifier

    Using imblearn Pipeline instead of sklearn Pipeline so SMOTE
    only runs during fit (not during predict/transform).
    """
    return ImbPipeline(steps=[
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("model", model),
    ])


def train_models(X_train, y_train):
    """Train Logistic Regression and Random Forest with SMOTE pipeline."""

    models = {
        "logistic_regression": build_pipeline(
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=RANDOM_STATE,
            )
        ),
        "random_forest": build_pipeline(
            RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        ),
    }

    trained = {}
    for name, pipeline in models.items():
        print(f"\nTraining {name}...")
        pipeline.fit(X_train, y_train)
        trained[name] = pipeline
        print(f"{name} trained successfully")

    return trained


def save_models(models, X_test, y_test):
    """Save trained models and test data for evaluation."""
    os.makedirs("artifacts", exist_ok=True)

    for name, model in models.items():
        path = f"artifacts/{name}.pkl"
        with open(path, "wb") as f:
            pickle.dump(model, f)
        print(f"Saved: {path}")

    # save test data for evaluate.py
    with open("artifacts/test_data.pkl", "wb") as f:
        pickle.dump({"X_test": X_test, "y_test": y_test}, f)
    print("Saved: artifacts/test_data.pkl")


def main():
    # generate dataset
    X, y = generate_dataset()

    # train/test split — stratify to maintain class ratio in both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"\nTrain size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

    # train both models
    models = train_models(X_train, y_train)

    # save models + test data
    save_models(models, X_test, y_test)

    print("\nAll models trained and saved to artifacts/")
    print("Run evaluate.py to see metrics and threshold analysis.")


if __name__ == "__main__":
    main()
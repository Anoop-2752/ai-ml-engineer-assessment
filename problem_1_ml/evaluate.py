"""
Model evaluation for the predictive maintenance pipeline.

We use PR-AUC and F2 score instead of accuracy because:
- Accuracy is misleading on imbalanced data (99.5% accuracy by predicting all normal)
- PR-AUC focuses on the minority class performance
- F2 score weights recall higher than precision — important when missing a
  failure (false negative) is far more costly than a false alarm (false positive)

Also includes threshold tuning for the business cost scenario where:
- Cost of False Negative (missing failure) = 100x
- Cost of False Positive (unnecessary check) = 1x
"""

import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    fbeta_score,
    precision_recall_curve,
    roc_auc_score,
)

warnings.filterwarnings("ignore")

FN_COST = 100  # cost of missing a failure
FP_COST = 1    # cost of unnecessary maintenance check


def load_artifacts():
    """Load saved models and test data."""
    models = {}
    for name in ["logistic_regression", "random_forest"]:
        with open(f"artifacts/{name}.pkl", "rb") as f:
            models[name] = pickle.load(f)

    with open("artifacts/test_data.pkl", "rb") as f:
        data = pickle.load(f)

    return models, data["X_test"], data["y_test"]


def evaluate_model(name, model, X_test, y_test):
    """Run full evaluation on a trained model."""
    print(f"\n{'='*50}")
    print(f"Model: {name.replace('_', ' ').title()}")
    print(f"{'='*50}")

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    pr_auc = average_precision_score(y_test, y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)
    f2 = fbeta_score(y_test, y_pred, beta=2)

    print(f"PR-AUC  : {pr_auc:.4f}")
    print(f"ROC-AUC : {roc_auc:.4f}")
    print(f"F2 Score: {f2:.4f}")
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")

    return y_proba, pr_auc


def tune_threshold(name, model, X_test, y_test):
    """
    Find the optimal decision threshold based on business costs.

    When FN cost = 100x FP cost, we want to minimize:
        total_cost = (fn_count * FN_COST) + (fp_count * FP_COST)

    We sweep across all thresholds from the precision-recall curve
    and pick the one with the lowest total business cost.
    """
    print(f"\n--- Threshold Tuning: {name.replace('_', ' ').title()} ---")

    y_proba = model.predict_proba(X_test)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)

    best_threshold = 0.5
    best_cost = float("inf")

    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)

        fn = np.sum((y_pred == 0) & (y_test == 1))
        fp = np.sum((y_pred == 1) & (y_test == 0))

        total_cost = (fn * FN_COST) + (fp * FP_COST)

        if total_cost < best_cost:
            best_cost = total_cost
            best_threshold = threshold

    # apply best threshold and report
    y_pred_tuned = (y_proba >= best_threshold).astype(int)
    fn_count = np.sum((y_pred_tuned == 0) & (y_test == 1))
    fp_count = np.sum((y_pred_tuned == 1) & (y_test == 0))

    print(f"Optimal threshold  : {best_threshold:.4f}")
    print(f"False Negatives    : {fn_count}")
    print(f"False Positives    : {fp_count}")
    print(f"Total Business Cost: {best_cost}")

    return best_threshold


def plot_pr_curves(results, y_test):
    """Plot precision-recall curves for both models."""
    plt.figure(figsize=(8, 6))

    for name, (y_proba, pr_auc) in results.items():
        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        label = f"{name.replace('_', ' ').title()} (PR-AUC = {pr_auc:.3f})"
        plt.plot(recall, precision, label=label)

    # baseline = random classifier performance at this failure rate
    baseline = y_test.mean()
    plt.axhline(y=baseline, color="gray", linestyle="--", label=f"Baseline ({baseline:.3f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves — Predictive Maintenance")
    plt.legend()
    plt.tight_layout()
    plt.savefig("artifacts/pr_curves.png", dpi=150)
    print("\nSaved: artifacts/pr_curves.png")
    plt.show()


def main():
    models, X_test, y_test = load_artifacts()

    results = {}
    for name, model in models.items():
        y_proba, pr_auc = evaluate_model(name, model, X_test, y_test)
        results[name] = (y_proba, pr_auc)

    print(f"\n{'='*50}")
    print("Business Cost Threshold Tuning")
    print(f"FN cost = {FN_COST}x | FP cost = {FP_COST}x")
    print(f"{'='*50}")

    for name, model in models.items():
        tune_threshold(name, model, X_test, y_test)

    plot_pr_curves(results, y_test)


if __name__ == "__main__":
    main()
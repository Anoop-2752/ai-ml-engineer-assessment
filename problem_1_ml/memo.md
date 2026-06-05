# Technical Memo — Predictive Maintenance Model

## Metric Selection: Why PR-AUC over ROC-AUC

With only 0.5% of samples being actual failures, ROC-AUC gives an
overly optimistic picture. It considers True Negatives heavily, and
since we have ~99,500 normal readings, a model can score high ROC-AUC
while still missing most failures.

PR-AUC only looks at the positive class (failures). It measures how
well the model balances catching real failures (recall) vs. not raising
too many false alarms (precision). On highly imbalanced datasets, this
is a much more honest metric.

We also use F2 score alongside PR-AUC because it weights recall twice
as much as precision — which makes sense here since missing a failure
is far worse than a false alarm.

## Threshold Adjustment for Business Costs

When the cost of a False Negative (missing a failure) is 100x higher
than a False Positive (unnecessary maintenance check), the default 0.5
threshold is not appropriate.

We sweep all thresholds from the precision-recall curve and pick the
one that minimizes total business cost:

    FN_COST = 100
    FP_COST = 1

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

This typically pushes the threshold lower (e.g. 0.2–0.3), making the
model more sensitive — it will raise more false alarms but will rarely
miss an actual failure, which is the right tradeoff for this use case.
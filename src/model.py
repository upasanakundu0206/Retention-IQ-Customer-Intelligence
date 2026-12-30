
"""
Part C: Churn modelling

Compare:
1. Recency-based baseline
2. Regularized Logistic Regression

Uses chronological validation and out-of-time testing.

Run from project root:
python src/model.py
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


# Features available before each prediction cutoff.
FEATURES = [
    "recency_days",
    "tenure_days",
    "frequency",
    "gross_365",
    "net_365",
    "cancel_365",
    "spend_90"
]

BINS = [0, 30, 60, 90, 180, 270, np.inf]

# Candidate regularization strengths.
C_VALUES = [0.01, 0.1, 1.0, 10.0]

# Fixed value for the earliest test window,
# where no separate validation window exists.
DEFAULT_C = 1.0


def signed_log(x):
    """Reduce the effect of highly skewed numerical features."""
    return np.sign(x) * np.log1p(np.abs(x))


def fit_logistic(train, c):
    """Train regularized Logistic Regression."""

    model = make_pipeline(
        FunctionTransformer(signed_log),
        StandardScaler(),
        LogisticRegression(
            C=c,
            max_iter=1000,
            random_state=42
        )
    )

    return model.fit(
        train[FEATURES],
        train["churn"]
    )


def recency_rule(train, test):
    """
    Baseline model:
    Estimate churn probability using historical
    churn rates for different recency groups.
    """

    rates = train.groupby(
        pd.cut(
            train["recency_days"],
            BINS,
            include_lowest=True
        ),
        observed=False
    )["churn"].mean()

    bands = pd.cut(
        test["recency_days"],
        BINS,
        include_lowest=True
    )

    predictions = bands.map(rates)

    # Handle a recency group not present in training.
    predictions = predictions.fillna(train["churn"].mean())

    return predictions.to_numpy(dtype=float)


def select_best_c(s, test_cutoff):
    """
    Select C using only an earlier chronological
    validation window.

    The current test window is never used for
    hyperparameter selection.
    """

    previous_cuts = sorted(
        s.loc[s["cutoff"] < test_cutoff, "cutoff"].unique()
    )

    # No separate validation window is available
    # for the earliest test cutoff.
    if len(previous_cuts) < 2:
        print(
            f"No separate validation window for {test_cutoff.date()}."
        )
        print(f"Using predefined C = {DEFAULT_C}")

        return DEFAULT_C

    validation_cutoff = previous_cuts[-1]

    train = s[s["cutoff"] < validation_cutoff]
    valid = s[s["cutoff"] == validation_cutoff]

    if train.empty or valid.empty:
        raise ValueError("Training or validation data is empty.")

    if train["churn"].nunique() < 2:
        raise ValueError("Training data must contain both churn classes.")

    if valid["churn"].nunique() < 2:
        raise ValueError("Validation data must contain both churn classes.")

    results = {}

    for c in C_VALUES:

        model = fit_logistic(train, c)

        probabilities = model.predict_proba(
            valid[FEATURES]
        )[:, 1]

        score = brier_score_loss(
            valid["churn"],
            probabilities
        )

        results[c] = score

    best_c = min(results, key=results.get)

    print("\nHyperparameter validation")
    print("Validation cutoff:", validation_cutoff.date())

    for c, score in results.items():
        print(f"C = {c}: Brier score = {score:.4f}")

    print("Selected C:", best_c)

    return best_c


def calculate_scores(y, rank, probabilities):
    """Calculate classification and probability metrics."""

    return {
        "pr_auc": average_precision_score(y, rank),
        "roc_auc": roc_auc_score(y, rank),
        "brier": brier_score_loss(y, probabilities),
        "actual_churn": y.mean(),
        "predicted_churn": probabilities.mean()
    }


def main():

    print("\nLoading customer snapshots...")

    s = pd.read_csv(
        "data/processed/snapshots.csv",
        parse_dates=["cutoff"]
    )

    s = s.sort_values("cutoff").reset_index(drop=True)

    # Check required columns.
    required = FEATURES + ["churn", "cutoff", "CustomerID"]

    for col in required:
        if col not in s.columns:
            raise ValueError(f"Missing column: {col}")

    if s[required].isna().any().any():
        raise ValueError(
            "Missing values found in model features or labels."
        )

    if not s["churn"].isin([0, 1]).all():
        raise ValueError("Churn labels must be 0 or 1.")

    cuts = sorted(s["cutoff"].unique())

    if len(cuts) < 3:
        raise ValueError(
            "At least three chronological cutoffs are required."
        )

    print("Available cutoffs:")

    for cut in cuts:
        print(pd.Timestamp(cut).date())

    rows = []
    final_test = None

    # Each test cutoff uses only earlier data.
    for cut in cuts[1:]:

        cut = pd.Timestamp(cut)

        print("\n" + "=" * 55)
        print("TEST CUTOFF:", cut.date())
        print("=" * 55)

        train = s[s["cutoff"] < cut]
        test = s[s["cutoff"] == cut].copy()

        if train.empty or test.empty:
            raise ValueError("Empty training or test window.")

        if train["churn"].nunique() < 2:
            raise ValueError("Training data must contain both classes.")

        if test["churn"].nunique() < 2:
            raise ValueError("Test data must contain both classes.")

        print("Training rows:", len(train))
        print("Testing rows:", len(test))

        # Select C using a previous validation window.
        best_c = select_best_c(s, cut)

        # Train using all information available before test cutoff.
        model = fit_logistic(train, best_c)

        # Predict churn probability.
        p_model = model.predict_proba(
            test[FEATURES]
        )[:, 1]

        # Calculate baseline probability.
        p_rule = recency_rule(train, test)

        y = test["churn"]

        # Evaluate both approaches.
        methods = [
            ("recency_rule", test["recency_days"], p_rule),
            ("logistic", p_model, p_model)
        ]

        for name, rank, probabilities in methods:

            metric = calculate_scores(
                y,
                rank,
                probabilities
            )

            rows.append({
                "test_cutoff": cut.date(),
                "method": name,
                "selected_C": best_c if name == "logistic" else np.nan,
                **metric
            })

        # Preserve final chronological test predictions.
        test["p_churn"] = p_model
        test["p_rule"] = p_rule

        final_test = test.copy()

    # Save final test predictions.
    final_test.to_csv(
        "reports/test_predictions.csv",
        index=False
    )

    # Save model evaluation results.
    result = pd.DataFrame(rows)

    result.to_csv(
        "reports/model_scores.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL MODEL EVALUATION")
    print("=" * 65)

    print(result.round(4).to_string(index=False))

    print("\nFinal test cutoff:",
          final_test["cutoff"].iloc[0].date())

    # Create reliability diagram for final test window.
    plt.figure(figsize=(7, 6))

    plt.plot(
        [0, 1],
        [0, 1],
        "k--",
        label="Perfect calibration"
    )

    for label, col in [
        ("Recency baseline", "p_rule"),
        ("Logistic regression", "p_churn")
    ]:

        actual, predicted = calibration_curve(
            final_test["churn"],
            final_test[col],
            n_bins=10,
            strategy="quantile"
        )

        plt.plot(
            predicted,
            actual,
            marker="o",
            label=label
        )

    plt.xlabel("Predicted chance of churn")
    plt.ylabel("Actual churn rate")
    plt.title("Reliability Diagram - Final Test Window")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        "reports/reliability.png",
        dpi=150
    )

    plt.close()

    print("\nFiles generated successfully:")
    print("1. reports/model_scores.csv")
    print("2. reports/test_predictions.csv")
    print("3. reports/reliability.png")


if __name__ == "__main__":
    main()


"""Part D: Customer Retention Policy Evaluation"""

import os
import pandas as pd

print("\nUPDATED POLICY.PY IS RUNNING")
print("Current project directory:", os.getcwd())

DEFAULTS = {
    "budget": 5000,
    "cost": 15.0,
    "margin": 0.30,
    "save_rate": 0.25
}


def validate_data(df):

    required_columns = [
        "CustomerID",
        "p_churn",
        "spend_90",
        "recency_days",
        "churn"
    ]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    if df.empty:
        raise ValueError("Dataset is empty.")

    df = df.copy()

    numeric_columns = [
        "p_churn",
        "spend_90",
        "recency_days",
        "churn"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[numeric_columns].isna().any().any():
        raise ValueError("Invalid or missing numeric values.")

    if df["CustomerID"].isna().any():
        raise ValueError("Missing CustomerID found.")

    if df["CustomerID"].duplicated().any():
        raise ValueError("Duplicate CustomerID found.")

    if not df["p_churn"].between(0, 1).all():
        raise ValueError("p_churn must be between 0 and 1.")

    if (df["spend_90"] < 0).any():
        raise ValueError("Negative spending found.")

    if (df["recency_days"] < 0).any():
        raise ValueError("Negative recency found.")

    if not df["churn"].isin([0, 1]).all():
        raise ValueError("Churn must be 0 or 1.")

    return df


def expected_value(df, cost, margin, save_rate):

    return (
        df["p_churn"]
        * save_rate
        * margin
        * df["spend_90"]
        - cost
    )


def select(df, policy, budget, cost, margin, save_rate):

    n = int(budget // cost)

    d = df.copy()

    d["ev"] = expected_value(
        d, cost, margin, save_rate
    )

    d["_customer_sort"] = d["CustomerID"].astype(str)

    if policy == "A":

        # Policy A: Highest recency first.
        d = d.sort_values(
            ["recency_days", "_customer_sort"],
            ascending=[False, True]
        )

    elif policy == "B":

        # Policy B: Highest predicted churn probability first.
        d = d.sort_values(
            ["p_churn", "_customer_sort"],
            ascending=[False, True]
        )

    elif policy == "C":

        # Policy C: Highest positive expected value first.
        d = d[d["ev"] > 0]

        d = d.sort_values(
            ["ev", "_customer_sort"],
            ascending=[False, True]
        )

    else:
        raise ValueError("Invalid policy.")

    return d.head(n).drop(columns=["_customer_sort"])


def evaluate(df, budget, cost, margin, save_rate):

    rows = []

    policies = [
        ("A", "Heuristic"),
        ("B", "Churn-only"),
        ("C", "Expected value")
    ]

    for key, name in policies:

        print("\nDEBUG: Evaluating policy", key)

        # Select customers.
        t = select(
            df, key, budget, cost, margin, save_rate
        )

        # Retention cost.
        spent = len(t) * cost

        # Simulated saved value.
        saved = (
            t["churn"]
            * save_rate
            * margin
            * t["spend_90"]
        ).sum()

        # Net profit and ROI.
        net_profit = saved - spent

        roi = net_profit / spent if spent > 0 else 0.0

        # Diagnostic information.
        print("-" * 50)
        print(f"Policy: {key}. {name}")
        print("Customers targeted:", len(t))
        print("Actual churners:", int(t["churn"].sum()))
        print(
            "Total last-90-day spend:",
            round(t["spend_90"].sum(), 2)
        )
        print("Simulated saved value:", round(saved, 2))
        print("Retention cost:", round(spent, 2))
        print("Net profit:", round(net_profit, 2))
        print("ROI:", round(roi, 4))
        print("-" * 50)

        rows.append({
            "policy": f"{key}. {name}",
            "targeted": len(t),
            "true_churners": int(t["churn"].sum()),
            "spent": spent,
            "net_profit": net_profit,
            "roi": roi
        })

    return pd.DataFrame(rows)


def main():

    print("\nLoading test predictions...")

    df = pd.read_csv("reports/test_predictions.csv")

    print("Dataset loaded successfully.")
    print("Number of customers:", len(df))

    df = validate_data(df)

    print("Data validation successful.")

    result = evaluate(df, **DEFAULTS)

    print("\n" + "=" * 65)
    print("FINAL POLICY COMPARISON")
    print("=" * 65)

    print(result.round(2).to_string(index=False))

    result.to_csv(
        "reports/policy_results.csv",
        index=False
    )

    print("\nResults saved to: reports/policy_results.csv")


if __name__ == "__main__":
    main()

"""Part B: time-ordered snapshots with no future information.

Run from the project root:  python src/backtest.py
"""
import pandas as pd

HORIZON = pd.Timedelta(days=90)
LOOKBACK = pd.Timedelta(days=365)
CUTOFFS = pd.to_datetime(["2010-12-14", "2011-03-14", "2011-06-12", "2011-09-10"])


def features(tx, cutoff):
    """One row per active customer, using only rows dated before the cutoff."""
    past = tx[tx["InvoiceDate"] < cutoff]
    year = past[past["InvoiceDate"] >= cutoff - LOOKBACK]
    sales = year[~year["IsCancel"]]

    f = sales.groupby("CustomerID").agg(
        first=("InvoiceDate", "min"), last=("InvoiceDate", "max"),
        frequency=("Invoice", "nunique"), gross_365=("Revenue", "sum"))
    f["recency_days"] = (cutoff - f.pop("last")).dt.days
    f["tenure_days"] = (cutoff - f.pop("first")).dt.days
    f["net_365"] = year.groupby("CustomerID")["Revenue"].sum()
    f["cancel_365"] = -year[year["IsCancel"]].groupby("CustomerID")["Revenue"].sum()
    recent = past[past["InvoiceDate"] >= cutoff - HORIZON]
    f["spend_90"] = recent.groupby("CustomerID")["Revenue"].sum().clip(lower=0)
    return f.fillna({"cancel_365": 0, "spend_90": 0})


def snapshot(tx, cutoff):
    """Features from before the cutoff, label from the 90 days after it."""
    end = cutoff + HORIZON
    assert tx["InvoiceDate"].max() >= end, "outcome window is incomplete"
    f = features(tx, cutoff)
    future = tx[(tx["InvoiceDate"] >= cutoff) & (tx["InvoiceDate"] < end)
                & ~tx["IsCancel"]]
    f["churn"] = (~f.index.isin(future["CustomerID"])).astype(int)
    f["cutoff"] = cutoff
    return f.reset_index()


def main():
    tx = pd.read_csv("data/processed/transactions_clean.csv",
                     dtype={"Invoice": str, "StockCode": str},
                     parse_dates=["InvoiceDate"])
    snaps = pd.concat([snapshot(tx, c) for c in CUTOFFS], ignore_index=True)
    snaps.to_csv("data/processed/snapshots.csv", index=False)

    snaps["group"] = (snaps["frequency"] > 1).map({True: "repeat", False: "one_order"})
    summary = snaps.groupby(["cutoff", "group"])["churn"].agg(
        customers="size", churn_rate="mean").round(3)
    summary.to_csv("reports/backtest_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
    
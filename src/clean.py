"""Part A: clean Online Retail II, reconcile totals, build the customer table.

Run from the project root:  python src/clean.py
"""
from pathlib import Path

import pandas as pd

RAW = Path("data/raw/online_retail_II.csv")
OUT = Path("data/processed")
REPORTS = Path("reports")

# Codes that are fees, adjustments, vouchers or tests rather than merchandise.
NON_PRODUCT = {"POST", "DOT", "M", "C2", "C3", "D", "S", "B", "BANK CHARGES",
               "ADJUST", "ADJUST2", "AMAZONFEE", "CRUK", "GIFT", "TEST001", "TEST002"}
WHOLESALE_QUANTILE = 0.99


def load() -> pd.DataFrame:
    df = pd.read_csv(RAW, dtype={"Invoice": str, "StockCode": str},
                     parse_dates=["InvoiceDate"])
    df = df.rename(columns={"Customer ID": "CustomerID"})
    df["Revenue"] = df["Quantity"] * df["Price"]
    return df


def clean(df: pd.DataFrame):
    """Apply removals in a fixed order, so each row is counted under one reason."""
    log = [("raw input", len(df), df["Revenue"].sum())]

    def drop(data, mask, reason):
        log.append((reason, -int(mask.sum()), -data.loc[mask, "Revenue"].sum()))
        return data[~mask]

    df = drop(df, df.duplicated(), "exact duplicate row")
    code = df["StockCode"].str.strip().str.upper()
    df = drop(df, code.isin(NON_PRODUCT) | code.str.startswith("GIFT_"),
              "non-product code")
    df = drop(df, df["Price"] <= 0, "zero or negative price")
    df = drop(df, df["CustomerID"].isna(), "missing Customer ID")

    df = df.copy()
    df["CustomerID"] = df["CustomerID"].astype(int)
    # Cancellations are KEPT, with their own dates. The backtest must only see
    # those dated before each cutoff.
    df["IsCancel"] = df["Invoice"].str.startswith("C") | (df["Quantity"] < 0)

    log.append(("clean output", len(df), df["Revenue"].sum()))
    report = pd.DataFrame(log, columns=["step", "rows", "revenue"])

    # Reconciliation: input minus removals must equal output.
    body, final = report.iloc[:-1], report.iloc[-1]
    assert body["rows"].sum() == final["rows"], "row counts do not reconcile"
    assert abs(body["revenue"].sum() - final["revenue"]) < 0.01, "revenue does not reconcile"
    return df, report


def customer_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per customer over the full history. Descriptive only:
    NOT for model features, because it sees the whole timeline."""
    df = df.sort_values(["CustomerID", "InvoiceDate", "Invoice", "StockCode"],
                        kind="mergesort")
    sales, cancels = df[~df["IsCancel"]], df[df["IsCancel"]]

    t = df.groupby("CustomerID").agg(
        net_revenue=("Revenue", "sum"),
        country=("Country", "last"),          # most recent country
        n_countries=("Country", "nunique"),
    )
    s = sales.groupby("CustomerID").agg(
        first_purchase=("InvoiceDate", "min"),
        last_purchase=("InvoiceDate", "max"),
        n_orders=("Invoice", "nunique"),
        units=("Quantity", "sum"),
        gross_revenue=("Revenue", "sum"),
    )
    t = t.join(s)
    t["cancelled_value"] = -cancels.groupby("CustomerID")["Revenue"].sum()
    t = t.fillna({"n_orders": 0, "units": 0, "gross_revenue": 0, "cancelled_value": 0})
    t[["n_orders", "units"]] = t[["n_orders", "units"]].astype(int)

    # Wholesale buyers are flagged, never removed: they carry real revenue.
    cut = t["net_revenue"].quantile(WHOLESALE_QUANTILE)
    t["is_wholesale"] = t["net_revenue"] > cut
    t["is_multi_country"] = t["n_countries"] > 1
    money = ["net_revenue", "gross_revenue", "cancelled_value"]
    t[money] = t[money].round(2)
    return t.reset_index()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    tx, report = clean(load())
    cust = customer_table(tx)
    assert abs(cust["net_revenue"].sum() - tx["Revenue"].sum()) < 1, \
        "customer table does not match transactions"

    monthly = (tx.groupby(tx["InvoiceDate"].dt.strftime("%Y-%m"))["Revenue"]
               .sum().round(2).rename_axis("month").reset_index())

    tx.to_csv(OUT / "transactions_clean.csv", index=False)
    cust.to_csv(OUT / "customers.csv", index=False)
    report.round(2).to_csv(REPORTS / "data_quality.csv", index=False)
    monthly.to_csv(REPORTS / "monthly_revenue.csv", index=False)

    print(report.round(2).to_string(index=False))
    w = cust[cust["is_wholesale"]]
    print(f"\ncustomers: {len(cust)}")
    print(f"only cancellations (no sale): {(cust['n_orders'] == 0).sum()}")
    print(f"wholesale: {len(w)}, share of net revenue "
          f"{w['net_revenue'].sum() / cust['net_revenue'].sum():.1%}")
    print(f"multi-country: {cust['is_multi_country'].sum()}")
    print("\n" + monthly.to_string(index=False))


if __name__ == "__main__":
    main()
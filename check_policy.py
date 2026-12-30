
import pandas as pd

df = pd.read_csv("reports/test_predictions.csv")

print("DATA QUALITY CHECK")
print("==============================")

print("Total customers:", len(df))

print("\nSpend distribution:")
print(df["spend_90"].describe())

print("\nZero spending customers:",
      (df["spend_90"] == 0).sum())

print("\nChurners with zero spending:",
      len(df[(df["churn"] == 1) &
             (df["spend_90"] == 0)]))

print("\nNon-churners with zero spending:",
      len(df[(df["churn"] == 0) &
             (df["spend_90"] == 0)]))

print("\nChurn rate:",
      df["churn"].mean())

print("\nPrediction probability range:")
print(df["p_churn"].min(), df["p_churn"].max())

print("\nCustomers with negative spending:",
      (df["spend_90"] < 0).sum())

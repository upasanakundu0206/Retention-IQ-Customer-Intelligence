# RETENTION IQ – Customer Retention Intelligence Platform

### Predict Customer Churn. Identify Valuable Customers. Make Smarter Retention Decisions.

**AntBox | Data Scientist Intern Assignment**

RETENTION IQ is a data-driven customer retention intelligence platform designed to predict customer churn, identify high-value customers, and optimize retention campaigns using machine learning and expected-value-based decision-making.

The project uses the **UCI Online Retail II dataset** to develop an end-to-end customer analytics pipeline, from data cleaning and feature engineering to chronological model evaluation, retention policy comparison, and an interactive Streamlit dashboard.

---

## Project Overview

Customer churn is a major challenge for businesses, as losing existing customers can directly impact revenue and long-term growth.

RETENTION IQ addresses this problem by combining historical transaction analysis, machine learning-based churn prediction, and business-oriented retention strategies.

The platform helps answer three important questions:

- Which customers are most likely to stop purchasing?
- Which customers should be targeted with retention offers?
- Which retention strategy generates the highest expected business value?

Rather than targeting customers based only on churn probability, the platform incorporates customer spending patterns, expected margins, offer costs, and estimated retention probability to support more informed campaign decisions.

---

## Key Features

- **Data Cleaning & Preparation:** Handles missing customer IDs, duplicate transactions, cancellations, and invalid product records.
- **Customer Intelligence:** Generates customer-level features using historical transaction data.
- **Churn Prediction:** Implements a regularized Logistic Regression model.
- **Chronological Backtesting:** Evaluates predictions across multiple historical cutoff dates.
- **Leakage Prevention:** Ensures future transactions and late cancellations do not influence historical features.
- **Model Evaluation:** Measures PR-AUC, ROC-AUC, Brier Score, and probability calibration.
- **Retention Policy Comparison:** Compares heuristic, churn-only, and expected-value-based strategies.
- **Campaign Optimization:** Allows users to adjust campaign budget, offer cost, gross margin, and save rate.
- **Interactive Dashboard:** Provides customer-level insights, churn analytics, model performance, and policy comparisons.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Plotly, Matplotlib |
| Dashboard | Streamlit |
| Testing | Pytest |
| Development Environment | VS Code, PowerShell |
| Version Control | Git, GitHub |

---

## Dataset

**Dataset:** UCI Online Retail II

The project uses the Online Retail II transactional dataset containing historical retail transactions.

Dataset source:

https://archive.ics.uci.edu/dataset/502/online+retail+ii

The dataset includes information such as:

- Invoice number
- Product stock code
- Product description
- Quantity purchased
- Invoice date
- Unit price
- Customer ID
- Country

These transaction-level records are used to construct customer-level features and predict future purchasing inactivity.

---

# Project Methodology

## Part A – Data Cleaning and Preparation

The first stage focuses on preparing reliable transactional data for analysis.

### Data Cleaning Steps

1. Loaded the original Online Retail II dataset.
2. Identified and removed exact duplicate transactions.
3. Removed non-product records.
4. Excluded records with zero or negative product prices.
5. Identified transactions with missing Customer IDs.
6. Retained cancellation transactions and flagged them separately.
7. Calculated transaction revenue using:

   `Revenue = Quantity × Price`

### Data Quality Reconciliation

| Cleaning Stage | Rows | Revenue |
|---|---:|---:|
| Raw Input | 1,067,371 | 19,287,250.57 |
| Exact Duplicates Removed | -34,335 | -431,716.87 |
| Non-Product Records Removed | -5,801 | 71,865.37 |
| Invalid Price Records Removed | -5,963 | 0.00 |
| Missing Customer IDs Removed | -227,089 | -2,568,806.36 |
| **Final Clean Dataset** | **794,183** | **16,358,592.71** |

*Revenue is expressed in the dataset's transaction currency.*

Additional customer-level analysis includes:

- Wholesale customer identification
- Multi-country purchasing behavior
- Customers with cancellation-only records
- Monthly revenue trends

---

## Part B – Churn Definition and Chronological Backtesting

The project uses a forward-looking churn definition based on customer purchasing activity.

### Churn Definition

A customer is considered eligible for evaluation if they made at least one valid purchase during the previous 365 days.

A customer is classified as churned if they make no valid purchase during the subsequent 90-day prediction window.

### Backtesting Strategy

Instead of randomly splitting the dataset, the project uses chronological cutoff dates to simulate realistic prediction scenarios.

**Historical Cutoff Dates:**

- 14 December 2010
- 14 March 2011
- 12 June 2011
- 10 September 2011

For each cutoff:

- Historical transactions are used for feature generation.
- The next 90 days are used to determine actual churn outcomes.
- Future transactions are excluded from model features.
- Late cancellations are prevented from influencing historical predictions.

### Leakage Prevention

Automated tests verify that:

- Future transactions do not change historical features.
- Late cancellations do not affect earlier predictions.
- Cancellations occurring before the cutoff are handled appropriately.
- Outcome windows do not overlap.

**Test Results:** 3 leakage tests passed successfully.

---

## Part C – Churn Prediction and Model Evaluation

Two approaches are implemented and compared.

### 1. Recency-Based Baseline

A simple rule-based approach that uses customer recency to estimate churn risk.

### 2. Regularized Logistic Regression

A machine learning classification model trained using customer-level behavioral features.

**Features include:**

- Recency days
- Customer tenure
- Purchase frequency
- Gross revenue over 365 days
- Net revenue over 365 days
- Cancellation value over 365 days
- Spending over the previous 90 days

The model uses feature transformation, scaling, and regularization to improve predictive performance.

### Evaluation Metrics

| Metric | Purpose |
|---|---|
| PR-AUC | Measures precision-recall performance |
| ROC-AUC | Measures the ability to distinguish churners from non-churners |
| Brier Score | Evaluates probability prediction accuracy |
| Reliability Analysis | Examines predicted probabilities against actual outcomes |

### Model Performance

The following results are from the chronological test evaluations.

| Test Cutoff | Model | PR-AUC | ROC-AUC | Brier Score |
|---|---|---:|---:|---:|
| Mar 2011 | Recency Rule | 0.785 | 0.715 | 0.224 |
| Mar 2011 | Logistic Regression | 0.826 | 0.778 | 0.188 |
| Jun 2011 | Recency Rule | 0.824 | 0.747 | 0.197 |
| Jun 2011 | Logistic Regression | 0.852 | 0.795 | 0.171 |
| Sep 2011 | Recency Rule | 0.660 | 0.707 | 0.255 |
| Sep 2011 | Logistic Regression | 0.721 | 0.766 | 0.228 |

**Observation:** Logistic Regression outperforms the recency-based baseline across all three reported test cutoffs on PR-AUC and ROC-AUC, while also achieving lower Brier Scores.

---

## Part D – Retention Policy Optimization

The final stage compares three retention strategies under a fixed campaign budget.

### Campaign Assumptions

| Parameter | Default Value |
|---|---:|
| Campaign Budget | $5,000 |
| Offer Cost per Customer | $15 |
| Gross Margin | 30% |
| Save Rate | 25% |

These are configurable campaign assumptions rather than observed historical business outcomes.

### Retention Policies

**A. Heuristic Policy**

Selects customers using a recency-based ranking strategy.

**B. Churn-Only Policy**

Prioritizes customers with the highest predicted churn probabilities.

**C. Expected-Value Policy**

Prioritizes customers based on their estimated incremental business value.

### Expected Value Formula

`Expected Value = (P(Churn) × Save Rate × Gross Margin × Expected Spend) − Offer Cost`

Where:

- P(Churn) = Predicted probability of customer churn
- Save Rate = Assumed probability that an offer retains a customer
- Gross Margin = Assumed business margin
- Expected Spend = Customer's spending over the previous 90 days
- Offer Cost = Cost of the retention offer

### Policy Comparison

Using the default campaign assumptions and the September 2011 test population:

| Metric | Heuristic | Churn-Only | Expected Value |
|---|---:|---:|---:|
| Targeted Customers | 333 | 333 | 333 |
| Actual Churners Targeted | 239 | 263 | 118 |
| Campaign Cost | $4,995 | $4,995 | $4,995 |
| Net Profit | -$4,995.00 | -$4,993.35 | $4,697.41 |
| ROI | -100% | -99.97% | 94.04% |

### Key Observation

The Expected-Value Policy produces the strongest simulated financial outcome under the selected assumptions.

Unlike strategies that prioritize churn probability or recency alone, it considers both churn risk and potential customer value.

*Note: These are backtested, assumption-based estimates, not guaranteed future campaign profits.*

---

# Interactive Dashboard – RETENTION IQ

The project includes a Streamlit dashboard designed to make customer intelligence and retention analysis accessible through an interactive interface.

### Dashboard Modules

**1. Overview**
- Customer and transaction insights
- Revenue trends
- Churn distribution
- Retention policy summaries

**2. Customer Intelligence**
- Individual customer lookup
- Predicted churn probability
- Customer spending profile
- Expected retention value
- Customer-level purchasing insights

**3. Policy Comparison**
- Heuristic vs Churn-Only vs Expected-Value strategies
- Targeted customer counts
- Campaign expenditure
- Estimated net profit and ROI

**4. Churn Analytics**
- Churn distribution
- Customer risk segments
- Spending vs churn probability
- One-time and repeat customer analysis

**5. Model Performance**
- PR-AUC comparison
- ROC-AUC comparison
- Brier Score comparison
- Reliability analysis

**6. Data Quality**
- Data cleaning reconciliation
- Revenue and transaction changes
- Data preparation decisions

**7. Campaign Settings**
- Adjustable campaign budget
- Offer cost
- Gross margin
- Save rate
- Dynamic retention policy recalculation

---

## Project Structure

```text
Retention-IQ-Customer-Intelligence/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   └── online_retail_II.csv
│   │
│   └── processed/
│       ├── customers.csv
│       ├── snapshots.csv
│       └── transactions_clean.csv
│
├── reports/
│   ├── backtest_summary.csv
│   ├── data_quality.csv
│   ├── model_scores.csv
│   ├── monthly_revenue.csv
│   ├── policy_results.csv
│   ├── reliability.png
│   └── test_predictions.csv
│
├── src/
│   ├── backtest.py
│   ├── clean.py
│   ├── model.py
│   └── policy.py
│
├── tests/
│   └── test_leakage.py
│
├── requirements.txt
└── README.md
```

---

# Installation and Setup

Follow these steps to run RETENTION IQ locally.

### 1. Clone the Repository

```bash
git clone https://github.com/upasanakundu0206/Retention-IQ-Customer-Intelligence.git
```

### 2. Navigate to the Project Directory

```bash
cd Retention-IQ-Customer-Intelligence
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Dashboard

```bash
streamlit run app/app.py
```

The dashboard will be available at:

```text
http://localhost:8501
```

---

# Running the Analysis

The individual pipeline components can also be executed independently.

### Data Cleaning

```bash
python src/clean.py
```

### Chronological Backtesting

```bash
python src/backtest.py
```

### Churn Model Training and Evaluation

```bash
python src/model.py
```

### Retention Policy Evaluation

```bash
python src/policy.py
```

### Run Leakage Tests

```bash
pytest -v
```

Run the analysis pipeline in the appropriate order when regenerating project outputs.

---

## Key Project Highlights

- Developed an end-to-end customer retention analytics pipeline.
- Processed more than one million raw retail transaction records.
- Implemented customer-level behavioral feature engineering.
- Applied chronological backtesting to simulate real-world prediction scenarios.
- Designed leakage prevention tests for reliable model evaluation.
- Compared baseline and machine learning-based churn prediction.
- Developed three business-oriented retention policies.
- Applied expected-value-based customer targeting.
- Built an interactive Streamlit dashboard with dynamic campaign controls.

---

## Future Improvements

- Experiment with advanced classification models such as Random Forest and XGBoost.
- Introduce customer lifetime value estimation.
- Explore explainable AI techniques for customer-level predictions.
- Add automated campaign monitoring.
- Evaluate retention strategies using real intervention outcomes.
- Deploy the dashboard to a cloud hosting platform.

---

## Author

**Upasana Kundu**

B.Tech – Computer Science and Engineering (Data Science)  
KIIT University

**Project:** RETENTION IQ – Customer Retention Intelligence Platform

**Assignment:** AntBox – Data Scientist Intern

**GitHub Repository:**  
https://github.com/upasanakundu0206/Retention-IQ-Customer-Intelligence

---

## Disclaimer

This project is developed for data science learning and internship assessment purposes.

Churn predictions and retention policy outcomes are based on historical transaction data and specified campaign assumptions. Estimated profits and ROI represent backtested simulations and should not be interpreted as guaranteed real-world business results.

---

**RETENTION IQ | Turning Customer Data into Smarter Retention Decisions.**

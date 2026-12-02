# Cluster Analysis

Does observed account tenure reveal customer lifecycle stages that recency, frequency and monetary value alone miss?

**Full write-up:** https://srw-data-portfolio.pages.dev/projects/cluster-analysis.html

## Data

The UCI Machine Learning Repository's Online Retail II dataset contains approximately 1.07 million transaction rows from a UK non-store retailer between December 2009 and December 2011. Cleaning removed exact duplicates, excluded records without usable account IDs, reconciled cancellations against purchases and deducted manual credits from account spend. The final analysis included 5,823 accounts with positive net activity.

## Methods

- Applied k-means to four standardized features: recency, log purchase frequency, log average order value and observed tenure.
- Compared solutions from k=2 through k=10 using silhouette width, the Davies–Bouldin index and the Calinski–Harabasz criterion.
- Checked cluster stability through bootstrap resampling and compared assignments with Ward hierarchical clustering using the adjusted Rand index.

## Key findings

- The three-stage solution had the strongest internal scores and the highest bootstrap stability (adjusted Rand index ≈ 0.981).
- The Active core represented 37.6% of accounts and generated 84.8% of net revenue.
- Newer accounts had a median observed tenure of 182 days and spanned RFM scores from 4 through 15. The Active core had a median tenure of 655 days.
- In the five-segment solution, Key accounts represented 18% of accounts and generated 72.8% of observed net revenue.

## Repository contents

- `cluster_analysis.py` — cleans transactions, builds account features, evaluates clusters and exports profiles and figures.
- `online_retail_II.xlsx` — the Online Retail II source data (December 2009 – December 2011).
- `Online_Retail.xlsx` — the earlier Online Retail workbook, used for the historical comparison.
- `srw-charts.mplstyle` — chart style used by the script.
- `audit_reports/` — transaction audit outputs (coverage, duplicates, price anomalies, returns and cancellations).
- `outputs/` — account features, cluster summaries for k=3 and k=5, the k=3 to k=5 mapping, the manual-credit sensitivity check, the analysis report and figures.

## How to run

Use Python with NumPy, pandas, Matplotlib and scikit-learn, plus `openpyxl` (to read the Excel files) and `pyarrow` (to write Parquet). From the repository root, run `python cluster_analysis.py`. The data files and `srw-charts.mplstyle` are already in place.

## Limitations

- Lifecycle stages have overlapping boundaries, and some account assignments depend on the clustering method.
- Tenure starts at the first observed purchase. Accounts already active on 1 December 2009 may have longer histories.
- The segments describe one retailer's historical accounts. Future churn, lifetime value and response to outreach were outside the analysis.

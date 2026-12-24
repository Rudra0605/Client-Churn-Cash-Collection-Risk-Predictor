# Client Churn & Cash-Collection Risk Predictor

Leakage-free client-month feature engineering, chronological model evaluation, actionable risk tiers, and executive reporting for B2B staffing and payroll operations.

## Overview

In B2B staffing and payroll agencies, **churn** means a client stops billing or leaves active placements. This project turns cleaned invoice data (`cleaned_staffing_sales_data.csv`) into an early-warning system that flags:

- **2-month forward churn risk** (`churn_next_2m`) without future data leakage.
- **Cash-collection / overdue exposure** (`high_overdue_risk` based on 3-month overdue ratio).
- **Prioritized action queues** for Account Management, Finance, HR, and Leadership.

## Project Structure

```text
staffing_analytics_portfolio/
├── cleaned_staffing_sales_data.csv      # Cleaned invoice input (from Task 1)
├── raw_staffing_sales_data.csv          # Raw reference dataset
├── step2_1_build_features.py            # Step 1: Client-month features & labels
├── step2_2_train_and_evaluate.py        # Step 2: Time split, models & scoring
├── step2_3_risk_tiers_and_report.py     # Step 3: Action queue, charts & Word brief
├── client_month_churn_features.csv      # Generated in Step 1
├── client_risk_scored_predictions.csv   # Generated in Step 2
├── task2_feature_importances.csv        # Generated in Step 2
├── high_risk_action_list.csv            # Generated in Step 3
└── task2_outputs/
    ├── risk_tiers.png
    ├── top_drivers.png
    └── Task2_Client_Risk_Brief.docx

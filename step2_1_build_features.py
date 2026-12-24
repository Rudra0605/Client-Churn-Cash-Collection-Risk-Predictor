import numpy as np
import pandas as pd

df = pd.read_csv("cleaned_staffing_sales_data.csv")
df["billing_dt"] = pd.to_datetime(df["billing_month"] + "-01")
df["cohort_dt"] = pd.to_datetime(df["cohort_month"] + "-01")

active = df[df["status"] != "Voided"].copy()

client_month = (
    active.groupby(
        ["client_id", "client_industry", "region", "cohort_dt", "billing_month", "billing_dt"],
        as_index=False,
    )
    .agg(
        invoices_cnt=("invoice_id", "count"),
        paid_cnt=("status", lambda s: (s == "Paid").sum()),
        pending_cnt=("status", lambda s: (s == "Pending").sum()),
        overdue_cnt=("status", lambda s: (s == "Overdue").sum()),
        role_diversity=("role_category", "nunique"),
        total_hours=("hours_billed", "sum"),
        avg_hours=("hours_billed", "mean"),
        gross_revenue_inr=("gross_revenue_inr", "sum"),
        gross_profit_inr=("gross_profit_inr", "sum"),
        overdue_revenue_inr=("gross_revenue_inr", lambda s: s[active.loc[s.index, "status"] == "Overdue"].sum()),
    )
    .sort_values(["client_id", "billing_dt"])
    .reset_index(drop=True)
)

client_month["margin_pct"] = np.where(client_month["gross_revenue_inr"] > 0, (client_month["gross_profit_inr"] / client_month["gross_revenue_inr"]) * 100, 0.0)
client_month["tenure_months"] = (client_month["billing_dt"].dt.year - client_month["cohort_dt"].dt.year) * 12 + (client_month["billing_dt"].dt.month - client_month["cohort_dt"].dt.month)
client_month["is_early_tenure"] = (client_month["tenure_months"] <= 3).astype(int)
client_month["month_num"] = client_month["billing_dt"].dt.month
client_month["is_q4"] = client_month["month_num"].isin([10, 11, 12]).astype(int)

g = client_month.groupby("client_id", group_keys=False)
client_month["rolling_3m_revenue_inr"] = g["gross_revenue_inr"].transform(lambda s: s.rolling(3, min_periods=1).mean())
client_month["rolling_3m_margin_pct"] = g["margin_pct"].transform(lambda s: s.rolling(3, min_periods=1).mean())
client_month["rolling_3m_invoices"] = g["invoices_cnt"].transform(lambda s: s.rolling(3, min_periods=1).sum())
client_month["rolling_3m_overdue_cnt"] = g["overdue_cnt"].transform(lambda s: s.rolling(3, min_periods=1).sum())
client_month["overdue_ratio_3m"] = np.where(client_month["rolling_3m_invoices"] > 0, client_month["rolling_3m_overdue_cnt"] / client_month["rolling_3m_invoices"], 0.0)
client_month["prev_revenue_inr"] = g["gross_revenue_inr"].shift(1)
client_month["revenue_mom_pct"] = np.where(client_month["prev_revenue_inr"] > 0, ((client_month["gross_revenue_inr"] - client_month["prev_revenue_inr"]) / client_month["prev_revenue_inr"]) * 100, 0.0)

active_pairs = set(zip(client_month["client_id"], client_month["billing_dt"]))
cutoff_dt = client_month["billing_dt"].max() - pd.DateOffset(months=2)
model_df = client_month[client_month["billing_dt"] <= cutoff_dt].copy()

t1_active = [(cid, bdt + pd.DateOffset(months=1)) in active_pairs for cid, bdt in zip(model_df["client_id"], model_df["billing_dt"])]
t2_active = [(cid, bdt + pd.DateOffset(months=2)) in active_pairs for cid, bdt in zip(model_df["client_id"], model_df["billing_dt"])]
model_df["churn_next_2m"] = [int((not a) and (not b)) for a, b in zip(t1_active, t2_active)]
model_df["high_overdue_risk"] = (model_df["overdue_ratio_3m"] >= 0.20).astype(int)

model_df.to_csv("client_month_churn_features.csv", index=False)
print(f"Step 1 complete: {len(model_df^):,} rows -^> client_month_churn_features.csv")

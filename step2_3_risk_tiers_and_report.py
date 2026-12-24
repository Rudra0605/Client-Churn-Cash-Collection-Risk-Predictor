import os
import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor

os.makedirs("task2_outputs", exist_ok=True)
scored = pd.read_csv("client_risk_scored_predictions.csv")

latest_month = scored["billing_month"].max()
latest_queue = (
    scored[scored["billing_month"] == latest_month]
    .sort_values(["churn_risk_score", "gross_revenue_inr"], ascending=[False, False])
    .copy()
)

action_cols = [
    "client_id",
    "client_industry",
    "region",
    "tenure_months",
    "gross_revenue_inr",
    "overdue_ratio_3m",
    "revenue_mom_pct",
    "churn_risk_score",
    "risk_tier",
    "high_overdue_risk",
]
latest_queue[action_cols].to_csv("high_risk_action_list.csv", index=False)

tier_counts = latest_queue["risk_tier"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0)
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(tier_counts.index, tier_counts.values, color=["#B91C1C", "#D97706", "#1E40AF"])
ax.set_title(f"Client Risk Tiers in Latest Scored Month ({latest_month})")
ax.set_ylabel("Clients")
ax.grid(axis="y", linestyle="--", alpha=0.35)
plt.tight_layout()
plt.savefig("task2_outputs/risk_tiers.png", dpi=160)
plt.close()

imp_path = "task2_feature_importances.csv"
has_imp = os.path.exists(imp_path)
if has_imp:
    imp_df = pd.read_csv(imp_path).head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.barh(imp_df["feature"], imp_df["importance"], color="#1B365D")
    ax.set_title("Top 8 Churn Risk Drivers")
    ax.set_xlabel("Importance")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig("task2_outputs/top_drivers.png", dpi=160)
    plt.close()

doc = Document()
title = doc.add_paragraph()
run = title.add_run("Task 2: Client Churn & Cash-Collection Risk Brief")
run.bold = True
run.font.size = Pt(18)
run.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

doc.add_paragraph(
    f"Scoring snapshot for {latest_month}: {len(latest_queue)} clients evaluated using leakage-free "
    "rolling billing, margin, tenure, and overdue features."
)
doc.add_paragraph(
    f"High-risk: {(latest_queue['risk_tier'] == 'High').sum()} | "
    f"Medium-risk: {(latest_queue['risk_tier'] == 'Medium').sum()} | "
    f"Flagged for 3-month overdue exposure: {int(latest_queue['high_overdue_risk'].sum())}."
)

doc.add_paragraph().add_run().add_picture("task2_outputs/risk_tiers.png", width=Inches(6.2))
if has_imp:
    doc.add_paragraph().add_run().add_picture("task2_outputs/top_drivers.png", width=Inches(6.2))

doc.add_heading("Recommended Playbook", level=1)
doc.add_paragraph("• High risk + high revenue: Account manager check-in within 48 hours and invoice check.")
doc.add_paragraph("• High overdue ratio (>= 20%): Finance payment review before approving new placements.")
doc.add_paragraph("• Early tenure (M1–M3): Run 30/60/90-day onboarding QA to cut early drop-off.")

out_docx = "task2_outputs/Task2_Client_Risk_Brief.docx"
doc.save(out_docx)
print(f"Done: high_risk_action_list.csv & {out_docx}")
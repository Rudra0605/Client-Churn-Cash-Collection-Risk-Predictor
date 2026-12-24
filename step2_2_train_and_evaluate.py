import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("client_month_churn_features.csv")
df["billing_dt"] = pd.to_datetime(df["billing_month"] + "-01")

numeric_features = [
    "tenure_months",
    "is_early_tenure",
    "invoices_cnt",
    "overdue_cnt",
    "role_diversity",
    "avg_hours",
    "gross_revenue_inr",
    "margin_pct",
    "rolling_3m_revenue_inr",
    "rolling_3m_margin_pct",
    "overdue_ratio_3m",
    "revenue_mom_pct",
    "is_q4",
]
categorical_features = ["client_industry", "region"]
target = "churn_next_2m"

unique_months = sorted(df["billing_dt"].unique())
split_idx = max(1, int(len(unique_months) * 0.75))
train_months = set(unique_months[:split_idx])

train_df = df[df["billing_dt"].isin(train_months)].copy()
test_df = df[~df["billing_dt"].isin(train_months)].copy()

if test_df.empty:
    raise ValueError("Test split is empty. Check that client_month_churn_features.csv spans multiple months.")

feature_cols = numeric_features + categorical_features
X_train, y_train = train_df[feature_cols], train_df[target]
X_test, y_test = test_df[feature_cols], test_df[target]

preprocess = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            ),
            numeric_features,
        ),
        (
            "cat",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore")),
                ]
            ),
            categorical_features,
        ),
    ]
)

models = {
    "LogisticRegression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=250,
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=42,
    ),
}

best_name = None
best_score = -1.0
best_pipe = None

for name, clf in models.items():
    pipe = Pipeline([("prep", preprocess), ("model", clf)])
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.50).astype(int)

    has_both = len(np.unique(y_test)) > 1
    roc = roc_auc_score(y_test, probs) if has_both else np.nan
    ap = average_precision_score(y_test, probs) if has_both else np.nan
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)

    print(f"\n--- {name} ---")
    print(f"ROC-AUC: {roc:.3f} | PR-AUC: {ap:.3f} | Prec: {prec:.3f} | Rec: {rec:.3f} | F1: {f1:.3f}")
    print(classification_report(y_test, preds, digits=3, zero_division=0))

    metric = ap if not np.isnan(ap) else f1
    if metric >= best_score:
        best_score = metric
        best_name = name
        best_pipe = pipe

full_probs = best_pipe.predict_proba(df[feature_cols])[:, 1]
scored = df.copy()
scored["churn_risk_score"] = np.round(full_probs, 4)
scored["risk_tier"] = pd.cut(
    scored["churn_risk_score"],
    bins=[-0.01, 0.35, 0.65, 1.01],
    labels=["Low", "Medium", "High"],
)
scored.to_csv("client_risk_scored_predictions.csv", index=False)

ohe_cols = list(
    best_pipe.named_steps["prep"]
    .named_transformers_["cat"]
    .named_steps["ohe"]
    .get_feature_names_out(categorical_features)
)
feat_names = numeric_features + ohe_cols
estimator = best_pipe.named_steps["model"]

if hasattr(estimator, "feature_importances_"):
    importances = estimator.feature_importances_
else:
    importances = np.abs(estimator.coef_[0])

imp_df = pd.DataFrame({"feature": feat_names, "importance": importances}).sort_values(
    "importance", ascending=False
)
imp_df.to_csv("task2_feature_importances.csv", index=False)
print(f"\nBest model: {best_name}")
print(imp_df.head(8).to_string(index=False))
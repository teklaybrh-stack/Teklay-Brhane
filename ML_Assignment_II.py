# Generated from: ML_Assignment_II.ipynb
# Converted at: 2026-12-21T13:32:17.172Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

# Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    roc_curve,
)


#Load Dataset
df=pd.read_csv(r"C:\Users\user\Desktop\Data Science\Machine Learning For Data Science\Assignment 2\Heart_Disease_Risk_Dataset.csv")

df.shape

df.describe()

df.isnull().sum()

df.duplicated().sum()

#Dataset Separation into X and Y for model training
target_col = "Heart_Risk"
feature_cols = [c for c in df.columns if c != target_col]
num_cols = ["Age"]
bin_cols = [c for c in feature_cols if c not in num_cols]
X = df[feature_cols]
y = df[target_col].astype(int)

# Statiatical Train_Validation_Test_Split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)


# Leakage safe preprocessing pipelines for models (LR, RF, Extra Trees) and combine them in to soft voting ensemble

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("bin", "passthrough", bin_cols),
    ]
)
lr_clf = Pipeline([
    ("prep", preprocessor),
    ("model", LogisticRegression(max_iter=1000, random_state=42)),
])
rf_clf = Pipeline([
    ("prep", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=10, n_jobs=-1, random_state=42
    )),
])
et_clf = Pipeline([
    ("prep", preprocessor),
    ("model", ExtraTreesClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=10, n_jobs=-1, random_state=42
    )),
])
voting_clf = VotingClassifier(
    estimators=[("lr", lr_clf), ("rf", rf_clf), ("et", et_clf)],
    voting="soft",
    weights=[1, 2, 2],
)
models = {
    "Logistic Regression": lr_clf,
    "Random Forest": rf_clf,
    "Extra Trees": et_clf,
    "Soft Voting Ensemble": voting_clf,
}


# Fit and Evaluate on held_out test set
results = []
probs_test = {}
for name, clf in models.items():
    clf.fit(X_train, y_train)
    p_test = clf.predict_proba(X_test)[:, 1]
    pred_test = (p_test >= 0.5).astype(int)
    probs_test[name] = p_test
    results.append({
        "Model": name,
        "ROC_AUC": roc_auc_score(y_test, p_test),
        "PR_AUC": average_precision_score(y_test, p_test),
        "Balanced_Acc": balanced_accuracy_score(y_test, pred_test),
        "Brier": brier_score_loss(y_test, p_test),
        "Log_Loss": log_loss(y_test, p_test),
    })
metrics_df = pd.DataFrame(results).round(4)
print("\n=== Test Set Performance ===")
print(metrics_df.to_string(index=False))

#Three_Tier patient risk stratification 
ens_probs = probs_test["Soft Voting Ensemble"]
strata = pd.cut(
    ens_probs,
    bins=[-0.01, 0.35, 0.65, 1.01],
    labels=["Low", "Medium", "High"],
)
strata_summary = (
    pd.DataFrame({"y_true": y_test.values, "risk_prob": ens_probs, "risk_tier": strata})
    .groupby("risk_tier", observed=False)
    .agg(
        patients=("y_true", "count"),
        share_pct=("y_true", lambda s: round(100 * len(s) / len(y_test), 1)),
        observed_risk_rate=("y_true", "mean"),
        mean_pred_prob=("risk_prob", "mean"),
    )
    .round(4)
)
print("\n=== Three-Tier Risk Stratification (Test Set) ===")
print(strata_summary.to_string())

# Visualizations
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for name, p_test in probs_test.items():
    fpr, tpr, _ = roc_curve(y_test, p_test)
    auc = roc_auc_score(y_test, p_test)
    axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", linewidth=2)
axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
axes[0].set_title("ROC Curves — Chronic Disease Risk")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend(loc="lower right", fontsize=8.5)
axes[0].grid(alpha=0.25)
tiers = strata_summary.index.astype(str)
x = np.arange(len(tiers))
w = 0.35
axes[1].bar(x - w / 2, strata_summary["observed_risk_rate"], width=w, label="Observed Rate")
axes[1].bar(x + w / 2, strata_summary["mean_pred_prob"], width=w, label="Mean Predicted Prob")
axes[1].set_xticks(x)
axes[1].set_xticklabels(tiers)
axes[1].set_ylim(0, 1.05)
axes[1].set_title("Stratified Risk Tiers (Observed vs. Predicted)")
axes[1].set_ylabel("Heart_Risk Probability")
axes[1].legend(fontsize=8.5)
axes[1].grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig("risk_stratification_summary.png", dpi=150)
plt.show()
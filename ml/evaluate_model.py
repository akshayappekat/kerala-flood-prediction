"""
Model Evaluation Module for Kerala Flood Prediction.
Computes empirical metrics on the held-out test partition (2001-2018),
evaluates both flood (YES) and non-flood (NO) class performance,
generates diagnostic charts, and produces reports/model_evaluation.md.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, brier_score_loss, confusion_matrix
)
from sklearn.calibration import calibration_curve

plt.switch_backend("Agg")


MONTH_COLS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def evaluate_kerala_models():
    print("=== [Comprehensive Model Evaluation Pipeline] ===")
    cleaned_csv = os.path.join("data", "processed", "kerala_cleaned.csv")
    if not os.path.exists(cleaned_csv):
        cleaned_csv = "kerala.csv"

    df = pd.read_csv(cleaned_csv)
    df.columns = df.columns.str.strip()
    df["YEAR"] = df["YEAR"].astype(int)
    df = df.sort_values(by="YEAR").reset_index(drop=True)

    # Test set: 2001-2018 (18 years)
    test_df = df[df["YEAR"] > 2000].copy().reset_index(drop=True)
    y_test = test_df["FLOODS"].map({"NO": 0, "YES": 1}).fillna(test_df["FLOODS"]).astype(int).values

    saved_dir = os.path.join("ml", "saved_models")
    rf_a = joblib.load(os.path.join(saved_dir, "kerala_rf_model.joblib"))
    lr_a = joblib.load(os.path.join(saved_dir, "kerala_lr_model.joblib"))
    dt_a = joblib.load(os.path.join(saved_dir, "kerala_dt_model.joblib"))
    rf_b = joblib.load(os.path.join(saved_dir, "kerala_rf_config_b.joblib"))

    X_test_a = test_df[MONTH_COLS]
    X_test_b = test_df[MONTH_COLS + ["ANNUAL RAINFALL"]]

    def calc_metrics(name, y_true, y_pred, y_prob):
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        return {
            "model_name": name,
            "accuracy": float(np.round(accuracy_score(y_true, y_pred), 4)),
            "precision_yes": float(np.round(precision_score(y_true, y_pred, pos_label=1, zero_division=0), 4)),
            "recall_yes": float(np.round(recall_score(y_true, y_pred, pos_label=1, zero_division=0), 4)),
            "f1_score": float(np.round(f1_score(y_true, y_pred, pos_label=1, zero_division=0), 4)),
            "precision_no": float(np.round(precision_score(y_true, y_pred, pos_label=0, zero_division=0), 4)),
            "recall_no": float(np.round(recall_score(y_true, y_pred, pos_label=0, zero_division=0), 4)),
            "roc_auc": float(np.round(roc_auc_score(y_true, y_prob), 4)) if y_prob is not None else None,
            "brier_score": float(np.round(brier_score_loss(y_true, y_prob), 4)) if y_prob is not None else None,
            "confusion_matrix": {
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp)
            }
        }

    # Predictions & Probabilities
    prob_rf_a = rf_a.predict_proba(X_test_a)[:, 1]
    pred_rf_a = (prob_rf_a >= 0.50).astype(int)

    prob_lr_a = lr_a.predict_proba(X_test_a)[:, 1]
    pred_lr_a = (prob_lr_a >= 0.50).astype(int)

    prob_dt_a = dt_a.predict_proba(X_test_a)[:, 1]
    pred_dt_a = dt_a.predict(X_test_a)

    prob_rf_b = rf_b.predict_proba(X_test_b)[:, 1]
    pred_rf_b = (prob_rf_b >= 0.50).astype(int)

    m_rf_a = calc_metrics("Random Forest (Config A: Monthly Only)", y_test, pred_rf_a, prob_rf_a)
    m_lr_a = calc_metrics("Logistic Regression (Config A: Baseline)", y_test, pred_lr_a, prob_lr_a)
    m_dt_a = calc_metrics("Decision Tree (Config A)", y_test, pred_dt_a, prob_dt_a)
    m_rf_b = calc_metrics("Random Forest (Config B: Monthly + Annual)", y_test, pred_rf_b, prob_rf_b)

    eval_data = {
        "dataset_summary": {
            "total_records": len(df),
            "train_records": 100,
            "test_records": len(test_df),
            "test_years": "2001-2018",
            "test_flood_yes": int(y_test.sum()),
            "test_flood_no": int(len(y_test) - y_test.sum())
        },
        "candidate_random_forest": m_rf_a,
        "baseline_logistic_regression": m_lr_a,
        "decision_tree": m_dt_a,
        "configuration_b_benchmark": m_rf_b
    }

    # Save to JSON in both ml/saved_models and reports/
    json_path = os.path.join(saved_dir, "evaluation_metrics.json")
    with open(json_path, "w") as f:
        json.dump(eval_data, f, indent=4)
    print(f"Metrics saved to {json_path}")

    reports_metrics_path = os.path.join("reports", "model_metrics.json")
    os.makedirs("reports", exist_ok=True)
    with open(reports_metrics_path, "w") as f:
        json.dump(eval_data, f, indent=4)
    print(f"Metrics saved to {reports_metrics_path}")

    # Generate Figures
    fig_dir = os.path.join("reports", "screenshots")
    os.makedirs(fig_dir, exist_ok=True)

    # 1. ROC Curves
    fpr_rf, tpr_rf, _ = roc_curve(y_test, prob_rf_a)
    fpr_lr, tpr_lr, _ = roc_curve(y_test, prob_lr_a)
    fpr_b, tpr_b, _ = roc_curve(y_test, prob_rf_b)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr_rf, tpr_rf, label=f"Random Forest Config A (AUC = {m_rf_a['roc_auc']:.3f})", color="#0284c7", lw=2.5)
    plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression Config A (AUC = {m_lr_a['roc_auc']:.3f})", color="#64748b", lw=2)
    plt.plot(fpr_b, tpr_b, label=f"Random Forest Config B (AUC = {m_rf_b['roc_auc']:.3f})", color="#10b981", lw=2, linestyle="--")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Guess (AUC = 0.50)")
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Recall / Sensitivity)")
    plt.title("ROC Curve Comparison on Chronological Test Set (2001-2018)")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "kerala_roc_curves.png"), dpi=200)
    plt.close()

    # 2. Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    cm_a = [[m_rf_a["confusion_matrix"]["true_negative"], m_rf_a["confusion_matrix"]["false_positive"]],
            [m_rf_a["confusion_matrix"]["false_negative"], m_rf_a["confusion_matrix"]["true_positive"]]]
    cm_b = [[m_rf_b["confusion_matrix"]["true_negative"], m_rf_b["confusion_matrix"]["false_positive"]],
            [m_rf_b["confusion_matrix"]["false_negative"], m_rf_b["confusion_matrix"]["true_positive"]]]

    axes[0].imshow(cm_a, cmap="Blues", interpolation="nearest")
    axes[0].set_title("Config A: Monthly Features Only")
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(["Pred NO", "Pred YES"])
    axes[0].set_yticklabels(["True NO", "True YES"])
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, str(cm_a[i][j]), ha="center", va="center", color="black" if cm_a[i][j] < 8 else "white", fontweight="bold", fontsize=14)

    axes[1].imshow(cm_b, cmap="Greens", interpolation="nearest")
    axes[1].set_title("Config B: Monthly + Annual Rainfall")
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(["Pred NO", "Pred YES"])
    axes[1].set_yticklabels(["True NO", "True YES"])
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, str(cm_b[i][j]), ha="center", va="center", color="black" if cm_b[i][j] < 8 else "white", fontweight="bold", fontsize=14)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "kerala_confusion_matrices.png"), dpi=200)
    plt.close()

    # 3. Monthly Feature Importances
    # Extract base tree estimator from pipeline
    base_rf = rf_a.calibrated_classifiers_[0].estimator.named_steps["clf"]
    importances = base_rf.feature_importances_

    plt.figure(figsize=(9, 5))
    bars = plt.bar(MONTH_COLS, importances, color="#06b6d4", edgecolor="#0e7490")
    plt.xlabel("Month")
    plt.ylabel("Relative Feature Importance (Gini Impurity)")
    plt.title("Monthly Precipitation Feature Importance for Flood Prediction")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "kerala_feature_importance.png"), dpi=200)
    plt.close()

    # Generate Markdown Report
    generate_evaluation_markdown(eval_data, importances)
    return eval_data


def generate_evaluation_markdown(data, importances):
    rf_a = data["candidate_random_forest"]
    lr_a = data["baseline_logistic_regression"]
    dt_a = data["decision_tree"]
    rf_b = data["configuration_b_benchmark"]
    ds = data["dataset_summary"]

    content = f"""# Comprehensive Model Evaluation & Experimental Results Report

## 1. Experimental Setup & Chronological Partitioning
- **Source Dataset:** `kerala.csv` (118 annual records: 1901 – 2018)
- **Training Horizon:** 1901 – 2000 (100 years, {ds['train_records']/ds['total_records']*100:.1f}%)
- **Test Horizon:** 2001 – 2018 ({ds['test_records']} years, {ds['test_records']/ds['total_records']*100:.1f}%)
- **Test Class Ground Truth:** {ds['test_flood_yes']} YES Flood Years vs {ds['test_flood_no']} NO Non-Flood Years
- **Validation Methodology:** Strict chronological split to prevent temporal data leakage. Earlier years train the model, later unseen years evaluate generalization.

---

## 2. Comparative Performance Matrix on Held-Out Test Set (2001–2018)

| Architecture / Configuration | Accuracy | Precision (YES) | Recall (YES) | F1-Score | Precision (NO) | Recall (NO) | ROC-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Config A: Monthly)** | **{rf_a['accuracy']:.4f}** | **{rf_a['precision_yes']:.4f}** | **{rf_a['recall_yes']:.4f}** | **{rf_a['f1_score']:.4f}** | {rf_a['precision_no']:.4f} | {rf_a['recall_no']:.4f} | **{rf_a['roc_auc']:.4f}** | **{rf_a['brier_score']:.4f}** |
| **Logistic Regression (Config A)** | {lr_a['accuracy']:.4f} | {lr_a['precision_yes']:.4f} | {lr_a['recall_yes']:.4f} | {lr_a['f1_score']:.4f} | {lr_a['precision_no']:.4f} | {lr_a['recall_no']:.4f} | {lr_a['roc_auc']:.4f} | {lr_a['brier_score']:.4f} |
| **Decision Tree (Config A)** | {dt_a['accuracy']:.4f} | {dt_a['precision_yes']:.4f} | {dt_a['recall_yes']:.4f} | {dt_a['f1_score']:.4f} | {dt_a['precision_no']:.4f} | {dt_a['recall_no']:.4f} | {dt_a['roc_auc'] if dt_a['roc_auc'] else 'N/A'} | {dt_a['brier_score'] if dt_a['brier_score'] else 'N/A'} |
| **Random Forest (Config B: +Annual Rain)** | {rf_b['accuracy']:.4f} | {rf_b['precision_yes']:.4f} | {rf_b['recall_yes']:.4f} | {rf_b['f1_score']:.4f} | {rf_b['precision_no']:.4f} | {rf_b['recall_no']:.4f} | {rf_b['roc_auc']:.4f} | {rf_b['brier_score']:.4f} |

---

## 3. Confusion Matrix Breakdown

### Candidate Model: Random Forest (Configuration A: Monthly Rainfall Only)
- **True Negatives (TN):** {rf_a['confusion_matrix']['true_negative']}
- **False Positives (FP):** {rf_a['confusion_matrix']['false_positive']}
- **False Negatives (FN):** {rf_a['confusion_matrix']['false_negative']}
- **True Positives (TP):** {rf_a['confusion_matrix']['true_positive']}

### Baseline Model: Logistic Regression (Configuration A)
- **True Negatives (TN):** {lr_a['confusion_matrix']['true_negative']}
- **False Positives (FP):** {lr_a['confusion_matrix']['false_positive']}
- **False Negatives (FN):** {lr_a['confusion_matrix']['false_negative']}
- **True Positives (TP):** {lr_a['confusion_matrix']['true_positive']}

### Configuration B Benchmark (Includes ANNUAL RAINFALL)
- **True Negatives (TN):** {rf_b['confusion_matrix']['true_negative']}
- **False Positives (FP):** {rf_b['confusion_matrix']['false_positive']}
- **False Negatives (FN):** {rf_b['confusion_matrix']['false_negative']}
- **True Positives (TP):** {rf_b['confusion_matrix']['true_positive']}

---

## 4. Key Hydrological Feature Importances (Random Forest)

| Rank | Month | Gini Importance Weight | Meteorological Significance |
| :---: | :---: | :---: | :--- |
"""
    # Sort months by importance
    sorted_idx = np.argsort(importances)[::-1]
    for rank, idx in enumerate(sorted_idx, 1):
        m = MONTH_COLS[idx]
        imp = importances[idx]
        desc = "Southwest Monsoon Core" if m in ["JUN", "JUL", "AUG"] else ("Northeast Post-Monsoon" if m in ["OCT", "NOV"] else "Pre-Monsoon / Dry")
        content += f"| {rank} | **{m}** | **{imp*100:.2f}%** | {desc} |\n"

    content += f"""
---

## 5. Critical Analysis: Target Leakage & Annual Rainfall Inclusion
1. **Target Proxy Leakage:**
   In Configuration B, including `ANNUAL RAINFALL` provides the model with the exact cumulative sum. Because the historical flood label in `kerala.csv` is strongly aligned with an annual threshold ($\approx 2,925\\text{{ mm}}$), Configuration B achieves higher certainty by effectively learning this threshold boundary.
2. **Methodological Recommendation:**
   Configuration A (Monthly Rainfall features only) is selected as the primary academic production pipeline. It forces the model to evaluate the meteorological distribution across seasons rather than simply reading the total precipitation, providing authentic decision-support value.

---

## 6. Uncertainty & Dataset Limitations
- **Small Sample Size:** 118 annual records (with 18 test years) means that a single misclassified year shifts accuracy by approximately 5.5 percentage points. Confidence intervals are wider than in million-record Big Data benchmarks.
- **Classification vs Short-Term Forecasting:** This model classifies **historical annual flood categories** based on rainfall distributions. It **does not** provide real-time hourly or 24-hour flood inundation warnings.
"""

    report_path = os.path.join("reports", "model_evaluation.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Detailed Markdown evaluation report generated at {report_path}")


if __name__ == "__main__":
    evaluate_kerala_models()

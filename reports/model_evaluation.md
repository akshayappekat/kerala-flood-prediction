# Comprehensive Model Evaluation & Experimental Results Report

## 1. Experimental Setup & Chronological Partitioning
- **Source Dataset:** `kerala.csv` (118 annual records: 1901 – 2018)
- **Training Horizon:** 1901 – 2000 (100 years, 84.7%)
- **Test Horizon:** 2001 – 2018 (18 years, 15.3%)
- **Test Class Ground Truth:** 8 YES Flood Years vs 10 NO Non-Flood Years
- **Validation Methodology:** Strict chronological split to prevent temporal data leakage. Earlier years train the model, later unseen years evaluate generalization.

---

## 2. Comparative Performance Matrix on Held-Out Test Set (2001–2018)

| Architecture / Configuration | Accuracy | Precision (YES) | Recall (YES) | F1-Score | Precision (NO) | Recall (NO) | ROC-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Config A: Monthly)** | **0.8333** | **0.7778** | **0.8750** | **0.8235** | 0.8889 | 0.8000 | **0.9625** | **0.0902** |
| **Logistic Regression (Config A)** | 0.9444 | 0.8889 | 1.0000 | 0.9412 | 1.0000 | 0.9000 | 1.0000 | 0.0565 |
| **Decision Tree (Config A)** | 0.8889 | 0.8000 | 1.0000 | 0.8889 | 1.0000 | 0.8000 | 0.9 | 0.1131 |
| **Random Forest (Config B: +Annual Rain)** | 0.9444 | 0.8889 | 1.0000 | 0.9412 | 1.0000 | 0.9000 | 0.9875 | 0.0493 |

---

## 3. Confusion Matrix Breakdown

### Candidate Model: Random Forest (Configuration A: Monthly Rainfall Only)
- **True Negatives (TN):** 8
- **False Positives (FP):** 2
- **False Negatives (FN):** 1
- **True Positives (TP):** 7

### Baseline Model: Logistic Regression (Configuration A)
- **True Negatives (TN):** 9
- **False Positives (FP):** 1
- **False Negatives (FN):** 0
- **True Positives (TP):** 8

### Configuration B Benchmark (Includes ANNUAL RAINFALL)
- **True Negatives (TN):** 9
- **False Positives (FP):** 1
- **False Negatives (FN):** 0
- **True Positives (TP):** 8

---

## 4. Key Hydrological Feature Importances (Random Forest)

| Rank | Month | Gini Importance Weight | Meteorological Significance |
| :---: | :---: | :---: | :--- |
| 1 | **JUN** | **16.65%** | Southwest Monsoon Core |
| 2 | **SEP** | **12.76%** | Pre-Monsoon / Dry |
| 3 | **AUG** | **12.32%** | Southwest Monsoon Core |
| 4 | **JUL** | **10.82%** | Southwest Monsoon Core |
| 5 | **NOV** | **10.63%** | Northeast Post-Monsoon |
| 6 | **MAY** | **8.58%** | Pre-Monsoon / Dry |
| 7 | **MAR** | **6.77%** | Pre-Monsoon / Dry |
| 8 | **OCT** | **6.04%** | Northeast Post-Monsoon |
| 9 | **FEB** | **4.22%** | Pre-Monsoon / Dry |
| 10 | **DEC** | **4.03%** | Pre-Monsoon / Dry |
| 11 | **APR** | **3.87%** | Pre-Monsoon / Dry |
| 12 | **JAN** | **3.32%** | Pre-Monsoon / Dry |

---

## 5. Critical Analysis: Target Leakage & Annual Rainfall Inclusion
1. **Target Proxy Leakage:**
   In Configuration B, including `ANNUAL RAINFALL` provides the model with the exact cumulative sum. Because the historical flood label in `kerala.csv` is strongly aligned with an annual threshold ($pprox 2,925\text{ mm}$), Configuration B achieves higher certainty by effectively learning this threshold boundary.
2. **Methodological Recommendation:**
   Configuration A (Monthly Rainfall features only) is selected as the primary academic production pipeline. It forces the model to evaluate the meteorological distribution across seasons rather than simply reading the total precipitation, providing authentic decision-support value.

---

## 6. Uncertainty & Dataset Limitations
- **Small Sample Size:** 118 annual records (with 18 test years) means that a single misclassified year shifts accuracy by approximately 5.5 percentage points. Confidence intervals are wider than in million-record Big Data benchmarks.
- **Classification vs Short-Term Forecasting:** This model classifies **historical annual flood categories** based on rainfall distributions. It **does not** provide real-time hourly or 24-hour flood inundation warnings.

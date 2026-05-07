# Credit Card Default Prediction — Project Report

**Dataset:** UCI Default of Credit Card Clients (Taiwan, 2005)  
**Task:** Binary Classification — predict payment default next month

---

## 1. Dataset Description

**Source:** UCI Machine Learning Repository  
**Records:** 30,000 credit card clients in Taiwan  
**Period:** April–September 2005  
**Features:** 23 original + 9 engineered = 32 total

| Category | Variables |
|---|---|
| Demographics | SEX, EDUCATION, MARRIAGE, AGE |
| Credit info | LIMIT_BAL (credit limit) |
| Payment history | PAY_0–PAY_6 (repayment status per month) |
| Bill amounts | BILL_AMT1–BILL_AMT6 (statement balance per month) |
| Payment amounts | PAY_AMT1–PAY_AMT6 (actual payment per month) |
| Target | default payment next month (1=default, 0=no default) |

**Payment status codes:** -2=no credit use, -1=paid duly, 0=use of revolving credit, 1–8=months delayed

---

## 2. Data Cleaning

| Issue | Treatment |
|---|---|
| ID column | Dropped (identifier, not predictive) |
| EDUCATION values 0, 5, 6 | Merged into 4 (undocumented → "Others") |
| MARRIAGE value 0 | Merged into 3 (undocumented → "Others") |
| Outliers in BILL_AMT, PAY_AMT, LIMIT_BAL | Clipped to [1%, 99%] percentile range |
| Missing values | None — dataset is complete |
| PAY_0 renamed | → PAY_1 for month-numbering consistency |

---

## 3. Feature Engineering

9 new features created from the 6-month time series:

| Feature | Formula | Rationale |
|---|---|---|
| `avg_pay_delay` | mean(PAY_1..PAY_6) | Average severity of payment delays |
| `delay_months` | count(PAY ≥ 1) | How many months had actual delays |
| `total_bill` | sum(BILL_AMT1..6) | Total outstanding balance |
| `total_paid` | sum(PAY_AMT1..6) | Total payments made |
| `utilisation` | total_bill / (LIMIT_BAL × 6) | Credit usage intensity |
| `payment_ratio` | total_paid / (total_bill + 1) | Fraction of debt repaid |
| `max_recent_delay` | max(PAY_1, PAY_2, PAY_3) | Worst delay in last 3 months |
| `bill_trend` | BILL_AMT1 − BILL_AMT6 | Rising/falling balance trend |
| `limit_age_ratio` | LIMIT_BAL / (AGE + 1) | Credit relative to life experience |

These engineered features collectively ranked among the top 10 most important predictors.

---

## 4. EDA Key Findings

- **Default rate:** 22.1% (6,636 defaults out of 30,000) — moderate imbalance
- **PAY_1 is the strongest predictor:** clients with ≥2 months delay have **70%** default rate vs **17%** for on-time payers
- **Lower credit limits → higher default rates:** average limit NT$129,805 (defaulters) vs NT$177,319 (non-defaulters)
- **Gender:** male clients default slightly more (24.2%) than female (20.8%)
- **Education:** graduate school clients default less (19.4%) vs high school (25.9%)
- **High utilisation (>80%) correlates strongly with default**
- **Bill trend is informative:** rising balances month-over-month predict default

---

## 5. Feature Selection

Top 20 features selected by Random Forest importance (100 trees, max_depth=10):

1. PAY_1 (0.144)
2. max_recent_delay (0.120)
3. delay_months (0.083)
4. avg_pay_delay (0.081)
5. PAY_2 (0.055)
6. limit_age_ratio (0.032)
7. PAY_3 (0.029)
8. payment_ratio (0.028)
9. total_paid (0.028)
10. total_bill (0.026)

Remaining bill amount columns and payment amount columns complete the top 20.

---

## 6. Model Development

**Train/Test split:** 80/20 stratified (24,000 train, 6,000 test)  
**Preprocessing:** StandardScaler fitted on train, applied to test

### Models Trained

**Logistic Regression** — C=0.1, class_weight="balanced", max_iter=1000. Fast linear baseline.

**Random Forest** — 200 trees, max_depth=15, class_weight="balanced". Captures non-linear patterns.

**XGBoost** — 200 trees, scale_pos_weight=3, learning_rate=0.05, max_depth=6. Gradient boosting with subsampling.

**XGBoost (Tuned)** — GridSearchCV over n_estimators [200,300], max_depth [4,6], learning_rate [0.05,0.1]. CV=3, scoring=ROC-AUC.

---

## 7. Model Evaluation

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.761 | 0.467 | 0.578 | 0.517 | 0.745 | 0.758 |
| Random Forest | 0.800 | 0.558 | 0.455 | 0.501 | 0.766 | 0.775 |
| XGBoost | 0.784 | 0.510 | 0.582 | 0.544 | 0.776 | 0.779 |
| **XGBoost (Tuned)** | **0.779** | **0.500** | **0.604** | **0.547** | **0.778** | **0.784** |

**Best model:** XGBoost (Tuned) — selected for highest ROC-AUC (0.778) and best CV-AUC (0.784), demonstrating consistent generalisation.

**Decision threshold:** 0.525 (F1-optimised rather than default 0.5). At this threshold, recall improves to 0.604 — catching more true defaulters, which is the primary business goal.

---

## 8. Deployment

Streamlit app featuring:
- Client profile inputs (demographics, credit limit)
- 6-month payment history dropdowns with real status labels
- Bill statement and payment amount inputs with auto-calculated summaries
- Live utilisation rate and payment-to-bill ratio indicators
- Colour-coded risk gauge scaled to model's real probability range
- Factor status table with ✅/⚠️/⚡ indicators
- Prediction summary card with threshold display

---

## 9. Limitations & Future Work

| Limitation | Improvement |
|---|---|
| 22% default class — mild imbalance | Apply SMOTE or threshold tuning |
| Static model trained on 2005 Taiwan data | Retrain on current local data |
| No transaction-level features | Add spending category data |
| Streamlit localhost only | Deploy to Streamlit Cloud or AWS |
| No model monitoring | Add drift detection with Evidently |

---

## 10. Conclusion

A complete data science pipeline was built on the UCI Credit Card Default dataset achieving ROC-AUC of **0.778** with XGBoost. The project demonstrates rigorous preprocessing (handling undocumented category values, outlier clipping), 9 domain-driven engineered features, multi-model comparison with cross-validation, F1-optimised thresholding, and a production-quality Streamlit web application with a finance-appropriate navy/gold UI theme.

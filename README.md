# 💳 Credit Card Default Prediction

> **Data Science Certification Project** — End-to-end ML pipeline with Streamlit deployment

---

## 📌 Project Overview

This project builds a **binary classification model** to predict whether a credit card holder will **default on their payment next month**. It covers the complete data science lifecycle: data ingestion, cleaning, feature engineering, EDA, model training, evaluation, hyperparameter tuning, and a Streamlit web app.

**Dataset:** UCI Default of Credit Card Clients — Taiwan, 2005 (30,000 clients, 23 features)  
**Target:** `default payment next month` → `1` = default, `0` = no default  
**Best Model:** XGBoost (Tuned) — ROC-AUC: **0.778**, F1: **0.551**, Recall: **0.604**

---

## 📁 Project Structure

```
credit_project/
│
├── data/
│   └── default_of_credit_card_clients.csv   # Raw dataset (UCI)
│
├── notebooks/
│   └── credit_default_analysis.py           # Full pipeline
│
├── app/
│   ├── app.py                               # Streamlit web application
│   └── model/
│       ├── best_model.pkl                   # Trained XGBoost model
│       ├── scaler.pkl                       # StandardScaler
│       ├── features.pkl                     # Selected feature names
│       └── meta.pkl                         # Threshold & probability range
│
├── docs/
│   ├── plots/                               # 11 EDA & evaluation plots
│   ├── model_comparison.csv                 # Model metrics table
│   └── report.md                            # Full project report
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

```bash
git clone https://github.com/<your-username>/credit-default-prediction.git
cd credit-default-prediction
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

---

## 🚀 Running the Pipeline

```bash
cd notebooks
python3 credit_default_analysis.py
```

Generates all plots, trains models, saves artifacts to `app/model/`.

---

## 🌐 Running the Streamlit App

```bash
cd app
streamlit run app.py
# → http://localhost:8501
```

---

## 📊 Model Performance

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.761 | 0.467 | 0.578 | 0.517 | 0.745 |
| Random Forest | 0.800 | 0.558 | 0.455 | 0.501 | 0.766 |
| XGBoost | 0.784 | 0.510 | 0.582 | 0.544 | 0.776 |
| **XGBoost (Tuned) ★** | **0.779** | **0.500** | **0.604** | **0.547** | **0.778** |

---

## 🔑 Top Features

1. `PAY_1` — most recent payment status (Sep)
2. `max_recent_delay` — max delay over last 3 months
3. `delay_months` — count of months with delayed payments
4. `avg_pay_delay` — average payment delay across 6 months
5. `PAY_2` — previous month payment status
6. `payment_ratio` — total payments / total bills
7. `total_paid` — total amount paid over 6 months
8. `limit_age_ratio` — credit limit relative to age

---

## 🧰 Dependencies

See `requirements.txt`. Key: `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`, `streamlit`, `joblib`

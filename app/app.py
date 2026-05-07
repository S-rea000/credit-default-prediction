# CREDIT CARD DEFAULT PREDICTION — STREAMLIT WEB APPLICATION 
# Run with:  python -m streamlit run app/app.py
import os
import numpy as np
import pandas as pd
import joblib
import streamlit as st 

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Default Predictor",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styles — finance / trust palette (navy, gold, clean white) ────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Serif+Display&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
    background-color: #f4f7fb !important;
    color: #1a2540 !important;
}
.block-container { padding: 2rem 3rem 3rem 3rem !important; max-width: 1400px; }

/* ── Header ── */
.app-header {
    background: linear-gradient(135deg, #1a2a6c 0%, #2e5bbd 60%, #b21f1f 100%);
    border-radius: 16px; padding: 2rem 2.5rem; margin-bottom: 2rem;
}
.app-header h1 {
    font-family: 'DM Serif Display', serif !important;
    font-size: 2.2rem; margin: 0 0 0.4rem 0;
    color: #ffffff !important; letter-spacing: -0.5px;
}
.app-header p { font-size: 1rem; color: #b8ccf4 !important; margin: 0; font-weight: 300; }

/* ── Section cards ── */
.section-card {
    background: #ffffff; border-radius: 14px;
    padding: 1.4rem 1.6rem 1.6rem; margin-bottom: 1.2rem;
    border: 1px solid #dce4f0;
    box-shadow: 0 2px 8px rgba(30,60,140,0.07);
}
.section-title {
    font-size: 0.75rem; font-weight: 600; letter-spacing: 0.12em;
    text-transform: uppercase; color: #2e5bbd !important;
    margin-bottom: 1rem; padding-bottom: 0.5rem;
    border-bottom: 2px solid #eef2fb;
}

/* ── Predict button ── */
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #1a2a6c, #2e5bbd) !important;
    color: #ffffff !important; border: none !important;
    border-radius: 10px !important; font-size: 1.05rem !important;
    font-weight: 600 !important; padding: 0.75rem 2rem !important;
    width: 100% !important; letter-spacing: 0.02em !important;
}
div[data-testid="stButton"] > button:hover { opacity: 0.88 !important; }

/* ── Result banners ── */
.result-high {
    background: #fdecea; border-left: 5px solid #c0392b;
    border-radius: 10px; padding: 1.2rem 1.5rem;
}
.result-low {
    background: #eaf6f0; border-left: 5px solid #1e8449;
    border-radius: 10px; padding: 1.2rem 1.5rem;
}
.result-title { font-size: 1.15rem; font-weight: 600; margin: 0 0 0.3rem 0; }
.result-sub   { font-size: 0.9rem; color: #4a5568; margin: 0; }

/* ── Metric cards ── */
.metric-card {
    background: #eef2fb; border-radius: 12px;
    padding: 1.1rem 1.4rem; text-align: center;
    border: 1px solid #d0dcf5;
}
.metric-value { font-size: 2rem; font-weight: 700; color: #1a2a6c; line-height: 1; }
.metric-label { font-size: 0.75rem; color: #4a5568; margin-top: 0.35rem;
                font-weight: 500; text-transform: uppercase; letter-spacing: 0.08em; }

/* ── Risk gauge ── */
.gauge-track { background: #dce4f0; border-radius: 99px; height: 16px; overflow: hidden; margin: 0.5rem 0 0.3rem; }
.gauge-low   { background: linear-gradient(90deg,#1e8449,#2ecc71); height:100%; border-radius:99px; }
.gauge-mid   { background: linear-gradient(90deg,#d4ac0d,#f7dc6f); height:100%; border-radius:99px; }
.gauge-high  { background: linear-gradient(90deg,#c0392b,#e74c3c); height:100%; border-radius:99px; }

/* ── Factor table ── */
.factor-table { width:100%; border-collapse:collapse; margin-top:0.8rem; }
.factor-table th { background:#1a2a6c; color:#ffffff; font-size:0.75rem;
                   letter-spacing:0.07em; text-transform:uppercase;
                   padding:0.6rem 1rem; text-align:left; }
.factor-table td { padding:0.55rem 1rem; font-size:0.87rem; border-bottom:1px solid #eef2fb; }
.factor-table tr:last-child td { border-bottom:none; }
.factor-table tr:nth-child(even) td { background:#f4f7fb; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a2a6c 0%, #12203d 100%) !important;
}
[data-testid="stSidebar"] * { color: #ffffff !important; }
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3
    { color: #b8ccf4 !important; font-family:'DM Serif Display',serif !important; }
[data-testid="stSidebar"] hr  { border-color: rgba(255,255,255,0.15) !important; }
[data-testid="stSidebar"] th  { color:#b8ccf4 !important; background:rgba(255,255,255,0.08) !important; }
[data-testid="stSidebar"] td  { color:rgba(255,255,255,0.85) !important; }

/* ── Disclaimer ── */
.disclaimer {
    background: rgba(46,91,189,0.06); border:1px solid #c5d3ee;
    border-radius:10px; padding:0.9rem 1.2rem;
    font-size:0.82rem; color:#4a5568 !important; margin-top:1.5rem;
}

/* ── Widget tweaks ── */
.stSlider > div > div > div > div { background: #2e5bbd !important; }
div[data-baseweb="select"] > div  { border-color:#c5d3ee !important; border-radius:8px !important; }
div[data-baseweb="input"]  > div  { border-color:#c5d3ee !important; border-radius:8px !important; }
</style>
""", unsafe_allow_html=True)


# ── Load model artifacts ──────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")

@st.cache_resource
def load_artifacts():
    m    = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
    s    = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    f    = joblib.load(os.path.join(MODEL_DIR, "features.pkl"))
    meta = joblib.load(os.path.join(MODEL_DIR, "meta.pkl"))
    return m, s, f, meta

try:
    model, scaler, features, meta = load_artifacts()
    THRESHOLD = meta["best_threshold"]
    PROB_MIN  = meta["prob_min"]
    PROB_MAX  = meta["prob_max"]
    MODEL_NAME = meta["model_name"]
except Exception as err:
    st.error(f"❌ Could not load model artifacts.\nRun `notebooks/credit_default_analysis.py` first.\n\n`{err}`")
    st.stop()


# ── Encoding helpers ──────────────────────────────────────────────────────────
PAY_OPTIONS = {
    "-2 — No credit use":        -2,
    "-1 — Paid in full":         -1,
    " 0 — Revolving credit":      0,
    " 1 — 1 month delay":         1,
    " 2 — 2 month delay":         2,
    " 3 — 3 month delay":         3,
    " 4 — 4 month delay":         4,
    " 5 — 5 month delay":         5,
    " 6 — 6+ month delay":        6,
}

EDU_OPTIONS = {
    "Graduate School":  1,
    "University":       2,
    "High School":      3,
    "Others":           4,
}

MAR_OPTIONS = {
    "Married":  1,
    "Single":   2,
    "Others":   3,
}

SEX_OPTIONS = {
    "Male":   1,
    "Female": 2,
}


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 💳 About")
    st.markdown("""
Predicts whether a credit card holder will **default on payment next month**.

Trained on the **UCI Default of Credit Card Clients** dataset (Taiwan, 2005) — 30,000 clients.
""")
    st.markdown("---")
    st.markdown("### Model Performance")
    st.markdown(f"""
| Metric    | Score |
|-----------|-------|
| ROC-AUC   | 0.778 |
| F1-Score  | 0.551 |
| Recall    | 0.604 |
| Threshold | {THRESHOLD:.3f} |
| Algorithm | {MODEL_NAME} |
""")
    st.markdown("---")
    st.markdown("### Top Risk Factors")
    st.markdown("""
1. Most recent payment status (PAY_1)
2. Max recent delay (last 3 months)
3. Number of delayed months
4. Average payment delay
5. Previous month payment status
6. Payment-to-bill ratio
""")
    st.markdown("---")
    st.caption("🎓 Data Science Certification Project")


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <h1>💳 Credit Card Default Risk Predictor</h1>
    <p>Enter client details across the sections below and click <strong>Run Prediction</strong> to assess default risk.</p>
</div>
""", unsafe_allow_html=True)


# ── INPUT FORM ────────────────────────────────────────────────────────────────
row1_left, row1_right = st.columns(2, gap="large")
row2_left, row2_right = st.columns(2, gap="large")


# ══ CARD 1 — Client Profile ═══════════════════════════════════════════════════
with row1_left:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">👤 Client Profile</p>', unsafe_allow_html=True)

    sex_label = st.selectbox("Gender", list(SEX_OPTIONS.keys()))
    edu_label = st.selectbox("Education Level", list(EDU_OPTIONS.keys()), index=1)
    mar_label = st.selectbox("Marital Status", list(MAR_OPTIONS.keys()))
    age       = st.slider("Age", 21, 79, 35)

    st.markdown('<p class="section-title" style="margin-top:1.2rem">💰 Credit Information</p>',
                unsafe_allow_html=True)
    limit_bal = st.slider("Credit Limit (NT$)", 10_000, 1_000_000, 150_000, step=10_000,
                          help="Approved credit amount in New Taiwan Dollars")
    st.markdown(f"""
    <div style="background:#eef2fb;border-radius:8px;padding:0.7rem 1rem;
                border:1px solid #d0dcf5;margin-top:0.5rem;font-size:0.85rem;">
        <span style="color:#4a5568">Credit Limit: </span>
        <strong style="color:#1a2a6c">NT$ {limit_bal:,}</strong>
        <span style="color:#4a5568"> (≈ USD {limit_bal//30:,})</span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ══ CARD 2 — Payment History ═══════════════════════════════════════════════════
with row1_right:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">📅 Payment Status History</p>', unsafe_allow_html=True)
    st.caption("Payment status for each of the last 6 months (most recent first).")

    pc1, pc2 = st.columns(2)
    with pc1:
        pay1_label = st.selectbox("Sep (most recent)", list(PAY_OPTIONS.keys()), index=2, key="p1")
        pay3_label = st.selectbox("Jul",               list(PAY_OPTIONS.keys()), index=2, key="p3")
        pay5_label = st.selectbox("May",               list(PAY_OPTIONS.keys()), index=2, key="p5")
    with pc2:
        pay2_label = st.selectbox("Aug",               list(PAY_OPTIONS.keys()), index=2, key="p2")
        pay4_label = st.selectbox("Jun",               list(PAY_OPTIONS.keys()), index=2, key="p4")
        pay6_label = st.selectbox("Apr",               list(PAY_OPTIONS.keys()), index=2, key="p6")

    pay_vals = [PAY_OPTIONS[l] for l in [pay1_label, pay2_label, pay3_label,
                                          pay4_label, pay5_label, pay6_label]]
    delay_months = sum(1 for v in pay_vals if v >= 1)
    avg_delay    = np.mean(pay_vals)
    delay_color  = "#c0392b" if delay_months >= 2 else ("#d4ac0d" if delay_months == 1 else "#1e8449")

    st.markdown(f"""
    <div style="display:flex;gap:1rem;margin-top:0.8rem;">
        <div style="flex:1;background:#eef2fb;border-radius:8px;padding:0.7rem 1rem;
                    border:1px solid #d0dcf5;text-align:center;">
            <div style="font-size:1.5rem;font-weight:700;color:{delay_color}">{delay_months}</div>
            <div style="font-size:0.72rem;color:#4a5568;text-transform:uppercase;
                        letter-spacing:0.07em">Delayed Months</div>
        </div>
        <div style="flex:1;background:#eef2fb;border-radius:8px;padding:0.7rem 1rem;
                    border:1px solid #d0dcf5;text-align:center;">
            <div style="font-size:1.5rem;font-weight:700;color:{delay_color}">{avg_delay:.1f}</div>
            <div style="font-size:0.72rem;color:#4a5568;text-transform:uppercase;
                        letter-spacing:0.07em">Avg Delay</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ══ CARD 3 — Bill Amounts ══════════════════════════════════════════════════════
with row2_left:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">🧾 Monthly Bill Statements (NT$)</p>', unsafe_allow_html=True)
    st.caption("Statement balance at end of each month (most recent first).")

    bc1, bc2 = st.columns(2)
    with bc1:
        bill1 = st.number_input("Sep (most recent)", 0, 1_000_000, 51_000, step=1000, key="b1")
        bill3 = st.number_input("Jul",               0, 1_000_000, 49_000, step=1000, key="b3")
        bill5 = st.number_input("May",               0, 1_000_000, 47_000, step=1000, key="b5")
    with bc2:
        bill2 = st.number_input("Aug",               0, 1_000_000, 50_000, step=1000, key="b2")
        bill4 = st.number_input("Jun",               0, 1_000_000, 48_000, step=1000, key="b4")
        bill6 = st.number_input("Apr",               0, 1_000_000, 46_000, step=1000, key="b6")

    total_bill  = bill1 + bill2 + bill3 + bill4 + bill5 + bill6
    utilisation = min(total_bill / (limit_bal * 6 + 1), 3.0)
    bill_trend  = bill1 - bill6
    util_color  = "#c0392b" if utilisation > 0.8 else ("#d4ac0d" if utilisation > 0.5 else "#1e8449")

    st.markdown(f"""
    <div style="display:flex;gap:1rem;margin-top:0.8rem;">
        <div style="flex:1;background:#eef2fb;border-radius:8px;padding:0.7rem 1rem;
                    border:1px solid #d0dcf5;text-align:center;">
            <div style="font-size:1.3rem;font-weight:700;color:#1a2a6c">NT${total_bill//1000}k</div>
            <div style="font-size:0.72rem;color:#4a5568;text-transform:uppercase;
                        letter-spacing:0.07em">Total 6-Month Bill</div>
        </div>
        <div style="flex:1;background:#eef2fb;border-radius:8px;padding:0.7rem 1rem;
                    border:1px solid #d0dcf5;text-align:center;">
            <div style="font-size:1.3rem;font-weight:700;color:{util_color}">{utilisation:.1%}</div>
            <div style="font-size:0.72rem;color:#4a5568;text-transform:uppercase;
                        letter-spacing:0.07em">Utilisation Rate</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ══ CARD 4 — Payment Amounts ══════════════════════════════════════════════════
with row2_right:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">💸 Monthly Payments Made (NT$)</p>', unsafe_allow_html=True)
    st.caption("Actual payment amount made each month (most recent first).")

    pc1, pc2 = st.columns(2)
    with pc1:
        pamt1 = st.number_input("Sep (most recent)", 0, 500_000, 2_000, step=500, key="pa1")
        pamt3 = st.number_input("Jul",               0, 500_000, 1_500, step=500, key="pa3")
        pamt5 = st.number_input("May",               0, 500_000, 1_000, step=500, key="pa5")
    with pc2:
        pamt2 = st.number_input("Aug",               0, 500_000, 2_000, step=500, key="pa2")
        pamt4 = st.number_input("Jun",               0, 500_000, 1_000, step=500, key="pa4")
        pamt6 = st.number_input("Apr",               0, 500_000, 1_000, step=500, key="pa6")

    total_paid    = pamt1 + pamt2 + pamt3 + pamt4 + pamt5 + pamt6
    payment_ratio = min(total_paid / (total_bill + 1), 5.0)
    pay_color     = "#1e8449" if payment_ratio >= 0.1 else ("#d4ac0d" if payment_ratio >= 0.03 else "#c0392b")

    st.markdown(f"""
    <div style="display:flex;gap:1rem;margin-top:0.8rem;">
        <div style="flex:1;background:#eef2fb;border-radius:8px;padding:0.7rem 1rem;
                    border:1px solid #d0dcf5;text-align:center;">
            <div style="font-size:1.3rem;font-weight:700;color:#1a2a6c">NT${total_paid//1000}k</div>
            <div style="font-size:0.72rem;color:#4a5568;text-transform:uppercase;
                        letter-spacing:0.07em">Total 6-Month Paid</div>
        </div>
        <div style="flex:1;background:#eef2fb;border-radius:8px;padding:0.7rem 1rem;
                    border:1px solid #d0dcf5;text-align:center;">
            <div style="font-size:1.3rem;font-weight:700;color:{pay_color}">{payment_ratio:.1%}</div>
            <div style="font-size:0.72rem;color:#4a5568;text-transform:uppercase;
                        letter-spacing:0.07em">Payment/Bill Ratio</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ── Predict button ────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
_, btn_col, _ = st.columns([2, 3, 2])
with btn_col:
    predict_btn = st.button("🔍  Run Prediction", use_container_width=True, type="primary")


# ── Feature assembly ──────────────────────────────────────────────────────────
def build_features() -> pd.DataFrame:
    pay_list  = [PAY_OPTIONS[l] for l in [pay1_label, pay2_label, pay3_label,
                                           pay4_label, pay5_label, pay6_label]]
    bill_list = [bill1, bill2, bill3, bill4, bill5, bill6]
    pamt_list = [pamt1, pamt2, pamt3, pamt4, pamt5, pamt6]

    t_bill  = sum(bill_list)
    t_paid  = sum(pamt_list)
    util    = min(t_bill / (limit_bal * 6 + 1), 3.0)
    p_ratio = min(t_paid / (t_bill + 1), 5.0)
    avg_pay = float(np.mean(pay_list))
    n_delay = sum(1 for v in pay_list if v >= 1)
    max_rec = max(pay_list[:3])          # last 3 months
    b_trend = bill_list[0] - bill_list[5]
    lim_age = limit_bal / (age + 1)

    raw = {
        "LIMIT_BAL":  limit_bal,
        "SEX":        SEX_OPTIONS[sex_label],
        "EDUCATION":  EDU_OPTIONS[edu_label],
        "MARRIAGE":   MAR_OPTIONS[mar_label],
        "AGE":        age,
        "PAY_1":      pay_list[0],
        "PAY_2":      pay_list[1],
        "PAY_3":      pay_list[2],
        "PAY_4":      pay_list[3],
        "PAY_5":      pay_list[4],
        "PAY_6":      pay_list[5],
        "BILL_AMT1":  bill_list[0],
        "BILL_AMT2":  bill_list[1],
        "BILL_AMT3":  bill_list[2],
        "BILL_AMT4":  bill_list[3],
        "BILL_AMT5":  bill_list[4],
        "BILL_AMT6":  bill_list[5],
        "PAY_AMT1":   pamt_list[0],
        "PAY_AMT2":   pamt_list[1],
        "PAY_AMT3":   pamt_list[2],
        "PAY_AMT4":   pamt_list[3],
        "PAY_AMT5":   pamt_list[4],
        "PAY_AMT6":   pamt_list[5],
        "avg_pay_delay":    avg_pay,
        "delay_months":     n_delay,
        "total_bill":       t_bill,
        "total_paid":       t_paid,
        "utilisation":      util,
        "payment_ratio":    p_ratio,
        "max_recent_delay": max_rec,
        "bill_trend":       b_trend,
        "limit_age_ratio":  lim_age,
    }
    return pd.DataFrame([raw])[features]


# ── Prediction & results ──────────────────────────────────────────────────────
if predict_btn:
    with st.spinner("Analysing client profile…"):
        try:
            input_df     = build_features()
            input_scaled = scaler.transform(input_df)
            raw_proba    = model.predict_proba(input_scaled)[0]
            risk_score   = float(np.clip(raw_proba[1], 0.0, 1.0))
            safe_score   = float(np.clip(raw_proba[0], 0.0, 1.0))
            risk_pct     = risk_score * 100
            safe_pct     = safe_score * 100
            prediction   = 1 if risk_score >= THRESHOLD else 0
            gauge_pct    = float(np.clip(
                (risk_score - PROB_MIN) / (PROB_MAX - PROB_MIN) * 100, 2.0, 100.0
            ))
        except Exception as err:
            st.error(f"Prediction failed: {err}")
            st.stop()

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("---")

    # ── Outcome banner ────────────────────────────────────────────────
    if prediction == 1:
        st.markdown("""
        <div class="result-high">
            <p class="result-title">⚠️ HIGH RISK — Default likely next month</p>
            <p class="result-sub">This client's payment behaviour and credit profile indicate a
            significant probability of defaulting. Enhanced monitoring or risk mitigation measures
            are recommended.</p>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="result-low">
            <p class="result-title">✅ LOW RISK — No default expected next month</p>
            <p class="result-sub">This client's profile suggests they are likely to meet their
            next payment obligation. Standard account management applies.</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Metric cards ──────────────────────────────────────────────────
    prob_color = "#c0392b" if prediction == 1 else "#1e8449"
    risk_cat   = "High 🔴" if risk_pct >= THRESHOLD * 100 else (
                 "Moderate 🟡" if risk_pct >= 25 else "Low 🟢")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color:{prob_color}">{risk_pct:.1f}%</div>
            <div class="metric-label">Default Probability</div>
        </div>""", unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{safe_pct:.1f}%</div>
            <div class="metric-label">No-Default Probability</div>
        </div>""", unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="font-size:1.4rem">{risk_cat}</div>
            <div class="metric-label">Risk Category</div>
        </div>""", unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="font-size:1rem">XGB · {THRESHOLD:.3f}</div>
            <div class="metric-label">Model · Threshold</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Risk gauge ────────────────────────────────────────────────────
    if gauge_pct < 33:
        gcls, gcol, glbl = "gauge-low",  "color:#1e8449", "Low Risk"
    elif gauge_pct < 66:
        gcls, gcol, glbl = "gauge-mid",  "color:#d4ac0d", "Moderate Risk"
    else:
        gcls, gcol, glbl = "gauge-high", "color:#c0392b", "High Risk"

    st.markdown(f"""
    <div style="margin-bottom:1.5rem;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.3rem;">
            <span style="font-size:0.78rem;font-weight:600;text-transform:uppercase;
                         letter-spacing:0.1em;color:#4a5568;">Default Risk Gauge</span>
            <span style="font-size:0.82rem;{gcol};font-weight:600">{glbl} · {risk_pct:.1f}%</span>
        </div>
        <div class="gauge-track">
            <div class="{gcls}" style="width:{gauge_pct:.1f}%"></div>
        </div>
        <div style="display:flex;justify-content:space-between;font-size:0.72rem;
                    color:#829497;margin-top:0.2rem;">
            <span>Low ({int(PROB_MIN*100)}%)</span>
            <span>Threshold ({int(THRESHOLD*100)}%)</span>
            <span>High ({int(PROB_MAX*100)}%)</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Detail columns ────────────────────────────────────────────────
    res_left, res_right = st.columns([1.3, 1], gap="large")

    with res_left:
        st.markdown('<p class="section-title">🔑 Key Risk Factors</p>', unsafe_allow_html=True)
        pay1_val = PAY_OPTIONS[pay1_label]
        factors  = [
            ("Most Recent Pay Status",  pay1_label.strip(),
             "⚠️ Delayed" if pay1_val >= 2 else ("⚡ Revolving" if pay1_val == 0 else "✅ OK")),
            ("Months with Delay",       delay_months,
             "⚠️ High"    if delay_months >= 2 else ("⚡ Watch"   if delay_months == 1 else "✅ None")),
            ("Avg Payment Delay",       f"{avg_delay:.1f}",
             "⚠️ High"    if avg_delay >= 1 else "✅ Normal"),
            ("Credit Limit",            f"NT${limit_bal:,}",
             "⚠️ Low"     if limit_bal <= 50_000 else "✅ Normal"),
            ("Utilisation Rate",        f"{utilisation:.1%}",
             "⚠️ High"    if utilisation > 0.8 else ("⚡ Moderate" if utilisation > 0.5 else "✅ Low")),
            ("Payment / Bill Ratio",    f"{payment_ratio:.1%}",
             "⚠️ Very low" if payment_ratio < 0.03 else ("⚡ Low" if payment_ratio < 0.1 else "✅ OK")),
            ("Bill Trend (Sep vs Apr)", f"NT${bill_trend:+,}",
             "⚠️ Rising"  if bill_trend > 5_000 else ("✅ Stable" if abs(bill_trend) <= 5_000 else "📉 Falling")),
            ("Age",                     age, "—"),
        ]
        rows = "".join(
            f"<tr><td>{n}</td><td><strong>{v}</strong></td><td>{s}</td></tr>"
            for n, v, s in factors
        )
        st.markdown(f"""
        <table class="factor-table">
            <thead><tr><th>Factor</th><th>Value</th><th>Status</th></tr></thead>
            <tbody>{rows}</tbody>
        </table>""", unsafe_allow_html=True)

    with res_right:
        st.markdown('<p class="section-title">📋 Prediction Summary</p>', unsafe_allow_html=True)
        outcome_txt = "⚠️ HIGH Risk — Default likely" if prediction == 1 \
                      else "✅ LOW Risk — No default expected"
        st.markdown(f"""
        <div style="background:#eef2fb;border-radius:12px;
                    padding:1.4rem;border:1px solid #d0dcf5;">
            <div style="font-size:1rem;font-weight:700;margin-bottom:1rem;
                        color:{prob_color}">{outcome_txt}</div>
            <table style="width:100%;font-size:0.87rem;border-collapse:collapse;">
                <tr><td style="padding:0.35rem 0;color:#4a5568">Gender</td>
                    <td style="font-weight:600;text-align:right">{sex_label}</td></tr>
                <tr><td style="padding:0.35rem 0;color:#4a5568">Education</td>
                    <td style="font-weight:600;text-align:right">{edu_label}</td></tr>
                <tr><td style="padding:0.35rem 0;color:#4a5568">Marital Status</td>
                    <td style="font-weight:600;text-align:right">{mar_label}</td></tr>
                <tr><td style="padding:0.35rem 0;color:#4a5568">Age</td>
                    <td style="font-weight:600;text-align:right">{age}</td></tr>
                <tr><td style="padding:0.35rem 0;color:#4a5568">Credit Limit</td>
                    <td style="font-weight:600;text-align:right">NT$ {limit_bal:,}</td></tr>
                <tr><td style="padding:0.35rem 0;color:#4a5568">Delayed Months</td>
                    <td style="font-weight:600;text-align:right">{delay_months} / 6</td></tr>
                <tr style="border-top:2px solid #d0dcf5;">
                    <td style="padding:0.6rem 0 0.2rem;color:#4a5568;font-weight:600">Risk Score</td>
                    <td style="font-size:1.3rem;font-weight:700;text-align:right;
                               color:{prob_color}">{risk_pct:.1f}%</td></tr>
                <tr><td style="padding:0.2rem 0;color:#4a5568;font-size:0.8rem">Threshold</td>
                    <td style="font-size:0.8rem;text-align:right;color:#4a5568">
                        {int(THRESHOLD*100)}% (F1-optimised)</td></tr>
            </table>
        </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="disclaimer">
        ⚠️ <strong>Educational Use Only.</strong> This tool was developed as part of a Data Science
        certification project using publicly available data. Predictions must <em>not</em> be used
        for actual credit decisions. Real-world credit assessment requires regulatory compliance and
        additional data sources.
    </div>
    """, unsafe_allow_html=True)

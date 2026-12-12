import joblib
import numpy as np
import pandas as pd
import streamlit as st

# 1. Page Configuration
st.set_page_config(
    page_title="Home Credit Payment Difficulty Predictor",
    page_icon="🏦",
    layout="wide"
)

# 2. Load Saved Pipeline Bundle (cached so it loads once)
@st.cache_resource
def load_pipeline():
    return joblib.load("models/home_credit_xgboost_pipeline.joblib")

bundle = load_pipeline()
model = bundle["model"]
scaler = bundle["scaler"]
cols_to_scale = bundle["cols_to_scale"]
feature_columns = bundle["feature_columns"]
num_medians = bundle["num_medians"]
cat_modes = bundle["cat_modes"]
cap_limits = bundle["cap_limits"]
skewed_cols = bundle["skewed_cols"]
nominal_cols = bundle["nominal_cols"]
threshold = bundle.get("threshold", 0.60)
scale_weight = bundle.get("scale_weight", 11.39)

# 3. Header
st.title("🏦 Home Credit Payment Difficulty Prediction")
st.markdown(
    "Enter loan applicant details below to estimate the likelihood of early installment payment difficulties (**Tuned XGBoost ROC-AUC: 0.7740**)."
)
st.divider()

# 4. User Input Form
with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("👤 Applicant Profile")
        age_years = st.slider("Age (Years)", min_value=18, max_value=75, value=35)
        code_gender = st.selectbox("Gender", ["F", "M"])
        education_type = st.selectbox(
            "Education Level",
            [
                "Secondary / secondary special",
                "Higher education",
                "Incomplete higher",
                "Lower secondary",
                "Academic degree"
            ]
        )
        income_type = st.selectbox(
            "Income Source",
            ["Working", "Commercial associate", "Pensioner", "State servant", "Unemployed"]
        )
        employed_years = st.number_input("Years Employed", min_value=0.0, max_value=50.0, value=5.0, step=0.5)
        flag_own_car = st.selectbox("Owns a Car?", ["N", "Y"])
        flag_own_realty = st.selectbox("Owns Real Estate?", ["Y", "N"])

    with col2:
        st.subheader("💰 Loan & Income Details")
        contract_type = st.selectbox("Loan Contract Type", ["Cash loans", "Revolving loans"])
        amt_income = st.number_input("Annual Income (₹)", min_value=10000.0, max_value=2000000.0, value=150000.0, step=5000.0)
        amt_credit = st.number_input("Requested Credit Amount (₹)", min_value=10000.0, max_value=4000000.0, value=500000.0, step=10000.0)
        amt_annuity = st.number_input("Annual Loan Annuity (₹)", min_value=1000.0, max_value=300000.0, value=25000.0, step=1000.0)
        amt_goods_price = st.number_input("Goods Price (₹)", min_value=10000.0, max_value=4000000.0, value=450000.0, step=10000.0)
        region_rating = st.selectbox("Region Rating (1 = Best, 3 = Worst)", [1, 2, 3], index=1)

    with col3:
        st.subheader("📊 External Scores & Credit Bureau")
        ext_source_1 = st.slider("External Credit Score 1", 0.0, 1.0, 0.50, 0.01)
        ext_source_2 = st.slider("External Credit Score 2", 0.0, 1.0, 0.55, 0.01)
        ext_source_3 = st.slider("External Credit Score 3", 0.0, 1.0, 0.50, 0.01)
        bureau_loan_count = st.number_input("Past Credit Bureau Loans", min_value=0, max_value=50, value=3)
        bureau_total_credit = st.number_input("Total Bureau Credit (₹)", min_value=0.0, max_value=5000000.0, value=200000.0, step=10000.0)
        bureau_total_debt = st.number_input("Total Bureau Debt (₹)", min_value=0.0, max_value=5000000.0, value=50000.0, step=5000.0)
        prev_app_count = st.number_input("Previous Home Credit Applications", min_value=0, max_value=50, value=2)

    submitted = st.form_submit_button("🔍 Predict Payment Difficulty Risk", use_container_width=True)

# 5. Preprocessing & Prediction Logic
if submitted:
    # Start with baseline median/mode values for all raw features
    input_dict = {}
    input_dict.update(num_medians)
    input_dict.update(cat_modes)

    # Override with user inputs
    input_dict["AGE_YEARS"] = float(age_years)
    input_dict["EMPLOYED_YEARS"] = float(employed_years)
    input_dict["DAYS_EMPLOYED_ANOM"] = 1 if income_type == "Pensioner" else 0
    input_dict["CODE_GENDER"] = code_gender
    input_dict["NAME_EDUCATION_TYPE"] = education_type
    input_dict["NAME_INCOME_TYPE"] = income_type
    input_dict["FLAG_OWN_CAR"] = flag_own_car
    input_dict["FLAG_OWN_REALTY"] = flag_own_realty
    input_dict["NAME_CONTRACT_TYPE"] = contract_type
    input_dict["AMT_INCOME_TOTAL"] = float(amt_income)
    input_dict["AMT_CREDIT"] = float(amt_credit)
    input_dict["AMT_ANNUITY"] = float(amt_annuity)
    input_dict["AMT_GOODS_PRICE"] = float(amt_goods_price)
    input_dict["REGION_RATING_CLIENT"] = int(region_rating)
    input_dict["REGION_RATING_CLIENT_W_CITY"] = int(region_rating)
    input_dict["EXT_SOURCE_1"] = float(ext_source_1)
    input_dict["EXT_SOURCE_2"] = float(ext_source_2)
    input_dict["EXT_SOURCE_3"] = float(ext_source_3)
    input_dict["BUREAU_LOAN_COUNT"] = float(bureau_loan_count)
    input_dict["BUREAU_TOTAL_CREDIT"] = float(bureau_total_credit)
    input_dict["BUREAU_TOTAL_DEBT"] = float(bureau_total_debt)
    input_dict["PREV_APP_COUNT"] = float(prev_app_count)

    df_in = pd.DataFrame([input_dict])

    # Recompute engineered ratios
    df_in["CREDIT_INCOME_RATIO"] = df_in["AMT_CREDIT"] / (df_in["AMT_INCOME_TOTAL"] + 1)
    df_in["ANNUITY_INCOME_RATIO"] = df_in["AMT_ANNUITY"] / (df_in["AMT_INCOME_TOTAL"] + 1)
    df_in["PAYMENT_RATE"] = df_in["AMT_ANNUITY"] / (df_in["AMT_CREDIT"] + 1)
    df_in["GOODS_CREDIT_RATIO"] = df_in["AMT_GOODS_PRICE"] / (df_in["AMT_CREDIT"] + 1)
    df_in["EMPLOYED_TO_AGE_RATIO"] = df_in["EMPLOYED_YEARS"] / (df_in["AGE_YEARS"] + 1)
    df_in["EXT_SOURCE_MEAN"] = df_in[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1)
    df_in["EXT_SOURCE_STD"] = df_in[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].std(axis=1).fillna(0)
    df_in["BUREAU_DEBT_CREDIT_RATIO"] = df_in["BUREAU_TOTAL_DEBT"] / (df_in["BUREAU_TOTAL_CREDIT"] + 1)

    # Apply 99th percentile caps
    for col, upper_limit in cap_limits.items():
        if col in df_in.columns:
            df_in[col] = np.clip(df_in[col], a_min=None, a_max=upper_limit)

    # Apply log1p transforms
    for col in skewed_cols:
        if col in df_in.columns:
            df_in[col] = np.log1p(df_in[col])

    # Apply binary & ordinal mappings
    binary_mapping = {
        "NAME_CONTRACT_TYPE": {"Cash loans": 0, "Revolving loans": 1},
        "CODE_GENDER": {"F": 0, "M": 1},
        "FLAG_OWN_CAR": {"N": 0, "Y": 1},
        "FLAG_OWN_REALTY": {"N": 0, "Y": 1},
        "EMERGENCYSTATE_MODE": {"No": 0, "Yes": 1}
    }
    for col, mapping in binary_mapping.items():
        if col in df_in.columns:
            df_in[col] = df_in[col].map(mapping)

    edu_mapping = {
        "Lower secondary": 0,
        "Secondary / secondary special": 1,
        "Incomplete higher": 2,
        "Higher education": 3,
        "Academic degree": 4
    }
    df_in["NAME_EDUCATION_TYPE"] = df_in["NAME_EDUCATION_TYPE"].map(edu_mapping)

    # One-hot encode & align columns to exact training order
    df_encoded = pd.get_dummies(df_in, columns=nominal_cols, drop_first=True, dtype=int)
    df_encoded = df_encoded.reindex(columns=feature_columns, fill_value=0)

    # Apply StandardScaler
    df_encoded[cols_to_scale] = scaler.transform(df_encoded[cols_to_scale])

    # Generate Weighted Score & True Calibrated Probability
    raw_score = float(model.predict_proba(df_encoded)[:, 1][0])
    true_prob = raw_score / (raw_score + scale_weight * (1 - raw_score))

    # Display Results
    st.divider()
    st.subheader("📋 Payment Difficulty Assessment Result")
    res_col1, res_col2, res_col3 = st.columns(3)

    with res_col1:
        st.metric("Estimated Payment Difficulty Risk", f"{true_prob * 100:.1f}%")

    with res_col2:
        if raw_score < 0.35:
            st.success("✅ **LOW RISK** — No Payment Difficulties Expected (Eligible for Approval)")
        elif raw_score < threshold:
            st.warning("⚠️ **MODERATE RISK** — Manual Underwriting Review Advised")
        else:
            st.error("🚨 **HIGH RISK** — High Likelihood of Payment Difficulties")

    with res_col3:
        st.metric("Model Decision Score (Cutoff: {:.2f})".format(threshold), f"{raw_score:.2f}")
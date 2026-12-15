# 🏦 Home Credit Payment Difficulty Prediction & Underwriting BI Suite

End-to-end machine learning pipeline, interactive Streamlit underwriting app, and 2-page Power BI executive dashboard to predict and analyze **early installment payment difficulties** (`TARGET = 1`, defined as a late payment exceeding *X* days on at least one of the first *Y* loan installments) versus all other cases (`TARGET = 0`).

## 🔗 Live Demos
- **Interactive ML Credit Risk Predictor (Streamlit):** [Launch Live App](https://home-credit-risk-predictor.streamlit.app/)
- **Interactive Executive BI Dashboard (Power BI):** [View Live Dashboard](https://app.powerbi.com/view?r=eyJrIjoiNWFhN2Q1ZTktNGI0YS00MDYyLThkYjQtM2E5ZGIxZDBkODJjIiwidCI6ImM2ZTU0OWIzLTVmNDUtNDAzMi1hYWU5LWQ0MjQ0ZGM1YjJjNCJ9)

## 📊 Business Problem & Dataset
- **Objective:** Help lenders evaluate credit risk for applicants with limited or non-traditional credit histories while balancing risk capture (Recall) against false rejections and financial loss.
- **Data:** 307,511 loan applications integrated across 8 relational SQLite tables (application data, credit bureau history, previous applications, POS/cash balance, installments, and credit card balances).
- **Class Imbalance:** ~91.9% No Payment Difficulties (`0`) vs. ~8.1% Payment Difficulties (`1`), handled using `scale_pos_weight` (`~11.39`) and post-prediction Bayes probability calibration.

## 📈 Power BI Executive Dashboard Preview
Built an interactive 2-page Power BI report (`₹184.21B` total credit exposure, `₹13.85B` exposure at risk) featuring dynamic DAX variance benchmarks (`Risk vs Baseline`), custom hover tooltips (`Risk Tooltip`), and underwriting risk segmentation:

### 1. Executive Summary
![Executive Summary](powerbi/dashboard/executive_summary.png)

### 2. Risk Drivers
![Risk Drivers](powerbi/dashboard/risk_drivers.png)

## 🗂️ Project Structure
```text
├── notebooks/
│   ├── 01_eda_and_data_extraction.ipynb
│   ├── 02_relational_feature_aggregation.ipynb
│   ├── 03_baseline_models.ipynb
│   ├── 04_feature_engineering_and_preprocessing.ipynb
│   ├── 05_modeling_and_pipeline_saving.ipynb
│   └── 06_powerbi_data_export.ipynb
├── models/
│   └── home_credit_xgboost_pipeline.joblib
├── powerbi/
│   ├── dashboard/
│   │   ├── executive_summary.png
│   │   └── risk_drivers.png
│   ├── icons/
│   └── powerbifile/
│       ├── Home_Credit_Risk_Dashboard.pbix
│       └── Home_Credit_Risk_Dashboard.pdf
├── app.py
├── requirements.txt
└── README.md
```

## 🏆 Model Performance & Key Risk Drivers
- **Best Model:** Hyperparameter-Tuned XGBoost Classifier
- **Test ROC-AUC:** **0.7740**
- **Decision Strategy:** Cost-sensitive probability thresholding (`0.60` cutoff on weighted score, capturing **54% of payment difficulty cases**) paired with Bayes prior calibration for realistic risk percentage display in production.
- **Top Risk Drivers:** External credit bureau scores (`EXT_SOURCE_MEAN`, `EXT_SOURCE_3`, `EXT_SOURCE_2`), loan payment rate (`AMT_ANNUITY / AMT_CREDIT`), goods-to-credit ratio, age/employment stability, and loan product type (`Cash loans` at `8.35%` risk vs. `Revolving loans` at `5.48%`).

## 🚀 Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
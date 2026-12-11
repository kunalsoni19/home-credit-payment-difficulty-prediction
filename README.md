# 🏦 Home Credit Payment Difficulty Prediction

End-to-end machine learning pipeline and interactive Streamlit web app to predict whether a loan applicant will experience **early installment payment difficulties** (`TARGET = 1`, defined as a late payment exceeding *X* days on at least one of the first *Y* loan installments) versus all other cases (`TARGET = 0`).

## 📊 Business Problem & Dataset
- **Objective:** Help lenders evaluate credit risk for applicants with limited or non-traditional credit histories while balancing risk capture (Recall) against false rejections.
- **Data:** 307,511 loan applications integrated across 8 relational tables (application data, credit bureau history, previous applications, POS/cash balance, installments, and credit card balances).
- **Class Imbalance:** ~91.9% No Payment Difficulties (`0`) vs. ~8.1% Payment Difficulties (`1`), handled using `scale_pos_weight` and post-prediction Bayes probability calibration.

## 🗂️ Project Structure
```text
├── notebooks/
│   ├── 01_eda_and_data_extraction.ipynb
│   ├── 02_relational_feature_aggregation.ipynb
│   ├── 03_baseline_models.ipynb
│   ├── 04_feature_engineering_and_preprocessing.ipynb
│   └── 05_modeling_and_pipeline_saving.ipynb
├── models/
│   └── home_credit_xgboost_pipeline.joblib
├── app.py
├── requirements.txt
└── README.md
```

## 🏆 Model Performance
- **Best Model:** Hyperparameter-Tuned XGBoost Classifier
- **Test ROC-AUC:** **0.7740**
- **Decision Strategy:** Cost-sensitive probability thresholding (`0.60` cutoff on weighted score) paired with Bayes prior calibration for realistic risk percentage display in production.

## 🚀 Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
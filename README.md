# 🏡 Advanced House Price Prediction Dashboard

## 📌 Project Overview
This project is an advanced Machine Learning web application designed to predict house prices based on property features. It serves as an automated valuation model (AVM) with a fully interactive frontend.

## 🏢 Industry Relevance
Real-estate portals and prop-techs use ML pricing for listings and mortgage underwriting. This project goes beyond basic modeling by implementing automated hyperparameter tuning and explainable AI (XAI) to build trust with end-users.

## 🛠 Tech Stack
- **Machine Learning:** XGBoost Regressor
- **Hyperparameter Tuning:** Optuna
- **Explainable AI (XAI):** SHAP (SHapley Additive exPlanations)
- **Frontend / UI:** Streamlit
- **Data Processing:** Pandas, NumPy, Scikit-learn

## 📈 Model Performance
- Utilized Optuna for Bayesian Optimization to minimize RMSE.
- Extracted feature importance using SHAP TreeExplainer, revealing that Location Quality and Area are the strongest predictors of property value.

## 🚀 How to Run Locally
1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Train the model: `python train.py`
4. Launch the application: `streamlit run app.py`

## 🖼 Screenshots
### 1. Interactive Web Dashboard
*(Add your screenshot of the Streamlit app here)*

### 2. SHAP Feature Importance
![SHAP Summary](images/shap_summary.png)

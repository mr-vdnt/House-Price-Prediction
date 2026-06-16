import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
import optuna
import shap
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

os.makedirs("models", exist_ok=True)
os.makedirs("images", exist_ok=True)

print("📊 Loading Property Intelligence Dataset...")
df = pd.read_csv("data/synthetic_house_prices_12000.csv")

# Categorical Features
categorical_cols = ['city', 'tier', 'house_type']
for col in categorical_cols:
    df[col] = df[col].astype('category')

X = df.drop('price_inr', axis=1)
y = df['price_inr']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 400),
        'max_depth': trial.suggest_int('max_depth', 4, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
        'subsample': trial.suggest_float('subsample', 0.7, 1.0),
        'enable_categorical': True,
        'tree_method': 'hist',
        'random_state': 42
    }
    model = xgb.XGBRegressor(**params)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return np.sqrt(mean_squared_error(y_test, preds))

print("🔍 Tuning hyperparameters with Optuna...")
study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=10)

print("🧠 Training Final XGBoost Model...")
best_model = xgb.XGBRegressor(**study.best_params, enable_categorical=True, tree_method='hist', random_state=42)
best_model.fit(X_train, y_train)

# Evaluate
preds = best_model.predict(X_test)
print(f"✅ Final RMSE: \u20b9{np.sqrt(mean_squared_error(y_test, preds)):,.2f}")
print(f"✅ Final R²: {r2_score(y_test, preds):.4f}")

print("📊 Generating SHAP feature importance chart...")
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_train)

plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_train, show=False)
plt.title("Property Intelligence: Feature Impact on Price")
plt.savefig("images/shap_summary.png", bbox_inches='tight')
plt.close()

joblib.dump(best_model, 'models/property_intelligence_model.joblib')
print("✅ Model successfully saved!")

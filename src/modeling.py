# src/modeling.py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
from xgboost import XGBRegressor, XGBClassifier


def prepare_insurance_data(df: pd.DataFrame, is_regression=True):
    """Preprocesses and splits data for frequency or severity modeling."""
    # Drop raw text IDs and target leaks
    cols_to_drop = ['UnderwrittenCoverID', 'PolicyID', 'TransactionMonth']
    features = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

    # Filter rows based on the actuarial task
    if is_regression:
        # Severity Model: Train only on rows where a claim occurred
        features = features[features['TotalClaims'] > 0]
        y = features['TotalClaims']
    else:
        # Frequency Model: Target is binary classification (1 if claim else 0)
        y = (features['TotalClaims'] > 0).astype(int)

    # Remove target columns from feature space
    features = features.drop(columns=['TotalClaims', 'TotalPremium'],
                             errors='ignore')

    # Simple categorical encoding via pandas get_dummies
    categorical_cols = features.select_dtypes(include=['object']).columns
    features = pd.get_dummies(features, columns=categorical_cols,
                              drop_first=True)

    # Fill missing values cleanly
    features = features.fillna(features.median())

    return train_test_split(features, y, test_size=0.3, random_state=42)


def train_and_evaluate_regressors(X_train, X_test, y_train, y_test):
    """Trains and compares Linear Regression, Random Forest, and XGBoost."""
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=50,
                                                         random_state=42,
                                                         n_jobs=-1),
        "XGBoost Regressor": XGBRegressor(n_estimators=50, random_state=42)
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        results[name] = {"RMSE": rmse, "R2": r2, "model_obj": model}

    return results


def train_and_evaluate_classifiers(X_train, X_test, y_train, y_test):
    """Trains and evaluates frequency classification models."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest Classifier": RandomForestClassifier(n_estimators=50,
                                                           random_state=42,
                                                           n_jobs=-1),
        "XGBoost Classifier": XGBClassifier(n_estimators=50, random_state=42)
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds_proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, preds_proba)
        results[name] = {"ROC-AUC": auc, "model_obj": model}

    return results

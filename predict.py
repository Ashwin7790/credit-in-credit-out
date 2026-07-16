"""
predict.py
Loads the trained model and scores a new applicant.

Usage:
    python src/predict.py
"""

import joblib
import pandas as pd

FEATURES = [
    "age",
    "annual_income",
    "credit_score",
    "existing_loans",
    "debt_to_income",
    "years_employed",
    "missed_payments_last_year",
    "loan_amount_requested",
]


def load_model(path: str = "models/credit_model.joblib"):
    return joblib.load(path)


def predict_applicant(model, applicant: dict) -> dict:
    df = pd.DataFrame([applicant])[FEATURES]
    proba = model.predict_proba(df)[0, 1]
    label = int(proba >= 0.5)
    return {
        "default_probability": round(float(proba), 4),
        "prediction": "HIGH RISK (likely default)" if label else "LOW RISK (likely repay)",
    }


if __name__ == "__main__":
    model = load_model()

    sample_applicant = {
        "age": 34,
        "annual_income": 48000,
        "credit_score": 610,
        "existing_loans": 2,
        "debt_to_income": 0.42,
        "years_employed": 5,
        "missed_payments_last_year": 1,
        "loan_amount_requested": 12000,
    }

    result = predict_applicant(model, sample_applicant)
    print("Applicant:", sample_applicant)
    print("Result:", result)

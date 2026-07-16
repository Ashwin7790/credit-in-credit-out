"""
generate_data.py
Generates a synthetic credit dataset for the Credit In, Credit Out project.

In a real deployment, replace this with a loader for your actual
bank/lending dataset (e.g. from Kaggle's "Give Me Some Credit" or
your institution's internal data warehouse).
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_SAMPLES = 5000


def generate_synthetic_credit_data(n_samples: int = N_SAMPLES) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)

    age = rng.integers(21, 65, n_samples)
    annual_income = rng.normal(55000, 20000, n_samples).clip(15000, 250000)
    credit_score = rng.normal(650, 80, n_samples).clip(300, 850)
    existing_loans = rng.integers(0, 6, n_samples)
    debt_to_income = rng.uniform(0.05, 0.65, n_samples)
    years_employed = rng.integers(0, 35, n_samples)
    missed_payments_last_year = rng.poisson(0.6, n_samples)
    loan_amount_requested = rng.normal(15000, 8000, n_samples).clip(1000, 80000)

    # Latent "risk score" combining factors, plus noise
    risk_score = (
        -0.012 * (credit_score - 650)
        + 2.2 * debt_to_income
        + 0.9 * missed_payments_last_year
        + 0.5 * existing_loans
        - 0.00004 * (annual_income - 55000)
        - 0.05 * years_employed
        + rng.normal(0, 0.4, n_samples)
    )

    default_prob = 1 / (1 + np.exp(-risk_score))
    defaulted = (rng.uniform(0, 1, n_samples) < default_prob).astype(int)

    df = pd.DataFrame(
        {
            "age": age,
            "annual_income": annual_income.round(2),
            "credit_score": credit_score.round(0),
            "existing_loans": existing_loans,
            "debt_to_income": debt_to_income.round(3),
            "years_employed": years_employed,
            "missed_payments_last_year": missed_payments_last_year,
            "loan_amount_requested": loan_amount_requested.round(2),
            "defaulted": defaulted,
        }
    )
    return df


if __name__ == "__main__":
    df = generate_synthetic_credit_data()
    df.to_csv("data/credit_data.csv", index=False)
    print(f"Generated {len(df)} rows -> data/credit_data.csv")
    print(df["defaulted"].value_counts(normalize=True))

# 💳 Credit In, Credit Out

A machine learning pipeline that predicts credit default risk from applicant
financial data — helping answer the question: **if credit goes in, does it
come back out?**

## 🎯 Overview

This project trains a classification model to estimate the probability that
a loan applicant will default, based on features like income, credit score,
existing debt, and payment history. It's built as a clean, extensible
baseline for credit risk scoring.

## 🧠 How It Works

1. **`generate_data.py`** — creates a synthetic dataset of applicants with
   realistic financial features and a simulated default outcome. Swap this
   for a real dataset loader when using actual data.
2. **`train.py`** — trains a `RandomForestClassifier` inside a scikit-learn
   pipeline (with feature scaling), evaluates it, and saves the fitted model.
3. **`predict.py`** — loads the saved model and scores a new applicant,
   returning a default probability and risk label.

## 📂 Project Structure

```
credit-in-credit-out/
├── data/                  # generated/raw datasets
├── models/                # saved trained models
├── src/
│   ├── generate_data.py   # synthetic data generator
│   ├── train.py           # model training + evaluation
│   └── predict.py          # inference on new applicants
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

```bash
git clone https://github.com/AryanSingh2304/credit-in-credit-out.git
cd credit-in-credit-out
pip install -r requirements.txt

# 1. Generate the dataset
python src/generate_data.py

# 2. Train the model
python src/train.py

# 3. Predict on a sample applicant
python src/predict.py
```

## 📊 Example Output

```
Accuracy: 0.79
ROC AUC: 0.82

Result: {'default_probability': 0.60, 'prediction': 'HIGH RISK (likely default)'}
```

## 🔧 Tech Stack

- Python
- pandas / NumPy
- scikit-learn
- SQL (for real-world data extraction/joins in production settings)

## 📌 Roadmap

- [ ] Swap synthetic data for a real credit dataset
- [ ] Add hyperparameter tuning (GridSearchCV / Optuna)
- [ ] Add SHAP-based model explainability
- [ ] Deploy as a REST API (FastAPI)

## 📝 Note

This repo currently uses **synthetic data** to demonstrate the full pipeline
end-to-end. Replace `generate_data.py`'s output with your real dataset to
apply this to production use cases.

## 👤 Author

**Ashwin Shukla** — CS Student
[LinkedIn](https://www.linkedin.com/in/ashwin-shukla-47a339344) · ashwinshukla359@gmail.com

# Cancer Risk Classification using Bayesian Inference

An interactive, 100% local probabilistic machine learning application for cancer risk stratification built with Python, Streamlit, scikit-learn, and Matplotlib. It estimates calibrated posterior probabilities with Gaussian Naïve Bayes, supports custom class priors, visualizes per-feature log-likelihood ratios, and demonstrates sequential Bayes updating across diagnostic tests.

> **Disclaimer:** This project uses synthetic data for educational and portfolio demonstration only. It is not intended for medical diagnosis or clinical decision-making.

## Features
- **Posterior Risk Predictor:** Interactive patient feature controls with real-time posterior probability, risk tiering, and per-feature log-likelihood ratio explanations.
- **Custom Prior Sensitivity:** Override empirical prevalence priors to inspect how baseline risk shifts posterior estimates.
- **Sequential Bayes Updater:** Apply Bayes' rule across one or two diagnostic tests with adjustable sensitivity and specificity.
- **Calibration & Evaluation:** ROC curve, calibration curve, Brier score, recall, accuracy, and confusion matrix on a stratified validation split.
- **Dataset Explorer:** Upload custom CSV datasets matching the schema or export the included 600-row synthetic cohort.

## Tech Stack
- **Python 3.10+**
- **Streamlit** (interactive UI)
- **scikit-learn** (`GaussianNB`, calibration, evaluation metrics)
- **pandas & numpy** (data processing & Bayesian math)
- **matplotlib** (evidence, ROC, calibration, and sequential update plots)

## Project Structure
```text
cancer_risk_bayesian_inference/
├── app.py                   # Streamlit dashboard entry point
├── bayesian_model.py        # Gaussian NB fitting, log-likelihood ratios, Bayes updater
├── requirements.txt         # Open-source Python dependencies
├── README.md                # Project documentation
└── data/
    └── cancer_risk_data.csv # Ready-to-run synthetic screening dataset (600 rows)
```

## Setup & Run
```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

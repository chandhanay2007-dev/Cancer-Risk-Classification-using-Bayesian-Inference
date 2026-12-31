"""Bayesian inference engine for cancer risk classification and calibration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

FEATURE_COLUMNS = [
    "age",
    "bmi",
    "smoking_years",
    "family_history",
    "exercise_hours_wk",
    "biomarker_a",
    "biomarker_b",
    "lesion_score",
]
TARGET_COLUMN = "risk_label"


@dataclass
class EvaluationReport:
    """Container for model evaluation metrics and curve arrays."""

    accuracy: float
    precision: float
    recall: float
    roc_auc: float
    brier_score: float
    confusion: np.ndarray
    fpr: np.ndarray
    tpr: np.ndarray
    prob_true: np.ndarray
    prob_pred: np.ndarray


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate the cancer risk dataset from CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    required = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")
    return df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).reset_index(drop=True)


def fit_bayesian_classifier(
    df: pd.DataFrame,
    prior_high_risk: float | None = None,
    test_size: float = 0.25,
    random_state: int = 42,
) -> tuple[GaussianNB, EvaluationReport, pd.DataFrame, pd.Series]:
    """Fit a Gaussian Naïve Bayes classifier with optional custom class prior."""
    X = df[FEATURE_COLUMNS].astype(float)
    y = df[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    priors = None
    if prior_high_risk is not None:
        p1 = float(np.clip(prior_high_risk, 0.01, 0.99))
        priors = [1.0 - p1, p1]

    model = GaussianNB(priors=priors)
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=8, strategy="uniform")

    report = EvaluationReport(
        accuracy=float(accuracy_score(y_test, y_pred)),
        precision=float(precision_score(y_test, y_pred, zero_division=0)),
        recall=float(recall_score(y_test, y_pred, zero_division=0)),
        roc_auc=float(roc_auc_score(y_test, y_prob)),
        brier_score=float(brier_score_loss(y_test, y_prob)),
        confusion=confusion_matrix(y_test, y_pred),
        fpr=fpr,
        tpr=tpr,
        prob_true=prob_true,
        prob_pred=prob_pred,
    )
    return model, report, X_test, y_test


def compute_posterior_with_contributions(
    model: GaussianNB,
    patient_features: dict[str, float],
) -> dict[str, Any]:
    """Compute posterior risk probability and per-feature log-likelihood ratios."""
    ordered = np.array([[float(patient_features[col]) for col in FEATURE_COLUMNS]])
    probs = model.predict_proba(ordered)[0]
    p_low, p_high = float(probs[0]), float(probs[1])

    # Per-feature Gaussian log-likelihood ratio: log P(x_i | High) - log P(x_i | Low)
    theta = model.theta_
    var = model.var_
    contributions = []
    for idx, col in enumerate(FEATURE_COLUMNS):
        x_val = float(patient_features[col])
        ll_low = -0.5 * (np.log(2.0 * np.pi * var[0, idx]) + ((x_val - theta[0, idx]) ** 2) / var[0, idx])
        ll_high = -0.5 * (np.log(2.0 * np.pi * var[1, idx]) + ((x_val - theta[1, idx]) ** 2) / var[1, idx])
        contributions.append({
            "feature": col,
            "value": x_val,
            "log_likelihood_ratio": float(ll_high - ll_low),
        })

    contrib_df = pd.DataFrame(contributions).sort_values(
        "log_likelihood_ratio", key=lambda s: s.abs(), ascending=False
    )

    if p_high >= 0.65:
        tier = "High Risk"
    elif p_high >= 0.30:
        tier = "Moderate Risk"
    else:
        tier = "Low Risk"

    return {
        "prob_low": p_low,
        "prob_high": p_high,
        "tier": tier,
        "prior_low": float(model.class_prior_[0]),
        "prior_high": float(model.class_prior_[1]),
        "contributions": contrib_df,
    }


def sequential_bayes_update(
    prior_prob: float,
    sensitivity: float,
    specificity: float,
    test_positive: bool,
) -> float:
    """Update disease probability using Bayes' rule for a single diagnostic test."""
    prior = float(np.clip(prior_prob, 1e-6, 1.0 - 1e-6))
    sens = float(np.clip(sensitivity, 1e-6, 1.0 - 1e-6))
    spec = float(np.clip(specificity, 1e-6, 1.0 - 1e-6))

    if test_positive:
        num = sens * prior
        den = num + (1.0 - spec) * (1.0 - prior)
    else:
        num = (1.0 - sens) * prior
        den = num + spec * (1.0 - prior)
    return float(num / den)

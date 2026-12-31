"""Cancer Risk Classification using Bayesian Inference — Interactive Streamlit App.

Provides calibrated posterior risk estimation with Gaussian Naïve Bayes, custom prior
sensitivity controls, per-feature log-likelihood ratio explanations, sequential Bayes
updating for diagnostic tests, and model calibration diagnostics.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from bayesian_model import (
    FEATURE_COLUMNS,
    compute_posterior_with_contributions,
    fit_bayesian_classifier,
    load_dataset,
    sequential_bayes_update,
)

DATA_PATH = Path(__file__).parent / "data" / "cancer_risk_data.csv"

st.set_page_config(
    page_title="Cancer Risk Bayesian Inference",
    page_icon="🩺",
    layout="wide",
)


@st.cache_data
def get_default_data(path_str: str) -> pd.DataFrame:
    """Cache the default synthetic clinical dataset."""
    return load_dataset(path_str)


def main() -> None:
    st.title("🩺 Cancer Risk Classification — Bayesian Inference")
    st.caption(
        "Educational & research prototype using Gaussian Naïve Bayes and explicit Bayes updating. "
        "Not for clinical diagnosis."
    )

    # Sidebar: data & prior settings
    with st.sidebar:
        st.header("Data & Prior Settings")
        uploaded = st.file_uploader(
            "Optional: Upload custom CSV",
            type=["csv"],
            help=f"Required columns: {', '.join(FEATURE_COLUMNS + ['risk_label'])}",
        )
        if uploaded is not None:
            try:
                df = pd.read_csv(uploaded)
                # Validate schema
                missing = set(FEATURE_COLUMNS + ["risk_label"]) - set(df.columns)
                if missing:
                    raise ValueError(f"Missing columns: {sorted(missing)}")
                df = df.dropna(subset=FEATURE_COLUMNS + ["risk_label"]).reset_index(drop=True)
                st.success(f"Loaded {len(df)} records.")
            except Exception as exc:
                st.error(f"Invalid CSV ({exc}). Using default dataset.")
                df = get_default_data(str(DATA_PATH))
        else:
            df = get_default_data(str(DATA_PATH))

        empirical_prior = float(df["risk_label"].mean())
        use_custom_prior = st.checkbox("Override empirical class prior", value=False)
        prior_high = None
        if use_custom_prior:
            prior_high = st.slider(
                "Prior P(High Risk)",
                min_value=0.05,
                max_value=0.90,
                value=round(empirical_prior, 2),
                step=0.01,
            )

        test_size = st.slider("Validation Split", min_value=0.15, max_value=0.40, value=0.25, step=0.05)

    model, report, _, _ = fit_bayesian_classifier(
        df, prior_high_risk=prior_high, test_size=test_size
    )

    # Top KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Dataset Rows", len(df))
    c2.metric("ROC-AUC", f"{report.roc_auc:.3f}")
    c3.metric("Brier Score", f"{report.brier_score:.3f}")
    c4.metric("Recall (High Risk)", f"{report.recall:.3f}")
    c5.metric("Accuracy", f"{report.accuracy:.3f}")

    tab_predict, tab_seq, tab_eval, tab_data = st.tabs(
        ["Patient Risk Predictor", "Sequential Bayes Updater", "Calibration & Metrics", "Dataset Explorer"]
    )

    # Tab 1: Individual patient posterior inference
    with tab_predict:
        st.subheader("Estimate Posterior Cancer Risk")
        col_left, col_right = st.columns(2)
        with col_left:
            age = st.slider("Age (years)", 20, 90, 56)
            bmi = st.slider("BMI", 16.0, 45.0, 27.5, 0.5)
            smoking_years = st.slider("Smoking History (years)", 0, 50, 8)
            family_history = st.selectbox("Family History of Cancer", [0, 1], format_func=lambda v: "Yes (1)" if v == 1 else "No (0)")
        with col_right:
            exercise_hours_wk = st.slider("Exercise (hours/week)", 0.0, 14.0, 2.5, 0.5)
            biomarker_a = st.slider("Biomarker A (normalized)", 0.1, 12.0, 3.2, 0.1)
            biomarker_b = st.slider("Biomarker B (normalized)", 0.1, 12.0, 2.4, 0.1)
            lesion_score = st.slider("Imaging Lesion Score (0–10)", 0.0, 10.0, 3.5, 0.1)

        patient = {
            "age": age,
            "bmi": bmi,
            "smoking_years": smoking_years,
            "family_history": family_history,
            "exercise_hours_wk": exercise_hours_wk,
            "biomarker_a": biomarker_a,
            "biomarker_b": biomarker_b,
            "lesion_score": lesion_score,
        }

        result = compute_posterior_with_contributions(model, patient)
        p_high = result["prob_high"]

        st.divider()
        r1, r2, r3 = st.columns(3)
        r1.metric("Posterior P(High Risk | X)", f"{p_high * 100:.1f}%")
        r2.metric("Prior P(High Risk)", f"{result['prior_high'] * 100:.1f}%")
        r3.metric("Risk Tier", result["tier"])

        st.progress(min(max(p_high, 0.0), 1.0))

        st.markdown("**Feature Evidence (Log-Likelihood Ratio: positive favors High Risk)**")
        contrib_df = result["contributions"]
        fig, ax = plt.subplots(figsize=(7, 3.4))
        colors = ["#c0392b" if v > 0 else "#2980b9" for v in contrib_df["log_likelihood_ratio"]]
        ax.barh(contrib_df["feature"][::-1], contrib_df["log_likelihood_ratio"][::-1], color=colors[::-1])
        ax.axvline(0, color="#555555", linewidth=0.9)
        ax.set_xlabel("Log-Likelihood Ratio  log P(x | High) - log P(x | Low)")
        ax.set_title("Per-Feature Bayesian Evidence")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # Tab 2: Sequential Bayes updating for screening + confirmatory test
    with tab_seq:
        st.subheader("Sequential Test Updating (Bayes' Rule)")
        st.write("See how prior risk updates after one or two diagnostic screening results.")

        base_prior = st.slider("Starting Prior Probability", 0.01, 0.90, round(p_high, 2), 0.01)

        s1, s2 = st.columns(2)
        with s1:
            st.markdown("**Test 1 (e.g., Screening Panel)**")
            t1_sens = st.slider("Test 1 Sensitivity", 0.50, 0.99, 0.88, 0.01)
            t1_spec = st.slider("Test 1 Specificity", 0.50, 0.99, 0.90, 0.01)
            t1_res = st.radio("Test 1 Result", ["Positive", "Negative"], horizontal=True)
        with s2:
            st.markdown("**Test 2 (e.g., Follow-up Imaging)**")
            t2_sens = st.slider("Test 2 Sensitivity", 0.50, 0.99, 0.92, 0.01)
            t2_spec = st.slider("Test 2 Specificity", 0.50, 0.99, 0.94, 0.01)
            t2_res = st.radio("Test 2 Result", ["Not Performed", "Positive", "Negative"], horizontal=True)

        post_1 = sequential_bayes_update(base_prior, t1_sens, t1_spec, t1_res == "Positive")
        stages = ["Prior", "After Test 1"]
        vals = [base_prior, post_1]
        if t2_res != "Not Performed":
            post_2 = sequential_bayes_update(post_1, t2_sens, t2_spec, t2_res == "Positive")
            stages.append("After Test 2")
            vals.append(post_2)

        fig2, ax2 = plt.subplots(figsize=(6.5, 3.2))
        ax2.plot(stages, [v * 100 for v in vals], marker="o", linewidth=2.5, color="#8e44ad")
        for x, v in zip(stages, vals):
            ax2.text(x, v * 100 + 2.5, f"{v * 100:.1f}%", ha="center", fontsize=10, fontweight="bold")
        ax2.set_ylim(0, 108)
        ax2.set_ylabel("Probability of High Risk (%)")
        ax2.set_title("Sequential Bayesian Probability Update")
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    # Tab 3: ROC, Calibration & Confusion Matrix
    with tab_eval:
        st.subheader("Model Calibration & Discrimination")
        e1, e2 = st.columns(2)
        with e1:
            fig_roc, ax_roc = plt.subplots(figsize=(5, 4))
            ax_roc.plot(report.fpr, report.tpr, color="#2c3e50", lw=2, label=f"Gaussian NB (AUC={report.roc_auc:.3f})")
            ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#95a5a6", lw=1)
            ax_roc.set_xlabel("False Positive Rate")
            ax_roc.set_ylabel("True Positive Rate")
            ax_roc.set_title("ROC Curve")
            ax_roc.legend(loc="lower right")
            fig_roc.tight_layout()
            st.pyplot(fig_roc)
            plt.close(fig_roc)

        with e2:
            fig_cal, ax_cal = plt.subplots(figsize=(5, 4))
            ax_cal.plot(report.prob_pred, report.prob_true, marker="s", color="#16a085", lw=2, label="Gaussian NB")
            ax_cal.plot([0, 1], [0, 1], linestyle="--", color="#95a5a6", lw=1, label="Perfectly calibrated")
            ax_cal.set_xlabel("Mean Predicted Probability")
            ax_cal.set_ylabel("Observed Fraction Positive")
            ax_cal.set_title(f"Calibration Curve (Brier={report.brier_score:.3f})")
            ax_cal.legend(loc="upper left")
            fig_cal.tight_layout()
            st.pyplot(fig_cal)
            plt.close(fig_cal)

        cm_df = pd.DataFrame(
            report.confusion,
            index=["Actual Low (0)", "Actual High (1)"],
            columns=["Predicted Low (0)", "Predicted High (1)"],
        )
        st.markdown("**Confusion Matrix (Validation Set)**")
        st.dataframe(cm_df, use_container_width=True)

    # Tab 4: Dataset preview & download
    with tab_data:
        st.subheader("Clinical Screening Dataset")
        st.dataframe(df.head(50), use_container_width=True, hide_index=True)
        st.download_button(
            "Download Current Dataset (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="cancer_risk_data.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()

"""ICT336 Group 404 — educational credit default demonstration."""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
SEX_LABELS = {1: "Male", 2: "Female"}
EDU_LABELS = {1: "Graduate School", 2: "University", 3: "High School", 4: "Other"}
MAR_LABELS = {1: "Married", 2: "Single", 3: "Other"}
PAY_OPTIONS = list(range(-2, 9))
# The public UCI dictionary does not fully explain -2 and 0; avoid asserting an exact meaning.
PAY_LABELS = {-2: "Code -2 (undocumented)", -1: "Pay duly (-1)", 0: "Code 0 (undocumented)",
              **{i: f"{i} month{'s' if i != 1 else ''} late ({i})" for i in range(1, 9)}}
PAY_LABELS[8] = "8 months late (8)"
PAY_KEYS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
FEATURES = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"] + PAY_KEYS + [f"BILL_AMT{i}" for i in range(1, 7)] + [f"PAY_AMT{i}" for i in range(1, 7)]
LOW_MAX = 0.35  # illustrative display band, not an optimized decision threshold

PRESETS = {
    "Example A — regular repayments": {
        "LIMIT_BAL": 250000, "SEX": 2, "EDUCATION": 1, "MARRIAGE": 1, "AGE": 38,
        "PAY_0": -1, "PAY_2": -1, "PAY_3": -1, "PAY_4": -1, "PAY_5": -1, "PAY_6": -1,
        "BILL_AMT1": 18000, "BILL_AMT2": 16500, "BILL_AMT3": 19000,
        "BILL_AMT4": 15000, "BILL_AMT5": 17000, "BILL_AMT6": 14000,
        "PAY_AMT1": 18000, "PAY_AMT2": 16500, "PAY_AMT3": 19000,
        "PAY_AMT4": 15000, "PAY_AMT5": 17000, "PAY_AMT6": 14000,
    },
    "Example B — recent payment delay": {
        "LIMIT_BAL": 80000, "SEX": 1, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 31,
        "PAY_0": 1, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
        "BILL_AMT1": 62000, "BILL_AMT2": 60000, "BILL_AMT3": 58000,
        "BILL_AMT4": 55000, "BILL_AMT5": 54000, "BILL_AMT6": 50000,
        "PAY_AMT1": 2000, "PAY_AMT2": 2200, "PAY_AMT3": 2000,
        "PAY_AMT4": 1800, "PAY_AMT5": 2000, "PAY_AMT6": 1500,
    },
    "Example C — repeated payment delays": {
        "LIMIT_BAL": 30000, "SEX": 1, "EDUCATION": 3, "MARRIAGE": 2, "AGE": 25,
        "PAY_0": 2, "PAY_2": 2, "PAY_3": 2, "PAY_4": 2, "PAY_5": 0, "PAY_6": 0,
        "BILL_AMT1": 29500, "BILL_AMT2": 28800, "BILL_AMT3": 28000,
        "BILL_AMT4": 27200, "BILL_AMT5": 26500, "BILL_AMT6": 25000,
        "PAY_AMT1": 0, "PAY_AMT2": 0, "PAY_AMT3": 500,
        "PAY_AMT4": 0, "PAY_AMT5": 1000, "PAY_AMT6": 1000,
    },
}

@st.cache_resource
def load_artifacts():
    # Load only the trusted model bundled with this project, never a user-uploaded pickle.
    model = joblib.load(BASE / "model.joblib")
    with (BASE / "model_info.json").open(encoding="utf-8") as f:
        info = json.load(f)
    features = list(info["features"])
    if features != FEATURES or list(model.feature_names_in_) != features:
        raise ValueError("Model features and metadata do not match Setup B.")
    if set(model.classes_) != {0, 1}:
        raise ValueError("Unexpected model classes.")
    if float(info["threshold"]) != 0.5:
        raise ValueError("Expected the evaluated 0.5 decision threshold.")
    return model, info


def make_row(values, sync_months=False):
    """Create exactly the model input columns; do not mutate widget state."""
    row = {key: int(values[key]) for key in FEATURES}
    if sync_months:
        for i in range(2, 7):
            row[f"PAY_{i}"] = row["PAY_0"]
            row[f"BILL_AMT{i}"] = row["BILL_AMT1"]
            row[f"PAY_AMT{i}"] = row["PAY_AMT1"]
    if not 10000 <= row["LIMIT_BAL"] <= 1000000 or not 21 <= row["AGE"] <= 79:
        raise ValueError("Age or credit limit is outside the supported data range.")
    for key, labels in [("SEX", SEX_LABELS), ("EDUCATION", EDU_LABELS), ("MARRIAGE", MAR_LABELS)]:
        if row[key] not in labels:
            raise ValueError(f"Invalid {key} category.")
    if any(row[k] not in PAY_OPTIONS for k in PAY_KEYS):
        raise ValueError("Invalid repayment status.")
    if any(not -340000 <= row[f"BILL_AMT{i}"] <= 1700000 or
           not 0 <= row[f"PAY_AMT{i}"] <= 1700000 for i in range(1, 7)):
        raise ValueError("Invalid bill or payment amount.")
    return row


def predict_risk(model, row, features):
    frame = pd.DataFrame([row], columns=features)
    positive_index = list(model.classes_).index(1)
    score = float(model.predict_proba(frame)[0, positive_index])
    flag = int(model.predict(frame)[0]) == 1
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid model score.")
    # predict() uses the same class decision as the evaluated notebook, including ties.
    if flag:
        return score, "High risk", "#d32f2f", "Flag for additional human review."
    if score < LOW_MAX:
        return score, "Low risk", "#2e7d32", "Continue standard monitoring; risk is not zero."
    return score, "Medium risk", "#ed6c02", "Consider closer monitoring and further assessment."


def comparison(info):
    """Do not compare a test score with a CV baseline or invent missing numbers."""
    f1 = float(info["test_scores"]["f1"])
    base = info.get("baseline_test_f1")
    gain = info.get("relative_gain_vs_test_baseline_pct")
    if base is None or gain is None or float(base) <= 0:
        return f1, None, None, None
    return f1, float(base), float(gain), f1 >= 0.48 and float(gain) >= 20


def load_preset():
    for k, v in PRESETS[st.session_state["preset_choice"]].items():
        st.session_state[k] = v
    st.session_state["sync_months"] = False


def show_model_info(info):
    with st.expander("About this model & limitations", expanded=False):
        ts = info["test_scores"]
        f1, base, gain, meets = comparison(info)
        for col, label, key in zip(st.columns(4), ["Test F1", "Precision", "Recall", "ROC-AUC"],
                                    ["f1", "precision", "recall", "roc_auc"]):
            col.metric(label, f"{ts[key]:.4f}")
        st.markdown(f"**Model:** {info['model']}")
        st.caption(f"Training: {info['n_train']:,} | Hold-out test: {info['n_test']:,} | Review threshold: {info['threshold']:.0%}")
        if base is not None:
            st.markdown(f"**Dummy test F1:** `{base:.4f}` | **Relative improvement:** `{gain:+.1f}%` (same hold-out set).")
            st.markdown(f"**Proposal target (F1 ≥ 0.48 and ≥ 20% above baseline):** {'Met' if meets else 'Not met'}.")
        else:
            st.warning("Same-test baseline comparison is unavailable. Success against the baseline cannot be confirmed.")
        if "baseline_cv_f1" in info:
            st.caption(f"Training CV only: tuned F1 {info['cv_f1_best']:.4f}; Dummy CV F1 {info['baseline_cv_f1']:.4f}.")
        cm = info.get("confusion_matrix_test")
        if cm:
            missed, actual = cm["FN"], cm["FN"] + cm["TP"]
            false, nondefault = cm["FP"], cm["FP"] + cm["TN"]
            st.markdown(f"**Errors:** missed {missed:,}/{actual:,} actual defaulters ({missed/actual:.1%}); "
                        f"wrongly flagged {false:,}/{nondefault:,} non-defaulters ({false/nondefault:.1%}).")
        drivers = info.get("top_3_drivers", [])
        if drivers:
            st.markdown("**Top drivers (global permutation importance, F1 drop):**")
            names = {"PAY_0": "Latest repayment status", "PAY_AMT1": "Latest payment amount", "BILL_AMT1": "Latest bill amount"}
            st.dataframe(pd.DataFrame([{"Feature": d["feature"], "Description": names.get(d["feature"], d["feature"]),
                                      "F1 drop": d["importance"]} for d in drivers]), hide_index=True)
            st.caption("Model reliance, not causation or an individual explanation.")
        for label, key in [("Sex", "fairness_sex"), ("Age band", "fairness_age")]:
            rows = info.get(key)
            if rows:
                st.markdown(f"**Fairness — {label} (hold-out test)**")
                tbl = pd.DataFrame(rows)
                view = tbl[["group", "n", "defaulters", "recall", "fpr"]].copy()
                view["recall"] = view["recall"].map(lambda v: f"{v:.1%}" if pd.notna(v) else "N/A")
                view["fpr"] = view["fpr"].map(lambda v: f"{v:.1%}" if pd.notna(v) else "N/A")
                st.dataframe(view.rename(columns={"group": "Group", "n": "Clients", "defaulters": "Defaults", "recall": "Recall", "fpr": "FPR"}), hide_index=True)
                rg = tbl["recall_gap_vs_best_pp"].max()
                fg = tbl["fpr_gap_vs_lowest_pp"].max()
                msg = f"Maximum gaps: recall {rg:.2f} pp; FPR {fg:.2f} pp (review threshold: 5 pp)."
                if rg > 5 or fg > 5:
                    st.warning(msg)
                else:
                    st.caption(msg + " Below the chosen threshold does not prove fairness.")
        older = next((g for g in info.get("fairness_age", []) if g["group"] == "60+"), None)
        if older:
            st.caption(f"The 60+ test group has {older['n']} clients and {older['defaulters']} defaults; small groups give uncertain rates.")
        st.caption("Investigate age-related performance gaps. SEX is a model input; the audit does not prove fairness.")
        st.markdown(f"**Data source:** {info['data_source']}")
        st.markdown("**Limitations:** Educational demonstration only. Historical Taiwan 2005 data do not establish modern banking suitability. "
                    "The score is not a calibrated probability of default. Do not use for automatic credit decisions or real customer screening.")


def main():
    st.set_page_config(page_title="Credit Risk Checker", layout="centered")
    st.title("Credit Card Default Risk Checker")
    st.write("Estimate next-month default risk for a synthetic credit card client. Educational demonstration for credit-officer review.")
    st.caption("Privacy: use fictional examples only. This app processes inputs in memory/session state and does not intentionally save them to files or a database. Hosting logs and settings require separate verification.")
    try:
        model, info = load_artifacts()
    except Exception:
        st.error("The model could not be loaded. Check the bundled artifacts and training library versions.")
        st.stop()
    if "preset_choice" not in st.session_state:
        st.session_state["preset_choice"] = next(iter(PRESETS))
        load_preset()
    st.selectbox("Quick-fill a synthetic customer", list(PRESETS), key="preset_choice", on_change=load_preset)
    st.caption("Example names describe payment behavior, not a guaranteed risk category. Edit the values to explore the model.")
    st.divider()
    st.subheader("Customer details")
    c1, c2 = st.columns(2)
    with c1:
        st.number_input("Credit limit (NT$)", min_value=10000, max_value=1000000, step=1000, key="LIMIT_BAL")
        st.selectbox("Recorded sex (model input)", list(SEX_LABELS), format_func=SEX_LABELS.get, key="SEX")
        st.selectbox("Marital status", list(MAR_LABELS), format_func=MAR_LABELS.get, key="MARRIAGE")
    with c2:
        st.slider("Age (years)", min_value=21, max_value=79, key="AGE")
        st.selectbox("Education", list(EDU_LABELS), format_func=EDU_LABELS.get, key="EDUCATION")
    st.subheader("Latest month activity")
    st.selectbox("Latest repayment status (Month 1)", PAY_OPTIONS, format_func=PAY_LABELS.get, key="PAY_0")
    b1, b2 = st.columns(2)
    with b1:
        st.number_input("Latest bill amount (NT$)", min_value=-340000, max_value=1700000, step=1000, key="BILL_AMT1")
    with b2:
        st.number_input("Latest payment amount (NT$)", min_value=0, max_value=1700000, step=1000, key="PAY_AMT1")
    sync = st.checkbox("Copy the latest month into the earlier five months", key="sync_months")
    if sync:
        st.warning("Copied history is assumed rather than observed; the resulting score is only illustrative.")
    with st.expander("Review or edit the earlier five months", expanded=False):
        st.caption("Prefilled history remains in use unless you edit it or enable copying. Month 2 is the next most recent month.")
        for i, key in enumerate(PAY_KEYS[1:], 2):
            m1, m2, m3 = st.columns([1.4, 1, 1])
            with m1:
                st.selectbox(f"M{i} status", PAY_OPTIONS, format_func=PAY_LABELS.get, key=key, disabled=sync)
            with m2:
                st.number_input(f"M{i} bill (NT$)", min_value=-340000, max_value=1700000, step=1000, key=f"BILL_AMT{i}", disabled=sync)
            with m3:
                st.number_input(f"M{i} paid (NT$)", min_value=0, max_value=1700000, step=1000, key=f"PAY_AMT{i}", disabled=sync)
    st.caption("Review the six-month history before calculating; changing a field requires a new calculation.")
    if st.button("Check default risk", type="primary", use_container_width=True):
        try:
            row = make_row(st.session_state, sync)
            score, band, color, action = predict_risk(model, row, info["features"])
        except Exception:
            st.error("Unable to calculate the score. Check the input values and model setup.")
        else:
            st.divider()
            show = {"Low risk": st.success, "Medium risk": st.warning, "High risk": st.error}[band]
            show(f"**{band} ({score:.1%})** — {action}")
            st.caption("35% is an illustrative display band. The review flag uses the trained model's evaluated 0.5 decision rule (ties follow predict()).")
            tab1, tab2 = st.tabs(["Risk score chart", "6-month bills vs. payments"])
            with tab1:
                fig, ax = plt.subplots(figsize=(7, 2.2))
                ax.barh(["Risk"], [score], color=color, height=.45)
                ax.axvline(LOW_MAX, color="#2e7d32", ls="--", label="Low/medium (35%)")
                ax.axvline(info["threshold"], color="#d32f2f", ls="--", label="Review threshold (50%)")
                ax.set(xlim=(0, 1), xlabel="Estimated default risk score")
                ax.legend(loc="lower right", fontsize=8)
                fig.tight_layout(); st.pyplot(fig); plt.close(fig)
            with tab2:
                x = np.arange(6)
                fig, ax = plt.subplots(figsize=(7, 2.8))
                ax.bar(x-.18, [row[f"BILL_AMT{i}"] for i in range(6,0,-1)], .36, label="Bill", color="#4C78A8")
                ax.bar(x+.18, [row[f"PAY_AMT{i}"] for i in range(6,0,-1)], .36, label="Paid", color="#54A24B")
                ax.set_xticks(x, ["M6", "M5", "M4", "M3", "M2", "Latest"])
                ax.set_ylabel("NT$"); ax.legend(fontsize=8)
                fig.tight_layout(); st.pyplot(fig); plt.close(fig)
            st.caption("Use for human review only; do not make automated credit decisions from this score.")
    show_model_info(info)


if __name__ == "__main__":
    main()

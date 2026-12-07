# -*- coding: utf-8 -*-
"""
BUS 458: Analytics - From Data to Decisions
Streamlit Interactive Deployment Template: Loan Data Analysis
"""

import streamlit as st
import pickle
import pandas as pd
import sklearn 

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION & MODEL LOADING
# ---------------------------------------------------------
st.set_page_config(page_title="Loan Approval", page_icon="💸", layout="wide")

# Updated way to load for performance (Essential for GitHub/Streamlit Cloud deployment)
@st.cache_resource
def load_model():
    with open("loan_approval_model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

if not hasattr(model, "feature_names_in_"):
    st.error(
        "The loaded model has no feature_names_in_. "
        "Set model_columns to the exact training feature names and order."
    )
    st.stop()

model_columns = list(model.feature_names_in_)

st.title("Loan Approval Dashboard")
st.write("BUS 458 Interactive Decision Tool")
st.divider()

# ---------------------------------------------------------
# 2. INPUT FORM (3-COLUMN LAYOUT)
# ---------------------------------------------------------
st.subheader("Applicant Profile")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("##### Loan Information")
    Requested_Loan_Amount = st.number_input("Loan Amount Requested ($)", min_value=1000, max_value=500000, value=20000, step=1000)
    Reason = st.selectbox("Reason for Loan", ["Cover an unexpected cost", "Credit card refinancing", "Home improvement", "Major purchase", "Debt Consolidation," "Other"])

with col2:
    st.markdown("##### Applicant History")
    Employment_Sector = st.selectbox("Employment Sector", ["Consumer Discretionary", "Information Technology", "Energy", "Consumer Staples", "Communication Services", "Materials", "Utlities", "Real Estate", "Health Care", "Industrials", "Financials", "Other"])
    Employment_Status = st.selectbox("Employment Status", ["Full Time", "Part Time", "Unemployed"])
    FICO_score = st.slider("FICO Score", min_value=90, max_value=250, value=1, step=1)
    
with col3:
    Monthly_Gross_Income = st.number_input("Monthly Gross Income", min_value=0.0, max_value=25000.0, value=20.0, step=0.1)
    Monthly_Housing_Payment = st.number_input("Monthly Housing Payment", min_value=0.0, max_value=50000.0, value=20.0, step=0.1)
    Ever_Bankrupt_or_Foreclose = st.selectbox("Have you ever filed for bankruptcy or experienced a foreclosure?", ["Yes", "No"])



# ---------------------------------------------------------
# 3. DATA PREPROCESSING
# ---------------------------------------------------------

# Assemble live user inputs into a one-row DataFrame

input_data = pd.DataFrame({
    "Requested_Loan_Amount": [Requested_Loan_Amount],
    "FICO_score": [FICO_score],
    "Monthly_Gross_Income": [Monthly_Gross_Income],
    "Monthly_Housing_Payment": [Monthly_Housing_Payment],
    "Ever_Bankrupt_or_Foreclose": [
        int(Ever_Bankrupt_or_Foreclose == "Yes")
    ],
    "Reason": [Reason],
    "Employment_Status": [
        Employment_Status.strip().lower().replace(" ", "_")
    ],
    "Employment_Sector": [
        Employment_Sector.strip().lower().replace(" ", "_")
    ],
})

categorical_cols = [
    "Reason",
    "Employment_Status",
    "Employment_Sector",
]


# One-hot encode categorical variables
st.write(input_data.columns.tolist())
input_data_encoded = pd.get_dummies(
    input_data,
    columns=categorical_cols,
    dtype=int
)

# Verify all required non-categorical features are available
dummy_prefixes = tuple(
    col + "_" for col in categorical_cols + ["Lender"]
)

missing_features = [
    col for col in model_columns
    if col not in input_data_encoded.columns
    and not col.startswith(dummy_prefixes)
]

if missing_features:
    st.error(
        f"Missing required model features: {missing_features}"
    )
    st.stop()

# Align columns to the exact training schema
input_data_encoded = input_data_encoded.reindex(
    columns=model_columns,
    fill_value=0
)

# ---------------------------------------------------------
# 4. PREDICTION & BUSINESS LOGIC
# ---------------------------------------------------------

st.divider()

payouts = {
    "Lender A": 250,
    "Lender B": 350,
    "Lender C": 150,
}

threshold = 0.5

if st.button(
    "Evaluate Loan Application",
    type="primary",
    use_container_width=True
):

    results = []

    # Identify the probability column for Approved = 1
    positive_class = list(model.classes_).index(1)

    # Simulate application with each lender
    for lender, bounty in payouts.items():

        X_sim = input_data_encoded.copy()

        # Reset lender dummy variables
        lender_columns = [
            col for col in model_columns
            if col.startswith("Lender_")
        ]

        X_sim[lender_columns] = 0

        # Assign simulated lender
        lender_column = f"Lender_{lender}"

        if lender_column in X_sim.columns:
            X_sim[lender_column] = 1

        # Predict approval probability
        probability = model.predict_proba(
            X_sim
        )[0, positive_class]

        # Apply optimized classification threshold
        prediction = int(probability >= threshold)

        # Calculate expected payout
        expected_payout = probability * bounty

        results.append({
            "Lender": lender,
            "Approval Probability": probability,
            "Prediction": (
                "Likely Approved"
                if prediction == 1
                else "Likely Denied"
            ),
            "Bounty": bounty,
            "Expected Payout": expected_payout
        })

    results_df = pd.DataFrame(results)

    # Select lender with highest expected payout
    best_lender = results_df.loc[
        results_df["Expected Payout"].idxmax()
    ]

    # -----------------------------------------------------
    # DISPLAY RESULTS
    # -----------------------------------------------------

    st.header("Recommended Lender")

    st.success(
        f"Recommended Lender: {best_lender['Lender']}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Approval Probability",
        f"{best_lender['Approval Probability']:.1%}"
    )

    col2.metric(
        "Expected Payout",
        f"${best_lender['Expected Payout']:,.2f}"
    )

    col3.metric(
        "Lender Bounty",
        f"${best_lender['Bounty']:,.2f}"
    )

    st.write(
        f"**Classification Threshold:** {threshold:.4f}"
    )

    if best_lender["Approval Probability"] >= threshold:

        st.success(
            "Prediction: Likely Approved"
        )

    else:

        st.warning(
            "Prediction: Likely Denied. "
            "This lender still has the highest expected payout."
        )

    # Display lender comparison
    st.header("Lender Comparison")

    display_df = results_df.copy()

    display_df["Approval Probability"] = (
        display_df["Approval Probability"]
        .map("{:.2%}".format)
    )

    display_df["Bounty"] = (
        display_df["Bounty"].map("${:,.2f}".format)
    )

    display_df["Expected Payout"] = (
        display_df["Expected Payout"]
        .map("${:,.2f}".format)
    )

    st.dataframe(
        display_df,
        hide_index=True,
        use_container_width=True
    )

    # Expected payout visualization
    st.subheader("Expected Payout by Lender")

    st.bar_chart(
        results_df.set_index("Lender")["Expected Payout"]
    )

    # Approval probability visualization
    st.subheader("Approval Probability by Lender")

    st.bar_chart(
        results_df.set_index("Lender")["Approval Probability"]
    )

    st.info(
        "The recommended lender maximizes expected revenue "
        "by considering both approval probability and lender bounty."
    )

    st.caption(
        "Educational model demonstration. Predictions are "
        "estimates, not actual lending decisions or guaranteed payouts."
    )


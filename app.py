import streamlit as st
import pandas as pd
import pickle

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide"
)

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    with open("loan_model.pkl", "rb") as file:
        model = pickle.load(file)
    return model

model = load_model()

# ==========================================
# 3. APPLICATION TITLE
# ==========================================

st.title("🏦 Loan Approval Prediction System")

st.write(
    "Enter the applicant's financial and personal details "
    "to predict their loan approval status."
)

st.divider()

# ==========================================
# 4. APPLICANT DETAILS
# ==========================================

st.subheader("👤 Applicant Information")

col1, col2 = st.columns(2)

with col1:
    no_of_dependents = st.number_input(
        "Number of Dependents",
        min_value=0,
        max_value=10,
        value=2
    )

    education = st.selectbox(
        "Education",
        ["Graduate", "Not Graduate"]
    )

    self_employed = st.selectbox(
        "Self Employed",
        ["Yes", "No"]
    )

    income_annum = st.number_input(
        "Annual Income (₹)",
        min_value=1,
        value=8000000,
        step=100000
    )

    loan_amount = st.number_input(
        "Loan Amount (₹)",
        min_value=1,
        value=10000000,
        step=100000
    )

    loan_term = st.number_input(
        "Loan Term (Years)",
        min_value=1,
        max_value=30,
        value=10
    )

with col2:
    cibil_score = st.slider(
        "CIBIL Score",
        min_value=300,
        max_value=900,
        value=750,
        step=1
    )

    residential_assets_value = st.number_input(
        "Residential Assets Value (₹)",
        min_value=0,
        value=8000000,
        step=100000
    )

    commercial_assets_value = st.number_input(
        "Commercial Assets Value (₹)",
        min_value=0,
        value=3000000,
        step=100000
    )

    luxury_assets_value = st.number_input(
        "Luxury Assets Value (₹)",
        min_value=0,
        value=5000000,
        step=100000
    )

    bank_asset_value = st.number_input(
        "Bank Asset Value (₹)",
        min_value=0,
        value=2000000,
        step=100000
    )

# ==========================================
# 5. LOAN PREDICTION
# ==========================================

st.divider()

if st.button("Predict Loan Status", type="primary", use_container_width=True):

    # Convert categorical inputs into numerical values

    education_encoded = 1 if education == "Graduate" else 0
    self_employed_encoded = 1 if self_employed == "Yes" else 0

    # Create input DataFrame

    input_data = pd.DataFrame([{
        "no_of_dependents": no_of_dependents,
        "education": education_encoded,
        "self_employed": self_employed_encoded,
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score,
        "residential_assets_value": residential_assets_value,
        "commercial_assets_value": commercial_assets_value,
        "luxury_assets_value": luxury_assets_value,
        "bank_asset_value": bank_asset_value
    }])

    # Generate prediction

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("✅ Loan Approved!")
        st.write(
            "Based on the supplied information, "
            "the model predicts that the loan will be approved."
        )

    else:
        st.error("❌ Loan Rejected")
        st.write(
            "Based on the supplied information, "
            "the model predicts that the loan will be rejected."
        )

    # Display applicant details

    with st.expander("View Submitted Applicant Details"):
        st.dataframe(input_data, use_container_width=True)

# ==========================================
# 6. FOOTER
# ==========================================

st.divider()

st.caption(
    "Loan Approval Prediction System | "
    "Powered by Machine Learning and Decision Tree Classification"
)
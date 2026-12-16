
import streamlit as st
from PIL import Image
import os

st.set_page_config(
    page_title="KidneyCare AI",
    page_icon="🩺",
    layout="wide"
)

# ---------------- SESSION STATE ----------------

if "patient" not in st.session_state:
    st.session_state.patient = {}

if "scan" not in st.session_state:
    st.session_state.scan = None

# ---------------- HEADER ----------------

logo_path = "assets/sit_logo.png"

if os.path.exists(logo_path):
    col1, col2 = st.columns([1, 5])
    with col1:
        st.image(logo_path, width=110)
    with col2:
        st.title("KidneyCare AI")
        st.write("Sethu Institute of Technology")
else:
    st.title("🩺 KidneyCare AI")
    st.subheader("Sethu Institute of Technology")

st.caption("Department of Artificial Intelligence and Data Science")
st.divider()

# ---------------- SIDEBAR ----------------

page = st.sidebar.radio(
    "APPLICATION MENU",
    [
        "Home",
        "Patient Registration",
        "Kidney Scan Analysis",
        "Model Comparison",
        "Measurements & Stages",
        "Treatment Information",
        "Food & Safety",
        "Hospital Recommendations",
        "PDF Report"
    ]
)

# ---------------- HOME ----------------

if page == "Home":
    st.title("Welcome to KidneyCare AI")

    st.write(
        "A kidney CT scan classification and "
        "patient information support application."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Models", "3")
    col2.metric("Classes", "4")
    col3.metric("Analysis", "Ensemble")

    st.info(
        "Register patient details and upload a kidney scan "
        "to begin the analysis."
    )

# ---------------- PATIENT REGISTRATION ----------------

elif page == "Patient Registration":

    st.header("👤 Patient Registration")

    with st.form("patient_form"):

        name = st.text_input("Patient Name")
        age = st.number_input("Age", 1, 120, 18)
        gender = st.selectbox(
            "Gender", ["Female", "Male", "Other"]
        )
        phone = st.text_input("Phone Number")
        location = st.text_input("City / Location")

        st.subheader("Medical History")

        diabetes = st.selectbox(
            "Diabetes", ["No", "Yes", "Not sure"]
        )

        bp = st.selectbox(
            "High Blood Pressure", ["No", "Yes", "Not sure"]
        )

        history = st.text_area("Previous Medical History")
        medicines = st.text_area("Current Medicines")
        allergies = st.text_area("Known Allergies")
        symptoms = st.text_area("Current Symptoms")

        submitted = st.form_submit_button("Save Patient Details")

        if submitted:
            st.session_state.patient = {
                "name": name,
                "age": age,
                "gender": gender,
                "phone": phone,
                "location": location,
                "diabetes": diabetes,
                "bp": bp,
                "history": history,
                "medicines": medicines,
                "allergies": allergies,
                "symptoms": symptoms
            }

            st.success("Patient details saved!")

# ---------------- SCAN UPLOAD ----------------

elif page == "Kidney Scan Analysis":

    st.header("🧪 Kidney CT Scan Analysis")

    uploaded_file = st.file_uploader(
        "Upload Kidney CT Scan",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Kidney Scan",
            width=450
        )

        if st.button("Save Scan"):
            st.session_state.scan = uploaded_file.getvalue()
            st.success("Scan uploaded successfully!")

    st.info(
        "Three-model prediction integration will be added "
        "in the next development phase."
    )

# ---------------- MODEL COMPARISON ----------------

elif page == "Model Comparison":

    st.header("📊 Three Model Comparison")

    st.write("Model 1 – Individual Prediction")
    st.write("Model 2 – Individual Prediction")
    st.write("Model 3 – Individual Prediction")

    st.info(
        "Individual predictions, test accuracy, "
        "confidence scores and majority voting will be "
        "connected in the model integration phase."
    )

# ---------------- MEASUREMENTS ----------------

elif page == "Measurements & Stages":

    st.header("📏 Kidney Measurements & Clinical Stage")

    condition = st.selectbox(
        "Condition",
        ["Normal", "Cyst", "Tumor", "Stone"]
    )

    size = st.number_input(
        "Lesion / Stone Size (mm)",
        min_value=0.0,
        step=0.1
    )

    location = st.text_input("Location / Radiology Findings")

    stage = st.text_input(
        "Doctor-confirmed Stage / Classification"
    )

    st.info(
        "Clinical stage must be confirmed by a qualified "
        "radiologist or doctor. The image classifier cannot "
        "determine clinical stage by itself."
    )

# ---------------- TREATMENT ----------------

elif page == "Treatment Information":

    st.header("🏥 Treatment Information")

    st.write(
        "General educational information will be provided "
        "based on clinician-confirmed findings."
    )

    st.warning(
        "This application does not prescribe treatment. "
        "Consult a qualified medical professional."
    )

# ---------------- FOOD AND SAFETY ----------------

elif page == "Food & Safety":

    st.header("🥗 Food Recommendations & Safety")

    st.write("General kidney health information")

    st.markdown("""
    - Follow a balanced diet.
    - Avoid excessive salt.
    - Follow doctor-recommended fluid intake.
    - Diet should depend on the diagnosed condition.
    - Do not replace medical treatment with home remedies.
    """)

    st.warning(
        "Personalised diet recommendations require "
        "medical assessment."
    )

# ---------------- HOSPITALS ----------------

elif page == "Hospital Recommendations":

    st.header("🏥 Hospital Recommendations")

    st.write(
        "Verified hospitals and relevant specialists "
        "will be added in a later phase."
    )

# ---------------- PDF REPORT ----------------

elif page == "PDF Report":

    st.header("📄 Patient PDF Report")

    st.write("Patient details:")

    if st.session_state.patient:
        st.json(st.session_state.patient)
    else:
        st.info("Please complete patient registration first.")

    st.info(
        "PDF generation with scan results and clinical "
        "information will be added in the report phase."
    )

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "KidneyCare AI | Sethu Institute of Technology | "
    "Educational Support Only – Not a Medical Diagnosis"
)


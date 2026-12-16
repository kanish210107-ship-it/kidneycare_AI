
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import os
import io

from PIL import Image
from datetime import date
from huggingface_hub import hf_hub_download
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="KidneyCare AI",
    page_icon="🩺",
    layout="wide"
)

CLASS_NAMES = ["Cyst", "Normal", "Stone", "Tumor"]
MODEL_SIZE = (224, 224)

REPO_ID = "kanishka210107/kidneycare-models"

MODEL_FILES = [
    "CT_kidney_classification(1).h5",
    "CT_Kidney_Classification (2).h5",
    "CT_kidney_classification(3).h5"
]


# =====================================================
# 2. SESSION STATE
# =====================================================

if "patient" not in st.session_state:
    st.session_state.patient = {}

if "predictions" not in st.session_state:
    st.session_state.predictions = None

if "scan_image" not in st.session_state:
    st.session_state.scan_image = None

if "scan_result" not in st.session_state:
    st.session_state.scan_result = None

if "measurements" not in st.session_state:
    st.session_state.measurements = {}


# =====================================================
# 3. LOAD THREE HUGGING FACE MODELS
# =====================================================

@st.cache_resource(show_spinner="Loading kidney models...")
def load_models(token):

    loaded_models = []

    for filename in MODEL_FILES:

        model_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            repo_type="model",
            token=token
        )

        model = tf.keras.models.load_model(
            model_path,
            compile=False
        )

        if model.output_shape[-1] != len(CLASS_NAMES):
            raise ValueError(
                f"{filename} does not have four output classes."
            )

        loaded_models.append(model)

    return loaded_models


# =====================================================
# 4. MODEL PREDICTION
# =====================================================

def prepare_image(image):

    image = image.convert("RGB")
    image = image.resize(MODEL_SIZE)

    array = np.array(image).astype("float32") / 255.0
    array = np.expand_dims(array, axis=0)

    return array


def predict_all_models(image, models):

    array = prepare_image(image)

    predictions = []

    for model in models:

        pred = model.predict(array, verbose=0)[0]

        if len(pred) != len(CLASS_NAMES):
            raise ValueError("Invalid model output.")

        predictions.append(pred)

    return predictions


def calculate_majority(predictions):

    individual_classes = [
        int(np.argmax(pred))
        for pred in predictions
    ]

    votes = np.bincount(
        individual_classes,
        minlength=len(CLASS_NAMES)
    )

    max_votes = int(np.max(votes))

    if max_votes < 2:
        return individual_classes, votes, None

    winner = int(np.argmax(votes))

    return individual_classes, votes, CLASS_NAMES[winner]


# =====================================================
# 5. GENERAL FOOD INFORMATION
# =====================================================

FOOD_GUIDANCE = {

    "Normal": """
    - Follow a balanced diet.
    - Include suitable fruits and vegetables.
    - Avoid excessive salt and processed foods.
    - Maintain healthy lifestyle habits.
    """,

    "Cyst": """
    - Follow a balanced diet.
    - Avoid excessive salt.
    - Maintain appropriate hydration if not fluid-restricted.
    - Follow the treating doctor's dietary advice.
    """,

    "Stone": """
    - Maintain appropriate fluid intake if not restricted.
    - Reduce excessive salt.
    - Dietary advice depends on the stone composition.
    - Consult a doctor for personalised dietary guidance.
    """,

    "Tumor": """
    - Maintain adequate nutrition.
    - Eat balanced meals as tolerated.
    - Follow the treating doctor's nutrition advice.
    - Do not replace medical treatment with home remedies.
    """
}


# =====================================================
# 6. PDF REPORT GENERATION
# =====================================================

def create_pdf(patient, predictions, result, measurements):

    buffer = io.BytesIO()

    pdf = canvas.Canvas(buffer, pagesize=A4)

    width, height = A4
    y = height - 50

    def write_line(text, font_size=10):

        nonlocal y

        if y < 55:
            pdf.showPage()
            y = height - 50

        pdf.setFont("Helvetica", font_size)
        pdf.drawString(45, y, str(text)[:105])
        y -= 18

    write_line("KIDNEYCARE AI - PATIENT REPORT", 15)
    write_line("Sethu Institute of Technology", 12)
    write_line("Department of Artificial Intelligence and Data Science")
    write_line("Report Date: " + str(date.today()))

    write_line("")
    write_line("PATIENT INFORMATION", 12)

    for key, value in patient.items():
        write_line(f"{key}: {value}")

    write_line("")
    write_line("MODEL PREDICTIONS", 12)

    if predictions:

        for i, pred in enumerate(predictions):

            index = int(np.argmax(pred))

            write_line(
                f"Model {i+1}: {CLASS_NAMES[index]} "
                f"({pred[index] * 100:.2f}%)"
            )

        write_line("Final Result: " + str(result))

    write_line("")
    write_line("CLINICIAN-CONFIRMED FINDINGS", 12)

    for key, value in measurements.items():
        write_line(f"{key}: {value}")

    write_line("")
    write_line("MEDICAL DISCLAIMER", 12)

    write_line("This is an educational screening support report.")
    write_line("It is not a medical diagnosis.")
    write_line("Consult a qualified doctor or radiologist.")

    pdf.save()

    buffer.seek(0)

    return buffer.getvalue()


# =====================================================
# 7. HEADER
# =====================================================

st.markdown(
    """
    <div style="
        background:linear-gradient(120deg,#102A43,#087E8B);
        padding:25px;
        border-radius:15px;
        text-align:center;
        color:white;">
        <h1 style="color:white;">🩺 KidneyCare AI</h1>
        <h3 style="color:white;">Sethu Institute of Technology</h3>
        <p style="color:white;">
        Department of Artificial Intelligence and Data Science
        </p>
        <p style="color:white;">
        Three-Model Kidney CT Classification System
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")


# =====================================================
# 8. SIDEBAR NAVIGATION
# =====================================================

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


# =====================================================
# 9. MODEL INITIALISATION
# =====================================================

try:

    hf_token = st.secrets["HF_TOKEN"]

    models = load_models(hf_token)

    model_status = True

except Exception as e:

    models = []
    model_status = False

    st.sidebar.error("Model loading failed.")
    st.sidebar.caption(str(e))

if model_status:
    st.sidebar.success("3 Models Loaded Successfully")


# =====================================================
# 10. HOME
# =====================================================

if page == "Home":

    st.title("Welcome to KidneyCare AI")

    st.write(
        "A machine-learning-based kidney CT classification "
        "and patient information support application."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Models", "3")
    col2.metric("Classes", "4")
    col3.metric("Prediction Method", "Majority Voting")

    st.info(
        "Register patient details and upload a kidney CT image "
        "to begin the analysis."
    )

    st.markdown("### Available Features")

    st.write("""
    - Patient registration
    - Kidney CT scan upload
    - Three-model prediction comparison
    - Majority voting
    - Clinical measurement entry
    - General treatment information
    - Food and safety guidance
    - Hospital search
    - PDF report generation
    """)


# =====================================================
# 11. PATIENT REGISTRATION
# =====================================================

elif page == "Patient Registration":

    st.header("👤 Patient Registration")

    with st.form("patient_registration"):

        name = st.text_input("Patient Name")

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=18
        )

        gender = st.selectbox(
            "Gender",
            ["Female", "Male", "Other"]
        )

        phone = st.text_input("Phone Number")

        location = st.text_input("City / Location")

        st.subheader("Medical History")

        diabetes = st.selectbox(
            "Diabetes",
            ["No", "Yes", "Not sure"]
        )

        bp = st.selectbox(
            "High Blood Pressure",
            ["No", "Yes", "Not sure"]
        )

        kidney_history = st.selectbox(
            "Previous Kidney Disease",
            ["No", "Yes", "Not sure"]
        )

        history = st.text_area("Other Medical History")

        medicines = st.text_area("Current Medicines")

        allergies = st.text_area("Known Allergies")

        symptoms = st.text_area("Current Symptoms")

        submitted = st.form_submit_button(
            "Save Patient Details"
        )

        if submitted:

            st.session_state.patient = {
                "Name": name,
                "Age": age,
                "Gender": gender,
                "Phone": phone,
                "Location": location,
                "Diabetes": diabetes,
                "Blood Pressure": bp,
                "Kidney History": kidney_history,
                "Medical History": history,
                "Medicines": medicines,
                "Allergies": allergies,
                "Symptoms": symptoms
            }

            st.success("Patient details saved successfully!")


# =====================================================
# 12. KIDNEY SCAN ANALYSIS
# =====================================================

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
            caption="Uploaded Kidney CT Scan",
            width=450
        )

        if st.button("Analyse Kidney Scan"):

            if not model_status:

                st.error(
                    "Models are not loaded. Check Hugging Face token."
                )

            else:

                with st.spinner("Analysing scan using three models..."):

                    try:

                        predictions = predict_all_models(
                            image,
                            models
                        )

                        individual, votes, majority = (
                            calculate_majority(predictions)
                        )

                        st.session_state.predictions = predictions
                        st.session_state.scan_image = uploaded_file.getvalue()
                        st.session_state.scan_result = majority

                        st.success("Analysis completed!")

                        if majority:
                            st.subheader(
                                "Majority Prediction: " + majority
                            )
                        else:
                            st.warning(
                                "No majority prediction. "
                                "Clinical review is required."
                            )

                    except Exception as e:

                        st.error("Prediction error: " + str(e))


# =====================================================
# 13. MODEL COMPARISON
# =====================================================

elif page == "Model Comparison":

    st.header("📊 Three Model Comparison")

    predictions = st.session_state.predictions

    if predictions is None:

        st.info("Upload and analyse a kidney scan first.")

    else:

        individual, votes, majority = calculate_majority(
            predictions
        )

        rows = []

        for i, pred in enumerate(predictions):

            index = int(np.argmax(pred))

            rows.append({
                "Model": f"Model {i+1}",
                "Prediction": CLASS_NAMES[index],
                "Confidence (%)": round(
                    float(pred[index] * 100), 2
                )
            })

        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True
        )

        st.subheader("Class Probability Comparison")

        probability_data = {}

        for i, pred in enumerate(predictions):
            probability_data[f"Model {i+1}"] = pred * 100

        chart_df = pd.DataFrame(
            probability_data,
            index=CLASS_NAMES
        )

        st.bar_chart(chart_df)

        st.subheader("Majority Voting Results")

        vote_df = pd.DataFrame({
            "Disease": CLASS_NAMES,
            "Votes": votes
        })

        st.dataframe(
            vote_df,
            use_container_width=True
        )

        if majority:

            st.success(
                f"Final Majority Prediction: {majority}"
            )

        else:

            st.warning(
                "All three models disagree. "
                "No majority prediction is available."
            )

        st.caption(
            "Confidence is not the same as test accuracy. "
            "Actual model accuracy requires a labelled test dataset."
        )


# =====================================================
# 14. MEASUREMENTS AND STAGES
# =====================================================

elif page == "Measurements & Stages":

    st.header("📏 Kidney Measurements and Clinical Stage")

    st.info(
        "Enter measurements and classification confirmed "
        "by a qualified radiologist or doctor."
    )

    condition = st.selectbox(
        "Condition",
        ["Normal", "Cyst", "Tumor", "Stone"]
    )

    size = st.number_input(
        "Lesion / Stone Size (mm)",
        min_value=0.0,
        step=0.1
    )

    location = st.text_input(
        "Location / Radiology Findings"
    )

    st.markdown("### Clinical Classification")

    if condition == "Cyst":

        stage = st.selectbox(
            "Doctor-confirmed Bosniak Classification",
            [
                "Not assessed",
                "Bosniak I",
                "Bosniak II",
                "Bosniak IIF",
                "Bosniak III",
                "Bosniak IV"
            ]
        )

    elif condition == "Tumor":

        stage = st.selectbox(
            "Doctor-confirmed TNM / Clinical Stage",
            [
                "Not assessed",
                "Stage I",
                "Stage II",
                "Stage III",
                "Stage IV"
            ]
        )

    elif condition == "Stone":

        stage = st.selectbox(
            "Stone Assessment",
            [
                "Not assessed",
                "Non-obstructing",
                "Obstructing",
                "Other / Needs review"
            ]
        )

    else:

        stage = "Not applicable"

    if st.button("Save Clinical Measurements"):

        st.session_state.measurements = {
            "Condition": condition,
            "Size (mm)": size,
            "Location": location,
            "Doctor-confirmed Classification": stage
        }

        st.success("Measurements saved!")


# =====================================================
# 15. TREATMENT INFORMATION
# =====================================================

elif page == "Treatment Information":

    st.header("🏥 General Treatment Information")

    disease = st.session_state.scan_result

    if disease is None:

        st.info("Complete scan analysis first.")

    else:

        st.write("Model result:", disease)

        st.warning(
            "This is general educational information only. "
            "A doctor must confirm the diagnosis and treatment plan."
        )

        if disease == "Cyst":

            st.write("""
            - Management depends on cyst type and imaging findings.
            - Some simple cysts may only need monitoring.
            - Complex cysts need specialist assessment.
            """)

        elif disease == "Stone":

            st.write("""
            - Management depends on stone size and location.
            - A clinician assesses obstruction and infection.
            - Treatment options vary by clinical findings.
            """)

        elif disease == "Tumor":

            st.write("""
            - A urologist or uro-oncologist should assess the finding.
            - Further imaging and clinical investigations may be required.
            - Treatment depends on confirmed diagnosis and stage.
            """)

        else:

            st.write("""
            - The model predicted Normal.
            - This does not rule out every kidney condition.
            - Consult a doctor if symptoms persist.
            """)


# =====================================================
# 16. FOOD AND SAFETY
# =====================================================

elif page == "Food & Safety":

    st.header("🥗 Food Recommendations and Safety")

    disease = st.session_state.scan_result

    if disease is None:

        st.info("Complete scan analysis first.")

    else:

        st.subheader("General Guidance: " + disease)

        st.markdown(FOOD_GUIDANCE[disease])

        st.warning(
            "Diet, salt and fluid recommendations depend on kidney "
            "function, other illnesses and clinician advice."
        )

        st.markdown("### Safety Precautions")

        st.write("""
        - Do not self-medicate.
        - Attend recommended medical follow-ups.
        - Follow clinician advice on medicines and fluids.
        - Seek urgent medical care for fever with flank pain,
          severe pain, or inability to pass urine.
        """)


# =====================================================
# 17. HOSPITAL RECOMMENDATIONS
# =====================================================

elif page == "Hospital Recommendations":

    st.header("🏥 Find Kidney Care Specialists")

    city = st.text_input(
        "Enter your city",
        placeholder="Example: Chennai"
    )

    specialist = st.selectbox(
        "Select Specialist",
        [
            "Urologist",
            "Nephrologist",
            "Uro-oncologist"
        ]
    )

    if city:

        from urllib.parse import quote_plus

        search_query = quote_plus(
            f"{specialist} kidney hospital in {city}"
        )

        map_url = (
            "https://www.google.com/maps/search/?api=1&query="
            + search_query
        )

        st.markdown(
            f"[Search nearby hospitals and specialists]({map_url})"
        )

        st.caption(
            "Verify hospital credentials, services and appointment "
            "availability directly before visiting."
        )


# =====================================================
# 18. PDF REPORT
# =====================================================

elif page == "PDF Report":

    st.header("📄 Patient Report")

    patient = st.session_state.patient
    predictions = st.session_state.predictions
    result = st.session_state.scan_result
    measurements = st.session_state.measurements

    if not patient:

        st.warning("Please register patient details first.")

    else:

        st.subheader("Patient Information")

        st.json(patient)

        if predictions is not None:

            st.subheader("Model Results")

            for i, pred in enumerate(predictions):

                index = int(np.argmax(pred))

                st.write(
                    f"Model {i+1}: {CLASS_NAMES[index]} "
                    f"({pred[index] * 100:.2f}%)"
                )

        else:

            st.info("Scan analysis has not been completed.")

        if st.button("Generate PDF Report"):

            pdf_data = create_pdf(
                patient,
                predictions,
                result,
                measurements
            )

            st.download_button(
                label="Download KidneyCare AI Report",
                data=pdf_data,
                file_name="KidneyCare_AI_Report.pdf",
                mime="application/pdf"
            )


# =====================================================
# 19. FOOTER
# =====================================================

st.divider()

st.caption(
    "KidneyCare AI | Sethu Institute of Technology | "
    "Educational screening support only. Not a medical diagnosis."
)


import streamlit as st
import numpy as np
import tensorflow as tf
import sqlite3
import json
import io
import urllib.parse

from PIL import Image
from huggingface_hub import hf_hub_download
from collections import Counter
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from xml.sax.saxutils import escape


# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="KidneyCare AI",
    page_icon="🩺",
    layout="wide"
)


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #f4f8fc !important;
    color: #243746 !important;
    overflow-x: hidden;
}

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #087f83 !important;
}

.stApp p,
.stApp label,
.stApp span,
.stApp li {
    color: #243746;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background-color: #ffffff !important;
    min-width: 260px;
}

[data-testid="stSidebar"] > div:first-child {
    background-color: #ffffff !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] li {
    color: #243746 !important;
    opacity: 1 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label,
[data-testid="stSidebar"] [data-testid="stRadio"] p {
    color: #243746 !important;
    opacity: 1 !important;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 8px;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    background-color: transparent !important;
}

/* INPUT FIELDS */

[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea {
    background-color: #ffffff !important;
    color: #243746 !important;
    border: 1px solid #cbd5df !important;
}

[data-testid="stTextInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder {
    color: #667788 !important;
    opacity: 1 !important;
}

/* SELECT BOX */

[data-testid="stSelectbox"] div {
    color: #243746 !important;
}

/* FILE UPLOADER */

[data-testid="stFileUploader"] {
    background-color: #ffffff !important;
    color: #243746 !important;
    border-radius: 12px;
    padding: 12px;
}

/* METRICS */

[data-testid="stMetricValue"] {
    font-size: 22px !important;
    overflow-wrap: anywhere;
    color: #243746 !important;
}

[data-testid="stMetricLabel"] {
    color: #243746 !important;
}

/* RESPONSIVE */

[data-testid="stHorizontalBlock"] {
    flex-wrap: wrap;
}

[data-testid="stAlert"] {
    overflow-wrap: anywhere;
}

/* CARDS */

.card {
    background-color: #ffffff !important;
    color: #243746 !important;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #dce5ed;
    margin-bottom: 15px;
}

.card h2,
.card h3,
.card p {
    color: #243746 !important;
}

/* BUTTONS */

.stButton button {
    background-color: #087f83 !important;
    color: #ffffff !important;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
}

.stButton button p {
    color: #ffffff !important;
}

.stButton button:hover {
    background-color: #06676a !important;
    color: #ffffff !important;
}

/* EXPANDER */

[data-testid="stExpander"] {
    background-color: #ffffff !important;
    border: 1px solid #dce5ed !important;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: #243746 !important;
}

/* CAPTIONS */

[data-testid="stCaptionContainer"] {
    color: #536575 !important;
}

/* DROPDOWN */

[data-baseweb="popover"],
[data-baseweb="menu"] {
    background-color: #ffffff !important;
}

[data-baseweb="menu"] * {
    color: #243746 !important;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# MODEL CONFIGURATION
# ==================================================

REPO_ID = "kanishka210107/kidneycare-models"

MODEL_FILES = [
    "CT_kidney_classification(1).h5",
    "CT_Kidney_Classification (2).h5",
    "CT_kidney_classification(3).h5"
]

CLASS_NAMES = [
    "Cyst",
    "Normal",
    "Stone",
    "Tumor"
]

IMAGE_SIZE = (224, 224)

DB_NAME = "kidneycare.db"


# ==================================================
# PAGE NAVIGATION
# ==================================================

PAGES = [
    "Welcome",
    "Patient Details",
    "CT Scan Upload",
    "Model Analysis",
    "Assessment",
    "Care Guidance",
    "Hospital Finder",
    "Prediction History",
    "PDF Report",
    "Scan Comparison",
    "Dashboard Analytics",
    "KidneyCare Chatbot"
]


def go_to_next_page():

    current_index = PAGES.index(
        st.session_state.navigation
    )

    if current_index < len(PAGES) - 1:

        st.session_state.navigation = PAGES[
            current_index + 1
        ]


# ==================================================
# DATABASE
# ==================================================

def get_connection():

    return sqlite3.connect(DB_NAME)


def initialize_database():

    conn = get_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT,
            patient_id TEXT,
            age INTEGER,
            gender TEXT,
            scan_name TEXT,
            prediction TEXT,
            model_results TEXT,
            created_at TEXT,
            image BLOB
        )
    """)

    conn.commit()
    conn.close()


initialize_database()


def save_prediction(
    patient_name,
    patient_id,
    age,
    gender,
    scan_name,
    prediction,
    model_results,
    image_bytes
):

    conn = get_connection()

    conn.execute("""
        INSERT INTO predictions (
            patient_name,
            patient_id,
            age,
            gender,
            scan_name,
            prediction,
            model_results,
            created_at,
            image
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        patient_name,
        patient_id,
        age,
        gender,
        scan_name,
        prediction,
        json.dumps(model_results),
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        image_bytes
    ))

    conn.commit()

    record_id = conn.execute(
        "SELECT last_insert_rowid()"
    ).fetchone()[0]

    conn.close()

    return record_id


def get_history():

    conn = get_connection()

    rows = conn.execute("""
        SELECT
            id,
            patient_name,
            patient_id,
            age,
            gender,
            scan_name,
            prediction,
            model_results,
            created_at
        FROM predictions
        ORDER BY id DESC
    """).fetchall()

    conn.close()

    return rows


def get_record(record_id):

    conn = get_connection()

    row = conn.execute("""
        SELECT *
        FROM predictions
        WHERE id = ?
    """, (record_id,)).fetchone()

    conn.close()

    return row


# ==================================================
# SESSION STATE
# ==================================================

defaults = {
    "patient_name": "",
    "patient_id": "",
    "age": 1,
    "gender": "Select",
    "uploaded_image": None,
    "uploaded_bytes": None,
    "scan_name": "",
    "model_results": [],
    "majority_result": None,
    "saved_record_id": None,
    "chat_messages": [],
    "navigation": "Welcome"
}

for key, value in defaults.items():

    if key not in st.session_state:

        st.session_state[key] = value


# ==================================================
# LOAD MODELS
# ==================================================

@st.cache_resource
def load_models():

    models = []

    token = st.secrets.get("HF_TOKEN", None)

    for filename in MODEL_FILES:

        model_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            token=token
        )

        model = tf.keras.models.load_model(
            model_path,
            compile=False
        )

        models.append(model)

    return models


# ==================================================
# PREDICTION FUNCTION
# ==================================================

def predict_models(image):

    models = load_models()

    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.array(
        image
    ).astype("float32")

    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    results = []

    for index, model in enumerate(models):

        prediction = model.predict(
            image_array,
            verbose=0
        )

        prediction = np.array(
            prediction
        ).flatten()

        if len(prediction) != len(CLASS_NAMES):

            raise ValueError(
                "Model output does not match the 4 configured classes."
            )

        predicted_index = int(
            np.argmax(prediction)
        )

        results.append({

            "model": f"Model {index + 1}",

            "prediction": CLASS_NAMES[predicted_index],

            "score": float(
                prediction[predicted_index]
            )

        })

    return results


# ==================================================
# PDF REPORT GENERATOR
# ==================================================

def create_pdf(record):

    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#087f83"),
        alignment=TA_CENTER,
        fontSize=20
    )

    story = []

    story.append(
        Paragraph(
            "KidneyCare AI Report",
            title_style
        )
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "AI-Assisted Kidney CT Scan Classification Report",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 20))

    (
        record_id,
        patient_name,
        patient_id,
        age,
        gender,
        scan_name,
        prediction,
        model_results,
        created_at,
        image
    ) = record

    patient_data = [
        ["Patient Details", "Information"],
        ["Patient Name", escape(str(patient_name or "Not provided"))],
        ["Patient ID", escape(str(patient_id or "Not provided"))],
        ["Age", str(age or "Not provided")],
        ["Gender", escape(str(gender or "Not provided"))],
        ["Scan Name", escape(str(scan_name or "Not provided"))],
        ["Date", escape(str(created_at))],
        ["AI Classification", escape(str(prediction))]
    ]

    table = Table(
        patient_data,
        colWidths=[170, 300]
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#087f83")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    story.append(table)

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Individual Model Results",
            styles["Heading2"]
        )
    )

    results = json.loads(model_results)

    model_data = [
        ["Model", "Prediction", "Raw Score"]
    ]

    for item in results:

        model_data.append([
            item["model"],
            item["prediction"],
            f"{item['score']:.4f}"
        ])

    model_table = Table(
        model_data,
        colWidths=[150, 150, 150]
    )

    model_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#087f83")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 9)
    ]))

    story.append(model_table)

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Important Medical Disclaimer",
            styles["Heading2"]
        )
    )

    story.append(
        Paragraph(
            "This AI-generated classification is not a confirmed "
            "medical diagnosis. Raw model scores are not necessarily "
            "calibrated probabilities. Consult a qualified healthcare "
            "professional for medical evaluation.",
            styles["Normal"]
        )
    )

    doc.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# ==================================================
# HEADER
# ==================================================

st.title("🩺 KidneyCare AI")

st.caption(
    "AI-Based Kidney CT Scan Classification and Assessment System"
)

st.divider()


# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("KidneyCare AI")

page = st.sidebar.radio(
    "Navigation",
    PAGES,
    key="navigation"
)


# ==================================================
# WELCOME
# ==================================================

if page == "Welcome":

    st.title("Welcome to KidneyCare AI")

    st.markdown("""
    <div class="card">

    <h3>Your AI-Assisted Kidney CT Scan Platform</h3>

    KidneyCare AI is an educational prototype designed
    to classify kidney CT scan images using three
    machine learning models.

    <h3>Features</h3>

    - Patient Information Management
    - CT Scan Image Upload
    - Three Model Classification
    - Majority Voting
    - Model Agreement Alert
    - Tamil and English Explanation
    - Prediction History
    - PDF Report Generation
    - Scan Comparison
    - Dashboard Analytics
    - KidneyCare Chatbot
    - Hospital Finder

    </div>
    """, unsafe_allow_html=True)

    st.info(
        "Educational prototype only. Not intended for medical diagnosis."
    )


# ==================================================
# PATIENT DETAILS
# ==================================================

elif page == "Patient Details":

    st.header("Patient Details")

    with st.form("patient_form"):

        name = st.text_input(
            "Patient Name",
            value=st.session_state.patient_name
        )

        patient_id = st.text_input(
            "Patient ID",
            value=st.session_state.patient_id
        )

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=int(st.session_state.age)
        )

        gender = st.selectbox(
            "Gender",
            ["Select", "Male", "Female", "Other"]
        )

        submitted = st.form_submit_button(
            "Save Patient Details"
        )

        if submitted:

            st.session_state.patient_name = name
            st.session_state.patient_id = patient_id
            st.session_state.age = age
            st.session_state.gender = gender

            st.success(
                "Patient details saved successfully!"
            )


# ==================================================
# CT SCAN UPLOAD
# ==================================================

elif page == "CT Scan Upload":

    st.header("Upload Kidney CT Scan")

    uploaded_file = st.file_uploader(
        "Choose CT scan image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        st.session_state.uploaded_image = image

        st.session_state.uploaded_bytes = image_bytes

        st.session_state.scan_name = uploaded_file.name

        st.image(
            image,
            caption="Uploaded CT Scan",
            width=400
        )

        st.success(
            "CT scan uploaded successfully!"
        )

        if st.button("Analyze CT Scan"):

            try:

                with st.spinner(
                    "Analyzing using three models..."
                ):

                    results = predict_models(image)

                    predictions = [
                        item["prediction"]
                        for item in results
                    ]

                    majority = Counter(
                        predictions
                    ).most_common(1)[0][0]

                    st.session_state.model_results = results

                    st.session_state.majority_result = majority

                    record_id = save_prediction(
                        st.session_state.patient_name,
                        st.session_state.patient_id,
                        st.session_state.age,
                        st.session_state.gender,
                        uploaded_file.name,
                        majority,
                        results,
                        image_bytes
                    )

                    st.session_state.saved_record_id = record_id

                st.success(
                    "Analysis completed and history saved!"
                )

                st.rerun()

            except Exception as e:

                st.error(
                    "Analysis failed."
                )

                st.exception(e)


# ==================================================
# MODEL ANALYSIS
# ==================================================

elif page == "Model Analysis":

    st.header("Model Analysis")

    if st.session_state.majority_result is None:

        st.warning(
            "Please upload and analyze a CT scan first."
        )

    else:

        for item in st.session_state.model_results:

            st.markdown(
                f"""
                <div class="card">

                <h3>{item['model']}</h3>

                <h2>{item['prediction']}</h2>

                Raw Model Score: {item['score']:.4f}

                </div>
                """,
                unsafe_allow_html=True
            )

        predictions = [
            item["prediction"]
            for item in st.session_state.model_results
        ]

        majority = st.session_state.majority_result

        agreement = Counter(
            predictions
        )[majority]

        st.subheader("Majority Voting Result")

        st.success(
            f"Final Classification: {majority}"
        )

        st.write(
            f"Model Agreement: {agreement}/3"
        )

        if len(set(predictions)) == 1:

            st.success(
                "All three models agree."
            )

        else:

            st.warning(
                "Model disagreement detected. "
                "Further medical review is recommended."
            )

        st.caption(
            "Raw scores are not necessarily calibrated clinical probabilities."
        )


# ==================================================
# ASSESSMENT
# ==================================================

elif page == "Assessment":

    st.header("Assessment Details")

    if st.session_state.majority_result is None:

        st.warning(
            "Please analyze a CT scan first."
        )

    else:

        result = st.session_state.majority_result

        language = st.selectbox(
            "Choose Language",
            ["English", "தமிழ்"]
        )

        st.success(
            f"AI Classification: {result}"
        )

        explanations = {

            "English": {

                "Cyst":
                "The model detected a pattern classified as Cyst. "
                "Consult a doctor for proper evaluation.",

                "Normal":
                "The model classified the scan as Normal. "
                "This does not rule out every medical condition.",

                "Stone":
                "The model detected a pattern classified as Stone. "
                "Medical evaluation is needed to confirm it.",

                "Tumor":
                "The model detected a pattern classified as Tumor. "
                "Consult a specialist for further examination."

            },

            "தமிழ்": {

                "Cyst":
                "சிறுநீரக நீர்க்கட்டி போன்ற அமைப்பை மாடல் "
                "கண்டறிந்துள்ளது. மருத்துவரை அணுகவும்.",

                "Normal":
                "ஸ்கேன் சாதாரணமானது என்று மாடல் கணித்துள்ளது. "
                "இது அனைத்து நோய்களையும் நிராகரிக்காது.",

                "Stone":
                "சிறுநீரகக் கல் போன்ற அமைப்பை மாடல் "
                "கண்டறிந்துள்ளது. மருத்துவரிடம் பரிசோதனை செய்யவும்.",

                "Tumor":
                "கட்டி போன்ற அமைப்பை மாடல் கண்டறிந்துள்ளது. "
                "மேலதிக பரிசோதனைக்காக நிபுணரை அணுகவும்."

            }
        }

        st.subheader("Result Explanation")

        st.info(
            explanations[language][result]
        )

        st.caption(
            "AI prediction is not a confirmed medical diagnosis."
        )


# ==================================================
# CARE GUIDANCE
# ==================================================

elif page == "Care Guidance":

    st.header("General Kidney Care Guidance")

    st.markdown("""
    <div class="card">

    - Maintain adequate hydration as advised by your doctor.
    - Follow a balanced and healthy diet.
    - Monitor blood pressure and blood sugar.
    - Avoid unnecessary use of pain medications.
    - Attend regular medical check-ups.
    - Consult a healthcare professional if symptoms occur.

    </div>
    """, unsafe_allow_html=True)

    st.warning(
        "Treatment decisions should be made with a qualified healthcare professional."
    )


# ==================================================
# HOSPITAL FINDER
# ==================================================

elif page == "Hospital Finder":

    st.header("Hospital Finder")

    location = st.text_input(
        "Enter City / Area / Pincode"
    )

    if st.button("Find Hospitals"):

        if location.strip():

            query = urllib.parse.quote(
                "kidney hospital nephrology near " + location
            )

            url = (
                "https://www.google.com/maps/search/"
                "?api=1&query=" + query
            )

            st.markdown(
                f"[Find Hospitals Near {location}]({url})"
            )

        else:

            st.warning(
                "Please enter your location."
            )


# ==================================================
# PREDICTION HISTORY
# ==================================================

elif page == "Prediction History":

    st.header("Prediction History")

    history = get_history()

    if not history:

        st.info(
            "No prediction history available."
        )

    else:

        st.write(
            f"Total Records: {len(history)}"
        )

        for row in history:

            (
                record_id,
                patient_name,
                patient_id,
                age,
                gender,
                scan_name,
                prediction,
                model_results,
                created_at
            ) = row

            with st.expander(
                f"Record #{record_id} - {prediction} - {created_at}"
            ):

                st.write(
                    f"Patient Name: {patient_name or 'Not provided'}"
                )

                st.write(
                    f"Patient ID: {patient_id or 'Not provided'}"
                )

                st.write(
                    f"Age: {age}"
                )

                st.write(
                    f"Gender: {gender}"
                )

                st.write(
                    f"Scan: {scan_name}"
                )

                st.write(
                    f"Prediction: {prediction}"
                )

                if st.button(
                    "Load This Record",
                    key=f"load_{record_id}"
                ):

                    st.session_state.saved_record_id = record_id

                    st.success(
                        "Record selected for report and comparison."
                    )

                    st.rerun()


# ==================================================
# PDF REPORT
# ==================================================

elif page == "PDF Report":

    st.header("Download PDF Report")

    history = get_history()

    if not history:

        st.warning(
            "No saved prediction records available."
        )

    else:

        record_options = {
            f"#{row[0]} - {row[6]} - {row[8]}": row[0]
            for row in history
        }

        selected = st.selectbox(
            "Select Prediction Record",
            list(record_options.keys())
        )

        if st.button("Generate PDF Report"):

            record_id = record_options[selected]

            record = get_record(record_id)

            if record:

                pdf_bytes = create_pdf(record)

                st.download_button(
                    label="Download PDF",
                    data=pdf_bytes,
                    file_name=f"KidneyCare_Report_{record_id}.pdf",
                    mime="application/pdf"
                )


# ==================================================
# SCAN COMPARISON
# ==================================================

elif page == "Scan Comparison":

    st.header("Scan Comparison")

    history = get_history()

    if not history:

        st.warning(
            "No saved scan records available."
        )

    elif st.session_state.saved_record_id is None:

        st.info(
            "Upload and analyze a scan first, or select a record from Prediction History."
        )

    else:

        current_id = st.session_state.saved_record_id

        current_record = get_record(current_id)

        if current_record is None:

            st.warning(
                "Selected record could not be found."
            )

        else:

            older_records = [
                row for row in history
                if row[0] != current_id
            ]

            if not older_records:

                st.info(
                    "At least two saved scan records are needed for comparison."
                )

            else:

                choices = {
                    f"#{row[0]} - {row[6]} - {row[8]}": row[0]
                    for row in older_records
                }

                selected = st.selectbox(
                    "Select Previous Scan",
                    list(choices.keys())
                )

                previous_record = get_record(
                    choices[selected]
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.subheader("Previous Scan")

                    if previous_record[9]:

                        st.image(
                            Image.open(
                                io.BytesIO(previous_record[9])
                            ),
                            use_container_width=True
                        )

                    st.write(
                        f"Prediction: {previous_record[6]}"
                    )

                    st.caption(
                        previous_record[8]
                    )

                with col2:

                    st.subheader("Selected Scan")

                    if current_record[9]:

                        st.image(
                            Image.open(
                                io.BytesIO(current_record[9])
                            ),
                            use_container_width=True
                        )

                    st.write(
                        f"Prediction: {current_record[6]}"
                    )

                    st.caption(
                        current_record[8]
                    )

                if previous_record[6] == current_record[6]:

                    st.success(
                        "Both records have the same model classification."
                    )

                else:

                    st.warning(
                        "The model classifications are different. "
                        "This does not by itself establish disease progression."
                    )


# ==================================================
# DASHBOARD ANALYTICS
# ==================================================

elif page == "Dashboard Analytics":

    st.header("Dashboard Analytics")

    history = get_history()

    if not history:

        st.info(
            "Analyze scans to view dashboard analytics."
        )

    else:

        total = len(history)

        predictions = [
            row[6] for row in history
        ]

        counts = Counter(predictions)

        c1, c2 = st.columns(2)

        with c1:

            st.metric(
                "Total Scans",
                total
            )

        with c2:

            st.metric(
                "Unique Classifications",
                len(counts)
            )

        st.subheader("Classification Distribution")

        chart_data = {
            "Classification": list(CLASS_NAMES),
            "Number of Scans": [
                counts.get(name, 0)
                for name in CLASS_NAMES
            ]
        }

        st.bar_chart(
            chart_data,
            x="Classification",
            y="Number of Scans"
        )

        st.subheader("Recent Predictions")

        for row in history[:5]:

            st.write(
                f"Record #{row[0]} | {row[6]} | {row[8]}"
            )

        st.caption(
            "These are application prediction counts, not clinical prevalence statistics."
        )


# ==================================================
# KIDNEYCARE CHATBOT
# ==================================================

elif page == "KidneyCare Chatbot":

    st.header("KidneyCare Chatbot")

    st.write(
        "Ask general questions about kidney health."
    )

    faq = {

        "what is kidney":
        "Kidneys are two organs that filter waste and extra fluid from the blood.",

        "kidney function":
        "Kidneys help remove waste, balance fluids and electrolytes, and support blood pressure regulation.",

        "kidney stone":
        "Kidney stones are hard deposits that form in the kidneys. Their management depends on size, location, symptoms, and clinical findings.",

        "kidney cyst":
        "A kidney cyst is a fluid-filled sac in or on the kidney. A healthcare professional can evaluate its features.",

        "kidney tumor":
        "A kidney tumor is an abnormal growth. Further imaging and specialist evaluation are needed to determine what it is.",

        "symptoms":
        "Possible kidney-related symptoms include pain, blood in urine, swelling, and changes in urination. Symptoms require medical evaluation.",

        "water":
        "Hydration needs vary by person. Follow your healthcare professional's advice, especially if you have kidney or heart conditions.",

        "doctor":
        "A nephrologist specializes in kidney health. A urologist also evaluates many kidney stone and urinary tract conditions."
    }

    user_question = st.text_input(
        "Enter your question"
    )

    if st.button("Send Message"):

        if user_question.strip():

            question = user_question.lower()

            answer = None

            for keyword, response in faq.items():

                if keyword in question:

                    answer = response
                    break

            if answer is None:

                answer = (
                    "I can answer general kidney health questions "
                    "about kidney function, stones, cysts, tumors, "
                    "symptoms, hydration, and specialists. "
                    "For personal medical advice, please consult a doctor."
                )

            st.session_state.chat_messages.append(
                ("You", user_question)
            )

            st.session_state.chat_messages.append(
                ("KidneyCare AI", answer)
            )

    for speaker, message in st.session_state.chat_messages:

        if speaker == "You":

            st.markdown(
                f"**You:** {message}"
            )

        else:

            st.info(
                f"**KidneyCare AI:** {message}"
            )

    if st.button("Clear Chat"):

        st.session_state.chat_messages = []

        st.rerun()


# ==================================================
# NEXT BUTTON - ALL PAGES
# ==================================================

st.divider()

current_index = PAGES.index(page)

if current_index < len(PAGES) - 1:

    st.write(
        f"Page {current_index + 1} of {len(PAGES)}"
    )

    progress = (
        (current_index + 1) / len(PAGES)
    )

    st.progress(progress)

    left, right = st.columns([4, 1])

    with right:

        st.button(
            "Next →",
            key=f"next_{current_index}",
            on_click=go_to_next_page,
            use_container_width=True
        )

else:

    st.success(
        "You have reached the final page!"
    )

    st.write(
        "Thank you for using KidneyCare AI."
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "KidneyCare AI | Educational Prototype | "
    "Not intended for medical diagnosis or treatment."
)


import os
import io
import re
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import plotly.graph_objects as go
import speech_recognition as sr

from PIL import Image
from huggingface_hub import hf_hub_download
from collections import Counter
from urllib.parse import quote
from datetime import datetime
from gtts import gTTS
from pypdf import PdfReader

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="KidneyCare AI | SIT",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. PROFESSIONAL COLOUR THEME
# ==================================================

st.markdown("""
<style>
.stApp {
    background: #F3F7FB;
    color: #24364B;
}

[data-testid="stHeader"] {
    background: #FFFFFF;
}

[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #DCE6EF;
}

[data-testid="stSidebar"] * {
    color: #173B5E;
}

h1, h2, h3 {
    color: #173B5E !important;
}

p, label, li {
    color: #46596D;
}

.main .block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(120deg, #153B5B, #087F83);
    padding: 35px 20px;
    border-radius: 18px;
    text-align: center;
    margin-bottom: 25px;
}

.hero h1, .hero h2, .hero p {
    color: white !important;
}

.hero h1 {
    font-size: 40px;
}

.hero p {
    font-size: 16px;
}

.info-card {
    background: #FFFFFF;
    border: 1px solid #DFE8F0;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 15px;
}

.info-card h3 {
    color: #087F83 !important;
}

.stButton > button {
    background: #087F83;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #06676A;
    color: white;
}

div[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid #DFE8F0;
    border-radius: 12px;
    padding: 20px;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #DFE8F0;
    border-radius: 12px;
    padding: 15px;
}

.footer {
    text-align: center;
    color: #718096;
    padding: 25px;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. MODEL CONFIGURATION
# ==================================================

REPO_ID = "kanishka210107/kidneycare-models"

MODEL_FILES = [
    "CT_kidney_classification(1).h5",
    "CT_Kidney_Classification (2).h5",
    "CT_kidney_classification(3).h5"
]

CLASS_NAMES = ["Cyst", "Normal", "Stone", "Tumor"]
IMAGE_SIZE = (224, 224)


# ==================================================
# 4. SESSION STATE
# ==================================================

DEFAULTS = {
    "patient": {},
    "registered": False,
    "scan_image": None,
    "scan_name": "",
    "results": None,
    "final_prediction": None,
    "scan_history": [],
    "clinical": {},
    "appointments": [],
    "chat_history": [],
    "diet_plan": [],
    "medicine_list": [],
    "patient_location": "",
    "last_report_text": ""
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# 5. LOAD MODELS
# ==================================================

@st.cache_resource(show_spinner="Loading kidney AI models...")
def load_models():

    token = st.secrets["HF_TOKEN"]
    loaded_models = []

    for filename in MODEL_FILES:

        model_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            token=token,
            repo_type="model"
        )

        model = tf.keras.models.load_model(
            model_path,
            compile=False
        )

        loaded_models.append(model)

    return loaded_models


models = None
model_error = None

try:
    models = load_models()
except Exception as error:
    model_error = str(error)


# ==================================================
# 6. COMMON FUNCTIONS
# ==================================================

def show_header():

    st.markdown("""
    <div class="hero">
        <h1>🩺 KidneyCare AI</h1>
        <h2>Sethu Institute of Technology</h2>
        <p>Department of Artificial Intelligence and Data Science</p>
        <p>Smart Kidney Health Support Platform</p>
    </div>
    """, unsafe_allow_html=True)


def preprocess_image(image):

    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

    array = np.array(image, dtype=np.float32)
    array = array / 255.0

    return np.expand_dims(array, axis=0)


def get_predictions(image):

    processed = preprocess_image(image)
    outputs = []

    for model in models:

        prediction = model.predict(processed, verbose=0)
        prediction = np.asarray(prediction).reshape(-1)

        if len(prediction) != 4:
            raise ValueError(
                "Model output does not contain four classes."
            )

        outputs.append(prediction)

    return outputs


def get_final_prediction(results):

    predicted_classes = [
        CLASS_NAMES[int(np.argmax(result))]
        for result in results
    ]

    votes = Counter(predicted_classes)
    return votes.most_common(1)[0][0]


def make_maps_url(location):

    query = quote(
        "Kidney hospital nephrologist urologist near " + location
    )

    return (
        "https://www.google.com/maps/search/?api=1&query="
        + query
    )


# ==================================================
# 7. SIDEBAR
# ==================================================

st.sidebar.markdown(
    "<h2 style='color:#087F83;'>🩺 KidneyCare AI</h2>",
    unsafe_allow_html=True
)

st.sidebar.caption("Sethu Institute of Technology")

st.sidebar.divider()

page = st.sidebar.radio(
    "APPLICATION MENU",
    [
        "Dashboard",
        "Patient Profile",
        "Kidney Scan AI",
        "AI Health Assistant",
        "Education Studio",
        "Diet & Nutrition",
        "Patient History",
        "Hospital Directory",
        "My Appointments",
        "About",
        "Medical Reports"
    ]
)

st.sidebar.divider()

if models:
    st.sidebar.success("AI Models Available")
else:
    st.sidebar.error("Model loading failed")
    st.sidebar.caption(model_error or "Check Hugging Face access.")

if st.session_state.registered:
    st.sidebar.markdown("### 👤 Patient Account")
    st.sidebar.write(st.session_state.patient.get("Name", "Patient"))


show_header()


# ==================================================
# 8. PATIENT REGISTRATION / PROFILE
# ==================================================

if page == "Patient Profile":

    st.title("👋 Welcome, Patient")

    st.subheader("Patient Profile Registration")

    with st.form("patient_registration"):

        name = st.text_input("Patient Full Name")
        email = st.text_input("Email Address")
        age = st.number_input(
            "Age", min_value=1, max_value=120, value=25
        )

        gender = st.selectbox(
            "Gender",
            ["Select", "Male", "Female", "Other"]
        )

        phone = st.text_input("Contact Number")
        location = st.text_input("City / Area / PIN Code")

        diabetes = st.selectbox("Diabetes", ["No", "Yes"])
        bp = st.selectbox("Blood Pressure", ["No", "Yes"])

        kidney_history = st.selectbox(
            "Previous Kidney Disease",
            ["No", "Yes"]
        )

        allergies = st.text_area("Allergies")
        symptoms = st.text_area("Current Symptoms")

        submitted = st.form_submit_button("Create Patient Profile")

    if submitted:

        if not name.strip() or gender == "Select":
            st.error("Enter patient name and select gender.")

        else:

            st.session_state.patient = {
                "Name": name,
                "Email": email,
                "Age": age,
                "Gender": gender,
                "Phone": phone,
                "Location": location,
                "Diabetes": diabetes,
                "Blood Pressure": bp,
                "Kidney History": kidney_history,
                "Allergies": allergies,
                "Symptoms": symptoms
            }

            st.session_state.patient_location = location
            st.session_state.registered = True

            st.success("Patient profile created successfully!")

    if st.session_state.registered:

        st.subheader("Patient Information")

        st.dataframe(
            pd.DataFrame(
                list(st.session_state.patient.items()),
                columns=["Information", "Details"]
            ),
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Prototype note: this profile is held in the current app session. "
        "It is not a persistent or secure patient account system."
    )


# ==================================================
# 9. DASHBOARD
# ==================================================

elif page == "Dashboard":

    st.title("Welcome to KidneyCare AI")

    st.markdown("""
    <div class="info-card">
    <h3>Smart Kidney Health Support</h3>
    <p>
    KidneyCare AI is a machine-learning-based platform
    designed to support preliminary kidney CT image
    classification and patient health information management.
    </p>
    <p>
    The platform combines kidney scan analysis, AI-assisted
    education, patient history, diet information and hospital
    search in one user-friendly interface.
    </p>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.registered:

        st.subheader(
            "Welcome, " + st.session_state.patient["Name"]
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Patient Age",
            st.session_state.patient["Age"]
        )

        c2.metric(
            "Scan Records",
            len(st.session_state.scan_history)
        )

        c3.metric(
            "Appointments",
            len(st.session_state.appointments)
        )

    else:

        st.info("Create your patient profile to get started.")

    st.subheader("Available Features")

    features = [
        ("👤 Patient Profile", "Patient information management."),
        ("🧠 Kidney Scan AI", "Four-class CT scan classification."),
        ("🤖 AI Assistant", "Tamil and English health education."),
        ("🫀 Education Studio", "Interactive kidney anatomy education."),
        ("🥗 Diet & Nutrition", "General kidney nutrition information."),
        ("🏥 Hospital Directory", "Location-based hospital search."),
        ("📊 Patient History", "View available scan records."),
        ("📄 Medical Reports", "Medical report explanation and PDF export.")
    ]

    cols = st.columns(2)

    for index, (title, description) in enumerate(features):

        with cols[index % 2]:

            st.markdown(
                f"""
                <div class="info-card">
                <h3>{title}</h3>
                <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.info(
        "Our goal is to make preliminary kidney scan analysis "
        "and kidney health education easier to access."
    )


# ==================================================
# 10. KIDNEY SCAN AI
# ==================================================

elif page == "Kidney Scan AI":

    st.title("🧠 Kidney CT Scan Analysis")

    if not st.session_state.registered:
        st.warning("Please create your patient profile first.")

    elif models is None:
        st.error("Models could not be loaded.")
        st.code(model_error or "Unknown model error")

    else:

        uploaded = st.file_uploader(
            "Upload Kidney CT Image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded:

            image = Image.open(uploaded).convert("RGB")

            st.session_state.scan_image = image
            st.session_state.scan_name = uploaded.name

            st.image(
                image,
                caption="Uploaded Kidney CT Image",
                width=400
            )

            if st.button("Analyze Kidney Scan"):

                try:

                    with st.spinner("Analyzing image..."):

                        results = get_predictions(image)
                        final_class = get_final_prediction(results)

                    st.session_state.results = results
                    st.session_state.final_prediction = final_class

                    st.session_state.scan_history.append({
                        "Date": datetime.now().strftime("%d-%m-%Y %H:%M"),
                        "Image": uploaded.name,
                        "Prediction": final_class
                    })

                    st.success("Analysis completed.")

                    st.subheader("Classification Result")

                    st.markdown(
                        f"""
                        <div class="info-card">
                        <h2>{final_class}</h2>
                        <p>Preliminary model classification result.</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    st.subheader("Individual Model Results")

                    for i, result in enumerate(results):

                        index = int(np.argmax(result))
                        score = float(result[index] * 100)

                        st.write(
                            f"Model {i+1}: "
                            f"**{CLASS_NAMES[index]}**"
                        )

                        st.progress(
                            min(max(score / 100, 0), 1)
                        )

                        st.caption(
                            f"Raw model output score: {score:.2f}%"
                        )

                    st.warning(
                        "These scores are not clinically calibrated "
                        "probabilities. The classification is not a diagnosis."
                    )

                except Exception as error:

                    st.error("Prediction failed.")
                    st.exception(error)


# ==================================================
# 11. GRAD-CAM HEATMAP
# ==================================================

elif page == "AI Health Assistant":

    st.title("🤖 AI Health Assistant")

    st.caption(
        "Ask general kidney health questions in Tamil or English."
    )

    st.subheader("AI Medical Report Explainer")

    report_file = st.file_uploader(
        "Upload medical report PDF",
        type=["pdf"],
        key="report_upload"
    )

    if report_file:

        try:

            reader = PdfReader(report_file)

            report_text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

            st.session_state.last_report_text = report_text

            st.text_area(
                "Extracted Report Text",
                report_text,
                height=180
            )

            st.info(
                "The extracted text can be used to understand "
                "medical terms. Confirm all interpretations with your doctor."
            )

        except Exception as error:

            st.error("Could not read this PDF.")
            st.caption(str(error))

    st.divider()

    st.subheader("Tamil + English Health Assistant")

    language = st.selectbox(
        "Choose Language",
        ["English", "Tamil"]
    )

    question = st.text_input(
        "Ask your kidney health question"
    )

    def health_response(text, language):

        q = text.lower()

        if any(x in q for x in ["stone", "கல்", "kidney stone"]):

            if language == "Tamil":
                return (
                    "சிறுநீரக கல் சிகிச்சை அதன் அளவு, இடம், "
                    "அடைப்பு மற்றும் அறிகுறிகளைப் பொறுத்தது. "
                    "மருத்துவரை அணுகி பரிசோதனை செய்ய வேண்டும்."
                )

            return (
                "Kidney stone management depends on its size, "
                "location, obstruction and symptoms. Consult a "
                "urologist for appropriate assessment."
            )

        if any(x in q for x in ["tumor", "cancer", "கட்டி"]):

            if language == "Tamil":
                return (
                    "சிறுநீரக கட்டி இருப்பது scan மட்டும் வைத்து "
                    "உறுதி செய்ய முடியாது. Radiologist மற்றும் "
                    "urologist மதிப்பீடு அவசியம்."
                )

            return (
                "A kidney tumor requires specialist evaluation. "
                "CT classification alone cannot determine the "
                "complete diagnosis or treatment."
            )

        if any(x in q for x in ["cyst", "நீர்க்கட்டி"]):

            if language == "Tamil":
                return (
                    "சிறுநீரக நீர்க்கட்டிகள் எளிமையானதாகவோ "
                    "சிக்கலானதாகவோ இருக்கலாம். அதன் வகையை "
                    "மருத்துவர் மதிப்பீடு செய்ய வேண்டும்."
                )

            return (
                "Kidney cysts can have different characteristics. "
                "A clinician or radiologist should assess the cyst "
                "and determine whether follow-up is required."
            )

        if language == "Tamil":

            return (
                "உங்கள் கேள்விக்கு பொதுவான சிறுநீரக ஆரோக்கிய "
                "தகவலை வழங்க முடியும். தனிப்பட்ட மருத்துவ "
                "ஆலோசனைக்கு மருத்துவரை அணுகவும்."
            )

        return (
            "I can provide general kidney health information. "
            "For personal diagnosis and treatment decisions, "
            "please consult a qualified healthcare professional."
        )

    if st.button("Get Answer"):

        if question.strip():

            answer = health_response(question, language)

            st.session_state.chat_history.append({
                "Question": question,
                "Answer": answer
            })

            st.markdown("### Assistant Response")
            st.info(answer)

            try:

                tts = gTTS(
                    text=answer,
                    lang="ta" if language == "Tamil" else "en"
                )

                audio_buffer = io.BytesIO()
                tts.write_to_fp(audio_buffer)

                st.audio(
                    audio_buffer.getvalue(),
                    format="audio/mp3"
                )

            except Exception:
                st.caption("Voice playback is unavailable right now.")

    st.markdown("### Conversation History")

    for item in st.session_state.chat_history:

        st.write("**You:**", item["Question"])
        st.info(item["Answer"])


# ==================================================
# 12. EDUCATION STUDIO + 3D KIDNEY
# ==================================================

elif page == "Education Studio":

    st.title("🫀 Kidney Animation & Education Studio")

    st.write(
        "Explore an illustrative 3D kidney model for anatomy education."
    )

    st.warning(
        "This is an educational schematic, not a clinical 3D reconstruction."
    )

    t = np.linspace(0, 2 * np.pi, 70)
    u = np.linspace(0, np.pi, 50)

    T, U = np.meshgrid(t, u)

    X = 1.0 * np.sin(U) * np.cos(T)
    Y = 0.65 * np.sin(U) * np.sin(T)
    Z = 1.3 * np.cos(U)

    # Create an indentation to suggest kidney shape.
    X = X - 0.25 * np.exp(-((Z - 0.1) ** 2) / 0.25)

    fig = go.Figure(
        data=[
            go.Surface(
                x=X,
                y=Y,
                z=Z,
                colorscale=[
                    [0, "#A83D50"],
                    [0.5, "#D97982"],
                    [1, "#F0B1B5"]
                ],
                showscale=False,
                opacity=0.95
            )
        ]
    )

    fig.update_layout(
        title="Illustrative 3D Kidney Model",
        scene=dict(
            xaxis_visible=False,
            yaxis_visible=False,
            zaxis_visible=False,
            bgcolor="#F3F7FB",
            aspectmode="data"
        ),
        paper_bgcolor="#F3F7FB",
        height=550
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Kidney Education")

    topic = st.selectbox(
        "Select a topic",
        [
            "Kidney Anatomy",
            "Kidney Stone Formation",
            "Kidney Cyst",
            "Kidney Tumor",
            "Nephron Function"
        ]
    )

    education = {
        "Kidney Anatomy": (
            "The kidneys filter blood and help regulate fluid "
            "and electrolyte balance."
        ),
        "Kidney Stone Formation": (
            "Kidney stones form when certain minerals and salts "
            "crystallize in urine."
        ),
        "Kidney Cyst": (
            "A kidney cyst is a fluid-filled sac. Different cyst "
            "types require different assessments."
        ),
        "Kidney Tumor": (
            "A kidney tumor is an abnormal growth that requires "
            "appropriate medical investigation."
        ),
        "Nephron Function": (
            "Nephrons are the functional units of the kidney "
            "responsible for filtering blood and forming urine."
        )
    }

    st.info(education[topic])


# ==================================================
# 13. DIET & NUTRITION
# ==================================================

elif page == "Diet & Nutrition":

    st.title("🥗 Diet & Nutrition Studio")

    st.info(
        "Dietary needs vary according to kidney function, "
        "blood tests, medicines and individual health conditions."
    )

    food_data = {
        "General healthy habits": [
            "Follow a balanced diet.",
            "Avoid excessive salt where medically advised.",
            "Follow your clinician's hydration guidance.",
            "Discuss dietary changes with a renal dietitian."
        ],
        "Food safety": [
            "Check food labels.",
            "Discuss potassium and phosphorus restrictions "
            "if you have kidney disease.",
            "Avoid unverified herbal kidney remedies."
        ]
    }

    for category, items in food_data.items():

        with st.expander(category, expanded=True):

            for item in items:
                st.write("•", item)

    st.subheader("Personal Nutrition Notes")

    with st.form("nutrition_form"):

        preference = st.text_area(
            "Food preferences and restrictions"
        )

        allergies = st.text_area(
            "Food allergies"
        )

        diet_submit = st.form_submit_button("Save Nutrition Notes")

    if diet_submit:

        st.session_state.diet_plan = [
            preference,
            allergies
        ]

        st.success("Nutrition notes saved for this session.")

    st.warning(
        "This application does not prescribe a kidney diet. "
        "Ask a renal dietitian for an individualized meal plan."
    )


# ==================================================
# 14. PATIENT HISTORY
# ==================================================

elif page == "Patient History":

    st.title("📊 Patient Medical History")

    if not st.session_state.registered:

        st.warning("Register patient profile first.")

    else:

        st.subheader("Patient Profile")

        st.write(
            st.session_state.patient["Name"]
        )

        st.subheader("Scan History")

        if st.session_state.scan_history:

            st.dataframe(
                pd.DataFrame(st.session_state.scan_history),
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("No scan history available.")

        if len(st.session_state.scan_history) >= 2:

            st.subheader("Previous Scan Comparison")

            history = pd.DataFrame(
                st.session_state.scan_history
            )

            st.dataframe(
                history.tail(2),
                use_container_width=True,
                hide_index=True
            )

        st.caption(
            "History is session-based in this prototype. "
            "It will not be permanently stored after the session ends."
        )


# ==================================================
# 15. HOSPITAL DIRECTORY
# ==================================================

elif page == "Hospital Directory":

    st.title("🏥 Nearby Hospital & Specialist Directory")

    st.write(
        "Find hospitals and kidney specialists using the patient's location."
    )

    default_location = st.session_state.patient_location

    location = st.text_input(
        "Enter Patient City / Area / PIN Code",
        value=default_location,
        placeholder="Example: Kariapatti, Virudhunagar"
    )

    specialty = st.selectbox(
        "Choose Specialist",
        [
            "Kidney Hospital",
            "Nephrologist",
            "Urologist",
            "Dialysis Centre",
            "Multi-speciality Hospital"
        ]
    )

    if st.button("Find Nearby Hospitals"):

        if location.strip():

            st.session_state.patient_location = location

            search = quote(
                specialty + " near " + location
            )

            maps_url = (
                "https://www.google.com/maps/search/?api=1&query="
                + search
            )

            st.success(
                "Hospital search prepared for: " + location
            )

            st.markdown(
                f"[📍 View Nearby Hospitals on Google Maps]({maps_url})"
            )

            st.info(
                "Check the hospital's current services, "
                "availability and contact details before visiting."
            )

        else:

            st.error("Please enter the patient's location.")

    st.caption(
        "The directory uses the location entered by the patient. "
        "It does not automatically track GPS or verify hospital availability."
    )


# ==================================================
# 16. APPOINTMENTS
# ==================================================

elif page == "My Appointments":

    st.title("📅 My Appointments")

    if not st.session_state.registered:

        st.warning("Register your profile first.")

    else:

        with st.form("appointment_form"):

            doctor = st.selectbox(
                "Specialist",
                ["Nephrologist", "Urologist", "General Physician"]
            )

            hospital = st.text_input("Hospital Name")

            appointment_date = st.date_input(
                "Appointment Date"
            )

            appointment_time = st.time_input(
                "Appointment Time"
            )

            reason = st.text_area(
                "Reason for Appointment"
            )

            save = st.form_submit_button("Save Appointment")

        if save:

            st.session_state.appointments.append({
                "Doctor": doctor,
                "Hospital": hospital,
                "Date": str(appointment_date),
                "Time": str(appointment_time),
                "Reason": reason
            })

            st.success("Appointment saved in this session.")

        if st.session_state.appointments:

            st.subheader("Appointment History")

            st.dataframe(
                pd.DataFrame(st.session_state.appointments),
                use_container_width=True,
                hide_index=True
            )


# ==================================================
# 17. ABOUT
# ==================================================

elif page == "About":

    st.title("About KidneyCare AI")

    st.markdown("""
    **KidneyCare AI** is a student-developed healthcare
    support application from the Department of Artificial
    Intelligence and Data Science, Sethu Institute of Technology.

    The application combines:

    - Machine-learning-based kidney CT classification
    - Three-model prediction comparison
    - Grad-CAM explainability
    - Kidney anatomy education
    - Bilingual health assistance
    - Nutrition information
    - Patient history
    - Hospital search
    - Medical report support
    """)

    st.subheader("Project Objective")

    st.write(
        "To develop an accessible educational platform that "
        "supports preliminary kidney CT image classification "
        "and provides organized kidney health information."
    )

    st.warning(
        "This project is not a replacement for medical diagnosis, "
        "radiology reporting or professional treatment."
    )


# ==================================================
# 18. MEDICAL REPORTS
# ==================================================

elif page == "Medical Reports":

    st.title("📄 Medical Reports")

    st.subheader("AI Medical Report Explainer")

    uploaded_pdf = st.file_uploader(
        "Upload a medical report",
        type=["pdf"],
        key="medical_report_page"
    )

    if uploaded_pdf:

        try:

            reader = PdfReader(uploaded_pdf)

            text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

            st.text_area(
                "Extracted Report Content",
                text,
                height=300
            )

            st.info(
                "Review the report with your doctor. "
                "The extracted text is not a diagnosis."
            )

        except Exception as error:

            st.error("Unable to extract report.")
            st.caption(str(error))

    st.divider()

    st.subheader("Download Patient Summary")

    if st.session_state.registered:

        if st.button("Prepare PDF Summary"):

            buffer = io.BytesIO()

            pdf = SimpleDocTemplate(
                buffer,
                pagesize=A4
            )

            styles = getSampleStyleSheet()

            title_style = ParagraphStyle(
                "CustomTitle",
                parent=styles["Title"],
                textColor=colors.HexColor("#153B5B"),
                alignment=TA_CENTER
            )

            story = [
                Paragraph("KidneyCare AI", title_style),
                Spacer(1, 15),
                Paragraph(
                    "Sethu Institute of Technology",
                    styles["Heading2"]
                ),
                Paragraph(
                    "Patient Information Summary",
                    styles["Heading2"]
                ),
                Spacer(1, 12)
            ]

            patient_data = [["Field", "Details"]]

            for key, value in st.session_state.patient.items():

                patient_data.append([
                    str(key),
                    str(value) if value else "-"
                ])

            table = Table(
                patient_data,
                colWidths=[150, 350]
            )

            table.setStyle(
                TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0),
                     colors.HexColor("#153B5B")),
                    ("TEXTCOLOR", (0, 0), (-1, 0),
                     colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5,
                     colors.HexColor("#DCE6EF")),
                    ("PADDING", (0, 0), (-1, -1), 7),
                    ("VALIGN", (0, 0), (-1, -1), "TOP")
                ])
            )

            story.append(table)

            story.append(Spacer(1, 20))

            result = (
                st.session_state.final_prediction
                or "No scan prediction recorded"
            )

            story.append(
                Paragraph(
                    "Latest CT Classification: " + result,
                    styles["Normal"]
                )
            )

            story.append(Spacer(1, 15))

            story.append(
                Paragraph(
                    "Disclaimer: Educational preliminary screening "
                    "support only. Not a medical diagnosis.",
                    styles["Italic"]
                )
            )

            pdf.build(story)

            buffer.seek(0)

            st.download_button(
                "Download PDF",
                buffer.getvalue(),
                file_name="KidneyCare_AI_Report.pdf",
                mime="application/pdf"
            )

    else:

        st.info("Register a patient profile to prepare a summary.")


# ==================================================
# 19. FOOTER
# ==================================================

st.markdown("""
<hr>
<div class="footer">
<b>KidneyCare AI</b><br>
Sethu Institute of Technology<br>
Department of Artificial Intelligence and Data Science<br>
Smart Kidney Health Support Platform<br><br>
© 2026 KidneyCare AI
</div>
""", unsafe_allow_html=True)


import io
import os
from datetime import datetime
from collections import Counter
from urllib.parse import quote

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import plotly.graph_objects as go

from PIL import Image
from huggingface_hub import hf_hub_download
from gtts import gTTS
from pypdf import PdfReader

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
)


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="KidneyCare AI | SIT",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. PROFESSIONAL LIGHT THEME
# =========================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F4F7FB !important;
    color: #24364B !important;
}

.main .block-container {
    max-width: 1250px;
    padding: 2rem 2rem 4rem 2rem;
}

/* Headings */
h1, h2, h3, h4, h5 {
    color: #153B5B !important;
    font-weight: 700 !important;
}

/* Text */
p, li, label {
    color: #34495E !important;
    font-size: 15px;
}

/* Header */
[data-testid="stHeader"] {
    background-color: #FFFFFF !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    border-right: 1px solid #DCE5EF;
}

[data-testid="stSidebar"] * {
    color: #173B5B !important;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stDateInput input,
.stTimeInput input,
.stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #1E293B !important;
    border: 1px solid #B8C9D9 !important;
    border-radius: 9px !important;
    font-size: 16px !important;
    font-weight: 500 !important;
    -webkit-text-fill-color: #1E293B !important;
}

/* Placeholder */
.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #718096 !important;
    opacity: 1 !important;
}

/* Dropdown */
.stSelectbox div[data-baseweb="select"] > div,
.stMultiSelect div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #1E293B !important;
    border: 1px solid #B8C9D9 !important;
    border-radius: 9px !important;
}

/* Dropdown menu */
[data-baseweb="popover"],
[data-baseweb="menu"] {
    background-color: #FFFFFF !important;
}

[data-baseweb="menu"] * {
    color: #1E293B !important;
}

/* Forms */
div[data-testid="stForm"] {
    background: #FFFFFF !important;
    border: 1px solid #DCE5EF !important;
    border-radius: 15px !important;
    padding: 24px !important;
    box-shadow: 0 3px 12px rgba(20, 50, 80, 0.05);
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
    background: linear-gradient(100deg, #153B5B, #087F83) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 10px 20px !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    min-height: 43px;
}

.stButton > button *,
.stFormSubmitButton > button *,
.stDownloadButton > button * {
    color: #FFFFFF !important;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover,
.stDownloadButton > button:hover {
    background: #075F65 !important;
}

/* Cards */
.info-card {
    background: #FFFFFF !important;
    border: 1px solid #DCE5EF;
    border-radius: 14px;
    padding: 22px;
    margin-bottom: 15px;
    box-shadow: 0 3px 12px rgba(20, 50, 80, 0.04);
}

.info-card h3 {
    color: #087F83 !important;
}

.info-card p {
    color: #526579 !important;
}

/* Hero */
.hero {
    background: linear-gradient(120deg, #153B5B, #087F83);
    padding: 35px 20px;
    border-radius: 18px;
    text-align: center;
    margin-bottom: 28px;
    box-shadow: 0 5px 18px rgba(21, 59, 91, 0.12);
}

.hero h1, .hero h2, .hero p {
    color: #FFFFFF !important;
}

/* Metrics */
[data-testid="stMetric"] {
    background: #FFFFFF !important;
    border: 1px solid #DCE5EF !important;
    border-radius: 13px !important;
    padding: 16px !important;
}

[data-testid="stMetricLabel"] {
    color: #526579 !important;
}

[data-testid="stMetricValue"] {
    color: #087F83 !important;
}

/* Tables */
[data-testid="stDataFrame"] {
    background: #FFFFFF !important;
    border: 1px solid #DCE5EF;
    border-radius: 10px;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1px dashed #8CAFC5;
    border-radius: 12px;
    padding: 15px;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748B !important;
    padding: 25px;
    font-size: 13px;
}

/* Mobile */
@media (max-width: 768px) {
    .main .block-container {
        padding: 1rem;
    }

    .hero h1 {
        font-size: 28px;
    }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. CONSTANTS
# =========================================================

REPO_ID = "kanishka210107/kidneycare-models"

MODEL_FILES = [
    "CT_kidney_classification(1).h5",
    "CT_Kidney_Classification (2).h5",
    "CT_kidney_classification(3).h5"
]

CLASS_NAMES = ["Cyst", "Normal", "Stone", "Tumor"]
IMAGE_SIZE = (224, 224)

PAGES = [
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


# =========================================================
# 4. SESSION STATE
# =========================================================

DEFAULTS = {
    "patient": {},
    "registered": False,
    "results": None,
    "final_prediction": None,
    "scan_history": [],
    "clinical": {},
    "appointments": [],
    "chat_history": [],
    "diet_notes": [],
    "page": "Dashboard",
    "report_text": ""
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def change_page(page_name):
    st.session_state.page = page_name


# =========================================================
# 5. MODEL LOADING
# =========================================================

@st.cache_resource(show_spinner="Loading kidney classification models...")
def load_models():

    token = st.secrets["HF_TOKEN"]
    loaded = []

    for filename in MODEL_FILES:

        path = hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            token=token,
            repo_type="model"
        )

        model = tf.keras.models.load_model(
            path,
            compile=False
        )

        loaded.append(model)

    return loaded


models = None
model_error = None

try:
    models = load_models()
except Exception as error:
    model_error = str(error)


# =========================================================
# 6. COMMON FUNCTIONS
# =========================================================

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

    array = np.asarray(image, dtype=np.float32)
    array = array / 255.0

    return np.expand_dims(array, axis=0)


def get_predictions(image):

    processed = preprocess_image(image)
    outputs = []

    for model in models:

        prediction = model.predict(
            processed,
            verbose=0
        )

        prediction = np.asarray(prediction).reshape(-1)

        if len(prediction) != len(CLASS_NAMES):
            raise ValueError(
                "Model output does not match the four classes."
            )

        outputs.append(prediction)

    return outputs


def majority_prediction(results):

    predictions = [
        CLASS_NAMES[int(np.argmax(result))]
        for result in results
    ]

    return Counter(predictions).most_common(1)[0][0]


def maps_url(location, specialty):

    query = quote(specialty + " near " + location)

    return (
        "https://www.google.com/maps/search/?api=1&query="
        + query
    )


def show_patient_required():

    if not st.session_state.registered:
        st.warning("Please complete Patient Profile first.")
        return False

    return True


# =========================================================
# 7. GRAD-CAM FUNCTION
# =========================================================

def generate_gradcam(model, image):

    """
    Grad-CAM works only when the model contains a compatible
    convolutional layer accessible from the model output.
    """

    last_conv = None

    for layer in reversed(model.layers):

        if isinstance(
            layer,
            tf.keras.layers.Conv2D
        ):
            last_conv = layer
            break

    if last_conv is None:
        raise ValueError(
            "No accessible Conv2D layer found in this model."
        )

    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[
            last_conv.output,
            model.output
        ]
    )

    with tf.GradientTape() as tape:

        conv_output, predictions = grad_model(
            image,
            training=False
        )

        class_index = tf.argmax(
            predictions[0]
        )

        class_score = predictions[:, class_index]

    gradients = tape.gradient(
        class_score,
        conv_output
    )

    if gradients is None:
        raise ValueError(
            "Could not calculate gradients for this architecture."
        )

    weights = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_output = conv_output[0]

    heatmap = tf.reduce_sum(
        conv_output * weights,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    max_value = tf.reduce_max(heatmap)

    heatmap = heatmap / (max_value + 1e-8)

    return heatmap.numpy()


# =========================================================
# 8. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.markdown(
    "<h2 style='color:#087F83;'>🩺 KidneyCare AI</h2>",
    unsafe_allow_html=True
)

st.sidebar.caption("Sethu Institute of Technology")
st.sidebar.divider()

st.sidebar.radio(
    "APPLICATION MENU",
    PAGES,
    key="page"
)

page = st.session_state.page

st.sidebar.divider()

if models is not None:
    st.sidebar.success("AI Models Loaded")
else:
    st.sidebar.error("Model Loading Failed")
    if model_error:
        st.sidebar.caption(model_error)

if st.session_state.registered:

    st.sidebar.markdown("### 👤 Patient Account")

    st.sidebar.write(
        st.session_state.patient.get("Name", "Patient")
    )

show_header()


# =========================================================
# 9. DASHBOARD
# =========================================================

if page == "Dashboard":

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
        The platform combines scan analysis, patient records,
        kidney education, nutrition information and hospital
        search in one user-friendly application.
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
        ("👤 Patient Profile", "Manage patient information."),
        ("🧠 Kidney Scan AI", "Preliminary four-class CT classification."),
        ("🤖 AI Health Assistant", "Tamil and English health education."),
        ("🫀 Education Studio", "Interactive kidney anatomy learning."),
        ("🥗 Diet & Nutrition", "General kidney nutrition information."),
        ("🏥 Hospital Directory", "Search hospitals using patient location."),
        ("📊 Patient History", "Review available scan records."),
        ("📄 Medical Reports", "Read PDF reports and prepare summaries.")
    ]

    col1, col2 = st.columns(2)

    for i, (title, description) in enumerate(features):

        with (col1 if i % 2 == 0 else col2):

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
        "Our goal is to support preliminary kidney scan analysis "
        "and provide accessible kidney health education."
    )


# =========================================================
# 10. PATIENT PROFILE
# =========================================================

elif page == "Patient Profile":

    st.title("👋 Patient Profile")

    st.write("Create or update your patient information.")

    with st.form("patient_profile_form"):

        col1, col2 = st.columns(2)

        with col1:

            name = st.text_input("Patient Full Name")
            email = st.text_input("Email Address")

            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=25
            )

            gender = st.selectbox(
                "Gender",
                ["Select", "Male", "Female", "Other"]
            )

            phone = st.text_input("Contact Number")

        with col2:

            location = st.text_input(
                "City / Area / PIN Code",
                value=st.session_state.patient.get("Location", "")
            )

            diabetes = st.selectbox(
                "Diabetes",
                ["No", "Yes"]
            )

            bp = st.selectbox(
                "Blood Pressure",
                ["No", "Yes"]
            )

            kidney_history = st.selectbox(
                "Previous Kidney Disease",
                ["No", "Yes"]
            )

        allergies = st.text_area("Allergies")
        symptoms = st.text_area("Current Symptoms")

        submitted = st.form_submit_button(
            "Save Patient Profile",
            use_container_width=True
        )

    if submitted:

        if not name.strip():
            st.error("Please enter patient name.")

        elif gender == "Select":
            st.error("Please select gender.")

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

            st.session_state.registered = True

            st.success("Patient profile saved successfully!")

    if st.session_state.registered:

        st.subheader("Patient Information")

        st.dataframe(
            pd.DataFrame(
                list(st.session_state.patient.items()),
                columns=["Field", "Details"]
            ),
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Prototype only: information is session-based and is not "
        "stored in a secure permanent patient database."
    )


# =========================================================
# 11. KIDNEY SCAN AI
# =========================================================

elif page == "Kidney Scan AI":

    st.title("🧠 Kidney CT Scan Analysis")

    if not show_patient_required():
        st.stop()

    if models is None:

        st.error("Models could not be loaded.")
        st.code(model_error or "Unknown model error")

    else:

        uploaded = st.file_uploader(
            "Upload Kidney CT Image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded:

            image = Image.open(uploaded).convert("RGB")

            st.image(
                image,
                caption="Uploaded Kidney CT Image",
                width=400
            )

            if st.button("Analyze Kidney Scan"):

                try:

                    with st.spinner("Analyzing CT image..."):

                        results = get_predictions(image)

                        final_class = majority_prediction(results)

                    st.session_state.results = results
                    st.session_state.final_prediction = final_class

                    st.session_state.scan_history.append({
                        "Date": datetime.now().strftime(
                            "%d-%m-%Y %H:%M"
                        ),
                        "Image": uploaded.name,
                        "Prediction": final_class
                    })

                    st.success("Scan analysis completed.")

                    st.markdown(
                        f"""
                        <div class="info-card">
                            <h2>{final_class}</h2>
                            <p>Preliminary classification result.</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    st.subheader("Individual Model Predictions")

                    for i, result in enumerate(results):

                        index = int(np.argmax(result))
                        score = float(result[index] * 100)

                        st.write(
                            f"Model {i + 1}: "
                            f"**{CLASS_NAMES[index]}**"
                        )

                        st.progress(
                            min(max(score / 100, 0), 1)
                        )

                        st.caption(
                            f"Raw model output score: {score:.2f}%"
                        )

                    st.warning(
                        "Scores are not clinically calibrated probabilities. "
                        "This prediction is not a medical diagnosis."
                    )

                except Exception as error:

                    st.error("Prediction failed.")
                    st.exception(error)

        # Grad-CAM
        if st.session_state.results is not None:

            st.divider()
            st.subheader("🔥 Grad-CAM AI Heatmap")

            st.write(
                "Visual explanation of image regions that influence "
                "the selected model's prediction."
            )

            model_choice = st.selectbox(
                "Choose model for heatmap",
                ["Model 1", "Model 2", "Model 3"]
            )

            if st.button("Generate Grad-CAM Heatmap"):

                try:

                    model_index = int(
                        model_choice.split()[-1]
                    ) - 1

                    selected_model = models[model_index]

                    scan = st.session_state.get(
                        "scan_image"
                    )

                    if scan is None:
                        st.warning("Upload and analyze a scan first.")

                    else:

                        processed = preprocess_image(scan)

                        heatmap = generate_gradcam(
                            selected_model,
                            processed
                        )

                        heatmap_image = Image.fromarray(
                            np.uint8(heatmap * 255)
                        )

                        heatmap_image = heatmap_image.resize(
                            scan.size
                        )

                        heatmap_array = np.asarray(
                            heatmap_image
                        )

                        import matplotlib.pyplot as plt

                        fig, ax = plt.subplots(figsize=(7, 6))

                        ax.imshow(scan)
                        ax.imshow(
                            heatmap_array,
                            cmap="jet",
                            alpha=0.4
                        )

                        ax.axis("off")
                        ax.set_title("Grad-CAM Visualization")

                        st.pyplot(fig)
                        plt.close(fig)

                except Exception as error:

                    st.error(
                        "Grad-CAM could not be generated for this model."
                    )

                    st.caption(str(error))


# =========================================================
# 12. AI HEALTH ASSISTANT
# =========================================================

elif page == "AI Health Assistant":

    st.title("🤖 AI Health Assistant")

    st.write(
        "Ask general kidney health questions in Tamil or English."
    )

    language = st.selectbox(
        "Choose Language",
        ["English", "Tamil"]
    )

    question = st.text_input(
        "Ask your question",
        placeholder="Example: What is a kidney stone?"
    )

    def answer_question(question, language):

        q = question.lower()

        if any(x in q for x in ["stone", "கல்"]):

            if language == "Tamil":
                return (
                    "சிறுநீரக கல் சிகிச்சை அதன் அளவு, இடம், "
                    "அடைப்பு மற்றும் அறிகுறிகளைப் பொறுத்தது. "
                    "மருத்துவரின் பரிசோதனை அவசியம்."
                )

            return (
                "Kidney stone management depends on its size, "
                "location, obstruction and symptoms. A urologist "
                "should assess the condition before treatment."
            )

        if any(x in q for x in ["tumor", "cancer", "கட்டி"]):

            if language == "Tamil":
                return (
                    "சிறுநீரக கட்டியை scan classification மட்டும் "
                    "வைத்து உறுதி செய்ய முடியாது. Radiologist "
                    "மற்றும் specialist மதிப்பீடு தேவை."
                )

            return (
                "A kidney tumor requires specialist evaluation. "
                "Scan classification alone cannot determine the "
                "complete diagnosis or treatment."
            )

        if any(x in q for x in ["cyst", "நீர்க்கட்டி"]):

            if language == "Tamil":
                return (
                    "சிறுநீரக நீர்க்கட்டி எளிமையானதாகவோ "
                    "சிக்கலானதாகவோ இருக்கலாம். அதன் வகையை "
                    "மருத்துவர் மதிப்பீடு செய்ய வேண்டும்."
                )

            return (
                "Kidney cysts have different characteristics. "
                "A radiologist should assess the cyst and decide "
                "whether follow-up is needed."
            )

        if language == "Tamil":

            return (
                "சிறுநீரக ஆரோக்கியம் பற்றிய பொதுவான தகவலை "
                "வழங்க முடியும். தனிப்பட்ட மருத்துவ ஆலோசனைக்கு "
                "மருத்துவரை அணுகவும்."
            )

        return (
            "I can provide general kidney health information. "
            "For personal diagnosis or treatment decisions, "
            "please consult a qualified healthcare professional."
        )

    if st.button("Get Answer"):

        if question.strip():

            answer = answer_question(question, language)

            st.session_state.chat_history.append({
                "Question": question,
                "Answer": answer
            })

            st.subheader("Assistant Response")
            st.info(answer)

            try:

                audio = io.BytesIO()

                tts = gTTS(
                    text=answer,
                    lang="ta" if language == "Tamil" else "en"
                )

                tts.write_to_fp(audio)

                st.audio(
                    audio.getvalue(),
                    format="audio/mp3"
                )

            except Exception:

                st.caption(
                    "Voice playback is currently unavailable."
                )

    st.subheader("Conversation History")

    for item in st.session_state.chat_history:

        st.write("**You:**", item["Question"])
        st.info(item["Answer"])

    st.caption(
        "This is a rule-based educational assistant with voice playback, "
        "not a connected medical AI model or voice-input system."
    )


# =========================================================
# 13. EDUCATION STUDIO - 3D KIDNEY
# =========================================================

elif page == "Education Studio":

    st.title("🫀 Kidney Animation & Education Studio")

    st.write(
        "Explore an illustrative 3D kidney model for anatomy education."
    )

    st.warning(
        "This is a schematic educational model, not a patient-specific "
        "3D reconstruction."
    )

    t = np.linspace(0, 2 * np.pi, 70)
    u = np.linspace(0, np.pi, 50)

    T, U = np.meshgrid(t, u)

    X = np.sin(U) * np.cos(T)
    Y = 0.65 * np.sin(U) * np.sin(T)
    Z = 1.3 * np.cos(U)

    X = X - 0.25 * np.exp(
        -((Z - 0.1) ** 2) / 0.25
    )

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
                showscale=False
            )
        ]
    )

    fig.update_layout(
        title="Illustrative 3D Kidney",
        height=520,
        scene=dict(
            xaxis_visible=False,
            yaxis_visible=False,
            zaxis_visible=False,
            bgcolor="#F4F7FB",
            aspectmode="data"
        ),
        paper_bgcolor="#F4F7FB"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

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

    explanations = {
        "Kidney Anatomy":
            "Kidneys filter blood and help regulate fluid and electrolytes.",

        "Kidney Stone Formation":
            "Kidney stones form when minerals and salts crystallize in urine.",

        "Kidney Cyst":
            "A kidney cyst is a fluid-filled sac. Different types require different assessment.",

        "Kidney Tumor":
            "A kidney tumor is an abnormal growth that needs medical investigation.",

        "Nephron Function":
            "Nephrons are the functional units responsible for blood filtration."
    }

    st.info(explanations[topic])


# =========================================================
# 14. DIET & NUTRITION
# =========================================================

elif page == "Diet & Nutrition":

    st.title("🥗 Diet & Nutrition Studio")

    st.info(
        "Dietary requirements depend on kidney function, blood tests, "
        "medicines and individual health conditions."
    )

    st.subheader("Healthy Kidney Habits")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="info-card">
            <h3>🥗 General Nutrition</h3>
            <p>Follow a balanced diet.</p>
            <p>Read food labels.</p>
            <p>Discuss salt intake with your clinician.</p>
            <p>Follow professional dietary guidance.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="info-card">
            <h3>⚠️ Food Safety</h3>
            <p>Do not use unverified herbal remedies.</p>
            <p>Discuss potassium restrictions if required.</p>
            <p>Discuss phosphorus restrictions if required.</p>
            <p>Follow individual hydration advice.</p>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("Personal Nutrition Notes")

    with st.form("diet_form"):

        preference = st.text_area(
            "Food preferences"
        )

        allergy = st.text_area(
            "Food allergies"
        )

        save_diet = st.form_submit_button(
            "Save Nutrition Notes"
        )

    if save_diet:

        st.session_state.diet_notes = [
            preference,
            allergy
        ]

        st.success("Nutrition notes saved for this session.")

    st.warning(
        "This application does not prescribe a kidney diet. "
        "Consult a renal dietitian for an individualized meal plan."
    )


# =========================================================
# 15. PATIENT HISTORY
# =========================================================

elif page == "Patient History":

    st.title("📊 Patient Medical History")

    if not show_patient_required():
        st.stop()

    st.subheader("Patient Information")

    st.write(
        st.session_state.patient["Name"]
    )

    st.subheader("Scan History")

    if st.session_state.scan_history:

        history_df = pd.DataFrame(
            st.session_state.scan_history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        if len(history_df) >= 2:

            st.subheader("Latest Scan Records")

            st.dataframe(
                history_df.tail(2),
                use_container_width=True,
                hide_index=True
            )

    else:

        st.info("No scan history available.")

    st.caption(
        "This prototype stores history only during the current session."
    )


# =========================================================
# 16. HOSPITAL DIRECTORY
# =========================================================

elif page == "Hospital Directory":

    st.title("🏥 Hospital & Specialist Directory")

    st.write(
        "Search hospitals and kidney specialists using the patient's location."
    )

    default_location = st.session_state.patient.get(
        "Location", ""
    )

    location = st.text_input(
        "Patient City / Area / PIN Code",
        value=default_location,
        placeholder="Example: Kariapatti, Virudhunagar"
    )

    specialty = st.selectbox(
        "Select Specialist",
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

            url = maps_url(location, specialty)

            st.success(
                "Search prepared for " + location
            )

            st.markdown(
                f"[📍 Open Nearby Hospital Results]({url})"
            )

            st.info(
                "Check the hospital's services, availability "
                "and contact information before visiting."
            )

        else:

            st.error("Please enter patient location.")

    st.caption(
        "Search uses the entered location through Google Maps. "
        "It does not automatically track GPS or verify hospital availability."
    )


# =========================================================
# 17. MY APPOINTMENTS
# =========================================================

elif page == "My Appointments":

    st.title("📅 My Appointments")

    if not show_patient_required():
        st.stop()

    with st.form("appointment_form"):

        specialist = st.selectbox(
            "Specialist",
            [
                "Nephrologist",
                "Urologist",
                "General Physician"
            ]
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

        submit = st.form_submit_button(
            "Save Appointment"
        )

    if submit:

        st.session_state.appointments.append({
            "Specialist": specialist,
            "Hospital": hospital,
            "Date": str(appointment_date),
            "Time": str(appointment_time),
            "Reason": reason
        })

        st.success("Appointment saved in this session.")

    if st.session_state.appointments:

        st.subheader("Appointment Records")

        st.dataframe(
            pd.DataFrame(st.session_state.appointments),
            use_container_width=True,
            hide_index=True
        )


# =========================================================
# 18. ABOUT
# =========================================================

elif page == "About":

    st.title("About KidneyCare AI")

    st.markdown("""
    <div class="info-card">
        <h3>Our Project</h3>
        <p>
        KidneyCare AI is a student-developed healthcare support
        application from the Department of Artificial Intelligence
        and Data Science, Sethu Institute of Technology.
        </p>
        <p>
        It combines machine-learning-based kidney CT classification,
        patient information management, kidney education,
        nutrition information and hospital search.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Project Objectives")

    objectives = [
        "Support preliminary kidney CT image classification.",
        "Compare predictions from multiple trained models.",
        "Provide kidney health educational information.",
        "Support patient information organization.",
        "Make hospital search easier using patient location."
    ]

    for objective in objectives:
        st.write("•", objective)

    st.warning(
        "This application is an educational and preliminary screening "
        "support tool, not a replacement for professional medical care."
    )


# =========================================================
# 19. MEDICAL REPORTS
# =========================================================

elif page == "Medical Reports":

    st.title("📄 Medical Reports")

    st.subheader("Upload Medical Report")

    uploaded_pdf = st.file_uploader(
        "Upload PDF report",
        type=["pdf"]
    )

    if uploaded_pdf:

        try:

            reader = PdfReader(uploaded_pdf)

            report_text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

            st.session_state.report_text = report_text

            st.text_area(
                "Extracted Report Text",
                report_text,
                height=250
            )

            st.info(
                "This feature extracts text from the PDF. "
                "It does not provide an AI-generated medical interpretation."
            )

        except Exception as error:

            st.error("Could not read PDF.")
            st.caption(str(error))

    st.divider()

    st.subheader("Generate Patient PDF Summary")

    if show_patient_required():

        if st.button("Prepare PDF Summary"):

            buffer = io.BytesIO()

            pdf = SimpleDocTemplate(
                buffer,
                pagesize=A4,
                rightMargin=40,
                leftMargin=40,
                topMargin=40,
                bottomMargin=40
            )

            styles = getSampleStyleSheet()

            title_style = ParagraphStyle(
                "KidneyTitle",
                parent=styles["Title"],
                textColor=colors.HexColor("#153B5B"),
                alignment=TA_CENTER
            )

            story = [
                Paragraph("KidneyCare AI", title_style),
                Spacer(1, 12),
                Paragraph(
                    "Sethu Institute of Technology",
                    styles["Heading2"]
                ),
                Paragraph(
                    "Patient Information Summary",
                    styles["Heading2"]
                ),
                Spacer(1, 15)
            ]

            data = [["Field", "Details"]]

            for key, value in st.session_state.patient.items():

                data.append([
                    str(key),
                    str(value) if value else "-"
                ])

            table = Table(
                data,
                colWidths=[150, 350]
            )

            table.setStyle(
                TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0),
                     colors.HexColor("#153B5B")),
                    ("TEXTCOLOR", (0, 0), (-1, 0),
                     colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5,
                     colors.HexColor("#DCE5EF")),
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
                "Download PDF Report",
                buffer.getvalue(),
                file_name="KidneyCare_AI_Report.pdf",
                mime="application/pdf"
            )


# =========================================================
# 20. PREVIOUS / NEXT NAVIGATION
# =========================================================

current_index = PAGES.index(st.session_state.page)

st.divider()

st.markdown(
    "<h4 style='text-align:center;'>Navigate Through KidneyCare AI</h4>",
    unsafe_allow_html=True
)

nav1, nav2, nav3 = st.columns([1, 2, 1])

with nav1:

    if current_index > 0:

        st.button(
            "← Previous",
            use_container_width=True,
            on_click=change_page,
            args=(PAGES[current_index - 1],)
        )

with nav2:

    st.markdown(
        f"""
        <p style='text-align:center;padding-top:10px;'>
        <b>Page {current_index + 1} of {len(PAGES)}</b>
        </p>
        """,
        unsafe_allow_html=True
    )

with nav3:

    if current_index < len(PAGES) - 1:

        st.button(
            "Next →",
            use_container_width=True,
            on_click=change_page,
            args=(PAGES[current_index + 1],)
        )


# =========================================================
# 21. FOOTER
# =========================================================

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

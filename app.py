
import io
from datetime import datetime
from collections import Counter
from urllib.parse import quote

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import plotly.graph_objects as go
import matplotlib.pyplot as plt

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


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="KidneyCare AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. PROFESSIONAL LIGHT THEME
# =====================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F5F8FC !important;
    color: #26374A !important;
}

.main .block-container {
    max-width: 1250px;
    padding: 2rem;
}

/* Headings */
h1, h2, h3, h4, h5, h6 {
    color: #173B5B !important;
    font-weight: 700 !important;
}

/* Normal text */
p, li, label {
    color: #34495E !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #EAF1F8 !important;
    border-right: 1px solid #D5E0EB;
}

[data-testid="stSidebar"] * {
    color: #173B5B !important;
}

/* ALL TEXT INPUT BOXES */
.stTextInput input,
.stTextArea textarea,
.stNumberInput input,
.stDateInput input,
.stTimeInput input {
    background-color: #FFFFFF !important;
    color: #26374A !important;
    -webkit-text-fill-color: #26374A !important;
    border: 1px solid #C5D3E0 !important;
    border-radius: 9px !important;
    caret-color: #087F83 !important;
}

/* Input placeholders */
.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #8493A5 !important;
    -webkit-text-fill-color: #8493A5 !important;
    opacity: 1 !important;
}

/* Input focus */
.stTextInput input:focus,
.stTextArea textarea:focus,
.stNumberInput input:focus,
.stDateInput input:focus {
    background-color: #FFFFFF !important;
    border: 2px solid #087F83 !important;
    box-shadow: none !important;
}

/* Dropdown boxes */
.stSelectbox div[data-baseweb="select"] > div,
.stMultiSelect div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #26374A !important;
    border: 1px solid #C5D3E0 !important;
    border-radius: 9px !important;
}

/* Dropdown text */
.stSelectbox div[data-baseweb="select"] *,
.stMultiSelect div[data-baseweb="select"] * {
    color: #26374A !important;
}

/* Dropdown popup */
[data-baseweb="popover"],
[data-baseweb="menu"] {
    background-color: #FFFFFF !important;
}

[data-baseweb="menu"] * {
    color: #26374A !important;
}

/* Radio buttons */
.stRadio label,
.stCheckbox label {
    color: #26374A !important;
}

/* Form */
div[data-testid="stForm"] {
    background-color: #FFFFFF !important;
    border: 1px solid #DCE5EF !important;
    border-radius: 14px !important;
    padding: 24px !important;
    box-shadow: 0 3px 12px rgba(20, 50, 80, 0.05);
}

/* Cards */
.info-card {
    background-color: #FFFFFF !important;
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
    background: linear-gradient(120deg, #DDEBF7, #DDF3F0) !important;
    border: 1px solid #D1E3EC;
    border-radius: 18px;
    padding: 35px 20px;
    text-align: center;
    margin-bottom: 28px;
}

.hero h1,
.hero h2,
.hero p {
    color: #173B5B !important;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
    background-color: #087F83 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    min-height: 42px;
}

.stButton > button *,
.stFormSubmitButton > button *,
.stDownloadButton > button * {
    color: #FFFFFF !important;
}

/* Metrics */
[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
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

/* Chat messages */
[data-testid="stChatMessage"] {
    background-color: #FFFFFF !important;
    border: 1px solid #DCE5EF !important;
    border-radius: 12px !important;
}

/* Chat input */
[data-testid="stChatInput"] {
    background-color: #FFFFFF !important;
    border: 1px solid #C5D3E0 !important;
    border-radius: 12px !important;
}

[data-testid="stChatInput"] textarea {
    background-color: #FFFFFF !important;
    color: #26374A !important;
    -webkit-text-fill-color: #26374A !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #FFFFFF !important;
    border: 1px dashed #9CB6CC !important;
    border-radius: 12px !important;
    padding: 15px;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    background-color: #FFFFFF !important;
}

/* Footer */
.footer {
    color: #64748B !important;
    text-align: center;
    padding: 25px;
}

/* Responsive */
@media (max-width: 768px) {
    .main .block-container {
        padding: 1rem;
    }
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. MODEL CONFIGURATION
# =====================================================

REPO_ID = "kanishka210107/kidneycare-models"

MODEL_FILES = [
    "CT_kidney_classification(1).h5",
    "CT_Kidney_Classification (2).h5",
    "CT_kidney_classification(3).h5"
]

CLASS_NAMES = ["Cyst", "Normal", "Stone", "Tumor"]

IMAGE_SIZE = (224, 224)


# =====================================================
# 4. APPLICATION PAGES
# =====================================================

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


# =====================================================
# 5. SESSION STATE
# =====================================================

DEFAULTS = {
    "patient": {},
    "registered": False,
    "results": None,
    "final_prediction": None,
    "scan_history": [],
    "scan_image": None,
    "appointments": [],
    "assistant_messages": [],
    "assistant_topic": None,
    "diet_notes": [],
    "report_text": "",
    "page": "Dashboard"
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def change_page(page_name):
    st.session_state.page = page_name


# =====================================================
# 6. LOAD AI MODELS
# =====================================================

@st.cache_resource(show_spinner="Loading KidneyCare AI models...")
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


# =====================================================
# 7. COMMON FUNCTIONS
# =====================================================

def show_header():

    st.markdown("""
    <div class="hero">
        <h1>🩺 KidneyCare AI</h1>
        <h2>Sethu Institute of Technology</h2>
        <p>Department of Artificial Intelligence and Data Science</p>
        <p>Smart Kidney Health Support Platform</p>
    </div>
    """, unsafe_allow_html=True)


def require_patient():

    if not st.session_state.registered:
        st.warning("Please complete Patient Profile first.")
        return False

    return True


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
                "Model output does not match four classes."
            )

        outputs.append(prediction)

    return outputs


def majority_prediction(results):

    predictions = [
        CLASS_NAMES[int(np.argmax(result))]
        for result in results
    ]

    return Counter(predictions).most_common(1)[0][0]


def hospital_search_url(location, specialty):

    query = quote(specialty + " near " + location)

    return (
        "https://www.google.com/maps/search/?api=1&query="
        + query
    )


# =====================================================
# 8. GRAD-CAM
# =====================================================

def generate_gradcam(model, image):

    last_conv = None

    for layer in reversed(model.layers):

        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv = layer
            break

    if last_conv is None:
        raise ValueError(
            "No compatible convolutional layer found."
        )

    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[last_conv.output, model.output]
    )

    with tf.GradientTape() as tape:

        conv_output, predictions = grad_model(
            image,
            training=False
        )

        class_index = tf.argmax(predictions[0])
        class_score = predictions[:, class_index]

    gradients = tape.gradient(
        class_score,
        conv_output
    )

    if gradients is None:
        raise ValueError(
            "Unable to calculate Grad-CAM gradients."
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

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    return heatmap.numpy()


# =====================================================
# 9. SIDEBAR
# =====================================================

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


# =====================================================
# 10. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.title("Welcome to KidneyCare AI")

    st.markdown("""
    <div class="info-card">
        <h3>Smart Kidney Health Support</h3>
        <p>
        KidneyCare AI is a machine-learning-based application
        designed to support preliminary kidney CT image
        classification and patient health information management.
        </p>
        <p>
        It combines scan analysis, patient records, kidney
        education, nutrition information and hospital search
        in one user-friendly platform.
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
        ("🧠 Kidney Scan AI", "Preliminary CT image classification."),
        ("🤖 AI Health Assistant", "Tamil and English health education."),
        ("🫀 Education Studio", "Interactive kidney anatomy education."),
        ("🥗 Diet & Nutrition", "Kidney health nutrition information."),
        ("🏥 Hospital Directory", "Location-based hospital search."),
        ("📊 Patient History", "Previous scan records."),
        ("📄 Medical Reports", "PDF report support.")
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


# =====================================================
# 11. PATIENT PROFILE
# =====================================================

elif page == "Patient Profile":

    st.title("👤 Patient Profile")

    with st.form("patient_profile"):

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
            "Create Patient Profile",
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

            st.success(
                "Patient profile saved successfully!"
            )

    if st.session_state.registered:

        st.subheader("Patient Details")

        st.dataframe(
            pd.DataFrame(
                list(st.session_state.patient.items()),
                columns=["Field", "Details"]
            ),
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Prototype: patient information is session-based, "
        "not a permanent secure medical record."
    )


# =====================================================
# 12. KIDNEY SCAN AI
# =====================================================

elif page == "Kidney Scan AI":

    st.title("🧠 Kidney CT Scan Analysis")

    if not require_patient():
        st.stop()

    if models is None:

        st.error("Models could not be loaded.")

        if model_error:
            st.code(model_error)

    else:

        uploaded = st.file_uploader(
            "Upload Kidney CT Image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded:

            image = Image.open(uploaded).convert("RGB")

            st.session_state.scan_image = image

            st.image(
                image,
                caption="Uploaded Kidney CT Image",
                width=400
            )

            if st.button("Analyze Kidney Scan"):

                try:

                    with st.spinner("Analyzing image..."):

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

                    st.subheader("Model Predictions")

                    for i, result in enumerate(results):

                        index = int(np.argmax(result))

                        score = float(
                            result[index] * 100
                        )

                        st.write(
                            f"Model {i + 1}: "
                            f"**{CLASS_NAMES[index]}**"
                        )

                        st.progress(
                            min(max(score / 100, 0), 1)
                        )

                        st.caption(
                            f"Raw output score: {score:.2f}%"
                        )

                    st.warning(
                        "Model scores are not clinically calibrated "
                        "probabilities and do not establish a diagnosis."
                    )

                except Exception as error:

                    st.error("Prediction failed.")

                    st.exception(error)

        if st.session_state.results is not None:

            st.divider()

            st.subheader("Model Comparison")

            comparison = []

            for i, result in enumerate(
                st.session_state.results
            ):

                index = int(np.argmax(result))

                comparison.append({
                    "Model": f"Model {i + 1}",
                    "Prediction": CLASS_NAMES[index],
                    "Output Score": round(
                        float(result[index] * 100), 2
                    )
                })

            st.dataframe(
                pd.DataFrame(comparison),
                use_container_width=True,
                hide_index=True
            )

            st.success(
                "Majority Voting: "
                + str(st.session_state.final_prediction)
            )

            st.divider()

            st.subheader("🔥 Grad-CAM AI Heatmap")

            model_choice = st.selectbox(
                "Choose Model",
                ["Model 1", "Model 2", "Model 3"]
            )

            if st.button("Generate Grad-CAM"):

                try:

                    model_index = (
                        int(model_choice.split()[-1]) - 1
                    )

                    heatmap = generate_gradcam(
                        models[model_index],
                        preprocess_image(
                            st.session_state.scan_image
                        )
                    )

                    heatmap_image = Image.fromarray(
                        np.uint8(heatmap * 255)
                    ).resize(
                        st.session_state.scan_image.size
                    )

                    fig, ax = plt.subplots(figsize=(7, 6))

                    ax.imshow(st.session_state.scan_image)

                    ax.imshow(
                        np.asarray(heatmap_image),
                        cmap="jet",
                        alpha=0.4
                    )

                    ax.axis("off")

                    ax.set_title("Grad-CAM Visualization")

                    st.pyplot(fig)

                    plt.close(fig)

                except Exception as error:

                    st.error(
                        "Grad-CAM is not supported by this model."
                    )

                    st.caption(str(error))


# =====================================================
# 13. AI HEALTH ASSISTANT
# =====================================================

elif page == "AI Health Assistant":

    st.title("💬 KidneyCare AI Assistant")

    st.caption(
        "Your kidney health education companion | Tamil + English"
    )

    language = st.selectbox(
        "Response Language",
        ["English", "Tamil"]
    )

    KNOWLEDGE = {

        "stone": (
            "Kidney stones are hard deposits formed from minerals "
            "and salts. Treatment depends on size, location, "
            "obstruction and symptoms. Some small uncomplicated "
            "stones may pass naturally. Other cases may require "
            "medication or a procedure."
        ),

        "tumor": (
            "A kidney mass is not automatically cancer. "
            "A radiologist and urologist should assess its "
            "imaging features. Treatment depends on pathology, "
            "stage, size and patient health."
        ),

        "cyst": (
            "A kidney cyst is a fluid-filled sac. Many simple "
            "cysts are benign. Complex cysts require radiological "
            "assessment and follow-up."
        ),

        "normal": (
            "Kidneys filter blood, regulate fluids and electrolytes, "
            "and support blood pressure regulation."
        )
    }

    TAMIL_CONTENT = {

        "stone": (
            "சிறுநீரக கற்கள் தாதுக்கள் மற்றும் உப்புகள் சேர்வதால் "
            "உருவாகின்றன. கல்லின் அளவு மற்றும் இடத்தைப் பொறுத்து "
            "சிகிச்சை மாறுபடும். மருத்துவரின் ஆலோசனை அவசியம்."
        ),

        "tumor": (
            "சிறுநீரகத்தில் கட்டி இருப்பது கண்டிப்பாக புற்றுநோய் "
            "என்று அர்த்தமில்லை. Radiologist மற்றும் Urologist "
            "மதிப்பீடு அவசியம்."
        ),

        "cyst": (
            "சிறுநீரக நீர்க்கட்டி என்பது திரவம் நிறைந்த பை போன்ற "
            "அமைப்பு. பல சாதாரண நீர்க்கட்டிகள் ஆபத்தற்றவை. "
            "சில வகைகளுக்கு மருத்துவர் கண்காணிப்பு தேவை."
        ),

        "normal": (
            "சிறுநீரகங்கள் இரத்தத்தை வடிகட்டி, உடலில் நீர் மற்றும் "
            "உப்புச் சமநிலையை பராமரிக்கின்றன."
        )
    }

    st.subheader("Explore Kidney Health")

    quick_questions = [
        ("🪨 Kidney Stones", "stone"),
        ("🧬 Kidney Tumors", "tumor"),
        ("💧 Kidney Cysts", "cyst"),
        ("🩺 Normal Kidney", "normal")
    ]

    col1, col2 = st.columns(2)

    for i, (label, topic) in enumerate(quick_questions):

        with (col1 if i % 2 == 0 else col2):

            if st.button(
                label,
                use_container_width=True,
                key="quick_" + topic
            ):

                st.session_state.assistant_topic = topic

    if st.session_state.assistant_topic:

        topic = st.session_state.assistant_topic

        st.divider()

        st.subheader("🤖 KidneyCare AI Explanation")

        answer = (
            TAMIL_CONTENT[topic]
            if language == "Tamil"
            else KNOWLEDGE[topic]
        )

        st.info(answer)

    st.divider()

    st.subheader("Ask Your Own Question")

    for message in st.session_state.assistant_messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    user_question = st.chat_input(
        "Ask about kidney health..."
    )

    def get_topic(question):

        q = question.lower()

        if any(x in q for x in [
            "tumor", "cancer", "கட்டி"
        ]):
            return "tumor"

        if any(x in q for x in [
            "stone", "கல்"
        ]):
            return "stone"

        if any(x in q for x in [
            "cyst", "நீர்க்கட்டி"
        ]):
            return "cyst"

        if any(x in q for x in [
            "normal", "kidney function", "சிறுநீரகம்"
        ]):
            return "normal"

        return None

    if user_question:

        st.session_state.assistant_messages.append({
            "role": "user",
            "content": user_question
        })

        topic = get_topic(user_question)

        if topic:

            answer = (
                TAMIL_CONTENT[topic]
                if language == "Tamil"
                else KNOWLEDGE[topic]
            )

        else:

            if language == "Tamil":

                answer = (
                    "இந்த கேள்விக்கு பொதுவான தகவலை வழங்க முடியும். "
                    "தனிப்பட்ட மருத்துவ ஆலோசனைக்கு மருத்துவரை அணுகவும்."
                )

            else:

                answer = (
                    "I can help with general kidney health education. "
                    "Please ask about kidney stones, cysts, tumors or "
                    "kidney function. Consult a qualified doctor for "
                    "personal medical decisions."
                )

        st.session_state.assistant_messages.append({
            "role": "assistant",
            "content": answer
        })

        st.rerun()

    if st.session_state.assistant_messages:

        last_message = st.session_state.assistant_messages[-1]

        if last_message["role"] == "assistant":

            if st.button("🔊 Listen to Latest Answer"):

                try:

                    audio_buffer = io.BytesIO()

                    tts = gTTS(
                        text=last_message["content"],
                        lang="ta" if language == "Tamil" else "en"
                    )

                    tts.write_to_fp(audio_buffer)

                    st.audio(
                        audio_buffer.getvalue(),
                        format="audio/mp3"
                    )

                except Exception:

                    st.error("Voice playback unavailable.")

    if st.button("Clear Chat History"):

        st.session_state.assistant_messages = []

        st.session_state.assistant_topic = None

        st.rerun()

    st.caption(
        "Educational assistant only. Not a substitute for a doctor."
    )


# =====================================================
# 14. EDUCATION STUDIO
# =====================================================

elif page == "Education Studio":

    st.title("🫀 Kidney Animation & Education Studio")

    st.info(
        "Illustrative 3D kidney anatomy model for educational use."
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
        height=500,
        scene=dict(
            xaxis_visible=False,
            yaxis_visible=False,
            zaxis_visible=False,
            aspectmode="data",
            bgcolor="#F5F8FC"
        ),
        paper_bgcolor="#F5F8FC"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    topic = st.selectbox(
        "Kidney Education Topics",
        [
            "Kidney Anatomy",
            "Kidney Stone Formation",
            "Kidney Cyst",
            "Kidney Tumor",
            "Nephron Function"
        ]
    )

    education = {

        "Kidney Anatomy":
            "Kidneys filter blood and regulate fluid and electrolytes.",

        "Kidney Stone Formation":
            "Kidney stones form when minerals and salts crystallize in urine.",

        "Kidney Cyst":
            "A kidney cyst is a fluid-filled sac requiring appropriate assessment.",

        "Kidney Tumor":
            "A kidney tumor is an abnormal growth requiring medical evaluation.",

        "Nephron Function":
            "Nephrons are the functional units responsible for kidney filtration."
    }

    st.info(education[topic])

    st.caption(
        "Educational schematic, not a patient-specific 3D reconstruction."
    )


# =====================================================
# 15. DIET & NUTRITION
# =====================================================

elif page == "Diet & Nutrition":

    st.title("🥗 Diet & Nutrition Studio")

    st.info(
        "Dietary requirements depend on kidney function, blood tests, "
        "medication and individual health conditions."
    )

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
            <p>Avoid unverified herbal remedies.</p>
            <p>Discuss potassium restrictions if required.</p>
            <p>Discuss phosphorus restrictions if required.</p>
            <p>Follow individual hydration advice.</p>
        </div>
        """, unsafe_allow_html=True)

    with st.form("diet_notes_form"):

        preferences = st.text_area("Food Preferences")

        allergies = st.text_area("Food Allergies")

        save = st.form_submit_button(
            "Save Nutrition Notes"
        )

    if save:

        st.session_state.diet_notes = [
            preferences,
            allergies
        ]

        st.success(
            "Nutrition notes saved for this session."
        )

    st.warning(
        "Consult a renal dietitian for an individualized meal plan."
    )


# =====================================================
# 16. PATIENT HISTORY
# =====================================================

elif page == "Patient History":

    st.title("📊 Patient Medical History")

    if not require_patient():
        st.stop()

    st.subheader("Patient Information")

    st.write(
        st.session_state.patient["Name"]
    )

    if st.session_state.scan_history:

        st.subheader("Scan History")

        history_df = pd.DataFrame(
            st.session_state.scan_history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No scan history available.")

    st.caption(
        "Records are session-based in this prototype."
    )


# =====================================================
# 17. HOSPITAL DIRECTORY
# =====================================================

elif page == "Hospital Directory":

    st.title("🏥 Hospital & Specialist Directory")

    location_default = st.session_state.patient.get(
        "Location", ""
    )

    location = st.text_input(
        "Patient City / Area / PIN Code",
        value=location_default,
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

            url = hospital_search_url(
                location,
                specialty
            )

            st.success(
                "Search prepared for " + location
            )

            st.markdown(
                f"[📍 View Nearby Hospitals on Google Maps]({url})"
            )

            st.info(
                "Check hospital services, availability and contact details."
            )

        else:

            st.error("Please enter patient location.")

    st.caption(
        "Search uses the entered location. It does not automatically "
        "track GPS or verify hospital availability."
    )


# =====================================================
# 18. MY APPOINTMENTS
# =====================================================

elif page == "My Appointments":

    st.title("📅 My Appointments")

    if not require_patient():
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

        save = st.form_submit_button(
            "Save Appointment"
        )

    if save:

        st.session_state.appointments.append({

            "Specialist": specialist,
            "Hospital": hospital,
            "Date": str(appointment_date),
            "Time": str(appointment_time),
            "Reason": reason

        })

        st.success(
            "Appointment saved for this session."
        )

    if st.session_state.appointments:

        st.dataframe(
            pd.DataFrame(
                st.session_state.appointments
            ),
            use_container_width=True,
            hide_index=True
        )


# =====================================================
# 19. ABOUT
# =====================================================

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
        It combines kidney CT classification, patient information,
        kidney education, nutrition and hospital search.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Project Objectives")

    objectives = [
        "Support preliminary kidney CT classification.",
        "Compare predictions from trained models.",
        "Provide kidney health educational information.",
        "Organize patient information.",
        "Make hospital search easier."
    ]

    for objective in objectives:

        st.write("•", objective)

    st.warning(
        "This application does not replace professional diagnosis "
        "or medical treatment."
    )


# =====================================================
# 20. MEDICAL REPORTS
# =====================================================

elif page == "Medical Reports":

    st.title("📄 Medical Reports")

    uploaded_pdf = st.file_uploader(
        "Upload Medical Report PDF",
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
                "This feature extracts text only. "
                "It does not independently interpret or diagnose the report."
            )

        except Exception as error:

            st.error("Could not read the PDF.")

            st.caption(str(error))

    st.divider()

    st.subheader("Patient PDF Summary")

    if require_patient():

        if st.button("Prepare PDF Summary"):

            buffer = io.BytesIO()

            pdf = SimpleDocTemplate(
                buffer,
                pagesize=A4
            )

            styles = getSampleStyleSheet()

            title_style = ParagraphStyle(
                "KidneyTitle",
                parent=styles["Title"],
                textColor=colors.HexColor("#153B5B"),
                alignment=TA_CENTER
            )

            story = [

                Paragraph(
                    "KidneyCare AI",
                    title_style
                ),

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

            data = [
                ["Field", "Details"]
            ]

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

                    (
                        "BACKGROUND",
                        (0, 0),
                        (-1, 0),
                        colors.HexColor("#153B5B")
                    ),

                    (
                        "TEXTCOLOR",
                        (0, 0),
                        (-1, 0),
                        colors.white
                    ),

                    (
                        "GRID",
                        (0, 0),
                        (-1, -1),
                        0.5,
                        colors.HexColor("#DCE5EF")
                    ),

                    (
                        "PADDING",
                        (0, 0),
                        (-1, -1),
                        7
                    ),

                    (
                        "VALIGN",
                        (0, 0),
                        (-1, -1),
                        "TOP"
                    )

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


# =====================================================
# 21. PREVIOUS / NEXT NAVIGATION
# =====================================================

current_index = PAGES.index(
    st.session_state.page
)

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


# =====================================================
# 22. FOOTER
# =====================================================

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

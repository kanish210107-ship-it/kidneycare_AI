
import io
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


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="KidneyCare AI | SIT",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. READABLE TEXT CSS
# =====================================================

st.markdown("""
<style>

/* Keep existing application backgrounds */
.stApp {
    color: #24364B;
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

/* Normal content */
.stMarkdown p,
.stMarkdown li {
    color: #34495E !important;
    font-size: 15px;
}

/* Labels */
.stTextInput label,
.stTextArea label,
.stNumberInput label,
.stSelectbox label,
.stDateInput label,
.stTimeInput label,
.stRadio label,
.stCheckbox label {
    color: #34495E !important;
    font-size: 15px !important;
    font-weight: 600 !important;
}

/* Text input: clear text on existing dark background */
.stTextInput input {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    font-size: 16px !important;
    font-weight: 600 !important;
    caret-color: #FFFFFF !important;
}

/* Text area */
.stTextArea textarea {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    font-size: 15px !important;
    font-weight: 500 !important;
}

/* Number input: light input background */
.stNumberInput input {
    color: #1E293B !important;
    -webkit-text-fill-color: #1E293B !important;
    font-size: 16px !important;
    font-weight: 600 !important;
}

/* Date and time inputs */
.stDateInput input,
.stTimeInput input {
    color: #1E293B !important;
    -webkit-text-fill-color: #1E293B !important;
    font-size: 15px !important;
    font-weight: 600 !important;
}

/* Dropdown selected value */
.stSelectbox div[data-baseweb="select"] > div {
    color: #FFFFFF !important;
    font-size: 15px !important;
    font-weight: 600 !important;
}

/* Dropdown selected text */
.stSelectbox div[data-baseweb="select"] span {
    color: #FFFFFF !important;
}

/* Dropdown options */
[data-baseweb="popover"] {
    background-color: #FFFFFF !important;
}

[data-baseweb="menu"] {
    background-color: #FFFFFF !important;
}

[data-baseweb="menu"] * {
    color: #1E293B !important;
}

/* Input placeholders */
.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #D5DCE5 !important;
    opacity: 1 !important;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
    color: #FFFFFF !important;
    font-size: 15px !important;
    font-weight: 600 !important;
}

/* Button text */
.stButton > button *,
.stFormSubmitButton > button *,
.stDownloadButton > button * {
    color: #FFFFFF !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    border-right: 1px solid #DCE5EF;
}

[data-testid="stSidebar"] * {
    font-size: 15px;
}

/* Forms */
div[data-testid="stForm"] {
    border-radius: 14px;
    padding: 22px;
}

/* Cards */
.info-card {
    background: #FFFFFF;
    border: 1px solid #DCE5EF;
    border-radius: 14px;
    padding: 22px;
    margin-bottom: 15px;
}

.info-card h3 {
    color: #087F83 !important;
}

.info-card p {
    color: #34495E !important;
}

/* Hero */
.hero {
    background: linear-gradient(120deg, #153B5B, #087F83);
    padding: 35px 20px;
    border-radius: 18px;
    text-align: center;
    margin-bottom: 28px;
}

.hero h1,
.hero h2,
.hero p {
    color: #FFFFFF !important;
}

/* Metrics */
[data-testid="stMetricLabel"] {
    color: #34495E !important;
}

[data-testid="stMetricValue"] {
    color: #087F83 !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748B;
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


# =====================================================
# 3. CONFIGURATION
# =====================================================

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


# =====================================================
# 4. SESSION STATE
# =====================================================

DEFAULTS = {
    "patient": {},
    "registered": False,
    "results": None,
    "final_prediction": None,
    "scan_history": [],
    "appointments": [],
    "chat_history": [],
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
# 5. LOAD MODELS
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
# 6. COMMON FUNCTIONS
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

        if len(prediction) != 4:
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


def require_patient():

    if not st.session_state.registered:
        st.warning("Please complete Patient Profile first.")
        return False

    return True


def hospital_search_url(location, specialty):

    query = quote(
        specialty + " near " + location
    )

    return (
        "https://www.google.com/maps/search/?api=1&query="
        + query
    )


# =====================================================
# 7. SIDEBAR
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
# 8. DASHBOARD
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
# 9. PATIENT PROFILE
# =====================================================

elif page == "Patient Profile":

    st.title("👋 Patient Profile")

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
                "City / Area / PIN Code"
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

            st.success("Patient profile saved successfully!")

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
# 10. KIDNEY SCAN AI
# =====================================================

elif page == "Kidney Scan AI":

    st.title("🧠 Kidney CT Scan Analysis")

    if not require_patient():
        st.stop()

    if models is None:

        st.error("Models could not be loaded.")
        st.code(model_error or "Unknown error")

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
                        score = float(result[index] * 100)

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

            for i, result in enumerate(st.session_state.results):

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


# =====================================================
# 11. AI HEALTH ASSISTANT
# =====================================================

elif page == "AI Health Assistant":

    st.title("🤖 AI Health Assistant")

    language = st.selectbox(
        "Choose Language",
        ["English", "Tamil"]
    )

    question = st.text_input(
        "Ask your kidney health question",
        placeholder="Example: What is a kidney stone?"
    )

    def assistant_answer(question, language):

        q = question.lower()

        if any(word in q for word in ["stone", "கல்"]):

            if language == "Tamil":
                return (
                    "சிறுநீரக கல் சிகிச்சை அதன் அளவு, இடம், "
                    "அடைப்பு மற்றும் அறிகுறிகளைப் பொறுத்தது. "
                    "மருத்துவரின் மதிப்பீடு அவசியம்."
                )

            return (
                "Kidney stone management depends on its size, "
                "location, obstruction and symptoms. Consult a urologist."
            )

        if any(word in q for word in ["tumor", "cancer", "கட்டி"]):

            if language == "Tamil":
                return (
                    "சிறுநீரக கட்டிக்கு radiologist மற்றும் "
                    "specialist மதிப்பீடு அவசியம். Scan classification "
                    "மட்டும் சிகிச்சையை தீர்மானிக்காது."
                )

            return (
                "A kidney tumor requires specialist assessment. "
                "Scan classification alone cannot determine treatment."
            )

        if any(word in q for word in ["cyst", "நீர்க்கட்டி"]):

            if language == "Tamil":
                return (
                    "சிறுநீரக நீர்க்கட்டியின் வகையை மருத்துவர் "
                    "மதிப்பீடு செய்ய வேண்டும்."
                )

            return (
                "Kidney cysts have different characteristics. "
                "A radiologist should assess the cyst."
            )

        if language == "Tamil":

            return (
                "சிறுநீரக ஆரோக்கியம் பற்றிய பொதுவான தகவலை "
                "வழங்க முடியும். தனிப்பட்ட மருத்துவ ஆலோசனைக்கு "
                "மருத்துவரை அணுகவும்."
            )

        return (
            "I can provide general kidney health information. "
            "Consult a qualified healthcare professional for personal advice."
        )

    if st.button("Get Answer"):

        if question.strip():

            answer = assistant_answer(question, language)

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

                st.caption("Voice playback is unavailable.")

    st.subheader("Conversation History")

    for item in st.session_state.chat_history:

        st.write("**You:**", item["Question"])
        st.info(item["Answer"])

    st.caption(
        "This is a rule-based educational assistant with voice playback, "
        "not a connected generative medical AI or voice-input service."
    )


# =====================================================
# 12. EDUCATION STUDIO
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
            aspectmode="data"
        )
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
            "A kidney cyst is a fluid-filled sac that requires appropriate assessment.",

        "Kidney Tumor":
            "A kidney tumor is an abnormal growth requiring medical evaluation.",

        "Nephron Function":
            "Nephrons are the functional units responsible for kidney filtration."
    }

    st.info(education[topic])

    st.caption(
        "This is an educational schematic, not a patient-specific 3D scan."
    )


# =====================================================
# 13. DIET & NUTRITION
# =====================================================

elif page == "Diet & Nutrition":

    st.title("🥗 Diet & Nutrition Studio")

    st.info(
        "Dietary requirements depend on kidney function, "
        "blood tests, medication and individual health conditions."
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

        save = st.form_submit_button("Save Nutrition Notes")

    if save:

        st.session_state.diet_notes = [
            preferences,
            allergies
        ]

        st.success("Nutrition notes saved for this session.")

    st.warning(
        "Consult a renal dietitian for an individualized meal plan."
    )


# =====================================================
# 14. PATIENT HISTORY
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

        if len(history_df) >= 2:

            st.subheader("Latest Scan Comparison")

            st.dataframe(
                history_df.tail(2),
                use_container_width=True,
                hide_index=True
            )

    else:

        st.info("No scan history available.")

    st.caption(
        "Records are session-based in this prototype."
    )


# =====================================================
# 15. HOSPITAL DIRECTORY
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
                "Check hospital services, availability and contact details "
                "before visiting."
            )

        else:

            st.error("Please enter patient location.")

    st.caption(
        "Search uses the entered location. It does not automatically "
        "track GPS or verify hospital availability."
    )


# =====================================================
# 16. APPOINTMENTS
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

        appointment_date = st.date_input("Appointment Date")
        appointment_time = st.time_input("Appointment Time")

        reason = st.text_area("Reason for Appointment")

        save = st.form_submit_button("Save Appointment")

    if save:

        st.session_state.appointments.append({
            "Specialist": specialist,
            "Hospital": hospital,
            "Date": str(appointment_date),
            "Time": str(appointment_time),
            "Reason": reason
        })

        st.success("Appointment saved for this session.")

    if st.session_state.appointments:

        st.dataframe(
            pd.DataFrame(st.session_state.appointments),
            use_container_width=True,
            hide_index=True
        )


# =====================================================
# 17. ABOUT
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
# 18. MEDICAL REPORTS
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


# =====================================================
# 19. PREVIOUS / NEXT NAVIGATION
# =====================================================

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


# =====================================================
# 20. FOOTER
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


import streamlit as st
import numpy as np
import tensorflow as tf

from PIL import Image
from huggingface_hub import hf_hub_download
from collections import Counter
import urllib.parse


# ==================================================
# PAGE CONFIGURATION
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
    background-color: #f4f8fc;
    color: #243746;
}

h1, h2, h3 {
    color: #087f83 !important;
}

p, label, span {
    color: #243746;
}

[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea {
    background-color: white !important;
    color: #243746 !important;
}

[data-testid="stSelectbox"] div {
    color: #243746 !important;
}

[data-testid="stFileUploader"] {
    background-color: white;
    border-radius: 12px;
    padding: 12px;
}

.card {
    background-color: white;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #dce5ed;
    margin-bottom: 15px;
}

.stButton button {
    background-color: #087f83;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
}

.stButton button:hover {
    background-color: #06676a;
    color: white;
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


# ==================================================
# SESSION STATE
# ==================================================

defaults = {
    "patient_name": "",
    "age": 1,
    "gender": "Select",
    "patient_id": "",
    "uploaded_image": None,
    "model_results": [],
    "majority_result": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# LOAD THREE MODELS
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

    image_array = np.array(image).astype("float32")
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

        prediction = np.array(prediction).flatten()

        predicted_index = int(
            np.argmax(prediction)
        )

        predicted_class = CLASS_NAMES[predicted_index]

        raw_score = float(
            prediction[predicted_index]
        )

        results.append({
            "model": f"Model {index + 1}",
            "prediction": predicted_class,
            "score": raw_score
        })

    return results


# ==================================================
# HEADER
# ==================================================

st.title("🩺 KidneyCare AI")

st.caption(
    "AI-Based Kidney CT Scan Classification and Assessment System"
)

st.divider()


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("KidneyCare AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Welcome",
        "Patient Details",
        "CT Scan Upload",
        "Model Analysis",
        "Assessment",
        "Care Guidance",
        "Hospital Finder"
    ]
)


# ==================================================
# WELCOME PAGE
# ==================================================

if page == "Welcome":

    st.title("Welcome to KidneyCare AI")

    st.markdown("""
    <div class="card">

    <h3>Your AI-Assisted Kidney CT Scan Platform</h3>

    KidneyCare AI is an educational prototype designed
    to classify kidney CT scan images using three
    machine learning models.

    <h3>Main Features</h3>

    - Patient Information Management
    - CT Scan Image Upload
    - Three Model Classification
    - Majority Voting Analysis
    - Model Agreement and Disagreement Alert
    - Tamil and English Result Explanation
    - Assessment Information
    - General Care Guidance
    - Hospital Finder

    </div>
    """, unsafe_allow_html=True)

    st.info(
        "This application is an educational prototype. "
        "It is not a replacement for professional medical diagnosis."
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

        patient_id = st.text_input(
            "Patient ID",
            value=st.session_state.patient_id
        )

        submitted = st.form_submit_button(
            "Save Patient Details"
        )

        if submitted:

            st.session_state.patient_name = name
            st.session_state.age = age
            st.session_state.gender = gender
            st.session_state.patient_id = patient_id

            st.success(
                "Patient details saved successfully!"
            )


# ==================================================
# CT SCAN UPLOAD
# ==================================================

elif page == "CT Scan Upload":

    st.header("Upload Kidney CT Scan")

    uploaded_file = st.file_uploader(
        "Choose CT Scan Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.session_state.uploaded_image = image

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
                    "Analyzing CT scan using three models..."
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

                st.success(
                    "Analysis completed successfully!"
                )

                st.rerun()

            except Exception as e:

                st.error(
                    "Model prediction failed."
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

        st.subheader("Individual Model Predictions")

        for result in st.session_state.model_results:

            st.markdown(
                f"""
                <div class="card">

                <h3>{result['model']}</h3>

                <h2>{result['prediction']}</h2>

                Raw Model Score: {result['score']:.4f}

                </div>
                """,
                unsafe_allow_html=True
            )

        # MAJORITY VOTING

        predictions = [
            item["prediction"]
            for item in st.session_state.model_results
        ]

        counts = Counter(predictions)

        majority = st.session_state.majority_result

        agreement_count = counts[majority]

        st.subheader("Majority Voting Result")

        st.success(
            f"Final Classification: {majority}"
        )

        st.write(
            f"Model Agreement: {agreement_count}/3 models"
        )

        # AGREEMENT / DISAGREEMENT ALERT

        if len(set(predictions)) == 1:

            st.success(
                "All three models agree on the same classification."
            )

        else:

            st.warning(
                "Model disagreement detected. "
                "The predictions are not fully consistent. "
                "Further medical review is required."
            )

        st.caption(
            "Raw model scores are not necessarily calibrated "
            "clinical probabilities or model accuracy."
        )


# ==================================================
# ASSESSMENT WITH TAMIL + ENGLISH
# ==================================================

elif page == "Assessment":

    st.header("Assessment Details")

    if st.session_state.majority_result is None:

        st.warning(
            "Please analyze a CT scan first."
        )

    else:

        result = st.session_state.majority_result

        # LANGUAGE SELECTION

        language = st.selectbox(
            "Choose Explanation Language",
            ["English", "தமிழ்"]
        )

        st.subheader("AI Classification Result")

        st.success(
            f"Prediction: {result}"
        )

        # BILINGUAL EXPLANATIONS

        explanations = {

            "English": {

                "Cyst":
                "A cyst is a fluid-filled sac. "
                "Consult a doctor for proper evaluation.",

                "Normal":
                "The model classified the uploaded scan as normal. "
                "This does not rule out every medical condition.",

                "Stone":
                "The model detected a pattern classified as a kidney stone. "
                "Medical evaluation is needed to confirm it.",

                "Tumor":
                "The model detected a pattern classified as a tumor. "
                "Consult a specialist for further examination."

            },

            "தமிழ்": {

                "Cyst":
                "சிறுநீரகத்தில் திரவம் நிறைந்த பை போன்ற அமைப்பு "
                "இருக்கலாம் என்று மாடல் கணித்துள்ளது. "
                "மருத்துவரிடம் பரிசோதனை செய்துகொள்ளவும்.",

                "Normal":
                "பதிவேற்றிய ஸ்கேன் சாதாரணமானது என்று மாடல் "
                "கணித்துள்ளது. இருப்பினும் அனைத்து நோய்களையும் "
                "இது நிராகரிக்காது.",

                "Stone":
                "சிறுநீரகக் கல் இருக்கலாம் என்று மாடல் கணித்துள்ளது. "
                "மருத்துவரின் பரிசோதனை மூலம் உறுதிப்படுத்த வேண்டும்.",

                "Tumor":
                "கட்டி போன்ற அமைப்பு இருக்கலாம் என்று மாடல் "
                "கணித்துள்ளது. மேலதிக பரிசோதனைக்காக "
                "நிபுணரை அணுகவும்."

            }
        }

        # RESULT EXPLANATION

        st.subheader("Result Explanation")

        st.info(
            explanations[language][result]
        )

        # ASSESSMENT DETAILS

        st.subheader("Clinical Assessment")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Lesion Size",
                "Not determined"
            )

        with col2:

            st.metric(
                "Kidney Side",
                "Not determined"
            )

        with col3:

            st.metric(
                "Clinical Stage",
                "Not determined"
            )

        st.caption(
            "These details are not available from the current "
            "classification models."
        )

        # GENERAL GUIDANCE

        if language == "English":

            st.subheader("General Guidance")

            st.write(
                "Please consult a qualified healthcare professional "
                "to confirm the result and discuss further evaluation."
            )

        else:

            st.subheader("பொதுவான வழிகாட்டுதல்")

            st.write(
                "இந்த முடிவை உறுதிப்படுத்தவும், அடுத்தகட்ட "
                "பரிசோதனைகள் பற்றி அறியவும் தகுதியான "
                "மருத்துவரை அணுகவும்."
            )

        st.warning(
            "AI prediction is not a confirmed medical diagnosis."
        )


# ==================================================
# CARE GUIDANCE
# ==================================================

elif page == "Care Guidance":

    st.header("General Kidney Care Guidance")

    st.markdown("""
    <div class="card">

    <h3>Healthy Kidney Habits</h3>

    - Maintain adequate hydration as advised by your doctor.
    - Follow a balanced and healthy diet.
    - Monitor blood pressure and blood sugar.
    - Avoid unnecessary use of pain medications.
    - Attend regular medical check-ups.
    - Consult a healthcare professional if symptoms occur.

    </div>
    """, unsafe_allow_html=True)

    st.warning(
        "Treatment depends on the confirmed diagnosis "
        "and individual medical condition."
    )


# ==================================================
# HOSPITAL FINDER
# ==================================================

elif page == "Hospital Finder":

    st.header("Hospital Finder")

    st.write(
        "Find hospitals and kidney specialists near your location."
    )

    location = st.text_input(
        "Enter City / Area / Pincode"
    )

    if st.button("Find Hospitals"):

        if location.strip():

            query = urllib.parse.quote(
                "kidney hospital nephrology near " + location
            )

            maps_url = (
                "https://www.google.com/maps/search/"
                "?api=1&query=" + query
            )

            st.markdown(
                f"[Find Hospitals Near {location}]({maps_url})"
            )

        else:

            st.warning(
                "Please enter your location."
            )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "KidneyCare AI | Educational Prototype | "
    "Not intended for medical diagnosis or treatment."
)

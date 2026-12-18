
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
from huggingface_hub import hf_hub_download
from urllib.parse import quote_plus


# =====================================================
# 1. PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="KidneyCare AI",
    page_icon="🩺",
    layout="wide"
)


# =====================================================
# 2. CONFIGURATION
# =====================================================

REPO_ID = "kanishka210107/kidneycare-models"

MODEL_FILES = [
    "CT_kidney_classification(1).h5",
    "CT_Kidney_Classification (2).h5",
    "CT_kidney_classification(3).h5"
]

CLASS_NAMES = ["Cyst", "Normal", "Stone", "Tumor"]

DEFAULT_IMAGE_SIZE = (224, 224)


# =====================================================
# 3. CUSTOM CSS
# =====================================================

st.markdown("""
<style>
.stApp {
    background-color: #F4F8FC;
    color: #20354A;
}

[data-testid="stSidebar"] {
    background-color: #E5EFF8;
}

h1, h2, h3 {
    color: #17476B;
}

div.stButton > button {
    background-color: #176B87;
    color: white;
    border-radius: 9px;
    border: none;
    height: 45px;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #10536B;
    color: white;
}

.info-card {
    background: white;
    border: 1px solid #D9E5EF;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 12px;
}

.result-card {
    background: #E6F4EE;
    border: 1px solid #B8DDCB;
    border-radius: 12px;
    padding: 20px;
}

.warning-card {
    background: #FFF4E5;
    border: 1px solid #F0D5A7;
    border-radius: 12px;
    padding: 15px;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. SESSION STATE
# =====================================================

if "patient" not in st.session_state:
    st.session_state.patient = {}

if "results" not in st.session_state:
    st.session_state.results = None

if "image_preview" not in st.session_state:
    st.session_state.image_preview = None


# =====================================================
# 5. LOAD THREE MODELS
# =====================================================

@st.cache_resource(show_spinner=False)
def load_models():

    import tensorflow as tf

    token = st.secrets["HF_TOKEN"]

    models = []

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


# =====================================================
# 6. IMAGE PREPROCESSING
# =====================================================

def preprocess_image(image, model):

    input_shape = model.input_shape

    if isinstance(input_shape, list):
        input_shape = input_shape[0]

    if len(input_shape) != 4:
        raise ValueError("Unsupported model input shape.")

    height = input_shape[1] or DEFAULT_IMAGE_SIZE[0]
    width = input_shape[2] or DEFAULT_IMAGE_SIZE[1]
    channels = input_shape[3] or 3

    if channels == 1:
        image = image.convert("L")
    else:
        image = image.convert("RGB")

    image = image.resize((width, height))

    array = np.asarray(image, dtype=np.float32)

    if channels == 1:
        array = np.expand_dims(array, axis=-1)

    # Assumes model training used pixel normalization /255.
    array = array / 255.0

    array = np.expand_dims(array, axis=0)

    return array


# =====================================================
# 7. MODEL PREDICTION
# =====================================================

def predict_model(model, image):

    prediction = model.predict(
        image,
        verbose=0
    )

    if isinstance(prediction, (list, tuple)):
        prediction = prediction[0]

    prediction = np.asarray(prediction)

    if prediction.ndim == 2:
        prediction = prediction[0]

    prediction = prediction.flatten()

    if len(prediction) != len(CLASS_NAMES):
        raise ValueError(
            "Model output has "
            + str(len(prediction))
            + " values instead of 4. Check model output."
        )

    if not np.all(np.isfinite(prediction)):
        raise ValueError("Invalid prediction values returned.")

    # Convert logits to probabilities when required.
    if (
        np.any(prediction < 0)
        or np.any(prediction > 1)
        or not np.isclose(np.sum(prediction), 1.0, atol=0.02)
    ):
        prediction = prediction - np.max(prediction)
        exp_values = np.exp(prediction)
        prediction = exp_values / np.sum(exp_values)

    index = int(np.argmax(prediction))

    return {
        "class": CLASS_NAMES[index],
        "confidence": float(prediction[index]) * 100,
        "probabilities": prediction
    }


# =====================================================
# 8. SIDEBAR
# =====================================================

st.sidebar.title("🩺 KidneyCare AI")

st.sidebar.caption(
    "AI-Based Kidney CT Classification"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Patient Details",
        "CT Image Analysis",
        "Model Comparison",
        "Final Assessment",
        "Care Guidance",
        "Hospital Finder"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Educational and research-based AI application."
)


# =====================================================
# 9. HOME PAGE
# =====================================================

if page == "Home":

    st.title("🩺 KidneyCare AI")

    st.subheader(
        "AI-Powered Kidney CT Image Classification System"
    )

    st.write(
        """
        KidneyCare AI uses three trained deep learning models
        to classify kidney CT images into four categories.
        """
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
        <h3>🧠 AI Classification</h3>
        Four-class kidney CT classification.
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
        <h3>📊 Model Comparison</h3>
        Compare predictions from three models.
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
        <h3>🏥 Hospital Finder</h3>
        Search for nearby hospitals.
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "Go to Patient Details and enter the required information "
        "before starting image analysis."
    )


# =====================================================
# 10. PATIENT DETAILS
# =====================================================

elif page == "Patient Details":

    st.title("👤 Patient Details")

    with st.form("patient_form"):

        col1, col2 = st.columns(2)

        with col1:

            name = st.text_input("Patient Name")

            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=20
            )

            gender = st.selectbox(
                "Gender",
                ["Select", "Female", "Male", "Other"]
            )

            phone = st.text_input("Phone Number")

        with col2:

            city = st.text_input("City / Location")

            diabetes = st.selectbox(
                "Diabetes",
                ["Select", "Yes", "No"]
            )

            symptoms = st.text_area("Symptoms")

            other_conditions = st.text_area(
                "Other Medical Conditions"
            )

        submit = st.form_submit_button(
            "Save Patient Details"
        )

        if submit:

            if not name.strip():
                st.error("Enter patient name.")

            elif gender == "Select":
                st.error("Select gender.")

            else:

                st.session_state.patient = {
                    "Name": name,
                    "Age": age,
                    "Gender": gender,
                    "Phone": phone,
                    "City": city,
                    "Diabetes": diabetes,
                    "Symptoms": symptoms,
                    "Other Conditions": other_conditions
                }

                st.success("Patient details saved!")


# =====================================================
# 11. CT IMAGE ANALYSIS
# =====================================================

elif page == "CT Image Analysis":

    st.title("🖼️ Kidney CT Image Analysis")

    st.write(
        "Upload a CT image in JPG, JPEG or PNG format."
    )

    uploaded_file = st.file_uploader(
        "Choose CT Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        try:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded CT Image",
                width=400
            )

            if st.button("Analyze CT Image"):

                if not st.session_state.patient:

                    st.warning(
                        "Please save patient details first."
                    )

                else:

                    try:

                        with st.spinner(
                            "Loading three AI models and analyzing image..."
                        ):

                            models = load_models()

                            results = []

                            for i, model in enumerate(models):

                                processed_image = preprocess_image(
                                    image,
                                    model
                                )

                                prediction = predict_model(
                                    model,
                                    processed_image
                                )

                                results.append({
                                    "Model": "Model " + str(i + 1),
                                    "Prediction": prediction["class"],
                                    "Confidence": prediction["confidence"],
                                    "Probabilities": prediction["probabilities"]
                                })

                            st.session_state.results = results

                            st.session_state.image_preview = image

                        st.success("Analysis completed successfully!")

                    except Exception as error:

                        st.error("Model loading or prediction failed.")

                        st.exception(error)

    else:

        st.caption("Upload an image to begin analysis.")


# =====================================================
# 12. MODEL COMPARISON
# =====================================================

elif page == "Model Comparison":

    st.title("📊 Three Model Comparison")

    results = st.session_state.results

    if results is None:

        st.info("Analyze a CT image first.")

    else:

        comparison = []

        for result in results:

            comparison.append({
                "Model": result["Model"],
                "Predicted Class": result["Prediction"],
                "Confidence (%)": round(
                    result["Confidence"], 2
                )
            })

        df = pd.DataFrame(comparison)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Prediction Probability Comparison")

        probability_data = {}

        for result in results:

            probability_data[result["Model"]] = (
                result["Probabilities"] * 100
            )

        probability_df = pd.DataFrame(
            probability_data,
            index=CLASS_NAMES
        )

        st.bar_chart(probability_df)

        for result in results:

            with st.expander(result["Model"]):

                st.write(
                    "Prediction:",
                    result["Prediction"]
                )

                st.write(
                    "Confidence:",
                    f'{result["Confidence"]:.2f}%'
                )


# =====================================================
# 13. FINAL ASSESSMENT
# =====================================================

elif page == "Final Assessment":

    st.title("📋 Final Assessment")

    results = st.session_state.results

    if results is None:

        st.info("Complete CT image analysis first.")

    else:

        st.subheader("Individual Model Results")

        for result in results:

            st.write(
                f'{result["Model"]}: '
                f'{result["Prediction"]} '
                f'({result["Confidence"]:.2f}%)'
            )

        st.divider()

        predictions = [
            result["Prediction"] for result in results
        ]

        counts = {}

        for prediction in predictions:

            counts[prediction] = (
                counts.get(prediction, 0) + 1
            )

        max_votes = max(counts.values())

        winners = [
            name for name, votes in counts.items()
            if votes == max_votes
        ]

        st.subheader("Majority Voting Result")

        if max_votes >= 2:

            final_class = winners[0]

            st.markdown(
                f"""
                <div class="result-card">
                    <h2>Final Classification: {final_class}</h2>
                    <h3>{max_votes} out of 3 models agree</h3>
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.warning(
                "No majority consensus. All three models "
                "predicted different classes."
            )

        st.caption(
            "Model confidence is not the same as clinical accuracy."
        )

        st.divider()

        st.subheader("Patient Information")

        if st.session_state.patient:

            patient_df = pd.DataFrame(
                list(st.session_state.patient.items()),
                columns=["Field", "Value"]
            )

            st.dataframe(
                patient_df,
                use_container_width=True,
                hide_index=True
            )

        st.markdown("""
        <div class="warning-card">
        <b>Medical Information Notice</b><br>
        This application provides research-based AI classification.
        It does not provide a medical diagnosis, kidney stage,
        lesion size or treatment recommendation.
        Please consult a qualified doctor or radiologist.
        </div>
        """, unsafe_allow_html=True)


# =====================================================
# 14. CARE GUIDANCE
# =====================================================

elif page == "Care Guidance":

    st.title("💚 Kidney Care Guidance")

    st.markdown("""
    - Follow a balanced diet.
    - Maintain hydration as advised by your doctor.
    - Monitor blood pressure.
    - Manage diabetes with medical guidance.
    - Avoid self-medication.
    - Attend regular medical check-ups.
    - Consult a qualified nephrologist for concerns.
    """)

    st.warning(
        "Individual diet and treatment decisions should be "
        "made with a healthcare professional."
    )


# =====================================================
# 15. HOSPITAL FINDER
# =====================================================

elif page == "Hospital Finder":

    st.title("🏥 Hospital Finder")

    city = st.text_input(
        "Enter your city or location",
        placeholder="Example: Nagercoil"
    )

    if st.button("Find Hospitals"):

        if city.strip():

            query = quote_plus(
                "Kidney hospital nephrology hospital in " + city
            )

            url = (
                "https://www.google.com/maps/search/"
                + query
            )

            st.markdown(
                f"[Find hospitals on Google Maps]({url})"
            )

        else:

            st.warning("Enter your location.")


# =====================================================
# 16. FOOTER
# =====================================================

st.divider()

st.caption(
    "© 2026 KidneyCare AI | Educational and Research Application"
)

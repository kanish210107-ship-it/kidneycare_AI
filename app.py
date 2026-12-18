
# ============================================================
# KIDNEYCARE AI - COMPLETE STREAMLIT APPLICATION
# ============================================================

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
from huggingface_hub import hf_hub_download
from urllib.parse import quote_plus


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="KidneyCare AI",
    page_icon="🩺",
    layout="wide"
)


# ============================================================
# 2. MODEL CONFIGURATION
# ============================================================

REPO_ID = "kanishka210107/kidneycare-models"

MODEL_FILES = [
    "CT_kidney_classification(1).h5",
    "CT_Kidney_Classification (2).h5",
    "CT_kidney_classification(3).h5"
]

CLASS_NAMES = ["Cyst", "Normal", "Stone", "Tumor"]

DEFAULT_IMAGE_SIZE = (224, 224)


# ============================================================
# 3. CUSTOM CSS
# ============================================================

st.markdown("""
<style>
.stApp {
    background-color: #F4F8FC;
    color: #24364B;
}

[data-testid="stSidebar"] {
    background-color: #E5EFF8;
}

h1, h2, h3 {
    color: #17476B;
}

.info-card {
    background-color: white;
    padding: 20px;
    border: 1px solid #D9E5EF;
    border-radius: 12px;
    margin-bottom: 12px;
}

.result-card {
    background-color: #E6F4EE;
    padding: 20px;
    border: 1px solid #B8DDCB;
    border-radius: 12px;
}

.warning-card {
    background-color: #FFF4E5;
    padding: 16px;
    border: 1px solid #F0D5A7;
    border-radius: 12px;
}

.stButton button {
    background-color: #176B87;
    color: white;
    border-radius: 8px;
    border: none;
    min-height: 42px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. SESSION STATE
# ============================================================

if "patient" not in st.session_state:
    st.session_state.patient = {}

if "results" not in st.session_state:
    st.session_state.results = None

if "image_preview" not in st.session_state:
    st.session_state.image_preview = None


# ============================================================
# 5. LOAD THREE H5 MODELS
# ============================================================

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


# ============================================================
# 6. IMAGE PREPROCESSING
# ============================================================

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

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    if channels == 1:
        image_array = np.expand_dims(
            image_array,
            axis=-1
        )

    # Assumes the models were trained with /255 normalization.
    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ============================================================
# 7. PREDICTION FUNCTION
# ============================================================

def predict_model(model, image_array):

    prediction = model.predict(
        image_array,
        verbose=0
    )

    if isinstance(prediction, (list, tuple)):
        prediction = prediction[0]

    prediction = np.asarray(prediction)

    if prediction.ndim == 2:
        prediction = prediction[0]

    prediction = prediction.flatten().astype(np.float64)

    if len(prediction) != len(CLASS_NAMES):
        raise ValueError(
            "Model output does not contain four class values. "
            "Check the model output and class order."
        )

    if not np.all(np.isfinite(prediction)):
        raise ValueError("Model returned invalid prediction values.")

    # Convert logits to probabilities when necessary.
    if (
        np.any(prediction < 0)
        or np.any(prediction > 1)
        or not np.isclose(np.sum(prediction), 1.0, atol=0.02)
    ):
        prediction = prediction - np.max(prediction)
        exp_values = np.exp(prediction)
        prediction = exp_values / np.sum(exp_values)

    predicted_index = int(np.argmax(prediction))

    return {
        "class": CLASS_NAMES[predicted_index],
        "confidence": float(prediction[predicted_index]) * 100,
        "probabilities": prediction
    }


# ============================================================
# 8. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🩺 KidneyCare AI")

st.sidebar.caption(
    "AI-Based Kidney CT Classification System"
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


# ============================================================
# 9. HOME PAGE
# ============================================================

if page == "Home":

    st.title("🩺 KidneyCare AI")

    st.subheader(
        "AI-Powered Kidney CT Image Classification System"
    )

    st.write("""
    KidneyCare AI is an AI-based application that uses
    three trained deep learning models to classify
    kidney CT images into four categories.
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h3>🧠 AI Classification</h3>
            <p>Four-class kidney CT classification.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h3>📊 Model Comparison</h3>
            <p>Compare three trained model predictions.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <h3>🏥 Hospital Finder</h3>
            <p>Search for hospitals by location.</p>
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "Start by entering patient details and uploading a CT image."
    )


# ============================================================
# 10. PATIENT DETAILS PAGE
# ============================================================

elif page == "Patient Details":

    st.title("👤 Patient Details")

    with st.form("patient_details_form"):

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

                st.error("Please enter patient name.")

            elif gender == "Select":

                st.error("Please select gender.")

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

                st.success(
                    "Patient details saved successfully!"
                )


# ============================================================
# 11. CT IMAGE ANALYSIS PAGE
# ============================================================

elif page == "CT Image Analysis":

    st.title("🖼️ Kidney CT Image Analysis")

    st.write(
        "Upload a kidney CT image in JPG, JPEG or PNG format."
    )

    uploaded_file = st.file_uploader(
        "Upload CT Image",
        type=["jpg", "jpeg", "png"],
        key="kidney_ct_upload"
    )

    if uploaded_file is not None:

        try:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded Kidney CT Image",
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
                            "Loading models and analyzing image..."
                        ):

                            models = load_models()

                            results = []

                            for index, model in enumerate(models):

                                processed_image = preprocess_image(
                                    image,
                                    model
                                )

                                prediction = predict_model(
                                    model,
                                    processed_image
                                )

                                results.append({
                                    "Model": f"Model {index + 1}",
                                    "Prediction": prediction["class"],
                                    "Confidence": prediction["confidence"],
                                    "Probabilities": prediction["probabilities"]
                                })

                            st.session_state.results = results

                            st.session_state.image_preview = image

                        st.success(
                            "CT image analysis completed successfully!"
                        )

                    except Exception as error:

                        st.error(
                            "Model loading or prediction failed."
                        )

                        st.exception(error)

        except Exception as error:

            st.error("Unable to read the uploaded image.")

            st.exception(error)

    else:

        st.info("Please upload a CT image to begin.")


# ============================================================
# 12. MODEL COMPARISON PAGE
# ============================================================

elif page == "Model Comparison":

    st.title("📊 Three Model Comparison")

    results = st.session_state.results

    if results is None:

        st.info(
            "Please complete CT Image Analysis first."
        )

    else:

        comparison_data = []

        for result in results:

            comparison_data.append({
                "Model": result["Model"],
                "Predicted Class": result["Prediction"],
                "Confidence (%)": round(
                    result["Confidence"], 2
                )
            })

        comparison_df = pd.DataFrame(comparison_data)

        st.dataframe(
            comparison_df,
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
                    "Predicted Class:",
                    result["Prediction"]
                )

                st.write(
                    "Confidence:",
                    f'{result["Confidence"]:.2f}%'
                )


# ============================================================
# 13. FINAL ASSESSMENT PAGE
# ============================================================

elif page == "Final Assessment":

    st.title("📋 Final Assessment")

    results = st.session_state.results

    if results is None:

        st.info(
            "Please analyze a CT image first."
        )

    else:

        st.subheader("Individual Model Predictions")

        for result in results:

            st.write(
                f'{result["Model"]}: '
                f'{result["Prediction"]} '
                f'({result["Confidence"]:.2f}%)'
            )

        st.divider()

        predictions = [
            result["Prediction"]
            for result in results
        ]

        vote_counts = {}

        for prediction in predictions:

            vote_counts[prediction] = (
                vote_counts.get(prediction, 0) + 1
            )

        max_votes = max(vote_counts.values())

        winners = [
            name
            for name, count in vote_counts.items()
            if count == max_votes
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
            It is not a medical diagnosis. It does not determine kidney
            stage, lesion size or treatment. Consult a qualified
            doctor or radiologist for clinical interpretation.
        </div>
        """, unsafe_allow_html=True)


# ============================================================
# 14. CARE GUIDANCE PAGE
# ============================================================

elif page == "Care Guidance":

    st.title("💚 Kidney Care Guidance")

    st.markdown("""
    - Follow a balanced diet.
    - Maintain hydration as advised by your doctor.
    - Monitor blood pressure regularly.
    - Manage diabetes with medical guidance.
    - Avoid self-medication.
    - Attend regular medical check-ups.
    - Consult a qualified nephrologist for concerns.
    """)

    st.warning(
        "Individual treatment and diet decisions should be "
        "made with a healthcare professional."
    )


# ============================================================
# 15. HOSPITAL FINDER PAGE
# ============================================================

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

            maps_url = (
                "https://www.google.com/maps/search/"
                + query
            )

            st.markdown(
                f"[Find Hospitals on Google Maps]({maps_url})"
            )

        else:

            st.warning(
                "Please enter your location."
            )


# ============================================================
# 16. FOOTER
# ============================================================

st.divider()

st.caption(
    "© 2026 KidneyCare AI | Educational and Research Application"
)


import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf

from PIL import Image
from huggingface_hub import hf_hub_download
from urllib.parse import quote_plus


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="KidneyCare AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# 2. CUSTOM CSS
# ==========================================================

st.markdown("""
<style>
.stApp {
    background-color: #F5F8FC;
    color: #172B4D;
}

[data-testid="stSidebar"] {
    background-color: #EAF2FA;
}

h1, h2, h3 {
    color: #173B65 !important;
}

p, label, span {
    color: #263B53;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #173B65;
}

.subtitle {
    font-size: 17px;
    color: #52677E;
}

.info-card {
    background-color: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #DCE6F0;
    margin-bottom: 15px;
}

.result-card {
    background-color: #E7F4EF;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #B8DDCE;
    margin-top: 15px;
}

.warning-card {
    background-color: #FFF5E5;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #F2D49C;
}

.stButton button {
    background-color: #176B87;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 22px;
}

.stButton button:hover {
    background-color: #12536A;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. MODEL CONFIGURATION
# ==========================================================

REPO_ID = "kanishka210107/kidneycare-models"

MODEL_FILES = [
    "CT_kidney_classification(1).h5",
    "CT_Kidney_Classification (2).h5",
    "CT_kidney_classification(3).h5"
]

CLASS_NAMES = ["Cyst", "Normal", "Stone", "Tumor"]

IMAGE_SIZE = (224, 224)


# ==========================================================
# 4. LOAD MODELS FROM HUGGING FACE
# ==========================================================

@st.cache_resource(show_spinner="Loading AI models. Please wait...")
def load_models():

    try:
        hf_token = st.secrets["HF_TOKEN"]

        loaded_models = []

        for filename in MODEL_FILES:

            model_path = hf_hub_download(
                repo_id=REPO_ID,
                filename=filename,
                token=hf_token
            )

            model = tf.keras.models.load_model(
                model_path,
                compile=False
            )

            loaded_models.append(model)

        return loaded_models, None

    except Exception as error:
        return None, str(error)


# ==========================================================
# 5. IMAGE PREPROCESSING
# ==========================================================

def preprocess_image(uploaded_file):

    image = Image.open(uploaded_file).convert("RGB")

    image = image.resize(IMAGE_SIZE)

    image_array = np.array(image, dtype=np.float32)

    image_array = image_array / 255.0

    image_array = np.expand_dims(image_array, axis=0)

    return image, image_array


# ==========================================================
# 6. PREDICTION FUNCTION
# ==========================================================

def get_prediction(model, image_array):

    prediction = model.predict(
        image_array,
        verbose=0
    )

    if isinstance(prediction, (list, tuple)):
        prediction = prediction[0]

    prediction = np.asarray(prediction)

    if prediction.ndim > 1:
        prediction = prediction[0]

    prediction = prediction.astype(np.float64).flatten()

    if len(prediction) != len(CLASS_NAMES):
        raise ValueError(
            "Model output does not contain 4 class values. "
            "Check the model's output layer and class order."
        )

    if not np.all(np.isfinite(prediction)):
        raise ValueError("Model returned invalid prediction values.")

    # Convert logits to probabilities if necessary.
    if (
        np.any(prediction < 0)
        or np.any(prediction > 1)
        or not np.isclose(np.sum(prediction), 1.0, atol=0.02)
    ):
        prediction = prediction - np.max(prediction)
        exp_values = np.exp(prediction)
        prediction = exp_values / np.sum(exp_values)

    predicted_index = int(np.argmax(prediction))

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(prediction[predicted_index]) * 100

    return predicted_class, confidence, prediction


# ==========================================================
# 7. HOSPITAL FINDER
# ==========================================================

def hospital_finder():

    st.subheader("🏥 Hospital Finder")

    city = st.text_input(
        "Enter your city or location",
        placeholder="Example: Nagercoil"
    )

    if st.button("Find Nearby Hospitals"):

        if city.strip():

            search_query = quote_plus(
                "Kidney hospital nephrology hospital in " + city
            )

            maps_url = (
                "https://www.google.com/maps/search/"
                + search_query
            )

            st.markdown(
                f"[Open nearby hospitals in Google Maps]({maps_url})"
            )

        else:
            st.warning("Please enter your location.")


# ==========================================================
# 8. SIDEBAR NAVIGATION
# ==========================================================

st.sidebar.title("🩺 KidneyCare AI")

st.sidebar.caption(
    "AI-Based Kidney CT Classification System"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Welcome",
        "Patient Details",
        "CT Image Analysis",
        "Model Comparison",
        "Assessment",
        "Care Guidance",
        "Hospital Finder"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "This application provides AI-based image classification "
    "for educational and research purposes."
)


# ==========================================================
# 9. SESSION STATE
# ==========================================================

if "patient" not in st.session_state:
    st.session_state.patient = {}

if "results" not in st.session_state:
    st.session_state.results = None

if "uploaded_image" not in st.session_state:
    st.session_state.uploaded_image = None


# ==========================================================
# 10. WELCOME PAGE
# ==========================================================

if page == "Welcome":

    st.markdown(
        '<div class="main-title">KidneyCare AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'AI-Powered Kidney CT Image Classification System'
        '</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.image(
        "https://images.unsplash.com/photo-1576091160399-112ba8d25d1d",
        use_container_width=True
    )

    st.markdown("## Welcome to KidneyCare AI")

    st.write(
        """
        KidneyCare AI is an AI-based application designed to
        classify kidney CT images using three trained deep
        learning models.
        """
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            '<div class="info-card">'
            '<h3>🧠 AI Classification</h3>'
            '<p>Four-class kidney CT image classification.</p>'
            '</div>',
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            '<div class="info-card">'
            '<h3>📊 Model Comparison</h3>'
            '<p>Compare predictions from three trained models.</p>'
            '</div>',
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            '<div class="info-card">'
            '<h3>🏥 Hospital Finder</h3>'
            '<p>Find hospitals using your location.</p>'
            '</div>',
            unsafe_allow_html=True
        )

    st.info(
        "Start with Patient Details, then upload a kidney CT image "
        "for AI classification."
    )


# ==========================================================
# 11. PATIENT DETAILS PAGE
# ==========================================================

elif page == "Patient Details":

    st.title("👤 Patient Details")

    st.write("Enter the patient information below.")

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

            email = st.text_input("Email Address")

        with col2:

            phone = st.text_input("Phone Number")

            city = st.text_input("City / Location")

            symptoms = st.text_area(
                "Symptoms",
                placeholder="Enter any symptoms..."
            )

            diabetes = st.selectbox(
                "Diabetes",
                ["Select", "Yes", "No"]
            )

            other_diseases = st.text_area(
                "Other Medical Conditions",
                placeholder="Enter if any..."
            )

        submitted = st.form_submit_button(
            "Save Patient Details"
        )

        if submitted:

            if not name.strip():
                st.error("Please enter the patient name.")

            elif gender == "Select":
                st.error("Please select gender.")

            else:

                st.session_state.patient = {
                    "Name": name,
                    "Age": age,
                    "Gender": gender,
                    "Email": email,
                    "Phone": phone,
                    "City": city,
                    "Symptoms": symptoms,
                    "Diabetes": diabetes,
                    "Other Conditions": other_diseases
                }

                st.success("Patient details saved successfully!")


# ==========================================================
# 12. CT IMAGE ANALYSIS PAGE
# ==========================================================

elif page == "CT Image Analysis":

    st.title("🖼️ Kidney CT Image Analysis")

    st.write(
        "Upload a kidney CT image in JPG, JPEG or PNG format."
    )

    uploaded_file = st.file_uploader(
        "Upload CT Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        try:

            original_image, image_array = preprocess_image(
                uploaded_file
            )

            st.image(
                original_image,
                caption="Uploaded Kidney CT Image",
                width=400
            )

            st.success("Image uploaded successfully.")

            if st.button("Analyze CT Image"):

                if not st.session_state.patient:
                    st.warning(
                        "Please save Patient Details before analysis."
                    )

                else:

                    with st.spinner(
                        "Loading models and analyzing image..."
                    ):

                        models, error = load_models()

                        if error:
                            st.error(
                                "Unable to load AI models. "
                                "Please check the Hugging Face repository "
                                "and Streamlit Secrets."
                            )

                            st.code(error)

                        else:

                            try:

                                all_results = []

                                for index, model in enumerate(models):

                                    predicted_class, confidence, probabilities = (
                                        get_prediction(
                                            model,
                                            image_array
                                        )
                                    )

                                    all_results.append({
                                        "Model": f"Model {index + 1}",
                                        "Prediction": predicted_class,
                                        "Confidence": round(confidence, 2),
                                        "Probabilities": probabilities
                                    })

                                st.session_state.results = all_results

                                st.session_state.uploaded_image = original_image

                                st.success(
                                    "CT image analysis completed!"
                                )

                                st.rerun()

                            except Exception as error:
                                st.error(
                                    "Prediction failed. "
                                    "Please check model compatibility."
                                )
                                st.exception(error)

        except Exception as error:
            st.error("Unable to process the uploaded image.")
            st.exception(error)


# ==========================================================
# 13. MODEL COMPARISON PAGE
# ==========================================================

elif page == "Model Comparison":

    st.title("📊 Three Model Comparison")

    results = st.session_state.results

    if results is None:

        st.info(
            "Please upload and analyze a CT image first."
        )

    else:

        st.write(
            "The following results are generated by the three trained models."
        )

        comparison_data = []

        for result in results:

            comparison_data.append({
                "Model": result["Model"],
                "Predicted Class": result["Prediction"],
                "Confidence (%)": result["Confidence"]
            })

        df = pd.DataFrame(comparison_data)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Individual Model Predictions")

        for result in results:

            with st.expander(result["Model"]):

                st.write(
                    "**Predicted Class:**",
                    result["Prediction"]
                )

                st.write(
                    "**Confidence:**",
                    f'{result["Confidence"]:.2f}%'
                )

                probability_df = pd.DataFrame({
                    "Class": CLASS_NAMES,
                    "Probability (%)": (
                        result["Probabilities"] * 100
                    ).round(2)
                })

                st.bar_chart(
                    probability_df.set_index("Class")
                )


# ==========================================================
# 14. FINAL ASSESSMENT - MAJORITY VOTING
# ==========================================================

elif page == "Assessment":

    st.title("📋 AI Assessment Result")

    results = st.session_state.results

    if results is None:

        st.info(
            "Please complete CT Image Analysis first."
        )

    else:

        predictions = [
            result["Prediction"] for result in results
        ]

        prediction_counts = {}

        for prediction in predictions:

            prediction_counts[prediction] = (
                prediction_counts.get(prediction, 0) + 1
            )

        highest_votes = max(prediction_counts.values())

        winning_classes = [
            class_name
            for class_name, count in prediction_counts.items()
            if count == highest_votes
        ]

        st.subheader("Individual Model Results")

        for result in results:

            st.write(
                f'**{result["Model"]}:** {result["Prediction"]} '
                f'({result["Confidence"]:.2f}%)'
            )

        st.divider()

        st.subheader("Majority Voting Result")

        if highest_votes >= 2:

            final_class = winning_classes[0]

            st.markdown(
                f"""
                <div class="result-card">
                    <h2>Final Classification: {final_class}</h2>
                    <h3>{highest_votes} out of 3 models agree</h3>
                    <p>Majority voting result based on model predictions.</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.warning(
                "No majority consensus. All three models predicted "
                "different classes. Please seek professional medical "
                "interpretation."
            )

        st.caption(
            "The displayed confidence is the model's prediction "
            "confidence, not a measure of clinical accuracy."
        )

        st.divider()

        st.subheader("Patient Information")

        if st.session_state.patient:

            st.dataframe(
                pd.DataFrame(
                    list(st.session_state.patient.items()),
                    columns=["Field", "Information"]
                ),
                use_container_width=True,
                hide_index=True
            )

        st.markdown(
            """
            <div class="warning-card">
            <b>Medical Information Notice</b><br>
            This AI result is only a research-based image classification.
            It is not a medical diagnosis. Consult a qualified doctor
            or radiologist for clinical interpretation.
            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================================
# 15. CARE GUIDANCE PAGE
# ==========================================================

elif page == "Care Guidance":

    st.title("💚 Kidney Care Guidance")

    st.write(
        "General kidney health information:"
    )

    st.markdown("""
    - Maintain adequate hydration as advised by your doctor.
    - Follow a balanced and healthy diet.
    - Monitor blood pressure regularly.
    - Manage diabetes with medical guidance.
    - Avoid taking medicines without medical advice.
    - Attend regular medical check-ups.
    - Consult a nephrologist for kidney-related concerns.
    """)

    st.warning(
        "Care guidance is general information. Treatment and diet "
        "must be decided by a qualified healthcare professional."
    )


# ==========================================================
# 16. HOSPITAL FINDER PAGE
# ==========================================================

elif page == "Hospital Finder":

    st.title("🏥 Healthcare & Hospital Finder")

    hospital_finder()


# ==========================================================
# 17. FOOTER
# ==========================================================

st.divider()

st.markdown(
    """
    <center>
    <p>© 2026 KidneyCare AI | AI-Based Kidney CT Classification</p>
    <p>For educational and research purposes only.</p>
    </center>
    """,
    unsafe_allow_html=True
)

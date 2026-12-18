
import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from huggingface_hub import hf_hub_download
from urllib.parse import quote_plus
import os
import json
import streamlit.components.v1 as components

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
# 2. CUSTOM PROFESSIONAL UI
# =====================================================

st.markdown("""
<style>
:root { color-scheme: light !important; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background-color: #F4F8FC !important;
    color: #172B4D !important;
}
[data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {
    background-color: #E4F0FA !important;
}
[data-testid="stSidebar"] * { color: #173B55 !important; }
.stApp p, .stApp span, .stApp label, .stApp li,
.stApp small, [data-testid="stMarkdownContainer"] {
    color: #20364D !important;
}
h1, h2, h3, h4, h5, h6 {
    color: #123B5D !important;
    font-weight: 800 !important;
}
.main-title {
    font-size: 42px; font-weight: 800;
    color: #123B5D !important; text-align: center;
}
.subtitle {
    font-size: 18px; color: #405B73 !important;
    text-align: center;
}
.section-title {
    color: #123B5D !important; font-size: 27px; font-weight: 700;
}
.info-card {
    background-color: #FFFFFF !important; color: #20364D !important;
    padding: 22px; border-radius: 15px;
    border: 1px solid #C8D8E6; margin-bottom: 15px;
}
.info-card * { color: #20364D !important; }
.small-heading { color: #07566B !important; font-size: 19px; font-weight: bold; }
.stButton > button, .stLinkButton > a,
[data-testid="stDownloadButton"] button,
[data-testid="stFormSubmitButton"] button {
    background-color: #087E8B !important; color: #FFFFFF !important;
    border: 1px solid #066875 !important; border-radius: 9px !important;
    min-height: 45px; font-weight: 700 !important; width: 100%;
}
.stButton > button *, .stLinkButton > a *,
[data-testid="stDownloadButton"] button * { color: #FFFFFF !important; }
.stButton > button:hover { background-color: #075A68 !important; color: #FFFFFF !important; }
.stApp input, .stApp textarea, .stApp [data-baseweb="input"] input,
.stApp [data-baseweb="textarea"] textarea {
    background-color: #FFFFFF !important; color: #172B4D !important;
    -webkit-text-fill-color: #172B4D !important; border: 1px solid #9CB3C8 !important;
}
.stApp input::placeholder, .stApp textarea::placeholder {
    color: #65798D !important; -webkit-text-fill-color: #65798D !important; opacity: 1 !important;
}
[data-baseweb="select"] > div, [data-baseweb="popover"], [data-baseweb="menu"] {
    background-color: #FFFFFF !important; color: #172B4D !important;
}
[data-baseweb="select"] * { color: #172B4D !important; }
[data-testid="stWidgetLabel"], [data-testid="stCaptionContainer"] { color: #40566D !important; }
div[data-testid="stMetric"] {
    background-color: #FFFFFF !important; padding: 15px;
    border-radius: 12px; border: 1px solid #C8D8E6;
}
div[data-testid="stMetric"] label, div[data-testid="stMetricValue"] { color: #173B55 !important; }
[data-testid="stFileUploader"], [data-testid="stCameraInput"] {
    background-color: #FFFFFF !important; color: #20364D !important;
    border: 1px solid #C8D8E6 !important; border-radius: 10px;
}
[data-testid="stExpander"] { background-color: #FFFFFF !important; border: 1px solid #C8D8E6 !important; border-radius: 10px; }
[data-testid="stAlert"] p, [data-testid="stAlert"] span { color: #20364D !important; }
.stApp a { color: #075F82 !important; font-weight: 700; }
hr { border-color: #C8D8E6 !important; }
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. CONSTANTS
# =====================================================

REPO_ID = "kanishka210107/kidneycare-models"

MODEL_FILES = {
    "Model 1": "CT_kidney_classification(1).h5",
    "Model 2": "CT_Kidney_Classification (2).h5",
    "Model 3": "CT_kidney_classification(3).h5"
}

CLASS_NAMES = [
    "Cyst",
    "Normal",
    "Stone",
    "Tumor"
]

# These are validation accuracies, NOT prediction confidence.
# Enter the actual validation accuracy of each model
# after checking your model evaluation results.

MODEL_VALIDATION_ACCURACY = {
    "Model 1": None,
    "Model 2": None,
    "Model 3": None
}


# =====================================================
# 4. SESSION STATE
# =====================================================

if "page" not in st.session_state:
    st.session_state.page = "Welcome"

if "patient" not in st.session_state:
    st.session_state.patient = {}

if "prediction" not in st.session_state:
    st.session_state.prediction = None


# =====================================================
# 5. LOAD THREE HUGGING FACE MODELS
# =====================================================

@st.cache_resource(show_spinner="Loading KidneyCare AI models...")
def load_models():

    models = {}

    token = os.getenv("HF_TOKEN")

    try:
        token = st.secrets.get("HF_TOKEN", token)
    except Exception:
        pass

    for model_name, filename in MODEL_FILES.items():

        model_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            token=token
        )

        models[model_name] = tf.keras.models.load_model(
            model_path,
            compile=False
        )

    return models


# =====================================================
# 6. IMAGE PREPROCESSING
# =====================================================

def preprocess_image(image, model):

    image = image.convert("RGB")

    input_shape = model.input_shape

    if isinstance(input_shape, list):
        input_shape = input_shape[0]

    height = input_shape[1] or 224
    width = input_shape[2] or 224

    image = image.resize((width, height))

    image_array = np.array(image).astype("float32")

    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# =====================================================
# 7. MODEL PREDICTION
# =====================================================

def predict_with_model(model, image):

    processed_image = preprocess_image(
        image,
        model
    )

    prediction = model.predict(
        processed_image,
        verbose=0
    )

    prediction = np.asarray(prediction)

    if prediction.ndim == 2:
        prediction = prediction[0]

    prediction = prediction.reshape(-1)

    if len(prediction) != 4:
        raise ValueError(
            "Model output must contain exactly 4 classes."
        )

    # Convert logits to probabilities if required.
    if (
        np.any(prediction < 0)
        or not np.isclose(np.sum(prediction), 1.0, atol=0.01)
    ):
        exp_values = np.exp(
            prediction - np.max(prediction)
        )
        prediction = exp_values / np.sum(exp_values)

    return prediction


# =====================================================
# 8. THREE MODEL COMPARISON
# =====================================================

def run_all_models(image):

    models = load_models()

    results = {}

    for model_name, model in models.items():

        probabilities = predict_with_model(
            model,
            image
        )

        predicted_index = int(
            np.argmax(probabilities)
        )

        results[model_name] = {
            "class": CLASS_NAMES[predicted_index],
            "confidence": float(
                probabilities[predicted_index] * 100
            ),
            "probabilities": probabilities
        }

    return results


# =====================================================
# 9. MAJORITY VOTING
# =====================================================

def majority_voting(results):

    votes = [
        result["class"]
        for result in results.values()
    ]

    vote_counts = pd.Series(
        votes
    ).value_counts()

    final_class = vote_counts.index[0]

    # If there is a tie, use the average probabilities.
    if len(vote_counts) > 1:

        max_votes = vote_counts.max()

        tied_classes = list(
            vote_counts[vote_counts == max_votes].index
        )

        if len(tied_classes) > 1:

            avg_probabilities = np.mean(
                [
                    result["probabilities"]
                    for result in results.values()
                ],
                axis=0
            )

            final_class = max(
                tied_classes,
                key=lambda name: avg_probabilities[
                    CLASS_NAMES.index(name)
                ]
            )

    return final_class, vote_counts


# =====================================================
# 10. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown(
    "# 🩺 KidneyCare AI"
)

st.sidebar.caption(
    "AI Powered Kidney CT Classification"
)

st.sidebar.divider()

pages = [
    "Welcome",
    "Patient Details",
    "AI Analysis",
    "Diet & Nutrition",
    "Hospital Finder"
]

for page in pages:

    if st.sidebar.button(
        page,
        key="nav_" + page
    ):
        st.session_state.page = page
        st.rerun()

st.sidebar.divider()

st.sidebar.info(
    "KidneyCare AI helps classify kidney CT images "
    "into four model-defined categories."
)


# =====================================================
# 11. PAGE 1 - WELCOME
# =====================================================

if st.session_state.page == "Welcome":

    st.markdown(
        '<div class="main-title">🩺 KidneyCare AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'AI Powered Kidney CT Image Classification System'
        '</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.image(
        "https://images.unsplash.com/photo-1576091160399-112ba8d25d1d"
        "?auto=format&fit=crop&w=1400&q=80",
        use_container_width=True
    )

    st.markdown(
        '<div class="section-title">'
        'Welcome to KidneyCare AI'
        '</div>',
        unsafe_allow_html=True
    )

    st.write("""
    KidneyCare AI is an intelligent medical imaging
    support system designed to analyze kidney CT images
    using three trained deep learning models.

    The system provides model-wise predictions and
    a combined classification result.
    """)

    st.markdown("### 🔬 Four Classification Categories")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(
            '<div class="info-card">🟢<br><b>Normal</b></div>',
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            '<div class="info-card">🟡<br><b>Stone</b></div>',
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            '<div class="info-card">🔵<br><b>Cyst</b></div>',
            unsafe_allow_html=True
        )

    with col4:
        st.markdown(
            '<div class="info-card">🔴<br><b>Tumor</b></div>',
            unsafe_allow_html=True
        )

    st.write("")

    if st.button("Get Started →"):

        st.session_state.page = "Patient Details"
        st.rerun()


# =====================================================
# 12. PAGE 2 - PATIENT DETAILS
# =====================================================

elif st.session_state.page == "Patient Details":

    st.markdown(
        '<div class="section-title">'
        '👤 Patient Registration'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter patient details before uploading the CT scan."
    )

    saved_patient = st.session_state.patient

    with st.form("patient_form"):

        col1, col2 = st.columns(2)

        with col1:

            name = st.text_input(
                "Patient Name",
                value=saved_patient.get("name", "")
            )

            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=saved_patient.get("age", 18)
            )

            gender = st.selectbox(
                "Gender",
                ["Select", "Female", "Male", "Other"],
                index=(
                    ["Select", "Female", "Male", "Other"].index(
                        saved_patient.get("gender", "Select")
                    )
                )
            )

        with col2:

            patient_id = st.text_input(
                "Patient ID",
                value=saved_patient.get("patient_id", "")
            )

            phone = st.text_input(
                "Phone Number",
                value=saved_patient.get("phone", "")
            )

            diabetes = st.selectbox(
                "Diabetes History",
                ["Select", "Yes", "No"],
                index=(
                    ["Select", "Yes", "No"].index(
                        saved_patient.get("diabetes", "Select")
                    )
                )
            )

        other_conditions = st.text_area(
            "Other Medical Conditions",
            value=saved_patient.get("conditions", "")
        )

        submitted = st.form_submit_button(
            "Save Patient Details"
        )

        if submitted:

            if not name.strip() or not patient_id.strip():
                st.error(
                    "Please enter patient name and patient ID."
                )

            elif gender == "Select" or diabetes == "Select":
                st.error(
                    "Please complete all required fields."
                )

            else:

                st.session_state.patient = {
                    "name": name,
                    "age": age,
                    "gender": gender,
                    "patient_id": patient_id,
                    "phone": phone,
                    "diabetes": diabetes,
                    "conditions": other_conditions
                }

                st.success(
                    "Patient details saved for this session!"
                )

    if st.session_state.patient:

        st.download_button(
            "Download Patient Profile",
            data=json.dumps(
                st.session_state.patient,
                indent=4
            ),
            file_name="patient_profile.json",
            mime="application/json"
        )

        st.caption(
            "Session details are retained while this Streamlit "
            "session remains active. Download the profile for "
            "your own copy."
        )

    st.divider()

    if st.button("Next: AI Analysis →"):

        if not st.session_state.patient:
            st.warning(
                "Please save patient details first."
            )
        else:
            st.session_state.page = "AI Analysis"
            st.rerun()


# =====================================================
# 13. PAGE 3 - CT SCAN AND AI ANALYSIS
# =====================================================

elif st.session_state.page == "AI Analysis":

    st.markdown(
        '<div class="section-title">'
        '🔬 Kidney CT Scan Analysis'
        '</div>',
        unsafe_allow_html=True
    )

    if not st.session_state.patient:

        st.warning(
            "Please complete patient registration first."
        )

        if st.button("Go to Patient Details"):
            st.session_state.page = "Patient Details"
            st.rerun()

    else:

        patient = st.session_state.patient

        st.markdown(
            '<div class="info-card">'
            f'<b>Patient:</b> {patient["name"]}<br>'
            f'<b>Patient ID:</b> {patient["patient_id"]}<br>'
            f'<b>Age:</b> {patient["age"]}'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown("### Upload CT Scan Image")

        uploaded_file = st.file_uploader(
            "Choose Kidney CT Image",
            type=["jpg", "jpeg", "png"],
            key="ct_upload"
        )

        st.markdown("### 📷 Live Camera")

        camera_image = st.camera_input(
            "Capture CT Image",
            key="ct_camera"
        )

        image_source = (
            uploaded_file
            if uploaded_file is not None
            else camera_image
        )

        if image_source is not None:

            image = Image.open(
                image_source
            ).convert("RGB")

            st.image(
                image,
                caption="Selected Kidney CT Image",
                use_container_width=True
            )

            if st.button(
                "🚀 Run AI Analysis",
                key="run_analysis"
            ):

                try:

                    with st.spinner(
                        "Analyzing CT scan with three AI models..."
                    ):

                        results = run_all_models(image)

                        final_class, vote_counts = majority_voting(
                            results
                        )

                        st.session_state.prediction = {
                            "results": results,
                            "final_class": final_class,
                            "votes": vote_counts.to_dict()
                        }

                    st.success(
                        "AI analysis completed successfully!"
                    )

                except Exception as error:

                    st.error(
                        f"Model analysis failed: {error}"
                    )

        # Display results

        if st.session_state.prediction is not None:

            prediction_data = st.session_state.prediction

            results = prediction_data["results"]

            final_class = prediction_data["final_class"]

            st.divider()

            st.markdown("### 📊 Three Model Comparison")

            comparison_data = []

            for model_name, result in results.items():

                comparison_data.append({
                    "Model": model_name,
                    "Prediction": result["class"],
                    "Confidence (%)": round(
                        result["confidence"], 2
                    )
                })

            comparison_df = pd.DataFrame(
                comparison_data
            )

            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True
            )

            st.markdown("### Model Confidence Comparison")

            chart_data = pd.DataFrame({
                "Model": list(results.keys()),
                "Confidence": [
                    result["confidence"]
                    for result in results.values()
                ]
            })

            st.bar_chart(
                chart_data.set_index("Model")
            )

            st.caption(
                "Confidence is not the same as validation accuracy. "
                "The chart compares prediction confidence."
            )

            st.markdown("### 🏆 Validation Accuracy Comparison")

            accuracy_rows = []

            for model_name, accuracy in (
                MODEL_VALIDATION_ACCURACY.items()
            ):

                accuracy_rows.append({
                    "Model": model_name,
                    "Validation Accuracy": (
                        f"{accuracy:.2f}%"
                        if accuracy is not None
                        else "Not provided"
                    )
                })

            st.dataframe(
                pd.DataFrame(accuracy_rows),
                use_container_width=True,
                hide_index=True
            )

            available_accuracies = {
                name: value
                for name, value in (
                    MODEL_VALIDATION_ACCURACY.items()
                )
                if value is not None
            }

            if available_accuracies:

                best_model = max(
                    available_accuracies,
                    key=available_accuracies.get
                )

                st.success(
                    f"Highest validation accuracy: {best_model} "
                    f"({available_accuracies[best_model]:.2f}%)"
                )

            else:

                st.info(
                    "Enter your actual validation accuracy values "
                    "in MODEL_VALIDATION_ACCURACY at the top of app.py "
                    "to identify the most accurate model."
                )

            st.divider()

            st.markdown("### 🗳️ Majority Voting Result")

            vote_df = pd.DataFrame(
                [
                    {
                        "Class": class_name,
                        "Votes": count
                    }
                    for class_name, count in (
                        prediction_data["votes"].items()
                    )
                ]
            )

            st.dataframe(
                vote_df,
                use_container_width=True,
                hide_index=True
            )

            st.markdown(
                f"""
                <div class="info-card">
                    <h2 style="color:#087E8B;text-align:center;">
                        Final Classification
                    </h2>
                    <h1 style="text-align:center;">
                        {final_class}
                    </h1>
                    <p style="text-align:center;">
                        Combined result from three AI models
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.warning(
                "This is an AI classification result, not a medical "
                "diagnosis. A qualified radiologist or doctor must "
                "review the CT scan."
            )

            if st.button("Next: Diet & Nutrition →"):

                st.session_state.page = "Diet & Nutrition"
                st.rerun()


# =====================================================
# 14. PAGE 4 - DIET AND NUTRITION
# =====================================================

elif st.session_state.page == "Diet & Nutrition":

    st.markdown(
        '<div class="section-title">'
        '🥗 Kidney Diet & Nutrition Guidance'
        '</div>',
        unsafe_allow_html=True
    )

    if st.session_state.prediction is None:

        st.warning(
            "Complete AI analysis before viewing the "
            "classification-based food guidance."
        )

    else:

        final_class = (
            st.session_state.prediction["final_class"]
        )

        st.markdown(
            f"""
            <div class="info-card">
                <h3>AI Classification: {final_class}</h3>
                <p>General nutritional information based on
                the model's classification.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        # STONE

        if final_class == "Stone":

            st.markdown("### 🟡 Kidney Stone - Food Guidance")

            st.markdown("""
            **General healthy choices:**

            - Drink sufficient water throughout the day.
            - Include fruits such as apples and pears.
            - Include vegetables such as cabbage and cauliflower.
            - Maintain normal dietary calcium through suitable foods.
            - Reduce excess salt in meals.
            - Avoid excessive intake of processed foods.

            **Foods to discuss with your doctor:**

            - Spinach and other high-oxalate foods.
            - Excessive animal protein.
            - High-sodium packaged foods.
            """)

            st.info(
                "Diet depends on the stone type. Calcium oxalate, "
                "uric acid and other stones require different dietary "
                "approaches. Do not eliminate calcium without "
                "medical advice."
            )

        # CYST

        elif final_class == "Cyst":

            st.markdown("### 🔵 Kidney Cyst - Food Guidance")

            st.markdown("""
            **General kidney-friendly choices:**

            - Fresh fruits in suitable portions.
            - Fresh vegetables.
            - Balanced meals with appropriate protein.
            - Limit excess salt.
            - Drink water according to medical advice.
            - Avoid excessive processed and packaged foods.
            """)

            st.info(
                "A simple kidney cyst does not usually require a "
                "special diet. Diet depends on kidney function, "
                "cyst type and associated medical conditions."
            )

        # TUMOR

        elif final_class == "Tumor":

            st.markdown("### 🔴 Kidney Tumor - Food Guidance")

            st.markdown("""
            **General supportive nutrition:**

            - Include a balanced variety of fruits.
            - Include suitable vegetables.
            - Choose appropriate protein sources.
            - Eat regular balanced meals.
            - Maintain adequate hydration as advised.
            - Limit excess salt and highly processed foods.
            """)

            st.warning(
                "Food cannot treat or remove a kidney tumor. "
                "A urologist or oncologist must evaluate the scan "
                "and recommend an appropriate treatment plan."
            )

        # NORMAL

        elif final_class == "Normal":

            st.markdown("### 🟢 Normal - Healthy Kidney Habits")

            st.markdown("""
            **Recommended healthy habits:**

            - Drink sufficient water.
            - Eat fresh fruits and vegetables.
            - Include balanced protein sources.
            - Limit excess salt.
            - Reduce sugary drinks.
            - Maintain a healthy lifestyle.
            """)

        st.divider()

        st.caption(
            "Nutrition information is general education, not an "
            "individualized medical diet. Patients with diabetes, "
            "chronic kidney disease or abnormal kidney function "
            "may need different food and fluid recommendations."
        )

        if st.button("Next: Hospital Finder →"):

            st.session_state.page = "Hospital Finder"
            st.rerun()


# =====================================================
# 15. PAGE 5 - HOSPITAL FINDER
# =====================================================

elif st.session_state.page == "Hospital Finder":

    st.markdown(
        '<div class="section-title">'
        '🏥 Nearby Hospital Finder'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter your city, area or PIN code to find nearby hospitals."
    )

    location = st.text_input(
        "Enter Your Location",
        placeholder="Example: Nagercoil, Tamil Nadu"
    )

    if st.button("🔍 Find Nearby Hospitals"):

        if location.strip():

            search_query = quote_plus(
                "hospitals near " + location.strip()
            )

            maps_url = (
                "https://www.google.com/maps/search/"
                + search_query
            )

            st.session_state.hospital_url = maps_url

            st.success(
                "Hospital search is ready!"
            )

        else:

            st.warning(
                "Please enter your location."
            )

    if st.session_state.get("hospital_url"):

        st.markdown(
            "### 📍 Hospitals Near Your Location"
        )

        st.link_button(
            "Open Nearby Hospitals in Google Maps",
            st.session_state.hospital_url,
            use_container_width=True
        )

        components.iframe(
            st.session_state.hospital_url,
            height=450,
            scrolling=True
        )

    st.caption(
        "Hospital results are provided by Google Maps. "
        "Please verify hospital services and availability."
    )

    st.divider()

    if st.button("← Back to Welcome Page"):

        st.session_state.page = "Welcome"
        st.rerun()


# =====================================================
# 16. FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;color:#526D82;">
        <b>KidneyCare AI</b><br>
        AI Powered Kidney CT Classification System<br>
        Developed using Python, TensorFlow and Streamlit
        <br><br>
        © 2026 KidneyCare AI
    </div>
    """,
    unsafe_allow_html=True
)

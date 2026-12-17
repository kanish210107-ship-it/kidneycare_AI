
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from huggingface_hub import hf_hub_download
from urllib.parse import quote

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="KidneyCare AI",
    page_icon="🩺",
    layout="wide"
)

# =====================================================
# MODEL CONFIGURATION
# =====================================================

# Check your exact Hugging Face repository ID
REPO_ID = "kanish210107/kidneycare-models"

MODEL_FILES = [
    "CT_kidney_classification(1).h5",
    "CT_Kidney_Classification (2).h5",
    "CT_kidney_classification(3).h5"
]

# IMPORTANT:
# This order must match the class-index order used during training.
CLASS_NAMES = ["Cyst", "Normal", "Stone", "Tumor"]

IMAGE_SIZE = (224, 224)


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #F5F8FC;
    color: #26374A;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
}

[data-testid="stSidebar"] {
    background-color: #EAF1F8;
}

.hero {
    background: linear-gradient(120deg, #DDEBF7, #DDF3F0);
    padding: 40px 25px;
    border-radius: 20px;
    text-align: center;
    margin-bottom: 25px;
}

.hero h1 {
    color: #173B5B;
    font-size: 42px;
}

.hero p {
    color: #456078;
    font-size: 17px;
}

.card {
    background: white;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #DCE5EF;
    margin-bottom: 15px;
}

.card h3 {
    color: #087F83;
}

.stButton button {
    background-color: #087F83;
    color: white;
    border-radius: 9px;
    border: none;
    font-weight: 600;
}

.stTextInput input,
.stTextArea textarea,
.stNumberInput input {
    background-color: white !important;
    color: #26374A !important;
}

.footer {
    text-align: center;
    color: #718096;
    padding: 25px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# SESSION STATE
# =====================================================

if "page" not in st.session_state:
    st.session_state.page = "Welcome"

if "patient" not in st.session_state:
    st.session_state.patient = {}

if "scan_image" not in st.session_state:
    st.session_state.scan_image = None

if "scan_filename" not in st.session_state:
    st.session_state.scan_filename = None

if "model_results" not in st.session_state:
    st.session_state.model_results = None

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "model_votes" not in st.session_state:
    st.session_state.model_votes = None


# =====================================================
# NAVIGATION
# =====================================================

pages = [
    "Welcome",
    "Patient Details",
    "CT Scan Upload",
    "Model Analysis",
    "Assessment",
    "Care Guidance",
    "Hospital Finder"
]


def navigate(page):
    st.session_state.page = page
    st.rerun()


# =====================================================
# LOAD MODELS
# =====================================================

@st.cache_resource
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


# =====================================================
# PREDICTION FUNCTION
# =====================================================

def predict_models(image):

    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # Must match the preprocessing used during training.
    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    models = load_models()

    results = []

    for index, model in enumerate(models):

        output = model.predict(
            image_array,
            verbose=0
        )

        output = np.asarray(output).reshape(-1)

        if len(output) != len(CLASS_NAMES):
            raise ValueError(
                f"Model {index + 1} returned {len(output)} outputs. "
                f"Expected {len(CLASS_NAMES)}."
            )

        predicted_index = int(np.argmax(output))

        results.append({
            "model": f"Model {index + 1}",
            "condition": CLASS_NAMES[predicted_index],
            "raw_score": float(output[predicted_index])
        })

    votes = [
        result["condition"]
        for result in results
    ]

    counts = {
        name: votes.count(name)
        for name in CLASS_NAMES
    }

    maximum_votes = max(counts.values())

    # Do not force a winner when all three models disagree.
    winners = [
        name for name, count in counts.items()
        if count == maximum_votes
    ]

    final_result = (
        winners[0] if len(winners) == 1 else "No consensus"
    )

    return results, final_result, counts


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("## 🩺 KidneyCare AI")

    st.caption("Your Kidney Health Companion")

    st.divider()

    for item in pages:

        if st.button(
            item,
            key="nav_" + item,
            use_container_width=True
        ):
            navigate(item)

    st.divider()

    if st.session_state.patient:
        st.success(
            "Patient: " +
            st.session_state.patient.get("name", "")
        )

    st.caption("Sethu Institute of Technology")
    st.caption("Department of AI & DS")


page = st.session_state.page


# =====================================================
# 1. WELCOME PAGE
# =====================================================

if page == "Welcome":

    st.markdown("""
    <div class="hero">
        <h1>🩺 KidneyCare AI</h1>
        <p>Smart Kidney Health Support Platform</p>
        <p>AI-powered CT classification and kidney health awareness</p>
    </div>
    """, unsafe_allow_html=True)

    st.title("Welcome to KidneyCare AI")

    st.write("""
    Explore kidney health awareness and use our AI-assisted
    platform to classify kidney CT images.
    """)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="card">
            <h3>🪨 Kidney Stones</h3>
            <p>Learn about kidney stones and their impact.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="card">
            <h3>🫧 Kidney Cysts</h3>
            <p>Understand kidney cysts and their assessment.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="card">
            <h3>🔬 Kidney Tumors</h3>
            <p>Learn why kidney masses need medical evaluation.</p>
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "This is an educational prototype, not a medical diagnosis."
    )

    if st.button("Get Started →", use_container_width=True):
        navigate("Patient Details")


# =====================================================
# 2. PATIENT DETAILS
# =====================================================

elif page == "Patient Details":

    st.title("Patient Details")

    st.write("Enter your basic information.")

    old = st.session_state.patient

    with st.form("patient_form"):

        c1, c2 = st.columns(2)

        with c1:

            name = st.text_input(
                "Full Name",
                value=old.get("name", "")
            )

            age = st.number_input(
                "Age",
                1,
                120,
                int(old.get("age", 20))
            )

            gender = st.selectbox(
                "Gender",
                ["Select", "Female", "Male", "Other"]
            )

        with c2:

            email = st.text_input(
                "Email Address",
                value=old.get("email", "")
            )

            phone = st.text_input(
                "Phone Number",
                value=old.get("phone", "")
            )

            city = st.text_input(
                "City / PIN Code",
                value=old.get("city", "")
            )

        symptoms = st.text_area(
            "Current Symptoms",
            value=old.get("symptoms", "")
        )

        submitted = st.form_submit_button(
            "Save & Continue →",
            use_container_width=True
        )

    if submitted:

        if (
            not name.strip()
            or gender == "Select"
            or not city.strip()
        ):

            st.error(
                "Please enter name, gender and city."
            )

        else:

            st.session_state.patient = {
                "name": name,
                "age": age,
                "gender": gender,
                "email": email,
                "phone": phone,
                "city": city,
                "symptoms": symptoms
            }

            st.success("Patient details saved.")

            navigate("CT Scan Upload")


# =====================================================
# 3. CT SCAN UPLOAD
# =====================================================

elif page == "CT Scan Upload":

    st.title("Upload Kidney CT Scan")

    st.write(
        "Upload your CT image to proceed with classification."
    )

    uploaded = st.file_uploader(
        "Choose CT image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded:

        image = Image.open(uploaded).convert("RGB")

        # Clear old predictions when a new image is uploaded.
        if uploaded.name != st.session_state.scan_filename:

            st.session_state.model_results = None
            st.session_state.prediction = None
            st.session_state.model_votes = None

        st.session_state.scan_image = image
        st.session_state.scan_filename = uploaded.name

        left, center, right = st.columns([1, 2, 1])

        with center:

            st.image(
                image,
                caption="Uploaded CT Image",
                use_container_width=True
            )

        st.success("Image uploaded successfully.")

        if st.button("Continue to Model Analysis →"):
            navigate("Model Analysis")


# =====================================================
# 4. MODEL ANALYSIS
# =====================================================

elif page == "Model Analysis":

    st.title("AI Model Analysis")

    st.write(
        "Three trained classification models analyze the uploaded image."
    )

    if st.session_state.scan_image is None:

        st.warning("Please upload a CT image first.")

        if st.button("Go to CT Upload"):
            navigate("CT Scan Upload")

    else:

        left, center, right = st.columns([1, 2, 1])

        with center:

            st.image(
                st.session_state.scan_image,
                caption="Uploaded CT Image",
                use_container_width=True
            )

        if st.button(
            "Run All 3 Models",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Loading models and analyzing CT image..."
                ):

                    results, final_result, counts = predict_models(
                        st.session_state.scan_image
                    )

                st.session_state.model_results = results
                st.session_state.prediction = final_result
                st.session_state.model_votes = counts

                st.success(
                    "All three models completed successfully!"
                )

            except Exception as e:

                st.error("Model prediction failed.")

                st.exception(e)

        if st.session_state.model_results:

            st.divider()

            st.subheader("Three Model Comparison")

            cols = st.columns(3)

            for i, result in enumerate(
                st.session_state.model_results
            ):

                with cols[i]:

                    st.markdown(
                        f"""
                        <div class="card">
                            <h3>{result['model']}</h3>
                            <h2>{result['condition']}</h2>
                            <p>Top raw output: {result['raw_score']:.4f}</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            st.divider()

            st.subheader("Final Classification Result")

            if st.session_state.prediction == "No consensus":

                st.warning(
                    "The three models disagree. No majority result is available."
                )

            else:

                st.success(
                    "Majority-vote result: "
                    + st.session_state.prediction
                )

            st.subheader("Model Voting Details")

            for condition, votes in (
                st.session_state.model_votes.items()
            ):

                if votes > 0:

                    st.write(
                        f"**{condition}:** {votes} model(s)"
                    )

            st.caption(
                "Raw output scores are not verified accuracy or "
                "calibrated probabilities. The model result is not "
                "a medical diagnosis."
            )

            if st.button("Continue to Assessment →"):
                navigate("Assessment")


# =====================================================
# 5. ASSESSMENT
# =====================================================

elif page == "Assessment":

    st.title("Kidney Scan Assessment")

    if not st.session_state.prediction:

        st.warning(
            "Please complete the model analysis first."
        )

        if st.button("Go to Model Analysis"):
            navigate("Model Analysis")

    else:

        result = st.session_state.prediction

        if result == "No consensus":

            st.warning(
                "The models did not reach a majority agreement."
            )

        else:

            st.success(
                f"Classification Result: {result}"
            )

        st.markdown("""
        <div class="card">
            <h3>Assessment Details</h3>
            <p><b>Lesion Size:</b> Not available</p>
            <p><b>Kidney Side:</b> Not available</p>
            <p><b>Clinical Stage:</b> Not available</p>
        </div>
        """, unsafe_allow_html=True)

        st.info(
            "The current classification models cannot determine lesion "
            "size, kidney side or clinical stage."
        )

        if st.button("Continue to Care Guidance →"):
            navigate("Care Guidance")


# =====================================================
# 6. CARE GUIDANCE
# =====================================================

elif page == "Care Guidance":

    st.title("Kidney Health & Care Guidance")

    result = st.session_state.prediction

    st.write(
        "Educational information based on the classifier output: "
        + str(result or "Not available")
    )

    guidance = {

        "Stone": [
            "Stone treatment depends on its size, location and symptoms.",
            "A doctor may recommend observation, medicines or a procedure.",
            "Discuss suitable fluid intake and dietary changes with a clinician."
        ],

        "Cyst": [
            "Many simple kidney cysts are benign.",
            "Complex cysts may need further imaging and specialist assessment.",
            "Treatment decisions depend on clinical evaluation."
        ],

        "Tumor": [
            "A kidney mass is not automatically cancer.",
            "Further imaging and specialist evaluation are important.",
            "Treatment depends on the confirmed diagnosis and clinical stage."
        ],

        "Normal": [
            "A Normal model output does not rule out every kidney condition.",
            "Discuss persistent symptoms or abnormal test results with a clinician."
        ]
    }

    for tip in guidance.get(result, [
        "The models did not reach agreement. Consult a specialist for assessment."
    ]):

        st.markdown("- " + tip)

    st.markdown("""
    <div class="card">
        <h3>Healthy Kidney Habits</h3>
        <ul>
            <li>Follow a balanced diet.</li>
            <li>Manage blood pressure and diabetes.</li>
            <li>Discuss suitable fluid intake with your doctor.</li>
            <li>Avoid self-medication.</li>
            <li>Attend regular medical check-ups.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    st.warning(
        "Treatment decisions such as tablets or surgery must be made "
        "by a qualified doctor after proper evaluation."
    )

    if st.button("Find Hospitals →"):
        navigate("Hospital Finder")


# =====================================================
# 7. HOSPITAL FINDER
# =====================================================

elif page == "Hospital Finder":

    st.title("Find Nearby Hospitals")

    default_city = st.session_state.patient.get(
        "city",
        ""
    )

    city = st.text_input(
        "Enter City / Area / PIN Code",
        value=default_city
    )

    specialty = st.selectbox(
        "Choose Specialist",
        [
            "Nephrologist",
            "Urologist",
            "Kidney Hospital",
            "Multi-speciality Hospital"
        ]
    )

    if st.button("Search Hospitals"):

        if city.strip():

            url = (
                "https://www.google.com/maps/search/?api=1&query="
                + quote(specialty + " near " + city)
            )

            st.markdown(
                f"[📍 Open Hospital Search]({url})"
            )

        else:

            st.error("Please enter a city.")

    st.info(
        "Hospital availability, quality and affordability should "
        "be verified directly with each hospital."
    )


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    <b>KidneyCare AI</b><br>
    Sethu Institute of Technology<br>
    Department of Artificial Intelligence & Data Science<br>
    Educational Prototype
</div>
""", unsafe_allow_html=True)

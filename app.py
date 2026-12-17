
import streamlit as st
from PIL import Image
from urllib.parse import quote

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="KidneyCare AI",
    page_icon="🩺",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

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
    padding: 45px 25px;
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


# ---------------- SESSION STATE ----------------

pages = [
    "Welcome",
    "Patient Details",
    "CT Scan Upload",
    "Model Analysis",
    "Assessment",
    "Care Guidance",
    "Hospital Finder"
]

if "page" not in st.session_state:
    st.session_state.page = "Welcome"

if "patient" not in st.session_state:
    st.session_state.patient = {}

if "scan_image" not in st.session_state:
    st.session_state.scan_image = None

if "scan_filename" not in st.session_state:
    st.session_state.scan_filename = None


def navigate(page):
    st.session_state.page = page
    st.rerun()


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("## 🩺 KidneyCare AI")
    st.caption("Your Kidney Health Companion")

    st.divider()

    for page in pages:

        if st.button(
            page,
            key="nav_" + page,
            use_container_width=True
        ):
            navigate(page)

    st.divider()

    st.caption("Sethu Institute of Technology")
    st.caption("Department of AI & DS")


page = st.session_state.page


# ==================================================
# 1. WELCOME PAGE
# ==================================================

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


# ==================================================
# 2. PATIENT DETAILS
# ==================================================

elif page == "Patient Details":

    st.title("Patient Details")
    st.write("Enter your basic information.")

    with st.form("patient_form"):

        c1, c2 = st.columns(2)

        with c1:

            name = st.text_input("Full Name")
            age = st.number_input("Age", 1, 120, 20)

            gender = st.selectbox(
                "Gender",
                ["Select", "Female", "Male", "Other"]
            )

        with c2:

            email = st.text_input("Email Address")
            phone = st.text_input("Phone Number")
            city = st.text_input("City / PIN Code")

        symptoms = st.text_area("Current Symptoms")

        submitted = st.form_submit_button(
            "Save & Continue →",
            use_container_width=True
        )

    if submitted:

        if not name.strip() or gender == "Select" or not city.strip():

            st.error("Please enter name, gender and city.")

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


# ==================================================
# 3. CT SCAN UPLOAD
# ==================================================

elif page == "CT Scan Upload":

    st.title("Upload Kidney CT Scan")

    st.write(
        "Upload your CT image to proceed with the classification workflow."
    )

    uploaded = st.file_uploader(
        "Choose CT image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded:

        image = Image.open(uploaded).convert("RGB")

        st.session_state.scan_image = image
        st.session_state.scan_filename = uploaded.name

        st.image(
            image,
            caption="Uploaded CT Image",
            width=450
        )

        st.success("Image uploaded successfully.")

        if st.button("Continue to Model Analysis →"):
            navigate("Model Analysis")


# ==================================================
# 4. MODEL ANALYSIS
# ==================================================

elif page == "Model Analysis":

    st.title("AI Model Analysis")

    st.write(
        "Three trained classification models will be integrated here."
    )

    if st.session_state.scan_image is None:

        st.warning("Please upload a CT image first.")

        if st.button("Go to CT Upload"):
            navigate("CT Scan Upload")

    else:

        st.image(
            st.session_state.scan_image,
            width=350
        )

        st.markdown("### Model Comparison")

        c1, c2, c3 = st.columns(3)

        for i, col in enumerate([c1, c2, c3], 1):

            with col:

                st.markdown(f"""
                <div class="card">
                    <h3>Model {i}</h3>
                    <p>Waiting for model integration</p>
                </div>
                """, unsafe_allow_html=True)

        st.info(
            "Actual predictions will appear after connecting the trained models."
        )

        if st.button("Continue to Assessment →"):
            navigate("Assessment")


# ==================================================
# 5. ASSESSMENT
# ==================================================

elif page == "Assessment":

    st.title("Kidney Scan Assessment")

    st.markdown("""
    <div class="card">
        <h3>Assessment Details</h3>
        <p><b>Predicted Condition:</b> Awaiting model integration</p>
        <p><b>Lesion Size:</b> Not available</p>
        <p><b>Kidney Side:</b> Not available</p>
        <p><b>Clinical Stage:</b> Not available</p>
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "The current classification models cannot determine lesion size, "
        "kidney side or clinical stage."
    )

    if st.button("Continue to Care Guidance →"):
        navigate("Care Guidance")


# ==================================================
# 6. CARE GUIDANCE
# ==================================================

elif page == "Care Guidance":

    st.title("Kidney Health & Care Guidance")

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


# ==================================================
# 7. HOSPITAL FINDER
# ==================================================

elif page == "Hospital Finder":

    st.title("Find Nearby Hospitals")

    default_city = st.session_state.patient.get("city", "")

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


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    <b>KidneyCare AI</b><br>
    Sethu Institute of Technology<br>
    Department of Artificial Intelligence & Data Science<br>
    Educational Prototype
</div>
""", unsafe_allow_html=True)

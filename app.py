
# =========================================================
# KIDNEYCARE AI - COMPLETE WEBSITE
# PART 1: SETUP, DATABASE, TRANSLATION AND DESIGN
# =========================================================

import streamlit as st
import sqlite3
import json
import os
import io
import uuid
import urllib.parse
import smtplib
import secrets
import hashlib

import numpy as np
import pandas as pd

from PIL import Image
from datetime import datetime, date, timedelta
from collections import Counter
from email.message import EmailMessage


# =========================================================
# OPTIONAL LIBRARIES
# =========================================================

try:
    import tensorflow as tf
    from huggingface_hub import hf_hub_download
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle
    )
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

try:
    import qrcode
    QR_AVAILABLE = True
except ImportError:
    QR_AVAILABLE = False


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="KidneyCare AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# PROJECT CONFIGURATION
# =========================================================

APP_NAME = "KidneyCare AI"

DB_NAME = "kidneycare.db"

IMAGE_SIZE = (224, 224)

CLASS_NAMES = [
    "Cyst",
    "Normal",
    "Stone",
    "Tumor"
]

HF_REPO_ID = "kanishka210107/kidneycare-models"

MODEL_FILES = [
    "CT_kidney_classification(1).h5",
    "CT_Kidney_Classification (2).h5",
    "CT_kidney_classification(3).h5"
]

PAGES = [
    "Welcome",
    "Awareness Video",
    "Patient Login & Profile",
    "CT Scan Analysis",
    "Education Studio",
    "Patient History",
    "Hospital Directory",
    "AI Assistant",
    "Medical Report"
]


# =========================================================
# LANGUAGE TRANSLATION
# =========================================================

TRANSLATIONS = {

    "English": {

        "welcome": "Welcome to KidneyCare AI",

        "tagline": "Your Kidney Health, Our Priority",

        "subtitle": (
            "Understand your kidney health with "
            "AI-assisted information."
        ),

        "awareness": "Awareness Video",

        "login": "Patient Login & Profile",

        "analysis": "CT Scan Analysis",

        "education": "Education Studio",

        "history": "Patient History",

        "hospitals": "Hospital Directory",

        "assistant": "AI Assistant",

        "report": "Medical Report",

        "name": "Full Name",

        "email": "Email Address",

        "age": "Age",

        "gender": "Gender",

        "location": "Location",

        "symptoms": "Current Symptoms",

        "save": "Save Profile",

        "upload": "Upload CT Scan",

        "analyze": "Analyze Scan",

        "download": "Download Report",

        "search": "Search",

        "get_started": "Get Started",

        "logout": "Logout",

        "language": "Choose Language",

        "disclaimer": (
            "This platform is for educational support "
            "and does not provide a confirmed medical diagnosis."
        )
    },


    "Tamil": {

        "welcome": "KidneyCare AI-க்கு வரவேற்கிறோம்",

        "tagline": "உங்கள் சிறுநீரக ஆரோக்கியம் எங்கள் முன்னுரிமை",

        "subtitle": (
            "AI உதவியுடன் சிறுநீரக ஆரோக்கியத்தைப் "
            "புரிந்துகொள்ளுங்கள்."
        ),

        "awareness": "விழிப்புணர்வு வீடியோ",

        "login": "நோயாளர் உள்நுழைவு மற்றும் விவரம்",

        "analysis": "CT Scan ஆய்வு",

        "education": "கல்வி மையம்",

        "history": "மருத்துவ வரலாறு",

        "hospitals": "மருத்துவமனை பட்டியல்",

        "assistant": "AI உதவியாளர்",

        "report": "மருத்துவ அறிக்கை",

        "name": "முழுப் பெயர்",

        "email": "மின்னஞ்சல் முகவரி",

        "age": "வயது",

        "gender": "பாலினம்",

        "location": "இருப்பிடம்",

        "symptoms": "தற்போதைய அறிகுறிகள்",

        "save": "விவரங்களைச் சேமி",

        "upload": "CT Scan பதிவேற்று",

        "analyze": "Scan ஆய்வு செய்",

        "download": "அறிக்கையைப் பதிவிறக்கு",

        "search": "தேடு",

        "get_started": "தொடங்கலாம்",

        "logout": "வெளியேறு",

        "language": "மொழியைத் தேர்ந்தெடுக்கவும்",

        "disclaimer": (
            "இது கல்வி மற்றும் தகவல் உதவிக்கான தளம் மட்டுமே. "
            "உறுதிப்படுத்தப்பட்ட மருத்துவ நோயறிதல் அல்ல."
        )
    }
}


# =========================================================
# SESSION STATE
# =========================================================

DEFAULTS = {

    "page": "Welcome",

    "language": "English",

    "logged_in": False,

    "patient": {},

    "patient_id": None,

    "otp_sent": False,

    "otp_email": "",

    "otp_hash": "",

    "otp_expiry": None,

    "scan_image": None,

    "scan_bytes": None,

    "scan_name": "",

    "model_results": [],

    "final_prediction": "",

    "prediction_saved": False,

    "report_id": None,

    "chat_history": [],

    "last_report": None
}


for key, value in DEFAULTS.items():

    if key not in st.session_state:

        st.session_state[key] = value


# =========================================================
# TRANSLATION FUNCTION
# =========================================================

def tr(key):

    language = st.session_state.language

    return TRANSLATIONS.get(
        language,
        TRANSLATIONS["English"]
    ).get(
        key,
        TRANSLATIONS["English"].get(key, key)
    )


# =========================================================
# CUSTOM CSS - PROFESSIONAL UI
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #f4f8fc;
    color: #263747;
}

.main .block-container {
    max-width: 1250px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

/* HEADINGS */

h1, h2, h3, h4 {
    color: #087f83 !important;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background-color: #ffffff;
    border-right: 1px solid #e2e8f0;
}

[data-testid="stSidebar"] * {
    color: #263747 !important;
}

/* BUTTONS */

.stButton button,
.stDownloadButton button {
    background-color: #087f83;
    color: #ffffff !important;
    border-radius: 9px;
    border: none;
    min-height: 42px;
}

.stButton button p,
.stDownloadButton button p {
    color: #ffffff !important;
}

.stButton button:hover {
    background-color: #06676a;
}

/* INPUTS */

.stTextInput input,
.stNumberInput input,
.stTextArea textarea,
.stDateInput input {
    background-color: #ffffff !important;
    color: #263747 !important;
    border: 1px solid #cbd5e1 !important;
}

/* FILE UPLOADER */

[data-testid="stFileUploader"],
[data-testid="stFileUploaderDropzone"] {
    background-color: #ffffff !important;
    color: #263747 !important;
    border: 1px dashed #087f83 !important;
    border-radius: 12px;
}

[data-testid="stFileUploader"] * {
    color: #263747 !important;
    opacity: 1 !important;
}

[data-testid="stFileUploader"] button {
    background-color: #087f83 !important;
    color: #ffffff !important;
}

/* HERO */

.kc-hero {
    background: linear-gradient(
        120deg,
        #dff7f3,
        #eef5ff
    );
    border: 1px solid #d5ecea;
    border-radius: 22px;
    padding: 38px;
    margin-bottom: 22px;
}

/* CARDS */

.kc-card {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 15px;
}

/* FOOTER */

.kc-footer {
    text-align: center;
    color: #64748b;
    padding: 22px;
    border-top: 1px solid #e2e8f0;
}

/* METRICS */

[data-testid="stMetricValue"] {
    color: #087f83 !important;
}

/* EXPANDER */

[data-testid="stExpander"] {
    background-color: #ffffff;
    border-radius: 10px;
}

/* ALERTS */

[data-testid="stAlert"] {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# DATABASE CONNECTION
# =========================================================

def get_connection():

    return sqlite3.connect(
        DB_NAME,
        check_same_thread=False
    )


# =========================================================
# DATABASE TABLE CREATION
# =========================================================

def initialize_database():

    conn = get_connection()

    # Patient profiles

    conn.execute("""
        CREATE TABLE IF NOT EXISTS patients (

            patient_id TEXT PRIMARY KEY,

            name TEXT,

            email TEXT UNIQUE,

            profile_json TEXT,

            created_at TEXT,

            updated_at TEXT

        )
    """)

    # Medical history

    conn.execute("""
        CREATE TABLE IF NOT EXISTS medical_history (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            patient_id TEXT,

            record_type TEXT,

            record_value TEXT,

            record_date TEXT,

            notes TEXT

        )
    """)

    # Scan history

    conn.execute("""
        CREATE TABLE IF NOT EXISTS scan_history (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            patient_id TEXT,

            scan_name TEXT,

            prediction TEXT,

            model_results TEXT,

            created_at TEXT

        )
    """)

    # OTP verification records

    conn.execute("""
        CREATE TABLE IF NOT EXISTS verification_logs (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            email TEXT,

            verified_at TEXT

        )
    """)

    conn.commit()

    conn.close()


initialize_database()


# =========================================================
# PATIENT ID GENERATION
# =========================================================

def generate_patient_id():

    unique_part = uuid.uuid4().hex[:5].upper()

    today = datetime.now().strftime("%Y%m%d")

    return f"KC-{today}-{unique_part}"


# =========================================================
# GET PATIENT PROFILE
# =========================================================

def get_patient_profile(email):

    conn = get_connection()

    row = conn.execute("""
        SELECT profile_json
        FROM patients
        WHERE email = ?
    """, (email.lower().strip(),)).fetchone()

    conn.close()

    if row:

        return json.loads(row[0])

    return {}


# =========================================================
# SAVE PATIENT PROFILE
# =========================================================

def save_patient_profile(profile):

    conn = get_connection()

    now = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    conn.execute("""
        INSERT INTO patients (
            patient_id,
            name,
            email,
            profile_json,
            created_at,
            updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?)

        ON CONFLICT(patient_id) DO UPDATE SET

            name = excluded.name,

            email = excluded.email,

            profile_json = excluded.profile_json,

            updated_at = excluded.updated_at
    """, (
        profile["patient_id"],
        profile["name"],
        profile["email"].lower().strip(),
        json.dumps(profile, ensure_ascii=False),
        now,
        now
    ))

    conn.commit()

    conn.close()


# =========================================================
# SAVE MEDICAL HISTORY
# =========================================================

def save_medical_history(
    patient_id,
    record_type,
    record_value,
    record_date,
    notes
):

    conn = get_connection()

    conn.execute("""
        INSERT INTO medical_history (
            patient_id,
            record_type,
            record_value,
            record_date,
            notes
        )
        VALUES (?, ?, ?, ?, ?)
    """, (
        patient_id,
        record_type,
        record_value,
        str(record_date),
        notes
    ))

    conn.commit()

    conn.close()


# =========================================================
# GET MEDICAL HISTORY
# =========================================================

def get_medical_history(patient_id):

    conn = get_connection()

    rows = conn.execute("""
        SELECT
            id,
            record_type,
            record_value,
            record_date,
            notes

        FROM medical_history

        WHERE patient_id = ?

        ORDER BY record_date DESC
    """, (patient_id,)).fetchall()

    conn.close()

    return rows


# =========================================================
# SAVE SCAN HISTORY
# =========================================================

def save_scan_history(
    patient_id,
    scan_name,
    prediction,
    model_results
):

    conn = get_connection()

    now = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    cursor = conn.execute("""
        INSERT INTO scan_history (
            patient_id,
            scan_name,
            prediction,
            model_results,
            created_at
        )
        VALUES (?, ?, ?, ?, ?)
    """, (
        patient_id,
        scan_name,
        prediction,
        json.dumps(model_results),
        now
    ))

    record_id = cursor.lastrowid

    conn.commit()

    conn.close()

    return record_id


# =========================================================
# GET SCAN HISTORY
# =========================================================

def get_scan_history(patient_id):

    conn = get_connection()

    rows = conn.execute("""
        SELECT
            id,
            scan_name,
            prediction,
            model_results,
            created_at

        FROM scan_history

        WHERE patient_id = ?

        ORDER BY id DESC
    """, (patient_id,)).fetchall()

    conn.close()

    return rows


# =========================================================
# FOOTER
# =========================================================

def show_footer():

    st.divider()

    st.markdown("""
    <div class="kc-footer">

        <b>KidneyCare AI</b><br>

        AI-Assisted Kidney Health Education Platform<br>

        For educational support only.
        Not a replacement for professional medical care.

    </div>
    """, unsafe_allow_html=True)


# =========================================================
# END OF PART 1
# =========================================================

# ==========================================================
# PART 2 - PATIENT LOGIN, GOOGLE SIGN-IN, EMAIL OTP & PROFILE
# ==========================================================

import streamlit as st
import secrets
import hashlib
import smtplib
import json
import sqlite3
from datetime import datetime, timedelta
from email.message import EmailMessage


# ----------------------------------------------------------
# SECRET CONFIGURATION
# ----------------------------------------------------------

def get_secret(section, key, default=None):
    try:
        return st.secrets[section][key]
    except Exception:
        return default


def get_smtp_settings():
    return {
        "host": get_secret("SMTP", "host"),
        "port": int(get_secret("SMTP", "port", 587)),
        "username": get_secret("SMTP", "username"),
        "password": get_secret("SMTP", "password"),
        "sender": get_secret("SMTP", "sender")
    }


# ----------------------------------------------------------
# EMAIL OTP FUNCTIONS
# ----------------------------------------------------------

def send_email_otp(email):

    settings = get_smtp_settings()

    required = [
        settings["host"],
        settings["username"],
        settings["password"],
        settings["sender"]
    ]

    if not all(required):
        st.error(
            "Email service is not configured. "
            "Configure SMTP details in secrets.toml."
        )
        return False

    otp = str(secrets.randbelow(900000) + 100000)

    otp_hash = hashlib.sha256(
        otp.encode()
    ).hexdigest()

    message = EmailMessage()
    message["Subject"] = "KidneyCare AI - Email Verification"
    message["From"] = settings["sender"]
    message["To"] = email

    message.set_content(
        f"""
Hello,

Your KidneyCare AI verification OTP is:

{otp}

This OTP is valid for 10 minutes.

Do not share this OTP with anyone.

Regards,
KidneyCare AI Team
"""
    )

    try:
        with smtplib.SMTP(
            settings["host"],
            settings["port"]
        ) as server:

            server.starttls()

            server.login(
                settings["username"],
                settings["password"]
            )

            server.send_message(message)

        st.session_state.otp_hash = otp_hash
        st.session_state.otp_email = email
        st.session_state.otp_expiry = (
            datetime.now() + timedelta(minutes=10)
        )
        st.session_state.otp_verified = False

        return True

    except Exception as error:
        st.error(f"Unable to send OTP: {error}")
        return False


def verify_email_otp(email, entered_otp):

    saved_email = st.session_state.get("otp_email")
    saved_hash = st.session_state.get("otp_hash")
    expiry = st.session_state.get("otp_expiry")

    if not saved_hash or not expiry:
        st.error("Please request an OTP first.")
        return False

    if email.lower().strip() != str(saved_email).lower().strip():
        st.error("Email does not match the OTP request.")
        return False

    if datetime.now() > expiry:
        st.error("OTP expired. Please request a new OTP.")
        return False

    entered_hash = hashlib.sha256(
        entered_otp.strip().encode()
    ).hexdigest()

    if secrets.compare_digest(saved_hash, entered_hash):

        st.session_state.otp_verified = True

        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT INTO verification_logs (email, verified_at)
            VALUES (?, ?)
            """,
            (
                email.lower().strip(),
                datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            )
        )

        conn.commit()
        conn.close()

        st.session_state.otp_hash = None

        st.success("Email verified successfully!")
        return True

    st.error("Incorrect OTP. Please try again.")
    return False


# ----------------------------------------------------------
# GOOGLE SIGN-IN
# ----------------------------------------------------------

def google_sign_in_available():

    required = [
        get_secret("auth", "client_id"),
        get_secret("auth", "client_secret"),
        get_secret("auth", "cookie_secret"),
        get_secret("auth", "redirect_uri")
    ]

    return (
        hasattr(st, "login")
        and hasattr(st, "user")
        and all(required)
    )


def handle_google_login():

    if not google_sign_in_available():
        st.warning(
            "Google Sign-In is not configured. "
            "Configure Google OAuth credentials first."
        )
        return

    try:
        user = st.user

        if user.is_logged_in:

            email = str(user.get("email", "")).lower().strip()
            name = str(user.get("name", "")).strip()

            if not email:
                st.error("Google account email was not received.")
                return

            profile = get_patient_profile(email)

            if profile:
                st.session_state.patient_id = profile["patient_id"]
                st.session_state.patient = profile
                st.session_state.logged_in = True
                st.session_state.auth_method = "google"
            else:
                st.session_state.google_email = email
                st.session_state.google_name = name
                st.session_state.auth_method = "google"

    except Exception as error:
        st.error(f"Google login error: {error}")


# ----------------------------------------------------------
# PATIENT PROFILE DATABASE
# ----------------------------------------------------------

def get_patient_profile(email):

    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM patients
        WHERE email = ?
        """,
        (email.lower().strip(),)
    )

    row = cursor.fetchone()
    conn.close()

    if row:
        profile = dict(row)

        try:
            extra_data = json.loads(
                profile.get("profile_json") or "{}"
            )
            profile.update(extra_data)
        except Exception:
            pass

        return profile

    return None


def save_patient_profile(profile):

    email = profile["email"].lower().strip()

    existing = get_patient_profile(email)

    if existing:
        patient_id = existing["patient_id"]
    else:
        patient_id = generate_patient_id()

    profile["patient_id"] = patient_id

    extra_profile = {
        key: value
        for key, value in profile.items()
        if key not in ["patient_id", "name", "email"]
    }

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO patients
        (patient_id, name, email, profile_json, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)

        ON CONFLICT(email) DO UPDATE SET
            name = excluded.name,
            profile_json = excluded.profile_json,
            updated_at = excluded.updated_at
        """,
        (
            patient_id,
            profile["name"],
            email,
            json.dumps(extra_profile),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
    )

    conn.commit()
    conn.close()

    return patient_id


# ----------------------------------------------------------
# PATIENT LOGIN AND REGISTRATION PAGE
# ----------------------------------------------------------

def render_patient_login_page():

    st.title("👤 Patient Login & Registration")

    st.write(
        "Create your patient profile or log in "
        "to access your KidneyCare AI dashboard."
    )

    st.info(
        "KidneyCare AI is an educational and screening-support "
        "application. It does not replace a doctor's diagnosis."
    )

    # GOOGLE SIGN-IN

    st.subheader("Continue with Google")

    if google_sign_in_available():

        if st.button(
            "🔐 Sign in with Google",
            use_container_width=True
        ):
            st.login("google")

        handle_google_login()

    else:
        st.caption(
            "Google Sign-In requires OAuth configuration."
        )

    # GOOGLE PROFILE

    google_email = st.session_state.get("google_email")
    google_name = st.session_state.get("google_name")

    if google_email and not st.session_state.logged_in:

        st.success(
            f"Google account verified: {google_email}"
        )

    st.divider()

    # EMAIL OTP

    st.subheader("Email Verification")

    email = st.text_input(
        "Enter your email address",
        value=google_email or "",
        key="login_email"
    )

    col1, col2 = st.columns(2)

    with col1:

        if st.button("Send OTP", use_container_width=True):

            if "@" not in email or "." not in email:
                st.error("Enter a valid email address.")
            else:
                if send_email_otp(email):
                    st.success("OTP sent to your email.")

    with col2:

        if st.button("Resend OTP", use_container_width=True):

            if "@" not in email or "." not in email:
                st.error("Enter a valid email address.")
            else:
                if send_email_otp(email):
                    st.success("New OTP sent.")

    otp = st.text_input(
        "Enter 6-digit OTP",
        max_chars=6,
        key="entered_otp"
    )

    if st.button("Verify Email", use_container_width=True):

        if verify_email_otp(email, otp):

            st.session_state.verified_email = email.lower().strip()

            existing = get_patient_profile(email)

            if existing:

                st.session_state.patient_id = existing["patient_id"]
                st.session_state.patient = existing
                st.session_state.logged_in = True

                st.success("Login successful!")
                st.rerun()

            else:
                st.session_state.show_profile_form = True

                st.success(
                    "Email verified. Complete your profile below."
                )

    st.divider()

    # PROFILE REGISTRATION

    show_form = (
        st.session_state.get("show_profile_form", False)
        or bool(google_email)
    )

    if show_form:

        st.subheader("Complete Patient Profile")

        verified_email = (
            st.session_state.get("verified_email")
            or google_email
        )

        if not verified_email:
            st.warning("Verify your email before registration.")
            return

        with st.form("patient_profile_form"):

            st.markdown("### Personal Information")

            name = st.text_input(
                "Full Name",
                value=google_name or ""
            )

            dob = st.date_input(
                "Date of Birth",
                value=None,
                min_value=datetime(1920, 1, 1).date(),
                max_value=datetime.now().date()
            )

            gender = st.selectbox(
                "Gender",
                [
                    "Select",
                    "Female",
                    "Male",
                    "Other",
                    "Prefer not to say"
                ]
            )

            blood_group = st.selectbox(
                "Blood Group",
                [
                    "Not Known", "A+", "A-", "B+", "B-",
                    "O+", "O-", "AB+", "AB-"
                ]
            )

            mobile = st.text_input("Mobile Number")

            occupation = st.text_input("Occupation")

            marital_status = st.selectbox(
                "Marital Status",
                ["Not specified", "Single", "Married", "Other"]
            )

            preferred_language = st.selectbox(
                "Preferred Language",
                ["English", "Tamil"]
            )

            st.markdown("### Address Details")

            address = st.text_area("Full Address")
            city = st.text_input("City")
            state = st.text_input("State")
            pincode = st.text_input("PIN Code")
            country = st.text_input("Country", value="India")

            st.markdown("### Medical Background")

            diabetes = st.selectbox(
                "Diabetes",
                ["No", "Yes", "Not Known"]
            )

            blood_pressure = st.selectbox(
                "High Blood Pressure",
                ["No", "Yes", "Not Known"]
            )

            heart_disease = st.selectbox(
                "Heart Disease",
                ["No", "Yes", "Not Known"]
            )

            thyroid = st.selectbox(
                "Thyroid Condition",
                ["No", "Yes", "Not Known"]
            )

            previous_kidney_disease = st.selectbox(
                "Previous Kidney Disease",
                ["No", "Yes", "Not Known"]
            )

            previous_surgery = st.text_area(
                "Previous Surgeries"
            )

            family_history = st.text_area(
                "Family Medical History"
            )

            medications = st.text_area(
                "Current Medications"
            )

            allergies = st.text_area(
                "Known Allergies"
            )

            other_conditions = st.text_area(
                "Other Medical Conditions"
            )

            st.markdown("### Current Health Information")

            symptoms = st.multiselect(
                "Symptoms (if any)",
                [
                    "Swelling",
                    "Fatigue",
                    "Changes in urination",
                    "Back or side discomfort",
                    "Nausea",
                    "Loss of appetite",
                    "Blood in urine",
                    "No symptoms",
                    "Other"
                ]
            )

            symptom_duration = st.text_input(
                "Symptom Duration"
            )

            emergency_contact = st.text_input(
                "Emergency Contact Number"
            )

            doctor_name = st.text_input(
                "Regular Doctor Name (optional)"
            )

            consent = st.checkbox(
                "I consent to storing the information "
                "I provide in this application."
            )

            submitted = st.form_submit_button(
                "Save Patient Profile",
                use_container_width=True
            )

            if submitted:

                if not name.strip():
                    st.error("Please enter your full name.")

                elif gender == "Select":
                    st.error("Please select your gender.")

                elif not consent:
                    st.error("Please provide consent.")

                else:

                    age = (
                        datetime.now().year - dob.year
                        - (
                            (datetime.now().month, datetime.now().day)
                            < (dob.month, dob.day)
                        )
                    )

                    profile = {
                        "name": name.strip(),
                        "email": verified_email.lower().strip(),
                        "age": age,
                        "date_of_birth": str(dob),
                        "gender": gender,
                        "blood_group": blood_group,
                        "mobile": mobile,
                        "occupation": occupation,
                        "marital_status": marital_status,
                        "preferred_language": preferred_language,
                        "address": address,
                        "city": city,
                        "state": state,
                        "pincode": pincode,
                        "country": country,
                        "diabetes": diabetes,
                        "blood_pressure": blood_pressure,
                        "heart_disease": heart_disease,
                        "thyroid": thyroid,
                        "previous_kidney_disease": previous_kidney_disease,
                        "previous_surgery": previous_surgery,
                        "family_history": family_history,
                        "medications": medications,
                        "allergies": allergies,
                        "other_conditions": other_conditions,
                        "symptoms": symptoms,
                        "symptom_duration": symptom_duration,
                        "emergency_contact": emergency_contact,
                        "doctor_name": doctor_name
                    }

                    patient_id = save_patient_profile(profile)

                    st.session_state.patient_id = patient_id
                    st.session_state.patient = profile
                    st.session_state.logged_in = True
                    st.session_state.show_profile_form = False

                    st.success("Patient profile saved successfully!")
                    st.balloons()
                    st.rerun()


# ----------------------------------------------------------
# PATIENT PROFILE DISPLAY
# ----------------------------------------------------------

def render_patient_profile():

    if not st.session_state.get("logged_in", False):
        st.warning("Please log in to view your profile.")
        return

    patient = st.session_state.get("patient", {})

    st.title("👤 My Patient Profile")

    st.write(
        f"**Patient ID:** {st.session_state.patient_id}"
    )

    st.write(f"**Name:** {patient.get('name', '')}")
    st.write(f"**Email:** {patient.get('email', '')}")
    st.write(f"**Age:** {patient.get('age', '')}")
    st.write(f"**Gender:** {patient.get('gender', '')}")
    st.write(f"**Blood Group:** {patient.get('blood_group', '')}")

    st.write(
        f"**Location:** {patient.get('city', '')}, "
        f"{patient.get('state', '')}"
    )

    st.divider()

    st.subheader("Medical Background")

    st.write(f"Diabetes: {patient.get('diabetes', 'Not provided')}")
    st.write(
        f"Blood Pressure: "
        f"{patient.get('blood_pressure', 'Not provided')}"
    )
    st.write(
        f"Previous Kidney Disease: "
        f"{patient.get('previous_kidney_disease', 'Not provided')}"
    )
    st.write(
        f"Medications: {patient.get('medications', 'Not provided')}"
    )
    st.write(
        f"Allergies: {patient.get('allergies', 'Not provided')}"
    )

    st.caption(
        "This profile is for record keeping. "
        "It does not provide a medical diagnosis."
    )


# ----------------------------------------------------------
# LOGOUT
# ----------------------------------------------------------

def patient_logout():

    st.session_state.logged_in = False
    st.session_state.patient = None
    st.session_state.patient_id = None
    st.session_state.results = None
    st.session_state.final_prediction = None

    try:
        if (
            hasattr(st, "user")
            and st.user.is_logged_in
            and hasattr(st, "logout")
        ):
            st.logout()
    except Exception:
        pass

    st.rerun()


# ===================== END OF PART 2 ======================

# ==========================================================
# PART 3 - WELCOME PAGE & AWARENESS VIDEO
# ==========================================================

import streamlit as st


# ----------------------------------------------------------
# LANGUAGE HELPER
# ----------------------------------------------------------

def get_current_language():

    return st.session_state.get("language", "English")


def welcome_text(english, tamil):

    if get_current_language() == "Tamil":
        return tamil

    return english


# ----------------------------------------------------------
# WELCOME HERO SECTION
# ----------------------------------------------------------

def render_welcome_page():

    st.markdown(
        """
        <style>
        .welcome-hero {
            background: linear-gradient(135deg, #123B5D, #167D9A);
            padding: 45px 30px;
            border-radius: 20px;
            color: white;
            text-align: center;
            margin-bottom: 25px;
        }

        .welcome-hero h1 {
            color: white;
            font-size: 42px;
            margin-bottom: 12px;
        }

        .welcome-hero p {
            color: #E8F6FA;
            font-size: 18px;
        }

        .welcome-card {
            background: #F0F7FA;
            border-left: 5px solid #1686A0;
            padding: 20px;
            border-radius: 12px;
            margin-bottom: 15px;
            color: #173B50;
        }

        .welcome-card h3 {
            color: #123B5D;
        }

        .welcome-step {
            background: #EAF5F8;
            border-radius: 12px;
            padding: 18px;
            text-align: center;
            min-height: 145px;
            color: #173B50;
        }

        .welcome-step h3 {
            color: #12627C;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="welcome-hero">
            <h1>🩺 KidneyCare AI</h1>
            <p>Your Kidney Health Awareness and
            AI-Assisted Learning Platform</p>
            <p>Understand. Learn. Stay Aware.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        f"### {welcome_text('Welcome to KidneyCare AI', 'KidneyCare AI-க்கு வரவேற்கிறோம்')}"
    )

    st.write(
        welcome_text(
            """
            KidneyCare AI is an educational platform designed
            to support kidney health awareness through medical
            information, CT scan model demonstrations,
            patient record management and healthcare resources.
            """,
            """
            KidneyCare AI என்பது சிறுநீரக ஆரோக்கியம் பற்றிய
            விழிப்புணர்வை வழங்கும் கல்வி தளமாகும்.
            இதில் மருத்துவ தகவல்கள், CT scan model demonstration,
            நோயாளர் பதிவுகள் மற்றும் மருத்துவமனை தகவல்கள் உள்ளன.
            """
        )
    )

    st.divider()

    # ------------------------------------------------------
    # PROJECT STORY
    # ------------------------------------------------------

    st.subheader(
        welcome_text(
            "Why KidneyCare AI?",
            "ஏன் KidneyCare AI?"
        )
    )

    st.write(
        welcome_text(
            """
            Imagine an elderly patient experiencing health
            discomfort and visiting a doctor for consultation.
            The doctor recommends a CT scan as part of the
            medical evaluation.

            After receiving the scan report, the patient finds
            the technical medical terms difficult to understand.

            This situation highlights the importance of
            accessible health education and understandable
            medical information.

            KidneyCare AI was designed to organize educational
            resources, patient records and experimental
            AI-assisted scan classification outputs in one place.
            """,
            """
            ஒரு வயதான நபருக்கு உடல்நலக் குறைவு ஏற்படுகிறது.
            அவர் மருத்துவரை அணுகுகிறார். மருத்துவர் மருத்துவ
            பரிசோதனையின் ஒரு பகுதியாக CT scan பரிந்துரைக்கிறார்.

            Scan report கிடைத்த பிறகு அதில் உள்ள மருத்துவ
            சொற்களைப் புரிந்துகொள்வது அவருக்குக் கடினமாகிறது.

            இதுபோன்ற சூழ்நிலையில் எளிதாகப் புரிந்துகொள்ளக்கூடிய
            மருத்துவ விழிப்புணர்வு மற்றும் தகவல்கள் தேவை.

            இந்த நோக்கத்திற்காகவே KidneyCare AI உருவாக்கப்பட்டது.
            இது நோயாளர் பதிவுகள், கல்வி தகவல்கள் மற்றும்
            பரிசோதனை AI model outputs ஆகியவற்றை ஒரே இடத்தில்
            ஒழுங்குபடுத்த உதவுகிறது.
            """
        )
    )

    st.info(
        welcome_text(
            "The application does not diagnose diseases. "
            "All scan outputs must be reviewed by a qualified doctor.",
            "இந்த application நோயை உறுதி செய்து கண்டறியாது. "
            "Scan முடிவுகளை தகுதியான மருத்துவர் பரிசீலிக்க வேண்டும்."
        )
    )

    st.divider()

    # ------------------------------------------------------
    # AWARENESS VIDEO SECTION
    # ------------------------------------------------------

    st.subheader(
        welcome_text(
            "🎬 Kidney Health Awareness Video",
            "🎬 சிறுநீரக ஆரோக்கிய விழிப்புணர்வு வீடியோ"
        )
    )

    st.write(
        welcome_text(
            "Watch an awareness video to understand the importance "
            "of kidney health and medical consultation.",
            "சிறுநீரக ஆரோக்கியத்தின் முக்கியத்துவத்தையும் "
            "மருத்துவ ஆலோசனையின் அவசியத்தையும் தெரிந்துகொள்ளுங்கள்."
        )
    )

    video_option = st.radio(
        "Choose video source",
        [
            "Upload Video",
            "Video URL"
        ],
        horizontal=True,
        key="awareness_video_option"
    )

    if video_option == "Upload Video":

        uploaded_video = st.file_uploader(
            "Upload Awareness Video",
            type=["mp4", "mov", "avi", "webm"],
            key="awareness_video_upload"
        )

        if uploaded_video is not None:

            st.video(uploaded_video)

            st.success(
                "Awareness video loaded successfully."
            )

    else:

        video_url = st.text_input(
            "Paste video URL",
            placeholder="Enter a direct video URL or supported YouTube link",
            key="awareness_video_url"
        )

        if video_url:

            if (
                video_url.startswith("https://")
                or video_url.startswith("http://")
            ):

                try:
                    st.video(video_url)
                except Exception:
                    st.warning(
                        "This video link could not be displayed. "
                        "Try a direct MP4 link or supported YouTube URL."
                    )

            else:
                st.error("Please enter a valid HTTP or HTTPS URL.")

    st.caption(
        "Note: Uploaded videos are displayed during the current "
        "session. They are not permanently saved by this code."
    )

    st.divider()

    # ------------------------------------------------------
    # HOW KIDNEYCARE AI WORKS
    # ------------------------------------------------------

    st.subheader(
        welcome_text(
            "How KidneyCare AI Works",
            "KidneyCare AI எப்படி செயல்படுகிறது?"
        )
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            <div class="welcome-step">
                <h3>👤 Patient Profile</h3>
                <p>Maintain patient details and health records.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")

        st.markdown(
            """
            <div class="welcome-step">
                <h3>🧠 AI Model Analysis</h3>
                <p>Compare experimental CT scan classification outputs.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            """
            <div class="welcome-step">
                <h3>📚 Education Studio</h3>
                <p>Learn about kidney health through educational resources.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")

        st.markdown(
            """
            <div class="welcome-step">
                <h3>🏥 Hospital Directory</h3>
                <p>Explore healthcare facilities and medical resources.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    # ------------------------------------------------------
    # PLATFORM FEATURES
    # ------------------------------------------------------

    st.subheader(
        welcome_text(
            "Explore Our Platform",
            "எங்கள் தளத்தின் அம்சங்கள்"
        )
    )

    feature_data = [
        (
            "👤 Patient Management",
            "Maintain patient profiles and medical records."
        ),
        (
            "🩻 CT Scan Analysis",
            "View experimental outputs from three classification models."
        ),
        (
            "📖 Health Education",
            "Explore kidney health awareness and nutrition education."
        ),
        (
            "🏥 Hospital Directory",
            "Find hospitals and healthcare resources."
        ),
        (
            "🤖 AI Assistant",
            "Explore a health education assistant."
        ),
        (
            "📄 Medical Reports",
            "Organize and download application reports."
        )
    ]

    for i in range(0, len(feature_data), 2):

        col1, col2 = st.columns(2)

        for col, feature in zip(
            [col1, col2],
            feature_data[i:i+2]
        ):

            with col:

                st.markdown(
                    f"""
                    <div class="welcome-card">
                        <h3>{feature[0]}</h3>
                        <p>{feature[1]}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    st.divider()

    # ------------------------------------------------------
    # IMPORTANT MEDICAL DISCLAIMER
    # ------------------------------------------------------

    st.subheader("⚕️ Medical Disclaimer")

    st.warning(
        """
        KidneyCare AI is an educational and experimental
        AI-assisted platform.

        It cannot diagnose kidney diseases, replace medical
        imaging interpretation or recommend individual treatment.

        Symptoms alone cannot confirm a kidney condition.
        Always consult a qualified healthcare professional
        for medical decisions.
        """
    )

    st.markdown(
        """
        <div style="text-align:center; padding:20px;">
            <h3 style="color:#167D9A;">
                KidneyCare AI
            </h3>
            <p>Understand Your Health. Stay Informed.</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ===================== END OF PART 3 ======================

# ==========================================================
# PART 4 - CT SCAN UPLOAD & THREE MODEL ANALYSIS
# ==========================================================

import streamlit as st
import numpy as np
import pandas as pd
import json
import os
import tempfile

from PIL import Image


# ----------------------------------------------------------
# MODEL LOADING
# ----------------------------------------------------------

@st.cache_resource(show_spinner="Loading KidneyCare AI models...")
def load_kidney_models():

    try:
        import tensorflow as tf
        from huggingface_hub import hf_hub_download

        token = get_secret("HF_TOKEN")

        loaded_models = {}

        for index, filename in enumerate(MODEL_FILES):

            model_path = hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=filename,
                token=token
            )

            model = tf.keras.models.load_model(
                model_path,
                compile=False
            )

            loaded_models[f"Model {index + 1}"] = model

        return loaded_models, None

    except Exception as error:

        return None, str(error)


# ----------------------------------------------------------
# IMAGE PREPROCESSING
# ----------------------------------------------------------

def preprocess_ct_image(image):

    image = image.convert("RGB")

    image = image.resize(IMAGE_SIZE)

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ----------------------------------------------------------
# SINGLE MODEL PREDICTION
# ----------------------------------------------------------

def predict_with_model(model, image_array):

    prediction = model.predict(
        image_array,
        verbose=0
    )

    if isinstance(prediction, dict):
        prediction = list(prediction.values())[0]

    if isinstance(prediction, (list, tuple)):
        prediction = prediction[0]

    prediction = np.asarray(prediction)

    prediction = np.squeeze(prediction)

    if prediction.ndim != 1:
        raise ValueError(
            "Unexpected model output shape. "
            "Expected one classification output."
        )

    if len(prediction) != len(CLASS_NAMES):
        raise ValueError(
            f"Model returned {len(prediction)} outputs, "
            f"but {len(CLASS_NAMES)} classes are configured. "
            "Check the model's training class order and output."
        )

    if not np.all(np.isfinite(prediction)):
        raise ValueError("Model returned invalid numerical values.")

    predicted_index = int(np.argmax(prediction))

    predicted_class = CLASS_NAMES[predicted_index]

    scores = {
        CLASS_NAMES[i]: float(prediction[i])
        for i in range(len(CLASS_NAMES))
    }

    return predicted_class, scores


# ----------------------------------------------------------
# THREE MODEL COMPARISON
# ----------------------------------------------------------

def analyze_with_three_models(image):

    models, error = load_kidney_models()

    if error:
        raise RuntimeError(error)

    if not models:
        raise RuntimeError("Models could not be loaded.")

    image_array = preprocess_ct_image(image)

    results = {}

    for model_name, model in models.items():

        predicted_class, scores = predict_with_model(
            model,
            image_array
        )

        results[model_name] = {
            "prediction": predicted_class,
            "scores": scores
        }

    return results


# ----------------------------------------------------------
# MAJORITY VOTING
# ----------------------------------------------------------

def calculate_majority_vote(results):

    predictions = [
        result["prediction"]
        for result in results.values()
    ]

    counts = {
        class_name: predictions.count(class_name)
        for class_name in CLASS_NAMES
    }

    final_prediction = max(
        counts,
        key=counts.get
    )

    agreement = counts[final_prediction]

    return final_prediction, counts, agreement


# ----------------------------------------------------------
# DISPLAY MODEL RESULTS
# ----------------------------------------------------------

def display_model_results(results):

    st.subheader("Individual Model Results")

    for model_name, result in results.items():

        st.markdown(f"### {model_name}")

        st.success(
            f"Predicted class: {result['prediction']}"
        )

        score_data = pd.DataFrame({
            "Class": list(result["scores"].keys()),
            "Model Output": list(result["scores"].values())
        })

        st.dataframe(
            score_data,
            use_container_width=True,
            hide_index=True
        )

        st.divider()


# ----------------------------------------------------------
# DISPLAY FINAL RESULT
# ----------------------------------------------------------

def display_final_result(results):

    final_prediction, counts, agreement = (
        calculate_majority_vote(results)
    )

    st.subheader("Three Model Comparison")

    comparison_data = []

    for model_name, result in results.items():

        comparison_data.append({
            "Model": model_name,
            "Prediction": result["prediction"]
        })

    comparison_df = pd.DataFrame(comparison_data)

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Majority Voting Result")

    st.metric(
        "Combined Model Output",
        final_prediction
    )

    st.write(
        f"Model agreement: {agreement} out of 3 models"
    )

    if agreement == 3:
        st.success("All three models produced the same class.")
    elif agreement == 2:
        st.warning(
            "Two models agreed. The outputs are not fully consistent."
        )
    else:
        st.error(
            "All models produced different classes. "
            "The result is uncertain."
        )

    st.markdown("### Class-wise Model Votes")

    vote_df = pd.DataFrame({
        "Class": list(counts.keys()),
        "Number of Votes": list(counts.values())
    })

    st.bar_chart(
        vote_df.set_index("Class")
    )

    st.session_state.results = results
    st.session_state.final_prediction = final_prediction

    return final_prediction


# ----------------------------------------------------------
# CT SCAN UPLOAD PAGE
# ----------------------------------------------------------

def render_ct_scan_page():

    st.title("🩻 CT Scan Upload & Analysis")

    st.write(
        "Upload a kidney CT scan image to view "
        "experimental classification outputs from three models."
    )

    if not st.session_state.get("logged_in", False):

        st.info(
            "You can explore the analysis page, but log in "
            "to save results to your patient history."
        )

    st.warning(
        "This is an experimental image-classification feature. "
        "It is not a medical diagnosis. A qualified radiologist "
        "or doctor must interpret the original scan."
    )

    st.divider()

    # IMAGE INPUT

    st.subheader("Upload or Capture CT Scan")

    upload_tab, camera_tab = st.tabs([
        "📁 Upload Image",
        "📷 Capture Image"
    ])

    uploaded_image = None

    with upload_tab:

        uploaded_file = st.file_uploader(
            "Choose CT scan image",
            type=["jpg", "jpeg", "png", "bmp"],
            key="kidney_ct_upload"
        )

        if uploaded_file is not None:

            uploaded_image = Image.open(uploaded_file)

    with camera_tab:

        camera_file = st.camera_input(
            "Capture CT scan image",
            key="kidney_ct_camera"
        )

        if camera_file is not None:

            uploaded_image = Image.open(camera_file)

    # IMAGE PREVIEW

    if uploaded_image is not None:

        st.subheader("CT Scan Preview")

        st.image(
            uploaded_image,
            caption="Selected CT scan image",
            use_container_width=True
        )

        scan_name = st.text_input(
            "Scan Name",
            value="Kidney CT Scan",
            key="scan_name_input"
        )

        # ANALYSIS BUTTON

        if st.button(
            "🔍 Analyze CT Scan",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Loading models and analyzing image..."
                ):

                    results = analyze_with_three_models(
                        uploaded_image
                    )

                    st.session_state.results = results

                st.success("Model analysis completed!")

            except Exception as error:

                st.session_state.results = None
                st.session_state.final_prediction = None

                st.error(
                    f"Unable to analyze image: {error}"
                )

        # SHOW RESULTS

        results = st.session_state.get("results")

        if results:

            st.divider()

            display_model_results(results)

            final_prediction = display_final_result(
                results
            )

            # SAVE TO PATIENT HISTORY

            st.divider()

            st.subheader("Save Analysis")

            if st.session_state.get("logged_in", False):

                if st.button(
                    "💾 Save to Patient History",
                    use_container_width=True
                ):

                    try:

                        save_scan_history(
                            st.session_state.patient_id,
                            scan_name,
                            final_prediction,
                            json.dumps(results)
                        )

                        st.success(
                            "Scan analysis saved successfully!"
                        )

                    except Exception as error:

                        st.error(
                            f"Unable to save scan history: {error}"
                        )

            else:

                st.info(
                    "Please log in to save this scan analysis."
                )

            st.warning(
                "The displayed class and model scores are "
                "experimental outputs, not confirmed disease "
                "findings or calibrated medical probabilities. "
                "Do not use them to make treatment decisions."
            )

    else:

        st.info(
            "Please upload a CT scan image or capture an image "
            "to begin analysis."
        )


# ===================== END OF PART 4 ======================

# ==========================================================
# PART 5 - KIDNEY HEALTH EDUCATION STUDIO
# ==========================================================

import streamlit as st


# ----------------------------------------------------------
# EDUCATION CONTENT
# ----------------------------------------------------------

KIDNEY_EDUCATION = {

    "Kidney Functions": {
        "English": """
        ### What are Kidneys?

        Kidneys are two bean-shaped organs located near
        the middle of your back.

        ### Main Functions

        1. Filter waste products from the blood.
        2. Remove extra water through urine.
        3. Help maintain fluid balance.
        4. Help regulate blood pressure.
        5. Support red blood cell production.
        6. Maintain the body's mineral balance.

        Healthy kidneys are important for overall health.
        """,

        "Tamil": """
        ### சிறுநீரகங்கள் என்றால் என்ன?

        சிறுநீரகங்கள் நமது உடலில் முதுகின் இருபுறங்களிலும்
        அமைந்துள்ள அவரை வடிவிலான இரண்டு உறுப்புகள்.

        ### முக்கிய பணிகள்

        1. இரத்தத்தில் உள்ள கழிவுகளை வடிகட்டுகின்றன.
        2. அதிகப்படியான நீரை சிறுநீராக வெளியேற்றுகின்றன.
        3. உடலில் நீர் சமநிலையை பராமரிக்கின்றன.
        4. இரத்த அழுத்தத்தை கட்டுப்படுத்த உதவுகின்றன.
        5. சிவப்பு இரத்த அணுக்கள் உருவாக உதவுகின்றன.
        6. தாதுப் பொருட்களின் சமநிலையை பராமரிக்கின்றன.
        """
    },

    "Common Kidney Conditions": {
        "English": """
        ### Common Kidney Conditions

        **1. Kidney Stones**

        Hard deposits of minerals and salts can form
        inside the kidneys.

        **2. Kidney Cysts**

        Fluid-filled sacs may develop in or on the kidneys.

        **3. Chronic Kidney Disease**

        A long-term condition in which kidney function
        gradually decreases.

        **4. Kidney Infections**

        Bacterial infections can affect the kidneys
        and require medical evaluation.

        A healthcare professional must evaluate symptoms
        and test results to identify a condition.
        """,

        "Tamil": """
        ### பொதுவான சிறுநீரக பிரச்சினைகள்

        **1. சிறுநீரக கற்கள்**

        சிறுநீரகத்தில் தாதுக்கள் மற்றும் உப்புகள்
        சேர்ந்து கற்களாக உருவாகலாம்.

        **2. சிறுநீரக நீர்க்கட்டிகள்**

        சிறுநீரகத்தில் அல்லது அதன் மேற்பரப்பில்
        திரவம் நிறைந்த பைகள் உருவாகலாம்.

        **3. நாள்பட்ட சிறுநீரக நோய்**

        நீண்ட காலமாக சிறுநீரக செயல்பாடு
        குறைந்து வரும் நிலை.

        **4. சிறுநீரக தொற்று**

        பாக்டீரியா தொற்று சிறுநீரகத்தை பாதிக்கலாம்.

        சரியான மருத்துவ பரிசோதனை மூலம் மட்டுமே
        நோயை மருத்துவர் கண்டறிய முடியும்.
        """
    },

    "Food & Nutrition": {
        "English": """
        ### Kidney Health and Nutrition

        Nutrition requirements differ from person to person.

        General educational points:

        1. Choose a balanced diet.
        2. Read food labels to understand sodium content.
        3. Avoid excessive salt intake.
        4. Discuss protein requirements with a healthcare professional.
        5. Follow medical advice about fluid intake.
        6. Ask your doctor before using herbal supplements.

        ### Important

        People with kidney conditions may need different
        amounts of potassium, phosphorus, protein and fluids.

        There is no single kidney diet suitable for everyone.
        """,

        "Tamil": """
        ### சிறுநீரக ஆரோக்கியம் மற்றும் உணவு

        ஒவ்வொருவருக்கும் தேவையான உணவு முறைகள்
        அவர்களின் உடல்நிலையைப் பொறுத்து மாறுபடும்.

        பொதுவான விழிப்புணர்வு குறிப்புகள்:

        1. சமச்சீரான உணவை தேர்வு செய்யுங்கள்.
        2. உணவில் உள்ள உப்பின் அளவை கவனியுங்கள்.
        3. அதிகப்படியான உப்பை தவிர்க்கவும்.
        4. புரதத்தின் அளவை மருத்துவரிடம் ஆலோசிக்கவும்.
        5. தண்ணீர் குடிக்கும் அளவை மருத்துவரிடம் கேளுங்கள்.
        6. மூலிகை மருந்துகளை பயன்படுத்தும் முன் ஆலோசிக்கவும்.

        சிறுநீரக பிரச்சினை உள்ளவர்களுக்கு பொட்டாசியம்,
        பாஸ்பரஸ், புரதம் மற்றும் நீரின் அளவு
        தனித்தனியாக பரிந்துரைக்கப்படலாம்.

        அனைவருக்கும் ஒரே உணவு முறை பொருந்தாது.
        """
    },

    "Healthy Lifestyle": {
        "English": """
        ### Healthy Lifestyle Habits

        1. Maintain regular physical activity as appropriate.
        2. Monitor blood pressure.
        3. Monitor blood glucose if advised.
        4. Avoid smoking.
        5. Attend regular health check-ups.
        6. Use medicines only as prescribed.
        7. Discuss painkiller use with a healthcare professional.

        Regular medical follow-up can help identify
        health concerns early.
        """,

        "Tamil": """
        ### ஆரோக்கியமான வாழ்க்கை முறை

        1. உடல்நிலைக்கு ஏற்ற உடற்பயிற்சி செய்யுங்கள்.
        2. இரத்த அழுத்தத்தை கண்காணியுங்கள்.
        3. மருத்துவர் அறிவுறுத்தினால் இரத்த சர்க்கரையை பரிசோதியுங்கள்.
        4. புகைபிடிப்பதை தவிர்க்கவும்.
        5. முறையான மருத்துவ பரிசோதனை மேற்கொள்ளுங்கள்.
        6. மருத்துவர் பரிந்துரைத்த மருந்துகளை மட்டுமே எடுத்துக்கொள்ளுங்கள்.
        7. வலி நிவாரண மருந்துகளை பயன்படுத்தும் முன் ஆலோசிக்கவும்.
        """
    },

    "Kidney Health Tests": {
        "English": """
        ### Common Kidney Health Tests

        **1. Serum Creatinine**

        A blood test used to assess kidney function.

        **2. eGFR**

        An estimate of how well the kidneys filter blood.

        **3. Urine Albumin Test**

        Checks for albumin in urine.

        **4. Blood Pressure Measurement**

        Blood pressure is important in kidney health.

        **5. Imaging Tests**

        Ultrasound or CT scans may be used when
        clinically indicated.

        Your doctor decides which tests are appropriate.
        """,

        "Tamil": """
        ### சிறுநீரக பரிசோதனைகள்

        **1. Serum Creatinine**

        சிறுநீரக செயல்பாட்டை மதிப்பிட உதவும் இரத்த பரிசோதனை.

        **2. eGFR**

        சிறுநீரகங்கள் இரத்தத்தை எவ்வாறு வடிகட்டுகின்றன
        என்பதை மதிப்பிட உதவும் அளவீடு.

        **3. Urine Albumin Test**

        சிறுநீரில் அல்புமின் உள்ளதா என்பதை பரிசோதிக்கும்.

        **4. இரத்த அழுத்த பரிசோதனை**

        சிறுநீரக ஆரோக்கியத்திற்கு இரத்த அழுத்தம் முக்கியம்.

        **5. Imaging Tests**

        தேவைக்கேற்ப Ultrasound அல்லது CT Scan செய்யப்படலாம்.

        எந்த பரிசோதனை தேவை என்பதை மருத்துவர் முடிவு செய்வார்.
        """
    }
}


# ----------------------------------------------------------
# EDUCATION VIDEO AND MEDIA
# ----------------------------------------------------------

def render_education_media():

    st.subheader("🎬 Learning Resources")

    media_type = st.radio(
        "Choose learning material",
        ["Video", "Audio", "Image"],
        horizontal=True,
        key="education_media_type"
    )

    if media_type == "Video":

        st.write("Watch kidney health awareness videos.")

        video_url = st.text_input(
            "Enter educational video URL",
            key="education_video_url"
        )

        if video_url:

            if video_url.startswith(("https://", "http://")):
                st.video(video_url)
            else:
                st.error("Enter a valid video URL.")

        uploaded_video = st.file_uploader(
            "Or upload an educational video",
            type=["mp4", "mov", "webm"],
            key="education_video_upload"
        )

        if uploaded_video:
            st.video(uploaded_video)

    elif media_type == "Audio":

        audio_file = st.file_uploader(
            "Upload educational audio",
            type=["mp3", "wav", "ogg"],
            key="education_audio_upload"
        )

        if audio_file:
            st.audio(audio_file)

    elif media_type == "Image":

        image_file = st.file_uploader(
            "Upload educational image",
            type=["png", "jpg", "jpeg"],
            key="education_image_upload"
        )

        if image_file:
            st.image(
                image_file,
                caption="Kidney Health Learning Material",
                use_container_width=True
            )


# ----------------------------------------------------------
# EDUCATION FAQ
# ----------------------------------------------------------

def render_education_faq():

    st.subheader("❓ Frequently Asked Questions")

    faq_data = {

        "What do kidneys do?":
        "Kidneys filter waste from blood and help maintain fluid and mineral balance.",

        "Can symptoms alone identify kidney disease?":
        "No. Symptoms are not enough to identify kidney disease. Medical tests and professional evaluation are needed.",

        "Is drinking more water always better?":
        "No. Fluid requirements differ between people. Some patients may need fluid restrictions.",

        "Can everyone follow the same kidney diet?":
        "No. Dietary requirements depend on kidney function, laboratory results and medical advice.",

        "Which tests are used for kidney health?":
        "Common tests include serum creatinine, eGFR and urine albumin testing."
    }

    for question, answer in faq_data.items():

        with st.expander(question):
            st.write(answer)


# ----------------------------------------------------------
# MAIN EDUCATION STUDIO PAGE
# ----------------------------------------------------------

def render_education_studio():

    st.title("📚 Kidney Health Education Studio")

    st.write(
        "Learn about kidney health, nutrition, lifestyle "
        "and common medical tests."
    )

    language = st.radio(
        "Select Learning Language",
        ["English", "Tamil"],
        horizontal=True,
        key="education_language"
    )

    st.divider()

    topic = st.selectbox(
        "Choose a Learning Topic",
        list(KIDNEY_EDUCATION.keys()),
        key="education_topic"
    )

    st.divider()

    st.subheader(topic)

    content = KIDNEY_EDUCATION[topic][language]

    st.markdown(content)

    st.divider()

    render_education_media()

    st.divider()

    render_education_faq()

    st.divider()

    st.warning(
        """
        Educational Disclaimer:

        This information is for general awareness only.
        It is not a personal diet plan or medical treatment.

        People with kidney disease should consult a qualified
        doctor or renal dietitian before changing their diet,
        fluid intake or medication.
        """
    )

    st.caption(
        "KidneyCare AI | Kidney Health Awareness and Education"
    )


# ===================== END OF PART 5 ======================


# ==========================================================
# PART 6 - PATIENT HISTORY & MEDICAL RECORDS
# ==========================================================

import streamlit as st
import pandas as pd
import json
import sqlite3

from datetime import datetime, date


# ----------------------------------------------------------
# SAVE MEDICAL RECORD
# ----------------------------------------------------------

def add_patient_medical_record(
    patient_id,
    record_type,
    record_value,
    record_date,
    notes=""
):

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO medical_history
        (patient_id, record_type, record_value, record_date, notes)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            patient_id,
            record_type,
            str(record_value),
            str(record_date),
            notes
        )
    )

    conn.commit()
    conn.close()


# ----------------------------------------------------------
# GET PATIENT MEDICAL RECORDS
# ----------------------------------------------------------

def fetch_patient_medical_records(patient_id):

    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM medical_history
        WHERE patient_id = ?
        ORDER BY record_date DESC, id DESC
        """,
        (patient_id,)
    )

    records = [
        dict(row)
        for row in cursor.fetchall()
    ]

    conn.close()

    return records


# ----------------------------------------------------------
# RECORD SUMMARY
# ----------------------------------------------------------

def get_record_summary(records):

    summary = {}

    for record in records:

        record_type = record["record_type"]

        if record_type not in summary:
            summary[record_type] = 0

        summary[record_type] += 1

    return summary


# ----------------------------------------------------------
# ADD NEW MEDICAL RECORD
# ----------------------------------------------------------

def render_add_medical_record():

    st.subheader("➕ Add New Medical Record")

    patient_id = st.session_state.get("patient_id")

    if not patient_id:
        st.warning("Patient ID is unavailable.")
        return

    record_types = {
        "Blood Pressure": "mmHg",
        "Blood Glucose": "mg/dL",
        "Serum Creatinine": "mg/dL",
        "eGFR": "mL/min/1.73 m²",
        "Urine Albumin": "mg/g or as reported",
        "Urine Protein": "As reported",
        "Blood Urea": "mg/dL",
        "Hemoglobin": "g/dL",
        "Other Medical Record": "As reported"
    }

    with st.form("add_medical_record_form"):

        record_type = st.selectbox(
            "Medical Record Type",
            list(record_types.keys())
        )

        unit = record_types[record_type]

        record_value = st.text_input(
            f"Enter Result ({unit})",
            placeholder="Enter the value shown in your report"
        )

        record_date = st.date_input(
            "Test / Record Date",
            value=date.today(),
            max_value=date.today()
        )

        notes = st.text_area(
            "Additional Notes",
            placeholder="Optional notes or laboratory reference information"
        )

        submitted = st.form_submit_button(
            "Save Medical Record",
            use_container_width=True
        )

        if submitted:

            if not record_value.strip():
                st.error("Please enter the medical record value.")

            else:

                add_patient_medical_record(
                    patient_id=patient_id,
                    record_type=record_type,
                    record_value=record_value.strip(),
                    record_date=record_date,
                    notes=notes.strip()
                )

                st.success("Medical record saved successfully!")

                st.rerun()


# ----------------------------------------------------------
# DISPLAY MEDICAL RECORDS
# ----------------------------------------------------------

def render_medical_record_table(records):

    st.subheader("📋 Medical Records")

    if not records:

        st.info("No medical records available yet.")
        return

    display_records = []

    for record in records:

        display_records.append({
            "Date": record["record_date"],
            "Test": record["record_type"],
            "Result": record["record_value"],
            "Notes": record["notes"]
        })

    dataframe = pd.DataFrame(display_records)

    st.dataframe(
        dataframe,
        use_container_width=True,
        hide_index=True
    )

    csv_data = dataframe.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Medical History CSV",
        data=csv_data,
        file_name="KidneyCare_Medical_History.csv",
        mime="text/csv",
        use_container_width=True
    )


# ----------------------------------------------------------
# MEDICAL HISTORY SUMMARY
# ----------------------------------------------------------

def render_medical_history_summary(records):

    st.subheader("📊 Medical History Summary")

    if not records:

        st.info("Add medical records to view your summary.")
        return

    total_records = len(records)

    record_types = len(
        set(record["record_type"] for record in records)
    )

    latest_record = records[0]["record_date"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Records",
        total_records
    )

    col2.metric(
        "Test Categories",
        record_types
    )

    col3.metric(
        "Latest Record",
        latest_record
    )

    st.markdown("### Record Category Distribution")

    summary = get_record_summary(records)

    summary_df = pd.DataFrame({
        "Category": list(summary.keys()),
        "Number of Records": list(summary.values())
    })

    st.bar_chart(
        summary_df.set_index("Category")
    )


# ----------------------------------------------------------
# MEDICAL RECORD DETAILS
# ----------------------------------------------------------

def render_medical_record_details(records):

    st.subheader("🔎 View Individual Records")

    if not records:
        return

    record_options = [
        f"{record['record_date']} - {record['record_type']}"
        for record in records
    ]

    selected = st.selectbox(
        "Select a medical record",
        record_options,
        key="selected_medical_record"
    )

    selected_index = record_options.index(selected)

    record = records[selected_index]

    st.markdown("### Record Information")

    st.write(
        f"**Test:** {record['record_type']}"
    )

    st.write(
        f"**Result:** {record['record_value']}"
    )

    st.write(
        f"**Date:** {record['record_date']}"
    )

    st.write(
        f"**Notes:** {record['notes'] or 'No additional notes'}"
    )


# ----------------------------------------------------------
# PATIENT SCAN HISTORY
# ----------------------------------------------------------

def render_previous_scan_history():

    st.subheader("🩻 Previous CT Scan History")

    patient_id = st.session_state.get("patient_id")

    if not patient_id:
        st.warning("Patient ID unavailable.")
        return

    scan_records = get_scan_history(patient_id)

    if not scan_records:

        st.info("No previous scan records available.")
        return

    scan_df = pd.DataFrame(scan_records)

    st.dataframe(
        scan_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = scan_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇️ Download Scan History",
        data=csv_data,
        file_name="KidneyCare_Scan_History.csv",
        mime="text/csv"
    )


# ----------------------------------------------------------
# MAIN PATIENT HISTORY PAGE
# ----------------------------------------------------------

def render_patient_history():

    st.title("📁 Patient History & Medical Records")

    st.write(
        "View and maintain your medical records "
        "and previous CT scan analysis history."
    )

    if not st.session_state.get("logged_in", False):

        st.warning(
            "Please log in to access your patient history."
        )
        return

    patient_id = st.session_state.get("patient_id")

    patient = st.session_state.get("patient", {})

    st.info(
        f"Patient: {patient.get('name', 'Patient')} | "
        f"Patient ID: {patient_id}"
    )

    st.divider()

    tab1, tab2, tab3 = st.tabs([
        "➕ Add Record",
        "📋 Medical History",
        "🩻 Scan History"
    ])

    with tab1:

        render_add_medical_record()

    with tab2:

        records = fetch_patient_medical_records(
            patient_id
        )

        render_medical_history_summary(records)

        st.divider()

        render_medical_record_table(records)

        st.divider()

        render_medical_record_details(records)

    with tab3:

        render_previous_scan_history()

    st.divider()

    st.warning(
        """
        Medical Information Notice:

        This page stores values entered by the patient.
        It does not interpret laboratory results or determine
        whether a result is normal or abnormal.

        Always discuss medical reports with your doctor.
        """
    )

    st.caption(
        "KidneyCare AI | Patient History Management"
    )


# ===================== END OF PART 6 ======================


# ==========================================================
# PART 7 - HOSPITAL DIRECTORY & HEALTHCARE FINDER
# ==========================================================

import streamlit as st
from urllib.parse import quote_plus


# ----------------------------------------------------------
# LOCATION SEARCH URLS
# ----------------------------------------------------------

def create_google_maps_url(query):

    encoded_query = quote_plus(query)

    return (
        "https://www.google.com/maps/search/"
        + encoded_query
    )


def create_google_search_url(query):

    encoded_query = quote_plus(query)

    return (
        "https://www.google.com/search?q="
        + encoded_query
    )


# ----------------------------------------------------------
# PATIENT LOCATION
# ----------------------------------------------------------

def get_patient_location():

    patient = st.session_state.get("patient", {})

    city = patient.get("city", "")
    state = patient.get("state", "")
    pincode = patient.get("pincode", "")
    country = patient.get("country", "India")

    location_parts = [
        city,
        state,
        pincode,
        country
    ]

    location = ", ".join(
        part for part in location_parts if part
    )

    return location


# ----------------------------------------------------------
# HOSPITAL SEARCH CARD
# ----------------------------------------------------------

def render_hospital_search_card(
    hospital_type,
    location
):

    search_query = f"{hospital_type} near {location}"

    maps_url = create_google_maps_url(
        search_query
    )

    website_url = create_google_search_url(
        f"{hospital_type} in {location} official website"
    )

    st.markdown(
        f"""
        <div style="
            background:#F0F7FA;
            padding:20px;
            border-radius:12px;
            margin-bottom:12px;
            border-left:5px solid #1686A0;
        ">
            <h4 style="color:#123B5D;">
                🏥 {hospital_type}
            </h4>
            <p style="color:#173B50;">
                Search healthcare facilities near {location}.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.link_button(
            "📍 Find on Google Maps",
            maps_url,
            use_container_width=True
        )

    with col2:

        st.link_button(
            "🌐 Find Official Websites",
            website_url,
            use_container_width=True
        )


# ----------------------------------------------------------
# HOSPITAL DIRECTORY
# ----------------------------------------------------------

def render_hospital_directory():

    st.title("🏥 Hospital Directory")

    st.write(
        "Find hospitals, kidney specialists and healthcare "
        "facilities based on your location."
    )

    st.info(
        "Search results are provided through external "
        "Google services. Verify hospital details, availability "
        "and contact information before visiting."
    )

    st.divider()

    # ------------------------------------------------------
    # LOCATION INPUT
    # ------------------------------------------------------

    st.subheader("📍 Select Your Location")

    saved_location = get_patient_location()

    if saved_location:

        st.success(
            f"Location from your profile: {saved_location}"
        )

    col1, col2 = st.columns(2)

    with col1:

        city = st.text_input(
            "City / Town",
            value=st.session_state.get(
                "hospital_city",
                st.session_state.get("patient", {}).get("city", "")
            ),
            key="hospital_city"
        )

    with col2:

        pincode = st.text_input(
            "PIN Code",
            value=st.session_state.get(
                "hospital_pincode",
                st.session_state.get("patient", {}).get("pincode", "")
            ),
            key="hospital_pincode"
        )

    state = st.text_input(
        "State",
        value=st.session_state.get(
            "hospital_state",
            st.session_state.get("patient", {}).get(
                "state", "Tamil Nadu"
            )
        ),
        key="hospital_state"
    )

    country = st.text_input(
        "Country",
        value="India",
        key="hospital_country"
    )

    location_parts = [
        city.strip(),
        state.strip(),
        pincode.strip(),
        country.strip()
    ]

    location = ", ".join(
        part for part in location_parts if part
    )

    st.divider()

    # ------------------------------------------------------
    # SEARCH HOSPITALS
    # ------------------------------------------------------

    st.subheader("🔍 Search Healthcare Facilities")

    hospital_type = st.selectbox(
        "Choose Hospital Category",
        [
            "Multi Specialty Hospital",
            "Kidney Hospital",
            "Nephrology Specialist",
            "Urology Hospital",
            "Dialysis Centre",
            "Government Hospital",
            "Private Hospital",
            "Medical College Hospital",
            "Diagnostic Centre"
        ]
    )

    if st.button(
        "Search Healthcare Facilities",
        use_container_width=True
    ):

        if not city.strip() and not pincode.strip():
            st.error(
                "Please enter your city or PIN Code."
            )

        else:

            st.session_state.hospital_search_location = location
            st.session_state.hospital_search_type = hospital_type
            st.session_state.hospital_search_done = True

    # ------------------------------------------------------
    # DISPLAY SEARCH RESULTS LINKS
    # ------------------------------------------------------

    if st.session_state.get(
        "hospital_search_done", False
    ):

        selected_location = st.session_state.get(
            "hospital_search_location",
            location
        )

        selected_type = st.session_state.get(
            "hospital_search_type",
            hospital_type
        )

        st.success(
            f"Search ready for {selected_type} near {selected_location}"
        )

        maps_url = create_google_maps_url(
            f"{selected_type} near {selected_location}"
        )

        website_url = create_google_search_url(
            f"{selected_type} near {selected_location} official website"
        )

        st.link_button(
            "📍 View Hospital Locations on Google Maps",
            maps_url,
            use_container_width=True
        )

        st.link_button(
            "🌐 Search Hospital Official Websites",
            website_url,
            use_container_width=True
        )

        st.caption(
            "Google Maps will display available matching "
            "locations. This application does not independently "
            "verify hospital listings."
        )

    st.divider()

    # ------------------------------------------------------
    # SPECIALIST SEARCH
    # ------------------------------------------------------

    st.subheader("👨‍⚕️ Find Medical Specialists")

    specialist_types = [
        "Nephrologist",
        "Urologist",
        "Radiologist",
        "General Physician",
        "Renal Dietitian"
    ]

    for specialist in specialist_types:

        render_hospital_search_card(
            specialist,
            location if location else "your location"
        )

    st.divider()

    # ------------------------------------------------------
    # EMERGENCY INFORMATION
    # ------------------------------------------------------

    st.subheader("🚨 Emergency Healthcare")

    st.warning(
        """
        If you experience a medical emergency, seek
        immediate medical attention at the nearest
        emergency department.

        Do not delay emergency care to use this application.
        """
    )

    st.markdown(
        """
        **India Emergency Helpline**

        - Emergency Response Support: 112
        - Ambulance: 108 (availability may vary by state)
        """
    )

    st.link_button(
        "📍 Find Nearest Emergency Hospital",
        create_google_maps_url(
            f"Emergency hospital near {location or 'me'}"
        ),
        use_container_width=True
    )

    st.divider()

    # ------------------------------------------------------
    # HOSPITAL VISIT CHECKLIST
    # ------------------------------------------------------

    st.subheader("📋 Before Visiting a Hospital")

    checklist = [
        "Carry previous medical reports.",
        "Carry CT scan images and reports.",
        "Bring current medication details.",
        "Carry identification and insurance documents if applicable.",
        "Call the hospital to confirm availability.",
        "Ask about appointment timings."
    ]

    for item in checklist:

        st.checkbox(
            item,
            key="hospital_check_" + str(checklist.index(item))
        )

    st.caption(
        "KidneyCare AI | Healthcare Facility Directory"
    )


# ===================== END OF PART 7 ======================

 by the patient.
        It does not interpret laboratory results or determine
        whether a result is normal or abnormal.

        Always discuss medical reports with your doctor.
        """
    )

    st.caption(
        "KidneyCare AI | Patient History Management"
    )


# ===================== END OF PART 6 ======================

# ==========================================================
# PART 7 - HOSPITAL DIRECTORY & HEALTHCARE FINDER
# ==========================================================

import streamlit as st
from urllib.parse import quote_plus


# ----------------------------------------------------------
# LOCATION SEARCH URLS
# ----------------------------------------------------------

def create_google_maps_url(query):

    encoded_query = quote_plus(query)

    return (
        "https://www.google.com/maps/search/"
        + encoded_query
    )


def create_google_search_url(query):

    encoded_query = quote_plus(query)

    return (
        "https://www.google.com/search?q="
        + encoded_query
    )


# ----------------------------------------------------------
# PATIENT LOCATION
# ----------------------------------------------------------

def get_patient_location():

    patient = st.session_state.get("patient", {})

    city = patient.get("city", "")
    state = patient.get("state", "")
    pincode = patient.get("pincode", "")
    country = patient.get("country", "India")

    location_parts = [
        city,
        state,
        pincode,
        country
    ]

    location = ", ".join(
        part for part in location_parts if part
    )

    return location


# ----------------------------------------------------------
# HOSPITAL SEARCH CARD
# ----------------------------------------------------------

def render_hospital_search_card(
    hospital_type,
    location
):

    search_query = f"{hospital_type} near {location}"

    maps_url = create_google_maps_url(
        search_query
    )

    website_url = create_google_search_url(
        f"{hospital_type} in {location} official website"
    )

    st.markdown(
        f"""
        <div style="
            background:#F0F7FA;
            padding:20px;
            border-radius:12px;
            margin-bottom:12px;
            border-left:5px solid #1686A0;
        ">
            <h4 style="color:#123B5D;">
                🏥 {hospital_type}
            </h4>
            <p style="color:#173B50;">
                Search healthcare facilities near {location}.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.link_button(
            "📍 Find on Google Maps",
            maps_url,
            use_container_width=True
        )

    with col2:

        st.link_button(
            "🌐 Find Official Websites",
            website_url,
            use_container_width=True
        )


# ----------------------------------------------------------
# HOSPITAL DIRECTORY
# ----------------------------------------------------------

def render_hospital_directory():

    st.title("🏥 Hospital Directory")

    st.write(
        "Find hospitals, kidney specialists and healthcare "
        "facilities based on your location."
    )

    st.info(
        "Search results are provided through external "
        "Google services. Verify hospital details, availability "
        "and contact information before visiting."
    )

    st.divider()

    # ------------------------------------------------------
    # LOCATION INPUT
    # ------------------------------------------------------

    st.subheader("📍 Select Your Location")

    saved_location = get_patient_location()

    if saved_location:

        st.success(
            f"Location from your profile: {saved_location}"
        )

    col1, col2 = st.columns(2)

    with col1:

        city = st.text_input(
            "City / Town",
            value=st.session_state.get(
                "hospital_city",
                st.session_state.get("patient", {}).get("city", "")
            ),
            key="hospital_city"
        )

    with col2:

        pincode = st.text_input(
            "PIN Code",
            value=st.session_state.get(
                "hospital_pincode",
                st.session_state.get("patient", {}).get("pincode", "")
            ),
            key="hospital_pincode"
        )

    state = st.text_input(
        "State",
        value=st.session_state.get(
            "hospital_state",
            st.session_state.get("patient", {}).get(
                "state", "Tamil Nadu"
            )
        ),
        key="hospital_state"
    )

    country = st.text_input(
        "Country",
        value="India",
        key="hospital_country"
    )

    location_parts = [
        city.strip(),
        state.strip(),
        pincode.strip(),
        country.strip()
    ]

    location = ", ".join(
        part for part in location_parts if part
    )

    st.divider()

    # ------------------------------------------------------
    # SEARCH HOSPITALS
    # ------------------------------------------------------

    st.subheader("🔍 Search Healthcare Facilities")

    hospital_type = st.selectbox(
        "Choose Hospital Category",
        [
            "Multi Specialty Hospital",
            "Kidney Hospital",
            "Nephrology Specialist",
            "Urology Hospital",
            "Dialysis Centre",
            "Government Hospital",
            "Private Hospital",
            "Medical College Hospital",
            "Diagnostic Centre"
        ]
    )

    if st.button(
        "Search Healthcare Facilities",
        use_container_width=True
    ):

        if not city.strip() and not pincode.strip():
            st.error(
                "Please enter your city or PIN Code."
            )

        else:

            st.session_state.hospital_search_location = location
            st.session_state.hospital_search_type = hospital_type
            st.session_state.hospital_search_done = True

    # ------------------------------------------------------
    # DISPLAY SEARCH RESULTS LINKS
    # ------------------------------------------------------

    if st.session_state.get(
        "hospital_search_done", False
    ):

        selected_location = st.session_state.get(
            "hospital_search_location",
            location
        )

        selected_type = st.session_state.get(
            "hospital_search_type",
            hospital_type
        )

        st.success(
            f"Search ready for {selected_type} near {selected_location}"
        )

        maps_url = create_google_maps_url(
            f"{selected_type} near {selected_location}"
        )

        website_url = create_google_search_url(
            f"{selected_type} near {selected_location} official website"
        )

        st.link_button(
            "📍 View Hospital Locations on Google Maps",
            maps_url,
            use_container_width=True
        )

        st.link_button(
            "🌐 Search Hospital Official Websites",
            website_url,
            use_container_width=True
        )

        st.caption(
            "Google Maps will display available matching "
            "locations. This application does not independently "
            "verify hospital listings."
        )

    st.divider()

    # ------------------------------------------------------
    # SPECIALIST SEARCH
    # ------------------------------------------------------

    st.subheader("👨‍⚕️ Find Medical Specialists")

    specialist_types = [
        "Nephrologist",
        "Urologist",
        "Radiologist",
        "General Physician",
        "Renal Dietitian"
    ]

    for specialist in specialist_types:

        render_hospital_search_card(
            specialist,
            location if location else "your location"
        )

    st.divider()

    # ------------------------------------------------------
    # EMERGENCY INFORMATION
    # ------------------------------------------------------

    st.subheader("🚨 Emergency Healthcare")

    st.warning(
        """
        If you experience a medical emergency, seek
        immediate medical attention at the nearest
        emergency department.

        Do not delay emergency care to use this application.
        """
    )

    st.markdown(
        """
        **India Emergency Helpline**

        - Emergency Response Support: 112
        - Ambulance: 108 (availability may vary by state)
        """
    )

    st.link_button(
        "📍 Find Nearest Emergency Hospital",
        create_google_maps_url(
            f"Emergency hospital near {location or 'me'}"
        ),
        use_container_width=True
    )

    st.divider()

    # ------------------------------------------------------
    # HOSPITAL VISIT CHECKLIST
    # ------------------------------------------------------

    st.subheader("📋 Before Visiting a Hospital")

    checklist = [
        "Carry previous medical reports.",
        "Carry CT scan images and reports.",
        "Bring current medication details.",
        "Carry identification and insurance documents if applicable.",
        "Call the hospital to confirm availability.",
        "Ask about appointment timings."
    ]

    for item in checklist:

        st.checkbox(
            item,
            key="hospital_check_" + str(checklist.index(item))
        )

    st.caption(
        "KidneyCare AI | Healthcare Facility Directory"
    )


# ===================== END OF PART 7 ======================



# ==========================================================
# PART 8 - KIDNEYCARE AI ASSISTANT WITH RAG
# ==========================================================

import streamlit as st
import re
import json


# ----------------------------------------------------------
# OPTIONAL OPENAI CLIENT
# ----------------------------------------------------------

def get_ai_client():

    api_key = get_secret("OPENAI", "api_key")

    if not api_key:
        return None

    try:
        from openai import OpenAI

        return OpenAI(api_key=api_key)

    except Exception:
        return None


# ----------------------------------------------------------
# KIDNEY HEALTH KNOWLEDGE BASE
# ----------------------------------------------------------

KIDNEY_KNOWLEDGE_BASE = [

    {
        "title": "Kidney Functions",
        "content": """
        The kidneys are two bean-shaped organs.
        They filter waste products from blood and remove
        excess water through urine.

        They help regulate blood pressure, maintain fluid
        and electrolyte balance, and support red blood
        cell production.
        """,
        "source": "KidneyCare AI - Kidney Health Education"
    },

    {
        "title": "Kidney Stones",
        "content": """
        Kidney stones are hard deposits made of minerals
        and salts that form inside the kidneys.

        Symptoms may include severe pain, blood in urine,
        nausea and difficulty urinating. Some stones may
        cause no symptoms.

        Diagnosis and treatment require medical evaluation.
        """,
        "source": "KidneyCare AI - Kidney Health Education"
    },

    {
        "title": "Kidney Cysts",
        "content": """
        Kidney cysts are fluid-filled sacs that may develop
        in or on the kidneys.

        Many simple kidney cysts do not cause symptoms.
        Other cystic conditions may require monitoring
        and medical evaluation.

        Imaging and clinical assessment help doctors
        understand the type of cyst.
        """,
        "source": "KidneyCare AI - Kidney Health Education"
    },

    {
        "title": "Chronic Kidney Disease",
        "content": """
        Chronic kidney disease is a long-term condition
        in which kidney structure or function is abnormal
        for at least three months.

        Blood tests such as eGFR and urine albumin testing
        help assess kidney health.

        A healthcare professional must interpret the
        results together with the patient's medical history.
        """,
        "source": "KidneyCare AI - Kidney Health Education"
    },

    {
        "title": "Serum Creatinine",
        "content": """
        Serum creatinine is a blood test used to help
        assess kidney function.

        Creatinine levels can be affected by muscle mass,
        age, diet, medicines and other factors.

        A single creatinine value does not provide a
        complete diagnosis.
        """,
        "source": "KidneyCare AI - Kidney Health Education"
    },

    {
        "title": "eGFR",
        "content": """
        Estimated glomerular filtration rate, or eGFR,
        estimates how well the kidneys filter blood.

        It is generally calculated using blood creatinine
        and other patient information.

        Doctors interpret eGFR with urine tests, medical
        history and changes over time.
        """,
        "source": "KidneyCare AI - Kidney Health Education"
    },

    {
        "title": "Urine Albumin",
        "content": """
        Urine albumin testing checks whether albumin,
        a type of protein, is present in urine.

        The urine albumin-to-creatinine ratio is commonly
        used to assess albumin leakage.

        Results should be interpreted by a healthcare
        professional.
        """,
        "source": "KidneyCare AI - Kidney Health Education"
    },

    {
        "title": "Kidney Nutrition",
        "content": """
        Kidney nutrition needs differ from person to person.

        Depending on kidney function and laboratory results,
        a person may need to adjust sodium, potassium,
        phosphorus, protein or fluid intake.

        There is no single kidney diet suitable for everyone.

        A renal dietitian or doctor should provide
        individual dietary guidance.
        """,
        "source": "KidneyCare AI - Nutrition Education"
    },

    {
        "title": "Kidney Health Lifestyle",
        "content": """
        General kidney health habits include monitoring
        blood pressure, managing blood glucose when needed,
        avoiding smoking and attending regular health checks.

        Medicines should be used as prescribed.

        Patients should discuss pain medicines and
        supplements with a healthcare professional.
        """,
        "source": "KidneyCare AI - Lifestyle Education"
    },

    {
        "title": "CT Scan Classification",
        "content": """
        CT scans produce detailed images of internal
        body structures.

        Image classification models can produce experimental
        class outputs based on patterns learned during training.

        Model outputs are not a confirmed medical diagnosis.
        A radiologist or qualified doctor must interpret
        the actual scan and clinical information.
        """,
        "source": "KidneyCare AI - AI Model Information"
    }

]


# ----------------------------------------------------------
# TEXT PROCESSING
# ----------------------------------------------------------

def tokenize_text(text):

    return set(
        re.findall(
            r"[a-zA-Z0-9]+",
            text.lower()
        )
    )


# ----------------------------------------------------------
# RETRIEVAL FUNCTION
# ----------------------------------------------------------

def retrieve_knowledge(question, top_k=3):

    question_words = tokenize_text(question)

    scored_documents = []

    for document in KIDNEY_KNOWLEDGE_BASE:

        combined_text = (
            document["title"] + " " + document["content"]
        )

        document_words = tokenize_text(combined_text)

        common_words = question_words.intersection(
            document_words
        )

        if not question_words:
            score = 0
        else:
            score = (
                len(common_words) / len(question_words)
            )

        if score > 0:

            scored_documents.append({
                "title": document["title"],
                "content": document["content"],
                "source": document["source"],
                "score": score
            })

    scored_documents.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return scored_documents[:top_k]


# ----------------------------------------------------------
# MEDICAL SAFETY FILTER
# ----------------------------------------------------------

def is_personal_medical_question(question):

    personal_patterns = [
        r"\bdo i have\b",
        r"\bdo i suffer\b",
        r"\bdiagnose me\b",
        r"\bwhat disease do i have\b",
        r"\bwhat medicine should i take\b",
        r"\bwhich medicine\b",
        r"\bwhat dose\b",
        r"\bshould i stop taking\b",
        r"\binterpret my scan\b",
        r"\bis my scan normal\b",
        r"\bis my creatinine normal\b",
        r"\bwhat should i eat\b",
        r"\bhow much water should i drink\b"
    ]

    lowered = question.lower()

    return any(
        re.search(pattern, lowered)
        for pattern in personal_patterns
    )


# ----------------------------------------------------------
# AI ANSWER GENERATION
# ----------------------------------------------------------

def generate_rag_answer(question, retrieved_documents):

    if not retrieved_documents:

        return (
            "I could not find relevant information in the "
            "KidneyCare AI knowledge base. Please consult "
            "a qualified healthcare professional for "
            "medical questions."
        )

    client = get_ai_client()

    # RETRIEVAL-ONLY FALLBACK

    if client is None:

        answer = (
            "I could not connect to the AI generation service. "
            "Here is the relevant information retrieved "
            "from the KidneyCare AI knowledge base:\n\n"
        )

        for document in retrieved_documents:

            answer += (
                f"### {document['title']}\n"
                f"{document['content']}\n\n"
            )

        return answer

    context = "\n\n".join(
        [
            f"Topic: {document['title']}\n"
            f"Content: {document['content']}\n"
            f"Source: {document['source']}"
            for document in retrieved_documents
        ]
    )

    language = st.session_state.get(
        "language",
        "English"
    )

    system_prompt = f"""
    You are KidneyCare AI, an educational kidney health assistant.

    Answer in {language}.

    Use only the supplied knowledge context.
    If the answer is not supported by the context,
    clearly say that the available information is insufficient.

    Do not diagnose diseases.
    Do not prescribe medicines or treatment.
    Do not provide personal diet or fluid prescriptions.
    Do not interpret individual CT scans or laboratory reports.
    Do not claim that experimental AI outputs confirm disease.

    For personal medical questions, recommend consultation
    with a qualified healthcare professional.

    Keep answers simple, clear and educational.
    Mention relevant source topics when appropriate.
    """

    try:

        response = client.chat.completions.create(
            model=get_secret(
                "OPENAI",
                "model",
                "gpt-4o-mini"
            ),
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": (
                        f"Knowledge context:\n{context}\n\n"
                        f"Question:\n{question}"
                    )
                }
            ],
            temperature=0.2
        )

        return response.choices[0].message.content

    except Exception as error:

        return (
            "The AI service is currently unavailable. "
            "Please try again later.\n\n"
            f"Technical detail: {error}"
        )


# ----------------------------------------------------------
# CHAT HISTORY
# ----------------------------------------------------------

def initialize_chat_history():

    if "kidneycare_chat_history" not in st.session_state:

        st.session_state.kidneycare_chat_history = [
            {
                "role": "assistant",
                "content": (
                    "Hello! Welcome to KidneyCare AI. "
                    "Ask me general questions about kidney "
                    "health, nutrition education and kidney tests."
                )
            }
        ]


# ----------------------------------------------------------
# DISPLAY CHAT HISTORY
# ----------------------------------------------------------

def display_chat_history():

    for message in st.session_state.kidneycare_chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])


# ----------------------------------------------------------
# MAIN AI ASSISTANT PAGE
# ----------------------------------------------------------

def render_kidneycare_chatbot():

    st.title("🤖 KidneyCare AI Assistant")

    st.write(
        "Ask educational questions about kidney health, "
        "common conditions, nutrition and medical tests."
    )

    st.info(
        "This assistant provides educational information only. "
        "It is not a doctor and cannot diagnose or prescribe."
    )

    initialize_chat_history()

    # CHAT HISTORY DISPLAY

    display_chat_history()

    # USER QUESTION

    question = st.chat_input(
        "Ask a kidney health education question..."
    )

    if question:

        st.session_state.kidneycare_chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            # SAFETY CHECK

            if is_personal_medical_question(question):

                answer = (
                    "I can provide general kidney health "
                    "education, but I cannot diagnose your "
                    "condition or recommend personal treatment, "
                    "medicines, diet or fluid amounts.\n\n"
                    "Please discuss your symptoms, scan reports "
                    "and laboratory results with a qualified "
                    "healthcare professional."
                )

                st.markdown(answer)

            else:

                with st.spinner(
                    "Searching kidney health knowledge..."
                ):

                    retrieved_documents = retrieve_knowledge(
                        question,
                        top_k=3
                    )

                    answer = generate_rag_answer(
                        question,
                        retrieved_documents
                    )

                st.markdown(answer)

                # SOURCE REFERENCES

                if retrieved_documents:

                    with st.expander(
                        "📚 Retrieved Knowledge Sources"
                    ):

                        for document in retrieved_documents:

                            st.markdown(
                                f"**{document['title']}**"
                            )

                            st.caption(
                                document["source"]
                            )

            st.session_state.kidneycare_chat_history.append({
                "role": "assistant",
                "content": answer
            })

    # CLEAR CHAT

    st.divider()

    if st.button(
        "🗑️ Clear Chat History",
        use_container_width=True
    ):

        st.session_state.kidneycare_chat_history = []

        st.rerun()

    st.caption(
        "KidneyCare AI | Educational AI Assistant"
    )


# ===================== END OF PART 8 ======================

# ==========================================================
# PART 9 - MEDICAL REPORT, PDF DOWNLOAD & EMAIL
# ==========================================================

import streamlit as st
import sqlite3
import json
import os
import tempfile
import smtplib

from datetime import datetime
from io import BytesIO
from email.message import EmailMessage


# ----------------------------------------------------------
# GET PATIENT SCAN RECORDS
# ----------------------------------------------------------

def get_patient_scan_records(patient_id):

    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM scan_history
        WHERE patient_id = ?
        ORDER BY created_at DESC
        """,
        (patient_id,)
    )

    records = [
        dict(row)
        for row in cursor.fetchall()
    ]

    conn.close()

    return records


# ----------------------------------------------------------
# PDF GENERATION
# ----------------------------------------------------------

def generate_medical_pdf():

    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.styles import (
            getSampleStyleSheet,
            ParagraphStyle
        )
        from reportlab.lib.enums import TA_CENTER
        from reportlab.platypus import (
            SimpleDocTemplate,
            Paragraph,
            Spacer,
            Table,
            TableStyle,
            PageBreak
        )
    except ImportError:
        raise RuntimeError(
            "ReportLab is not installed. Run: pip install reportlab"
        )

    patient = st.session_state.get("patient", {})

    patient_id = st.session_state.get("patient_id")

    if not patient_id:
        raise ValueError("Patient ID is missing.")

    scan_records = get_patient_scan_records(patient_id)

    medical_records = fetch_patient_medical_records(
        patient_id
    )

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=22,
        textColor=colors.HexColor("#12627C"),
        alignment=TA_CENTER,
        spaceAfter=15
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#12627C"),
        spaceBefore=14,
        spaceAfter=8
    )

    normal_style = styles["BodyText"]

    story = []

    # ------------------------------------------------------
    # HEADER
    # ------------------------------------------------------

    story.append(
        Paragraph(
            "KIDNEYCARE AI",
            title_style
        )
    )

    story.append(
        Paragraph(
            "Patient Health Information Report",
            ParagraphStyle(
                "Subtitle",
                parent=styles["Normal"],
                alignment=TA_CENTER,
                fontSize=12
            )
        )
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "1. Patient Information",
            heading_style
        )
    )

    patient_data = [
        ["Field", "Details"],
        ["Patient Name", str(patient.get("name", "Not provided"))],
        ["Patient ID", str(patient_id)],
        ["Email", str(patient.get("email", "Not provided"))],
        ["Age", str(patient.get("age", "Not provided"))],
        ["Gender", str(patient.get("gender", "Not provided"))],
        ["Blood Group", str(patient.get("blood_group", "Not provided"))],
        ["Mobile", str(patient.get("mobile", "Not provided"))],
        ["City", str(patient.get("city", "Not provided"))],
        ["State", str(patient.get("state", "Not provided"))]
    ]

    patient_table = Table(
        patient_data,
        colWidths=[150, 330]
    )

    patient_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#12627C")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 8),
            ("VALIGN", (0, 0), (-1, -1), "TOP")
        ])
    )

    story.append(patient_table)

    # ------------------------------------------------------
    # MEDICAL BACKGROUND
    # ------------------------------------------------------

    story.append(
        Paragraph(
            "2. Medical Background",
            heading_style
        )
    )

    background_data = [
        ["Medical Information", "Patient Details"],
        ["Diabetes", str(patient.get("diabetes", "Not provided"))],
        ["Blood Pressure", str(patient.get("blood_pressure", "Not provided"))],
        ["Heart Disease", str(patient.get("heart_disease", "Not provided"))],
        ["Thyroid", str(patient.get("thyroid", "Not provided"))],
        [
            "Previous Kidney Disease",
            str(patient.get("previous_kidney_disease", "Not provided"))
        ],
        ["Medications", str(patient.get("medications", "Not provided"))],
        ["Allergies", str(patient.get("allergies", "Not provided"))],
        [
            "Family History",
            str(patient.get("family_history", "Not provided"))
        ]
    ]

    background_table = Table(
        background_data,
        colWidths=[180, 300]
    )

    background_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#12627C")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 7),
            ("VALIGN", (0, 0), (-1, -1), "TOP")
        ])
    )

    story.append(background_table)

    # ------------------------------------------------------
    # MEDICAL RECORDS
    # ------------------------------------------------------

    story.append(
        Paragraph(
            "3. Medical Test Records",
            heading_style
        )
    )

    if medical_records:

        medical_data = [
            ["Date", "Test", "Result"]
        ]

        for record in medical_records:

            medical_data.append([
                str(record.get("record_date", "")),
                str(record.get("record_type", "")),
                str(record.get("record_value", ""))
            ])

        medical_table = Table(
            medical_data,
            colWidths=[100, 180, 200],
            repeatRows=1
        )

        medical_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0),
                 colors.HexColor("#12627C")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 7),
                ("VALIGN", (0, 0), (-1, -1), "TOP")
            ])
        )

        story.append(medical_table)

    else:

        story.append(
            Paragraph(
                "No medical test records have been added.",
                normal_style
            )
        )

    # ------------------------------------------------------
    # CT SCAN RESULTS
    # ------------------------------------------------------

    story.append(
        Paragraph(
            "4. CT Scan Classification History",
            heading_style
        )
    )

    if scan_records:

        scan_data = [
            ["Date", "Scan Name", "Model Output"]
        ]

        for record in scan_records:

            scan_data.append([
                str(record.get("created_at", "")),
                str(record.get("scan_name", "")),
                str(record.get("prediction", ""))
            ])

        scan_table = Table(
            scan_data,
            colWidths=[150, 170, 160],
            repeatRows=1
        )

        scan_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0),
                 colors.HexColor("#12627C")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 7),
                ("VALIGN", (0, 0), (-1, -1), "TOP")
            ])
        )

        story.append(scan_table)

        # Latest model comparison

        latest = scan_records[0]

        try:

            model_results = json.loads(
                latest.get("model_results", "{}")
            )

            story.append(
                Paragraph(
                    "Latest Three-Model Comparison",
                    heading_style
                )
            )

            comparison_data = [
                ["Model", "Classification Output"]
            ]

            for model_name, result in model_results.items():

                comparison_data.append([
                    str(model_name),
                    str(result.get("prediction", "Not available"))
                ])

            comparison_table = Table(
                comparison_data,
                colWidths=[200, 280]
            )

            comparison_table.setStyle(
                TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0),
                     colors.HexColor("#12627C")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("PADDING", (0, 0), (-1, -1), 7)
                ])
            )

            story.append(comparison_table)

        except Exception:
            story.append(
                Paragraph(
                    "Detailed model comparison is unavailable.",
                    normal_style
                )
            )

    else:

        story.append(
            Paragraph(
                "No CT scan analysis records are available.",
                normal_style
            )
        )

    # ------------------------------------------------------
    # DISCLAIMER
    # ------------------------------------------------------

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "5. Important Medical Disclaimer",
            heading_style
        )
    )

    story.append(
        Paragraph(
            """
            This document is an application-generated patient
            information summary. Experimental AI classification
            outputs are not confirmed diagnoses. Model scores
            are not calibrated medical probabilities.
            This report does not replace radiologist interpretation,
            clinical evaluation or professional medical advice.
            Please consult a qualified healthcare professional.
            """,
            normal_style
        )
    )

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            "Report Generated: "
            + datetime.now().strftime("%d-%m-%Y %H:%M"),
            normal_style
        )
    )

    story.append(Spacer(1, 10))

    story.append(
        Paragraph(
            "KidneyCare AI | Patient Information Report",
            ParagraphStyle(
                "Footer",
                parent=styles["Normal"],
                alignment=TA_CENTER,
                textColor=colors.grey
            )
        )
    )

    document.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# ----------------------------------------------------------
# EMAIL PDF REPORT
# ----------------------------------------------------------

def email_medical_report(pdf_data, recipient):

    settings = get_smtp_settings()

    required = [
        settings["host"],
        settings["username"],
        settings["password"],
        settings["sender"]
    ]

    if not all(required):

        return False, (
            "SMTP email service is not configured. "
            "Check secrets.toml."
        )

    patient = st.session_state.get("patient", {})

    message = EmailMessage()

    message["Subject"] = "KidneyCare AI - Patient Information Report"

    message["From"] = settings["sender"]

    message["To"] = recipient

    message.set_content(
        f"""
Hello {patient.get('name', 'Patient')},

Your KidneyCare AI patient information report
is attached to this email.

Please discuss the medical information and
experimental scan outputs with your doctor.

Regards,
KidneyCare AI Team
"""
    )

    message.add_attachment(
        pdf_data,
        maintype="application",
        subtype="pdf",
        filename="KidneyCare_Medical_Report.pdf"
    )

    try:

        with smtplib.SMTP(
            settings["host"],
            settings["port"]
        ) as server:

            server.starttls()

            server.login(
                settings["username"],
                settings["password"]
            )

            server.send_message(message)

        return True, "Report email sent successfully."

    except Exception as error:

        return False, str(error)


# ----------------------------------------------------------
# MAIN MEDICAL REPORT PAGE
# ----------------------------------------------------------

def render_medical_report_page():

    st.title("📄 Medical Report Center")

    st.write(
        "Generate, download and email your "
        "KidneyCare AI patient information report."
    )

    if not st.session_state.get("logged_in", False):

        st.warning(
            "Please log in to generate your patient report."
        )
        return

    patient = st.session_state.get("patient", {})

    st.subheader("Patient Information")

    col1, col2 = st.columns(2)

    with col1:

        st.write(
            f"**Patient Name:** {patient.get('name', '')}"
        )

        st.write(
            f"**Patient ID:** {st.session_state.patient_id}"
        )

    with col2:

        st.write(
            f"**Email:** {patient.get('email', '')}"
        )

        st.write(
            f"**Age:** {patient.get('age', '')}"
        )

    st.divider()

    st.subheader("Report Contents")

    st.markdown(
        """
        - Patient personal information
        - Medical background
        - Medical test history
        - CT scan classification history
        - Latest three-model comparison
        - Medical disclaimer
        """
    )

    if st.button(
        "📄 Generate Medical PDF",
        use_container_width=True
    ):

        try:

            with st.spinner("Generating PDF report..."):

                pdf_data = generate_medical_pdf()

                st.session_state.generated_pdf = pdf_data

            st.success("PDF report generated successfully!")

        except Exception as error:

            st.error(f"PDF generation failed: {error}")

    # DOWNLOAD PDF

    pdf_data = st.session_state.get("generated_pdf")

    if pdf_data:

        st.download_button(
            label="⬇️ Download Medical Report PDF",
            data=pdf_data,
            file_name="KidneyCare_Medical_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

        st.divider()

        # EMAIL REPORT

        st.subheader("📧 Email Medical Report")

        registered_email = patient.get("email", "")

        recipient = st.text_input(
            "Registered Email Address",
            value=registered_email,
            key="report_email_recipient"
        )

        consent = st.checkbox(
            "I confirm that I want to send my patient "
            "information report to this email address."
        )

        if st.button(
            "Send Report to Email",
            use_container_width=True
        ):

            if not consent:

                st.error("Please confirm email consent.")

            elif recipient.lower().strip() != registered_email.lower().strip():

                st.error(
                    "Please use the registered patient email address."
                )

            else:

                success, message = email_medical_report(
                    pdf_data,
                    recipient
                )

                if success:
                    st.success(message)
                else:
                    st.error(message)

    st.warning(
        "This report is an information summary, not a "
        "medical diagnosis. Protect your PDF because it "
        "contains sensitive patient information."
    )


# ===================== END OF PART 9 ======================

# ==========================================================
# PART 10 - KIDNEYCARE AI ANALYTICS DASHBOARD
# ==========================================================

import streamlit as st
import pandas as pd
import sqlite3
import json

from datetime import datetime


# ----------------------------------------------------------
# GET ALL SCAN RECORDS
# ----------------------------------------------------------

def get_all_scan_records():

    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM scan_history
        ORDER BY created_at DESC
        """
    )

    records = [
        dict(row)
        for row in cursor.fetchall()
    ]

    conn.close()

    return records


# ----------------------------------------------------------
# PREPARE SCAN DATA
# ----------------------------------------------------------

def prepare_scan_dataframe(records):

    if not records:
        return pd.DataFrame()

    dataframe = pd.DataFrame(records)

    if "created_at" in dataframe.columns:

        dataframe["created_at"] = pd.to_datetime(
            dataframe["created_at"],
            errors="coerce"
        )

    return dataframe


# ----------------------------------------------------------
# CLASS-WISE STATISTICS
# ----------------------------------------------------------

def calculate_class_statistics(dataframe):

    if dataframe.empty:
        return {}

    if "prediction" not in dataframe.columns:
        return {}

    return dataframe["prediction"].value_counts().to_dict()


# ----------------------------------------------------------
# THREE MODEL AGREEMENT STATISTICS
# ----------------------------------------------------------

def calculate_model_statistics(records):

    model_statistics = {
        "Model 1": {},
        "Model 2": {},
        "Model 3": {}
    }

    for record in records:

        try:

            results = json.loads(
                record.get("model_results", "{}")
            )

            for model_name, result in results.items():

                prediction = result.get("prediction")

                if model_name not in model_statistics:
                    model_statistics[model_name] = {}

                if prediction:

                    model_statistics[model_name][prediction] = (
                        model_statistics[model_name].get(
                            prediction, 0
                        ) + 1
                    )

        except Exception:
            continue

    return model_statistics


# ----------------------------------------------------------
# DASHBOARD SUMMARY CARDS
# ----------------------------------------------------------

def render_analytics_summary(dataframe, records):

    total_scans = len(dataframe)

    unique_patients = (
        dataframe["patient_id"].nunique()
        if "patient_id" in dataframe.columns
        else 0
    )

    total_classes = (
        dataframe["prediction"].nunique()
        if "prediction" in dataframe.columns
        else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Scans",
        total_scans
    )

    col2.metric(
        "Patients with Scans",
        unique_patients
    )

    col3.metric(
        "Prediction Classes",
        total_classes
    )

    col4.metric(
        "Model Records",
        len(records) * 3
    )


# ----------------------------------------------------------
# CLASS DISTRIBUTION CHART
# ----------------------------------------------------------

def render_class_distribution(dataframe):

    st.subheader("📊 Class-wise Prediction Distribution")

    if dataframe.empty:
        st.info("No prediction data available.")
        return

    class_statistics = calculate_class_statistics(
        dataframe
    )

    if not class_statistics:
        st.info("No classification records found.")
        return

    chart_df = pd.DataFrame({
        "Class": list(class_statistics.keys()),
        "Number of Predictions": list(
            class_statistics.values()
        )
    })

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Prediction Distribution**")

        st.bar_chart(
            chart_df.set_index("Class")
        )

    with col2:

        st.markdown("**Class Summary**")

        st.dataframe(
            chart_df,
            use_container_width=True,
            hide_index=True
        )


# ----------------------------------------------------------
# THREE MODEL COMPARISON CHART
# ----------------------------------------------------------

def render_three_model_analytics(records):

    st.subheader("🧠 Three Model Prediction Comparison")

    statistics = calculate_model_statistics(
        records
    )

    rows = []

    for model_name, class_counts in statistics.items():

        for class_name, count in class_counts.items():

            rows.append({
                "Model": model_name,
                "Class": class_name,
                "Predictions": count
            })

    if not rows:

        st.info("Model comparison data is not available.")
        return

    comparison_df = pd.DataFrame(rows)

    pivot_df = comparison_df.pivot_table(
        index="Class",
        columns="Model",
        values="Predictions",
        aggfunc="sum",
        fill_value=0
    )

    st.bar_chart(pivot_df)

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "These values represent model output counts, "
        "not model accuracy."
    )


# ----------------------------------------------------------
# DATE-WISE ANALYSIS
# ----------------------------------------------------------

def render_date_wise_analytics(dataframe):

    st.subheader("📅 Date-wise Scan Activity")

    if dataframe.empty:
        st.info("No scan activity available.")
        return

    if "created_at" not in dataframe.columns:
        st.info("Scan dates are unavailable.")
        return

    date_df = dataframe.dropna(
        subset=["created_at"]
    ).copy()

    if date_df.empty:
        st.info("No valid scan dates available.")
        return

    date_df["Scan Date"] = (
        date_df["created_at"].dt.date.astype(str)
    )

    daily_activity = (
        date_df.groupby("Scan Date")
        .size()
        .reset_index(name="Number of Scans")
    )

    st.line_chart(
        daily_activity.set_index("Scan Date")
    )

    st.dataframe(
        daily_activity,
        use_container_width=True,
        hide_index=True
    )


# ----------------------------------------------------------
# RECENT SCAN ACTIVITY
# ----------------------------------------------------------

def render_recent_scan_activity(dataframe):

    st.subheader("🕒 Recent Scan Activity")

    if dataframe.empty:
        st.info("No scan records found.")
        return

    display_columns = [
        column
        for column in [
            "patient_id",
            "scan_name",
            "prediction",
            "created_at"
        ]
        if column in dataframe.columns
    ]

    recent_df = dataframe[display_columns].head(10)

    st.dataframe(
        recent_df,
        use_container_width=True,
        hide_index=True
    )


# ----------------------------------------------------------
# MEDICAL RECORD ANALYTICS
# ----------------------------------------------------------

def render_medical_record_analytics():

    st.subheader("📋 Medical Record Statistics")

    conn = sqlite3.connect(DB_NAME)

    medical_df = pd.read_sql_query(
        """
        SELECT record_type, COUNT(*) AS total_records
        FROM medical_history
        GROUP BY record_type
        """,
        conn
    )

    conn.close()

    if medical_df.empty:

        st.info("No medical records available.")
        return

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Total Medical Records",
            int(medical_df["total_records"].sum())
        )

    with col2:

        st.metric(
            "Record Categories",
            len(medical_df)
        )

    st.bar_chart(
        medical_df.set_index("record_type")
    )

    st.dataframe(
        medical_df,
        use_container_width=True,
        hide_index=True
    )


# ----------------------------------------------------------
# DOWNLOAD ANALYTICS
# ----------------------------------------------------------

def render_analytics_download(dataframe):

    st.subheader("⬇️ Download Analytics Data")

    if dataframe.empty:

        st.info("No data available for download.")
        return

    csv_data = dataframe.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Scan Analytics CSV",
        data=csv_data,
        file_name="KidneyCare_Analytics.csv",
        mime="text/csv",
        use_container_width=True
    )


# ----------------------------------------------------------
# MAIN ANALYTICS DASHBOARD
# ----------------------------------------------------------

def render_analytics_dashboard():

    st.title("📈 KidneyCare AI Analytics Dashboard")

    st.write(
        "Explore scan activity, classification outputs "
        "and medical record statistics."
    )

    st.info(
        "Analytics are generated from records stored in "
        "the application database. They do not represent "
        "clinical outcomes or validated model accuracy."
    )

    # Load data

    records = get_all_scan_records()

    dataframe = prepare_scan_dataframe(records)

    st.divider()

    # Summary cards

    render_analytics_summary(
        dataframe,
        records
    )

    st.divider()

    # Tabs

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Predictions",
        "🧠 Model Comparison",
        "📅 Scan Activity",
        "📋 Medical Records"
    ])

    with tab1:

        render_class_distribution(
            dataframe
        )

    with tab2:

        render_three_model_analytics(
            records
        )

    with tab3:

        render_date_wise_analytics(
            dataframe
        )

        st.divider()

        render_recent_scan_activity(
            dataframe
        )

    with tab4:

        render_medical_record_analytics()

    st.divider()

    render_analytics_download(
        dataframe
    )

    st.caption(
        "KidneyCare AI | Analytics and Reporting"
    )


# ===================== END OF PART 10 ======================

# ==========================================
# PART 11 - FINAL PAGE INTEGRATION
# ==========================================

def render_patient_dashboard():
    st.title("🏠 Patient Dashboard")
    st.write("Welcome to your KidneyCare AI dashboard.")

    if not st.session_state.get("logged_in", False):
        st.warning("Please login to access your dashboard.")
        return

    patient = st.session_state.get("patient", {})
    st.subheader(f"Hello, {patient.get('name', 'Patient')}!")

    scans = get_scan_history(st.session_state.patient_id)
    records = fetch_patient_medical_records(st.session_state.patient_id)

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total CT Scans", len(scans))

    with col2:
        st.metric("Medical Records", len(records))

    st.info("Use the sidebar to access your kidney health features.")

    if scans:
        st.subheader("Recent Scan History")
        st.dataframe(
            pd.DataFrame(scans),
            use_container_width=True
        )


def render_settings_page():
    st.title("⚙️ Settings & Help")

    st.subheader("Language Settings")
    language = st.selectbox(
        "Choose Language",
        ["English", "Tamil"],
        index=0 if st.session_state.language == "English" else 1
    )

    st.session_state.language = language

    st.divider()

    st.subheader("About KidneyCare AI")
    st.write(
        "KidneyCare AI is an educational and research-oriented "
        "application that demonstrates kidney CT image classification."
    )

    st.warning(
        "This application is not a substitute for professional "
        "medical diagnosis or treatment."
    )

    st.divider()

    if st.button("Logout", use_container_width=True):
        patient_logout()
        st.rerun()


def render_sidebar():

    st.sidebar.title("🩺 KidneyCare AI")
    st.sidebar.caption("Smart Kidney Health Assistant")

    all_pages = [
        "Welcome",
        "Patient Login",
        "Patient Dashboard",
        "CT Scan Analysis",
        "Medical Report",
        "Patient History",
        "Education Studio",
        "Hospital Directory",
        "AI Assistant",
        "Analytics Dashboard",
        "Settings & Help"
    ]

    public_pages = [
        "Welcome",
        "Patient Login",
        "Education Studio",
        "Hospital Directory"
    ]

    if st.session_state.get("logged_in", False):
        available_pages = all_pages
    else:
        available_pages = public_pages

    current_page = st.session_state.get("page", "Welcome")

    if current_page not in available_pages:
        current_page = "Welcome"

    selected_page = st.sidebar.radio(
        "Navigation",
        available_pages,
        index=available_pages.index(current_page)
    )

    st.session_state.page = selected_page

    st.sidebar.divider()
    st.sidebar.caption("KidneyCare AI | AI & DS Project")


def main():

    render_sidebar()

    page = st.session_state.get("page", "Welcome")

    if page == "Welcome":
        render_welcome_page()

    elif page == "Patient Login":
        render_patient_login_page()

    elif page == "Patient Dashboard":
        render_patient_dashboard()

    elif page == "CT Scan Analysis":
        render_ct_scan_page()

    elif page == "Medical Report":
        render_medical_report_page()

    elif page == "Patient History":
        render_patient_history()

    elif page == "Education Studio":
        render_education_studio()

    elif page == "Hospital Directory":
        render_hospital_directory()

    elif page == "AI Assistant":
        render_kidneycare_chatbot()

    elif page == "Analytics Dashboard":
        render_analytics_dashboard()

    elif page == "Settings & Help":
        render_settings_page()

    show_footer()


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":
    main()



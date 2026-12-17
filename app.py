import io, os, tempfile, smtplib
from datetime import datetime
from email.message import EmailMessage
from urllib.parse import quote

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
from huggingface_hub import hf_hub_download
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from gtts import gTTS

try:
    from rag_engine import answer_question
except Exception:
    answer_question = None

st.set_page_config(
    page_title="KidneyCare AI | SIT",
    page_icon="🩺",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background:#F5F8FC!important;
    color:#26374A!important;
}
.main .block-container {
    max-width:1250px;
    padding:1.5rem 2rem;
}
h1,h2,h3,h4 {
    color:#173B5B!important;
}
p,li,label {
    color:#34495E!important;
}
[data-testid="stSidebar"] {
    background:#EAF1F8!important;
}
[data-testid="stSidebar"] * {
    color:#173B5B!important;
}
.stTextInput input,
.stTextArea textarea,
.stNumberInput input,
.stDateInput input,
.stTimeInput input {
    background:#FFF!important;
    color:#26374A!important;
    -webkit-text-fill-color:#26374A!important;
    border:1px solid #C5D3E0!important;
    border-radius:9px!important;
    caret-color:#087F83!important;
}
.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color:#8493A5!important;
    -webkit-text-fill-color:#8493A5!important;
    opacity:1!important;
}
.stSelectbox div[data-baseweb="select"]>div,
.stMultiSelect div[data-baseweb="select"]>div {
    background:#FFF!important;
    color:#26374A!important;
    border:1px solid #C5D3E0!important;
}
.stSelectbox div[data-baseweb="select"] *,
.stMultiSelect div[data-baseweb="select"] * {
    color:#26374A!important;
}
[data-baseweb="popover"],
[data-baseweb="menu"] {
    background:#FFF!important;
}
[data-baseweb="menu"] * {
    color:#26374A!important;
}
div[data-testid="stForm"] {
    background:#FFF!important;
    border:1px solid #DCE5EF!important;
    border-radius:14px!important;
    padding:20px!important;
}
.stButton>button,
.stFormSubmitButton>button,
.stDownloadButton>button {
    background:#087F83!important;
    color:#FFF!important;
    border:0!important;
    border-radius:9px!important;
    font-weight:600!important;
}
.stButton>button *,
.stFormSubmitButton>button *,
.stDownloadButton>button * {
    color:#FFF!important;
}
[data-testid="stMetric"] {
    background:#FFF!important;
    border:1px solid #DCE5EF!important;
    border-radius:12px!important;
    padding:15px!important;
}
[data-testid="stMetricValue"] {
    color:#087F83!important;
}
[data-testid="stFileUploader"] {
    background:#FFF!important;
    border:1px dashed #9CB6CC!important;
    border-radius:12px!important;
    padding:12px!important;
}
[data-testid="stChatMessage"] {
    background:#FFF!important;
    border:1px solid #DCE5EF!important;
    border-radius:12px!important;
}
[data-testid="stChatInput"] {
    background:#FFF!important;
    border:1px solid #C5D3E0!important;
}
[data-testid="stChatInput"] textarea {
    background:#FFF!important;
    color:#26374A!important;
    -webkit-text-fill-color:#26374A!important;
}
.hero {
    background:linear-gradient(120deg,#DDEBF7,#DDF3F0);
    border:1px solid #D1E3EC;
    border-radius:18px;
    padding:28px;
    text-align:center;
    margin-bottom:20px;
}
.hero h1,.hero h2,.hero p {
    color:#173B5B!important;
}
.card {
    background:#FFF;
    border:1px solid #DCE5EF;
    border-radius:14px;
    padding:18px;
    margin-bottom:12px;
}
.card h3 {
    color:#087F83!important;
}
.step {
    color:#087F83;
    font-weight:700;
    letter-spacing:.04em;
    text-transform:uppercase;
    font-size:12px;
}
.footer {
    text-align:center;
    color:#64748B;
    padding:20px;
}
</style>
""", unsafe_allow_html=True)


REPO_ID = "kanish210107/kidneycare-models"

MODEL_FILES = [
    "CT_kidney_classification(1).h5",
    "CT_Kidney_Classification (2).h5",
    "CT_kidney_classification(3).h5"
]

CLASS_NAMES = ["Cyst", "Normal", "Stone", "Tumor"]
IMAGE_SIZE = (224, 224)

STEPS = [
    "Welcome",
    "Patient Details",
    "CT Scan Analysis",
    "Assessment",
    "Care Guidance",
    "Hospital Finder",
    "Medical Report",
    "Report Assistant"
]

DEFAULTS = {
    "step": "Welcome",
    "patient": {},
    "scan_results": None,
    "scan_labels": None,
    "scan_prediction": None,
    "scan_filename": None,
    "history": [],
    "uploaded_report_text": "",
    "chat": [],
    "last_answer": "",
    "report_pdf": None,
    "voice_transcript": ""
}

for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def secret(name, default=None):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return os.getenv(name, default)


def go(name):
    st.session_state.step = name
    st.rerun()


def ready():
    return bool(st.session_state.patient.get("name"))


@st.cache_resource(show_spinner="Loading three kidney classification models...")
def load_models():

    token = secret("HF_TOKEN")

    if not token:
        raise RuntimeError("HF_TOKEN is missing in Streamlit Secrets.")

    loaded = []

    for filename in MODEL_FILES:

        path = hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            token=token,
            repo_type="model"
        )

        loaded.append(
            tf.keras.models.load_model(path, compile=False)
        )

    return loaded


def predict_all(image, models):

    image = image.convert("RGB").resize(IMAGE_SIZE)

    x = np.asarray(image, dtype=np.float32) / 255.0
    x = np.expand_dims(x, axis=0)

    results = []

    for model in models:

        output = np.asarray(
            model.predict(x, verbose=0)
        ).reshape(-1)

        if len(output) != 4:
            raise ValueError(
                f"Expected 4 class outputs, received {len(output)}"
            )

        results.append(output)

    labels = [
        CLASS_NAMES[int(np.argmax(x))]
        for x in results
    ]

    votes = {
        c: labels.count(c)
        for c in CLASS_NAMES
    }

    winner = max(votes, key=votes.get)

    return results, labels, winner


def make_pdf():

    p = st.session_state.patient

    buff = io.BytesIO()

    doc = SimpleDocTemplate(
        buff,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36
    )

    styles = getSampleStyleSheet()

    title = ParagraphStyle(
        "KC",
        parent=styles["Title"],
        textColor=colors.HexColor("#173B5B"),
        alignment=TA_CENTER
    )

    story = [
        Paragraph("KidneyCare AI – Patient Summary", title),
        Spacer(1, 8),
        Paragraph(
            "Sethu Institute of Technology · Department of AI & DS",
            styles["Normal"]
        ),
        Spacer(1, 14),
        Paragraph("Patient Details", styles["Heading2"])
    ]

    data = [["Field", "Details"]] + [
        [str(k), str(v or "-")]
        for k, v in p.items()
    ]

    table = Table(data, colWidths=[145, 365])

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#173B5B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), .5, colors.HexColor("#DCE5EF")),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "TOP")
    ]))

    story += [
        table,
        Spacer(1, 14),
        Paragraph("CT Scan Classification", styles["Heading2"])
    ]

    story.append(
        Paragraph(
            "Majority-vote class: <b>" +
            str(st.session_state.scan_prediction or "Not performed") +
            "</b>",
            styles["Normal"]
        )
    )

    if st.session_state.scan_results:

        rows = [
            ["Model", "Predicted class", "Top raw output score"]
        ]

        for i, (r, label) in enumerate(
            zip(
                st.session_state.scan_results,
                st.session_state.scan_labels
            ),
            1
        ):

            rows.append([
                f"Model {i}",
                label,
                f"{float(np.max(r))*100:.2f}%"
            ])

        mt = Table(rows, colWidths=[90, 190, 230])

        mt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDF3F0")),
            ("GRID", (0, 0), (-1, -1), .5, colors.HexColor("#DCE5EF")),
            ("PADDING", (0, 0), (-1, -1), 6)
        ]))

        story += [Spacer(1, 8), mt]

    story += [
        Spacer(1, 14),
        Paragraph("Measurements and staging", styles["Heading2"]),
        Paragraph(
            "Lesion size, side, anatomical location and clinical stage "
            "are not determined by the current four-class classification "
            "models. No measurement or stage is reported because a "
            "validated segmentation/localization model and clinical "
            "assessment are not connected.",
            styles["Normal"]
        ),
        Spacer(1, 10),
        Paragraph("Clinical disclaimer", styles["Heading2"]),
        Paragraph(
            "This is an educational AI-assisted summary, not a diagnosis, "
            "prescription or treatment plan. A qualified radiologist/"
            "urologist/nephrologist must review the original imaging and "
            "relevant clinical tests.",
            styles["Normal"]
        ),
        Spacer(1, 10),
        Paragraph(
            "Generated: " + datetime.now().strftime("%d-%m-%Y %H:%M"),
            styles["Italic"]
        )
    ]

    doc.build(story)

    buff.seek(0)

    return buff.getvalue()


def send_email(recipient, pdf):

    host = secret("SMTP_HOST")
    port = int(secret("SMTP_PORT", 587))
    username = secret("SMTP_USERNAME")
    password = secret("SMTP_PASSWORD")
    sender = secret("SMTP_FROM", username)

    if not all([host, username, password, sender]):
        raise RuntimeError(
            "SMTP settings are missing in Streamlit Secrets."
        )

    msg = EmailMessage()

    msg["Subject"] = "Your KidneyCare AI Medical Summary"
    msg["From"] = sender
    msg["To"] = recipient

    msg.set_content(
        "Your KidneyCare AI summary is attached. "
        "This is an educational report, not a diagnosis."
    )

    msg.add_attachment(
        pdf,
        maintype="application",
        subtype="pdf",
        filename="KidneyCare_AI_Report.pdf"
    )

    with smtplib.SMTP(host, port) as server:
        server.starttls()
        server.login(username, password)
        server.send_message(msg)


def transcribe(audio):

    from groq import Groq

    key = secret("GROQ_API_KEY")

    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is missing in Secrets."
        )

    client = Groq(api_key=key)

    with tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    ) as f:

        f.write(audio.getvalue())
        path = f.name

    try:

        with open(path, "rb") as f:

            result = client.audio.transcriptions.create(
                file=(os.path.basename(path), f.read()),
                model="whisper-large-v3-turbo",
                response_format="text"
            )

        return str(result)

    finally:

        try:
            os.remove(path)
        except OSError:
            pass


def speak(text, language):

    b = io.BytesIO()

    gTTS(
        text=text,
        lang="ta" if language == "Tamil" else "en"
    ).write_to_fp(b)

    b.seek(0)

    return b.getvalue()


st.markdown("""
<div class="hero">
<h1>🩺 KidneyCare AI</h1>
<h2>Smart Kidney Health Support Platform</h2>
<p>Sethu Institute of Technology · Department of Artificial Intelligence & Data Science</p>
</div>
""", unsafe_allow_html=True)


with st.sidebar:

    st.markdown("## 🩺 KidneyCare AI")
    st.caption("Patient journey")

    for i, s in enumerate(STEPS, 1):

        if st.button(
            f"{i:02d}  {s}",
            key="nav_" + s,
            use_container_width=True
        ):
            go(s)

    st.divider()

    if ready():
        st.success(
            "Patient: " + st.session_state.patient["name"]
        )

    st.caption(
        "Educational prototype · Clinician review required"
    )


step = st.session_state.step
pos = STEPS.index(step)

st.progress(
    (pos + 1) / len(STEPS),
    text=f"Step {pos+1} of {len(STEPS)} · {step}"
)


if step == "Welcome":

    st.markdown(
        '<div class="step">Step 01 · Welcome</div>',
        unsafe_allow_html=True
    )

    st.title(
        "Understand kidney health. Take the next informed step."
    )

    st.write(
        "A guided experience for kidney CT classification, "
        "patient information, medical education, hospital search "
        "and report assistance."
    )

    video = "assets/kidney_awareness.mp4"

    if os.path.exists(video):
        st.video(video)
    else:
        st.info(
            "Awareness video placeholder. Add an approved video "
            "at assets/kidney_awareness.mp4 to display it here."
        )

    cols = st.columns(3)

    for col, title, desc in zip(
        cols,
        ["Kidney stones", "Kidney cysts", "Kidney tumors"],
        [
            "Learn about stone formation, symptoms and assessment.",
            "Understand simple and complex cysts.",
            "Learn why kidney masses need specialist interpretation."
        ]
    ):

        with col:

            st.markdown(
                f'<div class="card"><h3>{title}</h3>'
                f'<p>{desc}</p></div>',
                unsafe_allow_html=True
            )

    st.markdown("""
    <div class="card">
    <h3>Early awareness. Better care.</h3>
    <p>Timely medical evaluation can help people understand their
    condition and available care. This platform does not promise recovery.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.button(
        "Get Started →",
        type="primary",
        use_container_width=True
    ):
        go("Patient Details")


elif step == "Patient Details":

    st.markdown(
        '<div class="step">Step 02 · Patient registration</div>',
        unsafe_allow_html=True
    )

    st.title("Patient Details")

    old = st.session_state.patient

    with st.form("patient_form"):

        c1, c2 = st.columns(2)

        with c1:

            name = st.text_input(
                "Full name",
                value=old.get("name", "")
            )

            age = st.number_input(
                "Age",
                1,
                120,
                int(old.get("age", 25))
            )

            gender = st.selectbox(
                "Gender",
                ["Select", "Female", "Male", "Other"],
                index=["Select", "Female", "Male", "Other"].index(
                    old.get("gender", "Select")
                )
            )

            email = st.text_input(
                "Email address",
                value=old.get("email", "")
            )

            phone = st.text_input(
                "Phone number",
                value=old.get("phone", "")
            )

        with c2:

            city = st.text_input(
                "City / PIN code",
                value=old.get("city", "")
            )

            diabetes = st.selectbox(
                "Diabetes history",
                ["No", "Yes", "Not sure"],
                index=["No", "Yes", "Not sure"].index(
                    old.get("diabetes", "No")
                )
            )

            bp = st.selectbox(
                "Blood pressure history",
                ["No", "Yes", "Not sure"],
                index=["No", "Yes", "Not sure"].index(
                    old.get("bp", "No")
                )
            )

            kidney_history = st.selectbox(
                "Previous kidney condition",
                ["No", "Yes", "Not sure"],
                index=["No", "Yes", "Not sure"].index(
                    old.get("kidney_history", "No")
                )
            )

        allergies = st.text_area(
            "Allergies",
            value=old.get("allergies", "")
        )

        symptoms = st.text_area(
            "Current symptoms",
            value=old.get("symptoms", "")
        )

        submit = st.form_submit_button(
            "Save details and continue →",
            use_container_width=True
        )

    if submit:

        if not name.strip() or gender == "Select" or not city.strip():

            st.error(
                "Name, gender and city/PIN code are required."
            )

        elif email and "@" not in email:

            st.error("Enter a valid email address.")

        else:

            st.session_state.patient = {
                "name": name.strip(),
                "age": age,
                "gender": gender,
                "email": email.strip(),
                "phone": phone.strip(),
                "city": city.strip(),
                "diabetes": diabetes,
                "bp": bp,
                "kidney_history": kidney_history,
                "allergies": allergies.strip(),
                "symptoms": symptoms.strip()
            }

            go("CT Scan Analysis")

    if st.button("← Back"):
        go("Welcome")


elif step == "CT Scan Analysis":

    st.markdown(
        '<div class="step">Step 03 · AI scan analysis</div>',
        unsafe_allow_html=True
    )

    st.title("Upload Kidney CT Image")

    if not ready():

        st.warning("Complete patient details first.")

        if st.button("Go to patient details"):
            go("Patient Details")

    else:

        st.caption(
            "This version accepts 2D PNG/JPG/JPEG images. "
            "Full DICOM study support is not included."
        )

        upload = st.file_uploader(
            "Upload CT image",
            type=["png", "jpg", "jpeg"]
        )

        if upload:

            image = Image.open(upload).convert("RGB")

            st.image(
                image,
                caption=upload.name,
                width=430
            )

            if st.button(
                "Run all 3 trained models",
                type="primary",
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        "Running all three classifiers..."
                    ):

                        models = load_models()

                        results, labels, winner = predict_all(
                            image,
                            models
                        )

                    st.session_state.scan_results = results
                    st.session_state.scan_labels = labels
                    st.session_state.scan_prediction = winner
                    st.session_state.scan_filename = upload.name

                    st.session_state.history.append({
                        "date": datetime.now().isoformat(timespec="minutes"),
                        "file": upload.name,
                        "prediction": winner
                    })

                    st.success("All three models completed.")

                except Exception as e:

                    st.error(
                        "Model inference failed. Verify model files, "
                        "class order, image size and preprocessing."
                    )

                    st.exception(e)

        if st.session_state.scan_results is not None:

            rows = []

            for i, (r, label) in enumerate(
                zip(
                    st.session_state.scan_results,
                    st.session_state.scan_labels
                ),
                1
            ):

                rows.append({
                    "Model": f"Model {i}",
                    "Predicted class": label,
                    "Top raw output score": (
                        f"{float(np.max(r))*100:.2f}%"
                    )
                })

            st.subheader("Three-model comparison")

            st.dataframe(
                pd.DataFrame(rows),
                use_container_width=True,
                hide_index=True
            )

            st.metric(
                "Majority-vote classification",
                st.session_state.scan_prediction
            )

            st.warning(
                "Raw output scores are not model accuracy and may not "
                "be calibrated probabilities. True accuracy comparison "
                "requires a labelled held-out test dataset."
            )

            if st.button(
                "Continue to assessment →",
                type="primary",
                use_container_width=True
            ):
                go("Assessment")

        if st.button("← Back to patient details"):
            go("Patient Details")


elif step == "Assessment":

    st.markdown(
        '<div class="step">Step 04 · Scan assessment</div>',
        unsafe_allow_html=True
    )

    st.title("Scan Assessment")

    if not st.session_state.scan_prediction:

        st.warning("Upload and analyze a CT image first.")

        if st.button("Go to CT scan upload"):
            go("CT Scan Analysis")

    else:

        st.metric(
            "Classifier output",
            st.session_state.scan_prediction
        )

        st.markdown("""
        <div class="card">
        <h3>What the current models can tell you</h3>
        <p>They classify the uploaded image into Cyst, Normal, Stone or Tumor.</p>
        </div>
        """, unsafe_allow_html=True)

        st.subheader("Measurements and staging")

        st.info(
            "Lesion size in mm, left/right side, exact anatomical "
            "location and clinical stage are not available from "
            "these three classification models."
        )

        st.markdown("""
        **Future integration plan**

        - Validated segmentation model to estimate lesion boundaries and dimensions.
        - Image calibration / DICOM metadata to convert pixels into millimetres.
        - Validated localization to identify side and anatomical region.
        - Tumor staging based on clinical criteria, imaging review and other investigations.
        """)

        st.warning(
            "Do not use this class label to decide whether tablets or "
            "surgery are needed. A radiologist/urologist must review "
            "the scan and clinical information."
        )

        if st.button(
            "Continue to care guidance →",
            type="primary",
            use_container_width=True
        ):
            go("Care Guidance")

        if st.button("← Back to scan"):
            go("CT Scan Analysis")


elif step == "Care Guidance":

    st.markdown(
        '<div class="step">Step 05 · Education and prevention</div>',
        unsafe_allow_html=True
    )

    st.title("Care Guidance & Kidney Health Education")

    category = st.session_state.scan_prediction or "Kidney health"

    st.write(
        f"Educational information for classifier category: **{category}**"
    )

    tips = {

        "Stone": [
            "Treatment depends on stone size, location, obstruction, infection and symptoms.",
            "A clinician may consider observation, medicines for selected cases, or a procedure.",
            "Do not start or stop medicines based on this AI classification.",
            "Ask a clinician whether fluid intake and dietary changes are appropriate."
        ],

        "Cyst": [
            "Many simple kidney cysts are benign; complex cysts need further assessment.",
            "The radiology report should describe cyst features and follow-up.",
            "Do not assume a cyst needs surgery based on this classifier."
        ],

        "Tumor": [
            "A kidney mass is not automatically cancer. Imaging and specialist assessment are essential.",
            "Treatment depends on confirmed diagnosis, size, location, stage, kidney function and overall health.",
            "Do not infer stage from this four-class model."
        ],

        "Normal": [
            "A Normal classifier output does not rule out every kidney condition.",
            "Discuss persistent symptoms or abnormal tests with a clinician.",
            "Continue routine care based on your medical history."
        ]
    }

    for tip in tips.get(category, tips["Normal"]):
        st.markdown("- " + tip)

    st.subheader("General prevention education")

    st.markdown("""
    - Follow a balanced diet recommended for your health needs.
    - Discuss salt, protein, potassium, phosphorus and fluid intake with a clinician or renal dietitian.
    - Manage diabetes and blood pressure with professional guidance.
    - Avoid unverified supplements and self-medication.
    - Attend recommended follow-up appointments.
    """)

    st.error(
        "Seek urgent medical care for severe pain with fever/chills, "
        "inability to pass urine, persistent vomiting, or other "
        "severe/worsening symptoms."
    )

    st.caption(
        "General education only; not a personalized diet, prescription or treatment plan."
    )

    if st.button(
        "Continue to hospital finder →",
        type="primary",
        use_container_width=True
    ):
        go("Hospital Finder")

    if st.button("← Back to assessment"):
        go("Assessment")


elif step == "Hospital Finder":

    st.markdown(
        '<div class="step">Step 06 · Hospital search</div>',
        unsafe_allow_html=True
    )

    st.title("Find Hospitals Near You")

    city = st.text_input(
        "City / Area / PIN code",
        value=st.session_state.patient.get("city", "")
    )

    specialty = st.selectbox(
        "Search for",
        [
            "Nephrologist",
            "Urologist",
            "Kidney hospital",
            "Dialysis centre",
            "Multi-speciality hospital"
        ]
    )

    if city.strip():

        url = (
            "https://www.google.com/maps/search/?api=1&query="
            + quote(f"{specialty} near {city}")
        )

        st.markdown(
            f"[📍 Search nearby hospitals on Google Maps]({url})"
        )

    st.info(
        "This is a location-based search, not a verified ranking. "
        "It does not confirm hospital quality, availability or affordability. "
        "Contact hospitals to compare consultation and treatment costs."
    )

    st.markdown("""
    **Questions to ask:**

    - Is the specialist available?
    - What is the consultation fee?
    - Can they review CT images?
    - Can they provide a written estimate?
    """)

    if st.button(
        "Continue to medical report →",
        type="primary",
        use_container_width=True
    ):
        go("Medical Report")

    if st.button("← Back to care guidance"):
        go("Care Guidance")


elif step == "Medical Report":

    st.markdown(
        '<div class="step">Step 07 · Medical summary</div>',
        unsafe_allow_html=True
    )

    st.title("Generate Medical Summary")

    if not ready():

        st.warning("Patient details are required.")

    else:

        st.write(
            "Review your details before generating the PDF."
        )

        st.json({
            "Patient": st.session_state.patient.get("name"),
            "Age": st.session_state.patient.get("age"),
            "City": st.session_state.patient.get("city"),
            "Classifier result": (
                st.session_state.scan_prediction or "Not available"
            ),
            "Image": (
                st.session_state.scan_filename or "Not uploaded"
            )
        })

        st.warning(
            "This PDF is an AI-assisted educational summary, "
            "not a radiology report or medical certificate. "
            "It states that size and stage were not measured."
        )

        if st.button(
            "Generate PDF report",
            type="primary"
        ):

            try:

                st.session_state.report_pdf = make_pdf()
                st.success("PDF generated.")

            except Exception as e:

                st.error(f"PDF generation failed: {e}")

        if st.session_state.report_pdf:

            st.download_button(
                "⬇ Download KidneyCare AI PDF",
                st.session_state.report_pdf,
                "KidneyCare_AI_Report.pdf",
                "application/pdf",
                use_container_width=True
            )

        recipient = st.text_input(
            "Email report to",
            value=st.session_state.patient.get("email", "")
        )

        if st.button("Email PDF report"):

            if not st.session_state.report_pdf:

                st.error("Generate PDF first.")

            elif "@" not in recipient:

                st.error("Enter a valid email.")

            else:

                try:

                    send_email(
                        recipient,
                        st.session_state.report_pdf
                    )

                    st.success("Email sent.")

                except Exception as e:

                    st.error(
                        f"Email failed. Check SMTP Secrets: {e}"
                    )

        if st.button(
            "Continue to report assistant →",
            type="primary",
            use_container_width=True
        ):
            go("Report Assistant")

        if st.button("← Back to hospital finder"):
            go("Hospital Finder")


elif step == "Report Assistant":

    st.markdown(
        '<div class="step">Step 08 · Medical report assistant</div>',
        unsafe_allow_html=True
    )

    st.title("Ask KidneyCare AI")

    st.write(
        "Upload a hospital report or ask questions using the "
        "indexed kidney medical references."
    )

    pdf = st.file_uploader(
        "Upload hospital report (PDF)",
        type=["pdf"],
        key="hospital_pdf"
    )

    if pdf:

        try:

            reader = PdfReader(pdf)

            st.session_state.uploaded_report_text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

            st.success(
                "Report text extracted for this session."
            )

            with st.expander("View extracted text"):

                st.text(
                    st.session_state.uploaded_report_text[:10000]
                )

        except Exception as e:

            st.error(f"PDF reading failed: {e}")

    language = st.selectbox(
        "Answer language",
        ["English", "Tamil"]
    )

    voice = st.audio_input(
        "Record a voice note in Tamil or English"
    )

    if voice is not None and st.button("Transcribe voice note"):

        try:

            st.session_state.voice_transcript = transcribe(voice)

            st.success(
                "Transcribed: " + st.session_state.voice_transcript
            )

        except Exception as e:

            st.error(
                f"Voice transcription failed: {e}"
            )

    question = st.chat_input(
        "Ask about your uploaded report or kidney health..."
    )

    if (
        st.session_state.voice_transcript
        and st.button("Ask using transcribed voice note")
    ):

        question = st.session_state.voice_transcript

    if question:

        st.session_state.chat.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):

            try:

                if answer_question is None:

                    raise RuntimeError(
                        "RAG engine unavailable. Build the vector index "
                        "and configure GROQ_API_KEY."
                    )

                answer, sources = answer_question(
                    question,
                    st.session_state.uploaded_report_text,
                    language
                )

                st.markdown(answer)

                if sources:

                    st.markdown("**References**")

                    for src in sources:

                        st.markdown(
                            f"- {src['source']} · page {src['page']}"
                        )

                st.session_state.last_answer = answer

                st.session_state.chat.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:

                st.error(f"Could not answer: {e}")

    for msg in st.session_state.chat[-8:]:

        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if (
        st.session_state.last_answer
        and st.button("🔊 Speak latest answer")
    ):

        try:

            st.audio(
                speak(st.session_state.last_answer, language),
                format="audio/mp3"
            )

        except Exception as e:

            st.error(f"Voice output failed: {e}")

    st.caption(
        "Document-grounded education only. No diagnosis, prescription "
        "or replacement for clinician review."
    )

    if st.button("← Back to medical report"):
        go("Medical Report")

    if st.button("Start a new patient journey"):

        for key in DEFAULTS:
            st.session_state[key] = DEFAULTS[key]

        st.rerun()


st.markdown(
    """
    <div class='footer'>
    KidneyCare AI · Sethu Institute of Technology · AI & DS
    <br>
    Educational prototype · Not a substitute for professional medical care
    </div>
    """,
    unsafe_allow_html=True
)

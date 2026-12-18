
# =====================================================
# 2. CUSTOM PROFESSIONAL UI - HIGH VISIBILITY
# =====================================================

st.markdown("""
<style>

:root {
    color-scheme: light !important;
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #F4F8FC !important;
    color: #172B4D !important;
}

/* Sidebar */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {
    background-color: #E4F0FA !important;
}

[data-testid="stSidebar"] * {
    color: #173B55 !important;
}

/* Main text */
.stApp p,
.stApp span,
.stApp label,
.stApp li,
.stApp small,
.stApp strong,
[data-testid="stMarkdownContainer"] {
    color: #20364D !important;
}

/* Headings */
h1, h2, h3, h4, h5, h6 {
    color: #123B5D !important;
    font-weight: 800 !important;
}

/* Main title */
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #123B5D !important;
    text-align: center;
}

.subtitle {
    font-size: 18px;
    color: #405B73 !important;
    text-align: center;
}

.section-title {
    color: #123B5D !important;
    font-size: 27px;
    font-weight: 800;
}

.small-heading {
    color: #07566B !important;
    font-size: 19px;
    font-weight: bold;
}

/* Cards */
.info-card {
    background-color: #FFFFFF !important;
    color: #20364D !important;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #C8D8E6;
    margin-bottom: 15px;
}

.info-card * {
    color: #20364D !important;
}

/* Buttons */
.stButton > button,
.stLinkButton > a,
[data-testid="stDownloadButton"] button,
[data-testid="stFormSubmitButton"] button {
    background-color: #087E8B !important;
    color: #FFFFFF !important;
    border: 1px solid #066875 !important;
    border-radius: 9px !important;
    min-height: 45px;
    font-weight: 700 !important;
    width: 100%;
}

.stButton > button *,
.stLinkButton > a *,
[data-testid="stDownloadButton"] button * {
    color: #FFFFFF !important;
}

.stButton > button:hover {
    background-color: #075A68 !important;
    color: #FFFFFF !important;
}

/* Text input */
.stApp input,
.stApp textarea,
.stApp [data-baseweb="input"] input,
.stApp [data-baseweb="textarea"] textarea {
    background-color: #FFFFFF !important;
    color: #172B4D !important;
    -webkit-text-fill-color: #172B4D !important;
    border: 1px solid #9CB3C8 !important;
}

/* Placeholder */
.stApp input::placeholder,
.stApp textarea::placeholder {
    color: #65798D !important;
    -webkit-text-fill-color: #65798D !important;
    opacity: 1 !important;
}

/* Dropdown */
[data-baseweb="select"] > div,
[data-baseweb="popover"],
[data-baseweb="menu"] {
    background-color: #FFFFFF !important;
    color: #172B4D !important;
}

[data-baseweb="select"] * {
    color: #172B4D !important;
}

/* Labels and captions */
[data-testid="stWidgetLabel"],
[data-testid="stCaptionContainer"] {
    color: #40566D !important;
}

/* Metrics */
div[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #C8D8E6;
}

div[data-testid="stMetric"] label,
div[data-testid="stMetricValue"] {
    color: #173B55 !important;
}

/* File uploader and camera */
[data-testid="stFileUploader"],
[data-testid="stCameraInput"] {
    background-color: #FFFFFF !important;
    color: #20364D !important;
    border: 1px solid #C8D8E6 !important;
    border-radius: 10px;
}

/* Expanders */
[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #C8D8E6 !important;
    border-radius: 10px;
}

/* Alerts */
[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    color: #20364D !important;
}

/* Links */
.stApp a {
    color: #075F82 !important;
    font-weight: 700;
}

/* Divider */
hr {
    border-color: #C8D8E6 !important;
}

</style>
""", unsafe_allow_html=True)

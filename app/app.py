from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from PIL import Image


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "cnn_baseline.keras"

IMAGE_SIZE = (224, 224)

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

DISPLAY_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary"
}


# ============================================================
# 2. STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NeuroScan AI | MRI Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 3. CUSTOM CSS
# ============================================================

st.html("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
);

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F3F7FB;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

section[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E5EDF4;
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 2rem;
}

.hero {
    background: linear-gradient(
        120deg,
        #E4F2FA,
        #F7FBFE
    );
    border: 1px solid #D9E8F2;
    border-radius: 20px;
    padding: 30px;
    margin-bottom: 25px;
}

.hero h1 {
    color: #16354D;
    font-size: 34px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #60798C;
    font-size: 15px;
    margin-bottom: 0;
}

.section-title {
    color: #193B55;
    font-size: 22px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 15px;
}

.metric-card {
    background: #FFFFFF;
    border: 1px solid #E2EBF2;
    border-radius: 15px;
    padding: 20px;
    min-height: 115px;
}

.metric-label {
    color: #71869A;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #183A53;
    font-size: 27px;
    font-weight: 800;
    margin-top: 8px;
}

.metric-description {
    color: #8A9BAB;
    font-size: 12px;
    margin-top: 3px;
}

.result-card {
    background: #FFFFFF;
    border: 1px solid #DCE8F1;
    border-radius: 18px;
    padding: 25px;
}

.result-label {
    color: #71869A;
    font-size: 13px;
    font-weight: 600;
}

.result-value {
    color: #167B9B;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

.info-card {
    background: #FFFFFF;
    border: 1px solid #E2EBF2;
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 12px;
}

.info-card h4 {
    color: #193B55;
    margin-bottom: 8px;
}

.info-card p {
    color: #71869A;
    font-size: 14px;
}

div[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1px dashed #9DBBCF;
    border-radius: 15px;
    padding: 15px;
}

.stButton > button {
    background: #167B9B;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 20px;
    font-weight: 700;
    min-height: 45px;
}

.stButton > button:hover {
    background: #126781;
    color: white;
    border: none;
}

.footer {
    text-align: center;
    color: #8A9BAB;
    font-size: 12px;
    padding: 25px 0 10px;
}

</style>
""")


# ============================================================
# 4. MODEL LOADING
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    loaded_model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    return loaded_model


# ============================================================
# 5. IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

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


# ============================================================
# 6. PREDICTION
# ============================================================

def predict_image(model, image):

    processed_image = preprocess_image(image)

    predictions = model.predict(
        processed_image,
        verbose=0
    )

    probabilities = np.asarray(
        predictions[0],
        dtype=np.float32
    )

    if probabilities.ndim != 1 or len(probabilities) != len(CLASS_NAMES):
        raise ValueError(
            "Model output does not match the four expected classes."
        )

    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Model returned invalid prediction values.")

    predicted_index = int(np.argmax(probabilities))

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(probabilities[predicted_index]) * 100

    return predicted_class, confidence, probabilities


# ============================================================
# 7. SESSION STATE
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []


if "last_result" not in st.session_state:
    st.session_state.last_result = None


# ============================================================
# 8. SIDEBAR
# ============================================================

with st.sidebar:

    st.html("""
    <div style="text-align:center; padding:10px 0 25px;">

        <div style="
            font-size:48px;
            color:#167B9B;
        ">
            🧠
        </div>

        <h2 style="
            color:#193B55;
            margin-bottom:0;
        ">
            NeuroScan AI
        </h2>

        <p style="
            color:#8295A5;
            font-size:12px;
        ">
            Brain MRI Classification
        </p>

    </div>
    """)

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Choose a page",
        [
            "Dashboard",
            "Analysis History",
            "About the Model"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Model Information")

    st.html("""
    **Architecture:** CNN

    **Input:** 224 × 224

    **Classes:** 4

    **Framework:** TensorFlow / Keras
    """)

    st.divider()

    st.caption(
        "Brain MRI Classification Project"
    )

    st.caption(
        "Research and educational purposes only."
    )


# ============================================================
# 9. DASHBOARD
# ============================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">

        <h1>Brain MRI Analysis</h1>

        <p>
            Intelligent image classification using a
            Convolutional Neural Network.
            Upload an MRI image to explore its predicted class.
        </p>

    </div>
    """)

    # Dashboard metrics

    col1, col2, col3 = st.columns(3)

    with col1:
        st.html("""
        <div class="metric-card">
            <div class="metric-label">CLASS CATEGORIES</div>
            <div class="metric-value">04</div>
            <div class="metric-description">
                Supported categories
            </div>
        </div>
        """)

    with col2:
        st.html("""
        <div class="metric-card">
            <div class="metric-label">IMAGE INPUT</div>
            <div class="metric-value">224 × 224</div>
            <div class="metric-description">
                Model input resolution
            </div>
        </div>
        """)

    with col3:
        st.html(f"""
        <div class="metric-card">
            <div class="metric-label">SESSION ANALYSES</div>
            <div class="metric-value">
                {len(st.session_state.history)}
            </div>
            <div class="metric-description">
                Images analyzed in this session
            </div>
        </div>
        """)

    st.markdown(
        '<div class="section-title">Upload MRI Image</div>',
        unsafe_allow_html=True
    )

    upload_col, preview_col = st.columns(
        [1.1, 0.9],
        gap="large"
    )

    with upload_col:

        uploaded_file = st.file_uploader(
            "Choose an MRI image",
            type=["jpg", "jpeg", "png"],
            help="Upload a brain MRI image in JPG, JPEG or PNG format."
        )

        if uploaded_file is not None:

            image = Image.open(uploaded_file).convert("RGB")

            st.success("Image uploaded successfully.")

            if st.button(
                "Analyze MRI Image",
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        "Analyzing MRI image..."
                    ):

                        model = load_model()

                        predicted_class, confidence, probabilities = (
                            predict_image(model, image)
                        )

                    result = {
                        "filename": uploaded_file.name,
                        "prediction": predicted_class,
                        "confidence": confidence,
                        "probabilities": probabilities.tolist(),
                        "timestamp": datetime.now().strftime(
                            "%d-%m-%Y %H:%M:%S"
                        ),
                        "image": image.copy()
                    }

                    st.session_state.last_result = result

                    st.session_state.history.insert(
                        0,
                        result
                    )

                    st.session_state.history = (
                        st.session_state.history[:20]
                    )

                    st.success("Analysis completed successfully!")

                except Exception as error:

                    st.error(
                        f"Prediction failed: {error}"
                    )

    with preview_col:

        if uploaded_file is not None:

            st.markdown("#### MRI Preview")

            st.image(
                image,
                use_container_width=True
            )

        else:

            st.html("""
            <div class="info-card"
                style="
                    min-height:220px;
                    display:flex;
                    flex-direction:column;
                    justify-content:center;
                    align-items:center;
                    text-align:center;
                ">

                <div style="font-size:55px;">🧠</div>

                <h4>Image Preview</h4>

                <p>
                    Your uploaded MRI image
                    will appear here.
                </p>

            </div>
            """)

    # Display prediction result

    result = st.session_state.last_result

    if result is not None:

        st.divider()

        st.markdown(
            '<div class="section-title">Classification Results</div>',
            unsafe_allow_html=True
        )

        result_col1, result_col2 = st.columns(
            [1, 1],
            gap="large"
        )

        with result_col1:

            st.html(f"""
            <div class="result-card">

                <div class="result-label">
                    PREDICTED CATEGORY
                </div>

                <div class="result-value">
                    {DISPLAY_NAMES[result["prediction"]]}
                </div>

                <br>

                <div class="result-label">
                    MODEL OUTPUT SCORE
                </div>

                <div style="
                    color:#193B55;
                    font-size:25px;
                    font-weight:800;
                ">
                    {result["confidence"]:.2f}%
                </div>

            </div>
            """)

            st.caption(
                "The model output score is not a measure of "
                "clinical certainty."
            )

        with result_col2:

            st.markdown("#### Class Probability Distribution")

            chart_data = pd.DataFrame({
                "Class": [
                    DISPLAY_NAMES[name]
                    for name in CLASS_NAMES
                ],
                "Score (%)": [
                    round(value * 100, 2)
                    for value in result["probabilities"]
                ]
            })

            st.bar_chart(
                chart_data.set_index("Class"),
                y="Score (%)",
                horizontal=True,
                height=220
            )

        with st.expander("View detailed prediction scores"):

            for name, value in zip(
                CLASS_NAMES,
                result["probabilities"]
            ):

                st.write(
                    f"**{DISPLAY_NAMES[name]}:** "
                    f"{value * 100:.2f}%"
                )

    st.divider()

    st.html("""
    <div class="info-card">

        <h4>Important Medical Disclaimer</h4>

        <p>
            This application is an educational and research
            project. Its predictions are experimental and
            must not be used for medical diagnosis,
            treatment decisions or clinical assessment.
            Always consult qualified medical professionals.
        </p>

    </div>
    """)


# ============================================================
# 10. ANALYSIS HISTORY
# ============================================================

elif page == "Analysis History":

    st.html("""
    <div class="hero">

        <h1>Analysis History</h1>

        <p>
            Review MRI images analyzed during the
            current application session.
        </p>

    </div>
    """)

    history = st.session_state.history

    if not history:

        st.info(
            "No analysis history available. "
            "Go to Dashboard and analyze an MRI image first."
        )

    else:

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Total Analyses",
                len(history)
            )

        with col2:

            st.metric(
                "Unique Predictions",
                len(set(item["prediction"] for item in history))
            )

        st.divider()

        for index, item in enumerate(history):

            with st.container(border=True):

                image_col, info_col = st.columns(
                    [0.8, 2],
                    gap="large"
                )

                with image_col:

                    st.image(
                        item["image"],
                        use_container_width=True
                    )

                with info_col:

                    st.markdown(
                        f"### {DISPLAY_NAMES[item['prediction']]}"
                    )

                    st.write(
                        f"**File:** {item['filename']}"
                    )

                    st.write(
                        f"**Output score:** "
                        f"{item['confidence']:.2f}%"
                    )

                    st.write(
                        f"**Date:** {item['timestamp']}"
                    )

                    with st.expander(
                        "View class probabilities"
                    ):

                        for name, value in zip(
                            CLASS_NAMES,
                            item["probabilities"]
                        ):

                            st.write(
                                f"{DISPLAY_NAMES[name]}: "
                                f"{value * 100:.2f}%"
                            )

        st.divider()

        if st.button(
            "Clear Analysis History",
            type="secondary"
        ):

            st.session_state.history = []

            st.session_state.last_result = None

            st.rerun()


# ============================================================
# 11. ABOUT THE MODEL
# ============================================================

elif page == "About the Model":

    st.html("""
    <div class="hero">

        <h1>About NeuroScan AI</h1>

        <p>
            Understanding the technology behind
            the Brain MRI Classification project.
        </p>

    </div>
    """)

    st.markdown(
        '<div class="section-title">Project Overview</div>',
        unsafe_allow_html=True
    )

    st.write("""
    NeuroScan AI is an educational deep-learning application
    that uses a Convolutional Neural Network (CNN) to classify
    brain MRI images into four predefined categories.

    The application uses TensorFlow and Keras for model
    inference and Streamlit for its web interface.
    """)

    st.markdown(
        '<div class="section-title">Model Specifications</div>',
        unsafe_allow_html=True
    )

    spec_col1, spec_col2 = st.columns(2)

    with spec_col1:

        st.html("""
        <div class="info-card">

            <h4>Model Architecture</h4>

            <p>
                Convolutional Neural Network (CNN)
            </p>

        </div>

        <div class="info-card">

            <h4>Input Dimensions</h4>

            <p>
                224 × 224 pixels, RGB format
            </p>

        </div>

        <div class="info-card">

            <h4>Deep Learning Framework</h4>

            <p>
                TensorFlow / Keras
            </p>

        </div>
        """)

    with spec_col2:

        st.html("""
        <div class="info-card">

            <h4>Output Categories</h4>

            <p>
                Four classification categories
            </p>

        </div>

        <div class="info-card">

            <h4>Image Preprocessing</h4>

            <p>
                RGB conversion, resizing and pixel
                normalization between 0 and 1
            </p>

        </div>

        <div class="info-card">

            <h4>Application Framework</h4>

            <p>
                Streamlit
            </p>

        </div>
        """)

    st.markdown(
        '<div class="section-title">Classification Categories</div>',
        unsafe_allow_html=True
    )

    category_data = [
        ("Glioma", "glioma"),
        ("Meningioma", "meningioma"),
        ("No Tumor", "notumor"),
        ("Pituitary", "pituitary")
    ]

    for display_name, class_name in category_data:

        with st.container(border=True):

            st.markdown(
                f"**{display_name}**"
            )

            st.caption(
                f"Model output class: {class_name}"
            )

    st.markdown(
        '<div class="section-title">How the Application Works</div>',
        unsafe_allow_html=True
    )

    st.html("""
    1. **Image Upload:** User uploads an MRI image.

    2. **Preprocessing:** Image is converted to RGB,
       resized to 224 × 224 and normalized.

    3. **Feature Extraction:** CNN extracts image features
       through convolutional layers.

    4. **Classification:** The trained model generates
       scores for the four output categories.

    5. **Visualization:** The predicted category and
       class scores are displayed.
    """)

    st.divider()

    st.markdown("""
    <div class="info-card">

        <h4>Research Disclaimer</h4>

        <p>
            This project is developed for academic,
            educational and research purposes.
            It is not clinically validated and cannot
            replace professional medical evaluation.
        </p>

    </div>
    """)


# ============================================================
# 12. FOOTER
# ============================================================

st.html("""
<div class="footer">

    NeuroScan AI | Brain MRI Classification Project

    <br>

    Built with Python, TensorFlow and Streamlit

    <br>

    For educational and research purposes only.

</div>
""")

from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "cnn_baseline.keras"
)


# ============================================================
# SETTINGS
# ============================================================

IMAGE_SIZE = (224, 224)

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Brain Tumor MRI Classifier",
    page_icon="🧠",
    layout="centered"
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# ============================================================
# PREDICTION
# ============================================================

def predict_image(image):

    image = image.resize(
        IMAGE_SIZE
    )

    image_array = np.array(
        image
    )

    # Convert grayscale/RGBA if necessary
    if image_array.ndim == 2:
        image_array = np.stack(
            [image_array] * 3,
            axis=-1
        )

    if image_array.shape[-1] == 4:
        image_array = image_array[:, :, :3]

    # Add batch dimension
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    model = load_model()

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(
        np.argmax(predictions)
    )

    predicted_class = CLASS_NAMES[
        predicted_index
    ]

    confidence = float(
        predictions[predicted_index]
    ) * 100

    return predicted_class, confidence, predictions


# ============================================================
# TITLE
# ============================================================

st.title("🧠 Brain Tumor MRI Classification")

st.write(
    "Upload an MRI image to classify it into one "
    "of four categories."
)

st.markdown(
    """
**Classes:**

- 🧠 Glioma
- 🧠 Meningioma
- ✅ No Tumor
- 🧠 Pituitary Tumor
"""
)


# ============================================================
# FILE UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "Upload an MRI image",
    type=[
        "jpg",
        "jpeg",
        "png"
    ]
)


# ============================================================
# PROCESS IMAGE
# ============================================================

if uploaded_file is not None:

    image = tf.keras.utils.load_img(
        uploaded_file
    )

    st.subheader("Uploaded MRI")

    st.image(
        image,
        caption="Uploaded MRI image",
        width="stretch"
    )

    if st.button(
        "🔍 Classify MRI",
        type="primary"
    ):

        with st.spinner(
            "Analyzing MRI..."
        ):

            try:

                predicted_class, confidence, predictions = (
                    predict_image(image)
                )

                st.subheader(
                    "Prediction"
                )

                st.success(
                    f"Predicted Class: {predicted_class}"
                )

                st.metric(
                    "Confidence",
                    f"{confidence:.2f}%"
                )

                st.subheader(
                    "Class Probabilities"
                )

                for class_name, probability in zip(
                    CLASS_NAMES,
                    predictions
                ):

                    st.write(
                        f"**{class_name.title()}**: "
                        f"{probability * 100:.2f}%"
                    )

                    st.progress(
                        float(probability)
                    )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )


# ============================================================
# DISCLAIMER
# ============================================================

st.divider()

st.warning(
    """
**Important:** This application is a research/educational
project and is **not a medical diagnostic tool**.

Predictions should not be used to diagnose, treat, or make
medical decisions about a patient. Always consult a qualified
medical professional for clinical interpretation of MRI scans.
"""
)
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "cnn_baseline.keras"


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
# LOAD MODEL
# ============================================================

print("Loading model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded successfully.")


# ============================================================
# PREDICT IMAGE
# ============================================================

def predict_image(image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMAGE_SIZE
    )

    image_array = tf.keras.utils.img_to_array(
        image
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    print("Image loaded.")
    print("Image shape:", image_array.shape)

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
# COMMAND LINE
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) != 2:

        print(
            "Usage: python src/predict.py <image_path>"
        )

        sys.exit(1)

    image_path = sys.argv[1]

    try:

        predicted_class, confidence, predictions = (
            predict_image(image_path)
        )

        print()
        print("=" * 60)
        print("BRAIN TUMOR MRI CLASSIFICATION")
        print("=" * 60)

        print(f"Image      : {image_path}")
        print(f"Prediction : {predicted_class}")
        print(f"Confidence : {confidence:.2f}%")

        print("\nClass probabilities:")

        for class_name, probability in zip(
            CLASS_NAMES,
            predictions
        ):
            print(
                f"  {class_name:<12}: "
                f"{probability * 100:.2f}%"
            )

        print("=" * 60)

        print(
            "\nWARNING:"
        )

        print(
            "This model is for research/educational "
            "purposes and is not a medical diagnosis."
        )

    except Exception as error:

        print()
        print("Prediction failed.")
        print("Error:", error)

        sys.exit(1)
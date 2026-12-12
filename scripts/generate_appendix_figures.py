
from pathlib import Path
import shutil
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from PIL import Image


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "processed"
MODELS = ROOT / "models"
NOTEBOOKS = ROOT / "notebooks"
RESULTS = ROOT / "results"

OUTPUT = RESULTS / "appendix_figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

DISPLAY = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary"
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 14,
    "figure.titlesize": 17
})


# ============================================================
# HELPER: SAVE FIGURES
# ============================================================

def save_figure(fig, filename):
    path = OUTPUT / filename
    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close(fig)
    print(f"Created: {path}")


# ============================================================
# FIGURE A.1: DATASET STRUCTURE
# ============================================================

def figure_a1():

    splits = ["train", "validation", "test"]

    fig, ax = plt.subplots(figsize=(13, 7))
    ax.axis("off")

    lines = [
        "BRAIN TUMOR MRI DATASET",
        "dataset/processed/"
    ]

    for split in splits:
        folder = DATASET / split
        lines.append(f"  ├── {split}/")

        for class_name in CLASSES:
            class_folder = folder / class_name

            if class_folder.exists():
                count = sum(
                    1 for p in class_folder.iterdir()
                    if p.is_file()
                )
                lines.append(
                    f"  │     ├── {class_name}/ "
                    f"({count:,} images)"
                )

    ax.text(
        0.04, 0.95,
        "\n".join(lines),
        va="top",
        ha="left",
        fontsize=13,
        family="monospace",
        linespacing=1.6
    )

    ax.set_title(
        "Figure A.1: MRI Dataset Structure",
        pad=20,
        fontweight="bold"
    )

    save_figure(fig, "Figure_A1_Dataset_Structure.png")


# ============================================================
# FIGURE A.2: IMAGE PREPROCESSING OUTPUT
# ============================================================

def figure_a2():

    fig, axes = plt.subplots(
        4, 2,
        figsize=(9, 14)
    )

    for row, class_name in enumerate(CLASSES):

        folder = DATASET / "train" / class_name

        if not folder.exists():
            continue

        images = sorted([
            p for p in folder.iterdir()
            if p.suffix.lower() in
            [".jpg", ".jpeg", ".png"]
        ])

        if not images:
            continue

        original = Image.open(images[0]).convert("RGB")
        resized = original.resize((224, 224))

        axes[row, 0].imshow(original)
        axes[row, 0].set_title(
            f"{DISPLAY[class_name]} - Dataset Image"
        )

        axes[row, 1].imshow(resized)
        axes[row, 1].set_title(
            f"{DISPLAY[class_name]} - Resized 224 × 224"
        )

        axes[row, 0].axis("off")
        axes[row, 1].axis("off")

    fig.suptitle(
        "Figure A.2: Image Preprocessing Output",
        fontweight="bold"
    )

    fig.tight_layout()

    save_figure(fig, "Figure_A2_Preprocessing_Output.png")


# ============================================================
# HELPER: MODEL SUMMARY AS IMAGE
# ============================================================

def create_model_summary(model_path, title, output_name):

    if not model_path.exists():
        print(f"Model not found: {model_path}")
        return

    print(f"Loading model: {model_path}")

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    summary_lines = []

    model.summary(
        print_fn=lambda line: summary_lines.append(line)
    )

    summary_text = "\n".join(summary_lines)

    fig, ax = plt.subplots(figsize=(16, 12))
    ax.axis("off")

    ax.text(
        0.01,
        0.99,
        summary_text,
        va="top",
        ha="left",
        family="monospace",
        fontsize=8
    )

    ax.set_title(
        title,
        fontweight="bold",
        pad=20
    )

    save_figure(fig, output_name)


# ============================================================
# FIGURE A.3: CUSTOM CNN MODEL SUMMARY
# ============================================================

def figure_a3():

    create_model_summary(
        MODELS / "cnn_baseline.keras",
        "Figure A.3: Custom CNN Model Summary",
        "Figure_A3_CNN_Model_Summary.png"
    )


# ============================================================
# FIGURE A.4: TRAINING AND VALIDATION ACCURACY
# ============================================================

def figure_a4():

    source = RESULTS / "graphs" / "cnn_accuracy.png"

    if source.exists():
        destination = OUTPUT / "Figure_A4_Training_Validation_Accuracy.png"
        shutil.copy2(source, destination)
        print(f"Copied: {destination}")
    else:
        print("CNN accuracy graph not found.")


# ============================================================
# FIGURE A.5: TRAINING AND VALIDATION LOSS
# ============================================================

def figure_a5():

    source = RESULTS / "graphs" / "cnn_loss.png"

    if source.exists():
        destination = OUTPUT / "Figure_A5_Training_Validation_Loss.png"
        shutil.copy2(source, destination)
        print(f"Copied: {destination}")
    else:
        print("CNN loss graph not found.")


# ============================================================
# FIGURE A.6: MOBILENETV2 MODEL ARCHITECTURE
# ============================================================

def figure_a6():

    create_model_summary(
        NOTEBOOKS / "mobilenetv2_best.keras",
        "Figure A.6: MobileNetV2 Model Architecture",
        "Figure_A6_MobileNetV2_Architecture.png"
    )


# ============================================================
# FIGURE A.7: MODEL PERFORMANCE COMPARISON
# ============================================================

def figure_a7():

    models = [
        "Custom CNN",
        "MobileNetV2",
        "Fine-tuned MobileNetV2"
    ]

    accuracy = [
        93.0608,
        86.4068,
        85.2662
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        models,
        accuracy,
        width=0.55
    )

    ax.set_title(
        "Figure A.7: Model Performance Comparison",
        fontweight="bold",
        pad=18
    )

    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(0, 105)

    ax.grid(
        axis="y",
        alpha=0.25
    )

    for bar, value in zip(bars, accuracy):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{value:.2f}%",
            ha="center",
            fontweight="bold"
        )

    fig.tight_layout()

    save_figure(fig, "Figure_A7_Model_Performance_Comparison.png")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("\nGenerating appendix figures...\n")

    figure_a1()
    figure_a2()
    figure_a3()
    figure_a4()
    figure_a5()
    figure_a6()
    figure_a7()

    print("\nFigure generation completed.")
    print(f"\nOutput directory: {OUTPUT}")

"""
Brain Tumor MRI Classification
================================

Dataset preprocessing pipeline.

This script:

1. Reads images from dataset/raw/
2. Validates image files
3. Detects exact duplicate images using SHA-256
4. Removes duplicate copies from the dataset manifest
5. Performs a stratified 70/15/15 train/validation/test split
6. Copies images into dataset/processed/
7. Creates dataset_manifest.csv
8. Prints detailed dataset statistics

Expected raw structure:

dataset/
└── raw/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/

The raw dataset is NEVER modified.
"""

from pathlib import Path
from collections import defaultdict
import hashlib
import shutil

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"

MANIFEST_PATH = PROCESSED_DIR / "dataset_manifest.csv"

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary",
]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}

# Dataset split
TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15

# Fixed random seed makes the split reproducible
RANDOM_STATE = 42


# ============================================================
# BASIC VALIDATION
# ============================================================

def validate_configuration():
    """Check that the required dataset structure exists."""

    print("=" * 70)
    print("VALIDATING DATASET CONFIGURATION")
    print("=" * 70)

    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"\nRaw dataset directory not found:\n{RAW_DIR}\n\n"
            "Expected location:\n"
            "dataset/raw/"
        )

    print(f"Project root : {PROJECT_ROOT}")
    print(f"Raw dataset  : {RAW_DIR}")
    print(f"Output       : {PROCESSED_DIR}")

    print("\nChecking classes...")

    missing_classes = []

    for class_name in CLASSES:
        class_dir = RAW_DIR / class_name

        if not class_dir.exists():
            missing_classes.append(class_name)
        else:
            print(f"  ✓ {class_name}")

    if missing_classes:
        raise FileNotFoundError(
            "\nMissing class directories:\n"
            + "\n".join(f"  - {c}" for c in missing_classes)
        )

    total = sum(
        len([
            p for p in (RAW_DIR / class_name).iterdir()
            if p.is_file()
        ])
        for class_name in CLASSES
    )

    print(f"\nTotal files found: {total}")


# ============================================================
# FIND IMAGES
# ============================================================

def find_images():
    """Find all supported image files in the raw dataset."""

    print("\n" + "=" * 70)
    print("FINDING IMAGE FILES")
    print("=" * 70)

    records = []

    for class_name in CLASSES:

        class_dir = RAW_DIR / class_name

        class_images = [
            path
            for path in class_dir.rglob("*")
            if (
                path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            )
        ]

        print(
            f"{class_name:<15}: "
            f"{len(class_images):>5} images"
        )

        for image_path in class_images:

            records.append({
                "filepath": str(image_path),
                "filename": image_path.name,
                "class": class_name,
            })

    df = pd.DataFrame(records)

    print(f"\nTotal images: {len(df)}")

    if len(df) == 0:
        raise ValueError(
            "No image files were found in dataset/raw/"
        )

    return df


# ============================================================
# IMAGE VALIDATION
# ============================================================

def validate_images(df):
    """
    Check that every image can be opened and loaded.

    Returns:
        valid_df
        corrupted_df
    """

    print("\n" + "=" * 70)
    print("VALIDATING IMAGE FILES")
    print("=" * 70)

    valid_records = []
    corrupted_records = []

    for index, row in df.iterrows():

        image_path = Path(row["filepath"])

        try:

            with Image.open(image_path) as image:

                # Force complete image loading
                image.load()

                width, height = image.size
                mode = image.mode

                if width <= 0 or height <= 0:
                    raise ValueError(
                        "Invalid image dimensions"
                    )

            record = row.to_dict()

            record["width"] = width
            record["height"] = height
            record["mode"] = mode

            valid_records.append(record)

        except Exception as error:

            corrupted_records.append({
                "filepath": str(image_path),
                "filename": row["filename"],
                "class": row["class"],
                "error": str(error),
            })

    valid_df = pd.DataFrame(valid_records)
    corrupted_df = pd.DataFrame(corrupted_records)

    print(f"Valid images     : {len(valid_df)}")
    print(f"Corrupted images : {len(corrupted_df)}")

    if len(corrupted_df) > 0:

        print("\nCorrupted images:")

        for _, row in corrupted_df.iterrows():
            print(
                f"  {row['filepath']}"
            )
            print(
                f"    Error: {row['error']}"
            )

    return valid_df, corrupted_df


# ============================================================
# SHA-256 HASH
# ============================================================

def calculate_sha256(filepath):
    """Calculate SHA-256 hash of a file."""

    sha256 = hashlib.sha256()

    with open(filepath, "rb") as file:

        while True:

            data = file.read(1024 * 1024)

            if not data:
                break

            sha256.update(data)

    return sha256.hexdigest()


# ============================================================
# DUPLICATE DETECTION
# ============================================================

def detect_duplicates(df):
    """
    Detect exact duplicate image files using SHA-256.

    If multiple files contain exactly the same bytes,
    only the first occurrence is retained.
    """

    print("\n" + "=" * 70)
    print("CHECKING FOR EXACT DUPLICATES")
    print("=" * 70)

    hashes = []
    hash_to_paths = defaultdict(list)

    for index, row in df.iterrows():

        image_path = Path(row["filepath"])

        file_hash = calculate_sha256(image_path)

        hashes.append(file_hash)

        hash_to_paths[file_hash].append(
            str(image_path)
        )

    df = df.copy()

    df["sha256"] = hashes

    duplicate_groups = {
        file_hash: paths
        for file_hash, paths in hash_to_paths.items()
        if len(paths) > 1
    }

    duplicate_count = sum(
        len(paths) - 1
        for paths in duplicate_groups.values()
    )

    print(
        f"Unique image hashes : {len(hash_to_paths)}"
    )

    print(
        f"Duplicate groups    : {len(duplicate_groups)}"
    )

    print(
        f"Duplicate copies    : {duplicate_count}"
    )

    if duplicate_groups:

        print("\nDuplicate groups found:")

        for group_number, (file_hash, paths) in enumerate(
            duplicate_groups.items(),
            start=1
        ):

            print(f"\nGroup {group_number}:")

            for path in paths:
                print(f"  {path}")

    else:

        print("No exact duplicate images found.")

    # Keep only the first occurrence of each exact image.
    cleaned_df = df.drop_duplicates(
        subset=["sha256"],
        keep="first"
    ).copy()

    print(
        f"\nImages after duplicate removal: "
        f"{len(cleaned_df)}"
    )

    return cleaned_df, duplicate_groups


# ============================================================
# STRATIFIED DATASET SPLIT
# ============================================================

def create_dataset_split(df):
    """
    Create a stratified:

        70% training
        15% validation
        15% testing

    split.

    Stratification ensures that each class keeps
    approximately the same proportion in every split.
    """

    print("\n" + "=" * 70)
    print("CREATING STRATIFIED DATASET SPLIT")
    print("=" * 70)

    if abs(
        TRAIN_SIZE + VALIDATION_SIZE + TEST_SIZE - 1.0
    ) > 1e-9:

        raise ValueError(
            "Train, validation and test sizes must sum to 1."
        )

    # --------------------------------------------------------
    # First split:
    #
    # 70% train
    # 30% temporary
    # --------------------------------------------------------

    train_df, temporary_df = train_test_split(
        df,
        test_size=(VALIDATION_SIZE + TEST_SIZE),
        stratify=df["class"],
        random_state=RANDOM_STATE,
    )

    # --------------------------------------------------------
    # Second split:
    #
    # Temporary 30%
    #
    # Half -> validation
    # Half -> test
    # --------------------------------------------------------

    validation_df, test_df = train_test_split(
        temporary_df,
        test_size=0.5,
        stratify=temporary_df["class"],
        random_state=RANDOM_STATE,
    )

    train_df = train_df.copy()
    validation_df = validation_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    validation_df["split"] = "validation"
    test_df["split"] = "test"

    final_df = pd.concat(
        [
            train_df,
            validation_df,
            test_df,
        ],
        ignore_index=True,
    )

    print("\nSplit sizes:")
    print(
        f"Training   : {len(train_df)} "
        f"({len(train_df) / len(df) * 100:.2f}%)"
    )

    print(
        f"Validation : {len(validation_df)} "
        f"({len(validation_df) / len(df) * 100:.2f}%)"
    )

    print(
        f"Test       : {len(test_df)} "
        f"({len(test_df) / len(df) * 100:.2f}%)"
    )

    return final_df


# ============================================================
# PRINT CLASS DISTRIBUTION
# ============================================================

def print_split_distribution(df):
    """Print class counts for every dataset split."""

    print("\n" + "=" * 70)
    print("CLASS DISTRIBUTION AFTER SPLITTING")
    print("=" * 70)

    distribution = pd.crosstab(
        df["class"],
        df["split"]
    )

    # Make sure columns always appear in expected order
    for column in ["train", "validation", "test"]:

        if column not in distribution.columns:
            distribution[column] = 0

    distribution = distribution[
        ["train", "validation", "test"]
    ]

    distribution["total"] = distribution.sum(axis=1)

    print(distribution.to_string())

    print("\n")


# ============================================================
# CREATE PROCESSED DIRECTORIES
# ============================================================

def create_processed_directories():
    """Create train/validation/test class directories."""

    print("=" * 70)
    print("CREATING PROCESSED DATASET DIRECTORIES")
    print("=" * 70)

    splits = [
        "train",
        "validation",
        "test",
    ]

    for split in splits:

        for class_name in CLASSES:

            directory = (
                PROCESSED_DIR
                / split
                / class_name
            )

            directory.mkdir(
                parents=True,
                exist_ok=True
            )

            print(f"Created: {directory}")


# ============================================================
# COPY IMAGES
# ============================================================

def copy_images(df):
    """
    Copy images into their respective processed
    train/validation/test directories.
    """

    print("\n" + "=" * 70)
    print("COPYING IMAGES")
    print("=" * 70)

    copied = 0
    skipped = 0

    for index, row in df.iterrows():

        source = Path(row["filepath"])

        destination_dir = (
            PROCESSED_DIR
            / row["split"]
            / row["class"]
        )

        destination_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        destination = (
            destination_dir
            / source.name
        )

        # This should almost never happen, but avoid
        # overwriting an existing file accidentally.
        if destination.exists():

            # If the destination already exists and has
            # identical content, skip it.
            if (
                calculate_sha256(source)
                == calculate_sha256(destination)
            ):

                skipped += 1
                continue

            # Otherwise generate a unique filename.
            counter = 1

            while destination.exists():

                destination = (
                    destination_dir
                    / f"{source.stem}_{counter}"
                    f"{source.suffix}"
                )

                counter += 1

        shutil.copy2(
            source,
            destination
        )

        copied += 1

        if copied % 500 == 0:

            print(
                f"Copied {copied} images..."
            )

    print(f"\nImages copied : {copied}")
    print(f"Images skipped: {skipped}")


# ============================================================
# SAVE MANIFEST
# ============================================================

def save_manifest(df):
    """Save dataset information as a CSV file."""

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Keep the useful columns in a clear order.
    columns = [
        "filepath",
        "filename",
        "class",
        "width",
        "height",
        "mode",
        "sha256",
        "split",
    ]

    available_columns = [
        column
        for column in columns
        if column in df.columns
    ]

    df[available_columns].to_csv(
        MANIFEST_PATH,
        index=False
    )

    print("\n" + "=" * 70)
    print("MANIFEST SAVED")
    print("=" * 70)

    print(MANIFEST_PATH)


# ============================================================
# VERIFY PROCESSED DATASET
# ============================================================

def verify_processed_dataset():
    """Verify the number of files in every processed split."""

    print("\n" + "=" * 70)
    print("VERIFYING PROCESSED DATASET")
    print("=" * 70)

    total = 0

    for split in [
        "train",
        "validation",
        "test",
    ]:

        print(f"\n{split.upper()}")

        split_total = 0

        for class_name in CLASSES:

            directory = (
                PROCESSED_DIR
                / split
                / class_name
            )

            count = len([
                path
                for path in directory.iterdir()
                if path.is_file()
                and path.suffix.lower()
                in IMAGE_EXTENSIONS
            ])

            split_total += count

            print(
                f"  {class_name:<15}: "
                f"{count:>5}"
            )

        print(
            f"  {'TOTAL':<15}: "
            f"{split_total:>5}"
        )

        total += split_total

    print(
        f"\nTotal processed images: {total}"
    )


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("BRAIN TUMOR MRI CLASSIFICATION")
    print("DATA PREPROCESSING PIPELINE")
    print("=" * 70)

    # 1. Validate configuration
    validate_configuration()

    # 2. Find all images
    df = find_images()

    # 3. Validate images
    valid_df, corrupted_df = validate_images(df)

    if len(valid_df) == 0:
        raise RuntimeError(
            "No valid images remain after image validation."
        )

    # 4. Detect exact duplicates
    cleaned_df, duplicate_groups = detect_duplicates(
        valid_df
    )

    # 5. Print cleaned class counts
    print("\n" + "=" * 70)
    print("CLEAN DATASET CLASS COUNTS")
    print("=" * 70)

    cleaned_counts = cleaned_df["class"].value_counts()

    for class_name in CLASSES:

        print(
            f"{class_name:<15}: "
            f"{cleaned_counts.get(class_name, 0)}"
        )

    # 6. Create stratified split
    split_df = create_dataset_split(
        cleaned_df
    )

    # 7. Print class distribution
    print_split_distribution(
        split_df
    )

    # 8. Create output directories
    create_processed_directories()

    # 9. Copy images
    copy_images(
        split_df
    )

    # 10. Save manifest
    save_manifest(
        split_df
    )

    # 11. Verify output
    verify_processed_dataset()

    # 12. Final report
    print("\n" + "=" * 70)
    print("PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print(
        f"\nOriginal images       : {len(df)}"
    )

    print(
        f"Corrupted images      : "
        f"{len(corrupted_df)}"
    )

    print(
        f"Exact duplicate copies: "
        f"{len(df) - len(cleaned_df) - len(corrupted_df)}"
    )

    print(
        f"Clean images          : "
        f"{len(cleaned_df)}"
    )

    print(
        f"\nProcessed dataset:"
        f"\n{PROCESSED_DIR}"
    )

    print(
        "\nRaw dataset was not modified."
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()

import os
import random
import shutil
from pathlib import Path

# =========================
# CONFIG
# =========================

SOURCE_DIR = "dataset_raw"
OUTPUT_DIR = "dataset"

TRAIN_RATIO = 0.8
RANDOM_SEED = 42

# Supported image formats
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp"]

random.seed(RANDOM_SEED)

# =========================
# CREATE OUTPUT FOLDERS
# =========================

for split in ["train", "val"]:
    os.makedirs(os.path.join(OUTPUT_DIR, split), exist_ok=True)

# =========================
# PROCESS EACH CLASS
# =========================

classes = sorted(os.listdir(SOURCE_DIR))

for class_name in classes:

    class_path = os.path.join(SOURCE_DIR, class_name)

    if not os.path.isdir(class_path):
        continue

    print(f"\nProcessing class: {class_name}")

    # Get image files
    images = [
        f for f in os.listdir(class_path)
        if Path(f).suffix.lower() in IMAGE_EXTENSIONS
    ]

    random.shuffle(images)

    # Split dataset
    split_index = int(len(images) * TRAIN_RATIO)

    train_images = images[:split_index]
    val_images = images[split_index:]

    # Create class folders
    train_class_dir = os.path.join(OUTPUT_DIR, "train", class_name)
    val_class_dir = os.path.join(OUTPUT_DIR, "val", class_name)

    os.makedirs(train_class_dir, exist_ok=True)
    os.makedirs(val_class_dir, exist_ok=True)

    # Copy training images
    for img in train_images:
        src = os.path.join(class_path, img)
        dst = os.path.join(train_class_dir, img)
        shutil.copy2(src, dst)

    # Copy validation images
    for img in val_images:
        src = os.path.join(class_path, img)
        dst = os.path.join(val_class_dir, img)
        shutil.copy2(src, dst)

    print(f"Train: {len(train_images)}")
    print(f"Val: {len(val_images)}")

print("\nDataset preparation complete!")
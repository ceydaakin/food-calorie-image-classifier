"""
Download and prepare the Food-101 dataset.

This script provides two options:
  1. Download the full Food-101 dataset via TensorFlow Datasets (101 classes, ~5 GB).
  2. Create a small mock/sample dataset with 10 food categories and placeholder images
     for rapid prototyping and testing.

Usage:
    # Create a small sample dataset (recommended for first run / testing):
    python data/download_dataset.py --sample

    # Download the full Food-101 dataset:
    python data/download_dataset.py --full

    # Download from Kaggle (requires kaggle CLI configured):
    #   pip install kaggle
    #   kaggle datasets download -d dansbecker/food-101
    #   Unzip into data/food_images/ so that each class has its own subfolder.
"""

import os
import sys
import argparse

import numpy as np
from PIL import Image

# Ensure project root is on the path so we can import config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ---------------------------------------------------------------------------
# Sample / mock dataset
# ---------------------------------------------------------------------------

SAMPLE_CLASSES = config.SAMPLE_CLASSES
IMAGES_PER_CLASS = config.SAMPLE_IMAGES_PER_CLASS
IMAGE_SIZE = config.IMAGE_SIZE


def _random_food_image(size: tuple[int, int] = IMAGE_SIZE) -> Image.Image:
    """Generate a random RGB image that loosely resembles food tones."""
    arr = np.random.randint(60, 220, (*size, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def create_sample_dataset(
    output_dir: str = config.DATA_DIR,
    classes: list[str] | None = None,
    images_per_class: int = IMAGES_PER_CLASS,
) -> str:
    """
    Create a small mock directory structure suitable for
    ``keras.preprocessing.image.ImageDataGenerator.flow_from_directory``.

    Directory layout:
        output_dir/
            pizza/
                pizza_001.jpg
                pizza_002.jpg
                ...
            sushi/
                sushi_001.jpg
                ...
            ...

    Parameters
    ----------
    output_dir : str
        Root directory where class sub-folders will be created.
    classes : list[str] | None
        List of class names.  Defaults to ``config.SAMPLE_CLASSES``.
    images_per_class : int
        Number of placeholder images per class.

    Returns
    -------
    str
        Absolute path to the created dataset directory.
    """
    classes = classes or SAMPLE_CLASSES
    os.makedirs(output_dir, exist_ok=True)

    for cls_name in classes:
        cls_dir = os.path.join(output_dir, cls_name)
        os.makedirs(cls_dir, exist_ok=True)

        for idx in range(1, images_per_class + 1):
            img_path = os.path.join(cls_dir, f"{cls_name}_{idx:03d}.jpg")
            if not os.path.exists(img_path):
                img = _random_food_image()
                img.save(img_path, "JPEG")

    total = len(classes) * images_per_class
    print(f"Sample dataset created at {output_dir}")
    print(f"  Classes : {len(classes)}")
    print(f"  Images  : {total}")
    return os.path.abspath(output_dir)


# ---------------------------------------------------------------------------
# Full Food-101 dataset via TensorFlow Datasets
# ---------------------------------------------------------------------------


def download_full_dataset(output_dir: str = config.DATA_DIR) -> str:
    """
    Download the full Food-101 dataset using ``tensorflow_datasets`` and
    re-organise it into a directory-per-class layout.

    Requires:
        pip install tensorflow-datasets

    Parameters
    ----------
    output_dir : str
        Root directory for the resulting class folders.

    Returns
    -------
    str
        Absolute path to the dataset directory.
    """
    try:
        import tensorflow_datasets as tfds
    except ImportError:
        print(
            "tensorflow-datasets is required.  Install with:\n"
            "  pip install tensorflow-datasets"
        )
        sys.exit(1)

    print("Downloading Food-101 via tensorflow_datasets (this may take a while)...")
    ds, info = tfds.load("food101", with_info=True)

    label_names = info.features["label"].names  # 101 class names

    os.makedirs(output_dir, exist_ok=True)

    for split_name in ("train", "validation"):
        if split_name not in ds:
            continue
        for i, example in enumerate(tfds.as_numpy(ds[split_name])):
            label_idx = int(example["label"])
            cls_name = label_names[label_idx]
            cls_dir = os.path.join(output_dir, cls_name)
            os.makedirs(cls_dir, exist_ok=True)

            img = Image.fromarray(example["image"])
            img_path = os.path.join(cls_dir, f"{cls_name}_{split_name}_{i:06d}.jpg")
            img.save(img_path, "JPEG")

            if (i + 1) % 5000 == 0:
                print(f"  Saved {i + 1} images...")

    print(f"Full Food-101 dataset saved to {output_dir}")
    return os.path.abspath(output_dir)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Download / generate the food image dataset."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--sample",
        action="store_true",
        help="Create a small sample dataset with random placeholder images.",
    )
    group.add_argument(
        "--full",
        action="store_true",
        help="Download the full Food-101 dataset via TensorFlow Datasets.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=config.DATA_DIR,
        help="Output directory for the dataset.",
    )
    args = parser.parse_args()

    if args.sample:
        create_sample_dataset(output_dir=args.output_dir)
    else:
        download_full_dataset(output_dir=args.output_dir)


if __name__ == "__main__":
    main()

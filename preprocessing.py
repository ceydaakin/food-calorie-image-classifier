"""
Image preprocessing utilities for the Food Calorie Image Classifier.

Functions for loading, validating, augmenting, and preparing images for model
inference and training.
"""

import os
from typing import Optional

import numpy as np
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore

import config

# Accepted image MIME / extension types
_VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
_MAX_FILE_SIZE_MB = 10


# ---------------------------------------------------------------------------
# Single-image helpers
# ---------------------------------------------------------------------------


def load_and_preprocess_image(
    image_path: str,
    target_size: tuple[int, int] = config.IMAGE_SIZE,
) -> np.ndarray:
    """
    Load an image from disk, resize it, and return a normalised float32 array.

    Parameters
    ----------
    image_path : str
        Path to the image file.
    target_size : tuple[int, int]
        (height, width) to resize the image to.

    Returns
    -------
    np.ndarray
        Image array with shape ``(height, width, 3)`` and values in ``[0, 1]``.
    """
    img = Image.open(image_path).convert("RGB")
    img = img.resize(target_size, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr


def preprocess_single_image(
    image: Image.Image | np.ndarray,
    target_size: tuple[int, int] = config.IMAGE_SIZE,
) -> np.ndarray:
    """
    Prepare a single image for model prediction.

    Performs resize, normalisation, and ``expand_dims`` so the result has batch
    dimension ``(1, H, W, 3)``.

    Parameters
    ----------
    image : PIL.Image.Image or np.ndarray
        The input image.
    target_size : tuple[int, int]
        (height, width) the model expects.

    Returns
    -------
    np.ndarray
        Ready-to-predict array of shape ``(1, H, W, 3)`` with float32 values
        in ``[0, 1]``.
    """
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype(np.uint8))

    image = image.convert("RGB")
    image = image.resize(target_size, Image.LANCZOS)
    arr = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def validate_image(file) -> bool:
    """
    Validate that *file* looks like a usable image.

    Checks performed:
    1. File extension is in the accepted list.
    2. File size is under the maximum threshold.
    3. The file can actually be opened and decoded by PIL.

    Parameters
    ----------
    file : str or file-like
        A file path (str) or an uploaded file object (e.g., Streamlit
        ``UploadedFile``).

    Returns
    -------
    bool
        ``True`` if the image passes all checks, ``False`` otherwise.
    """
    try:
        # --- Determine name and size ------------------------------------------
        if isinstance(file, str):
            name = file
            size_bytes = os.path.getsize(file)
        else:
            name = getattr(file, "name", "")
            size_bytes = getattr(file, "size", 0)

        # --- Extension check --------------------------------------------------
        ext = os.path.splitext(name)[1].lower()
        if ext not in _VALID_EXTENSIONS:
            return False

        # --- Size check -------------------------------------------------------
        if size_bytes > _MAX_FILE_SIZE_MB * 1024 * 1024:
            return False

        # --- Decode check -----------------------------------------------------
        if isinstance(file, str):
            img = Image.open(file)
        else:
            img = Image.open(file)
        img.verify()
        return True

    except Exception:
        return False


# ---------------------------------------------------------------------------
# Data generators for training
# ---------------------------------------------------------------------------


def create_data_generators(
    data_dir: str = config.DATA_DIR,
    batch_size: int = config.BATCH_SIZE,
    target_size: tuple[int, int] = config.IMAGE_SIZE,
    validation_split: float = config.VALIDATION_SPLIT,
) -> tuple:
    """
    Build Keras ``ImageDataGenerator`` objects for training and validation.

    Training generator applies the following augmentations:
    - Random rotation (up to 30 degrees)
    - Horizontal and vertical shifts (up to 20 %)
    - Zoom (up to 20 %)
    - Brightness adjustment
    - Horizontal flip
    - Rescale to ``[0, 1]``

    Validation generator only rescales.

    Parameters
    ----------
    data_dir : str
        Root directory containing one sub-folder per class.
    batch_size : int
        Batch size for both generators.
    target_size : tuple[int, int]
        (height, width) for resizing.
    validation_split : float
        Fraction of images reserved for validation.

    Returns
    -------
    tuple[DirectoryIterator, DirectoryIterator]
        ``(train_generator, val_generator)``
    """
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=config.ROTATION_RANGE,
        width_shift_range=config.WIDTH_SHIFT_RANGE,
        height_shift_range=config.HEIGHT_SHIFT_RANGE,
        zoom_range=config.ZOOM_RANGE,
        brightness_range=config.BRIGHTNESS_RANGE,
        horizontal_flip=config.HORIZONTAL_FLIP,
        fill_mode="nearest",
        validation_split=validation_split,
    )

    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=validation_split,
    )

    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
        shuffle=True,
    )

    val_generator = val_datagen.flow_from_directory(
        data_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
    )

    return train_generator, val_generator

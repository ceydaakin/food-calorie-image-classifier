"""
CNN model definition using MobileNetV2 transfer learning.

Provides functions to build, compile, and configure the food classification
model for both the initial frozen-base training phase and the fine-tuning
phase.
"""

import io

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model  # type: ignore

import config


def build_model(
    num_classes: int = config.NUM_CLASSES,
    input_shape: tuple[int, int, int] = config.INPUT_SHAPE,
    dropout_rate: float = config.DROPOUT_RATE,
    dense_units: int = config.DENSE_UNITS,
) -> Model:
    """
    Build a classification model on top of a frozen MobileNetV2 base.

    Architecture
    ------------
    MobileNetV2 (ImageNet weights, frozen)
      -> GlobalAveragePooling2D
      -> Dropout(dropout_rate)
      -> Dense(dense_units, relu)
      -> Dropout(dropout_rate)
      -> Dense(num_classes, softmax)

    Parameters
    ----------
    num_classes : int
        Number of output classes.
    input_shape : tuple[int, int, int]
        Input image shape ``(H, W, C)``.
    dropout_rate : float
        Dropout probability for both dropout layers.
    dense_units : int
        Number of units in the hidden dense layer.

    Returns
    -------
    keras.Model
        Compiled-ready Keras model (not yet compiled).
    """
    base_model = keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs, name="food_classifier")
    return model


def unfreeze_top_layers(model: Model, num_layers: int = config.UNFREEZE_LAYERS) -> None:
    """
    Unfreeze the top *num_layers* of the MobileNetV2 base model for
    fine-tuning while keeping earlier layers frozen.

    Parameters
    ----------
    model : keras.Model
        The model returned by :func:`build_model`.
    num_layers : int
        Number of layers (from the top) to unfreeze.
    """
    # The base model is the second layer (index 1) in our functional model
    base_model = model.layers[1]
    base_model.trainable = True

    # Freeze all layers except the last `num_layers`
    for layer in base_model.layers[:-num_layers]:
        layer.trainable = False

    trainable_count = sum(1 for l in base_model.layers if l.trainable)
    print(
        f"Base model: {len(base_model.layers)} total layers, "
        f"{trainable_count} now trainable (top {num_layers} unfrozen)."
    )


def compile_model(
    model: Model,
    learning_rate: float = config.LEARNING_RATE_PHASE1,
) -> None:
    """
    Compile the model with Adam optimiser and categorical cross-entropy loss.

    Parameters
    ----------
    model : keras.Model
        The model to compile (in-place).
    learning_rate : float
        Learning rate for the Adam optimiser.
    """
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )


def get_model_summary(model: Model) -> str:
    """
    Return the model summary as a string.

    Parameters
    ----------
    model : keras.Model

    Returns
    -------
    str
        Human-readable model summary.
    """
    buf = io.StringIO()
    model.summary(print_fn=lambda line: buf.write(line + "\n"))
    return buf.getvalue()

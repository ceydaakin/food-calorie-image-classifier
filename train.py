"""
Training script for the Food Calorie Image Classifier.

Two-phase training strategy:
  Phase 1 - Train the classifier head with the MobileNetV2 base frozen.
  Phase 2 - Unfreeze the top N layers of the base and fine-tune end-to-end
            with a much smaller learning rate.

Usage:
    python train.py
"""

import os
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
from tensorflow import keras

import config
from model import build_model, unfreeze_top_layers, compile_model, get_model_summary
from preprocessing import create_data_generators


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------


def _build_callbacks(phase: int) -> list[keras.callbacks.Callback]:
    """Return a list of Keras callbacks for the given training phase."""
    os.makedirs(os.path.dirname(config.MODEL_SAVE_PATH), exist_ok=True)

    checkpoint_path = config.MODEL_SAVE_PATH.replace(
        ".keras", f"_phase{phase}_best.keras"
    )

    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=config.REDUCE_LR_FACTOR,
            patience=config.REDUCE_LR_PATIENCE,
            min_lr=1e-7,
            verbose=1,
        ),
    ]


# ---------------------------------------------------------------------------
# History plotting
# ---------------------------------------------------------------------------


def _plot_history(history_phase1, history_phase2, save_path: str) -> None:
    """Plot training/validation accuracy and loss for both phases."""
    acc1 = history_phase1.history.get("accuracy", [])
    val_acc1 = history_phase1.history.get("val_accuracy", [])
    loss1 = history_phase1.history.get("loss", [])
    val_loss1 = history_phase1.history.get("val_loss", [])

    acc2 = history_phase2.history.get("accuracy", [])
    val_acc2 = history_phase2.history.get("val_accuracy", [])
    loss2 = history_phase2.history.get("loss", [])
    val_loss2 = history_phase2.history.get("val_loss", [])

    total_acc = acc1 + acc2
    total_val_acc = val_acc1 + val_acc2
    total_loss = loss1 + loss2
    total_val_loss = val_loss1 + val_loss2
    epochs = range(1, len(total_acc) + 1)
    phase1_end = len(acc1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    ax1.plot(epochs, total_acc, "b-", label="Train accuracy")
    ax1.plot(epochs, total_val_acc, "r-", label="Val accuracy")
    ax1.axvline(x=phase1_end, color="gray", linestyle="--", label="Phase 2 start")
    ax1.set_title("Model Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Loss
    ax2.plot(epochs, total_loss, "b-", label="Train loss")
    ax2.plot(epochs, total_val_loss, "r-", label="Val loss")
    ax2.axvline(x=phase1_end, color="gray", linestyle="--", label="Phase 2 start")
    ax2.set_title("Model Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Training history plot saved to {save_path}")


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------


def train() -> None:
    """Run the full two-phase training pipeline."""

    # --- Data generators -----------------------------------------------------
    print("=" * 60)
    print("Preparing data generators ...")
    print("=" * 60)
    train_gen, val_gen = create_data_generators()

    num_classes = train_gen.num_classes
    class_names = list(train_gen.class_indices.keys())
    print(f"Detected {num_classes} classes, {train_gen.samples} training images.")

    # Save class names for later use in prediction
    os.makedirs(os.path.dirname(config.MODEL_SAVE_PATH), exist_ok=True)
    class_names_path = config.MODEL_SAVE_PATH.replace(".keras", "_classes.json")
    with open(class_names_path, "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"Class names saved to {class_names_path}")

    # --- Build model ---------------------------------------------------------
    print("\n" + "=" * 60)
    print("Building model ...")
    print("=" * 60)
    model = build_model(num_classes=num_classes)
    print(get_model_summary(model))

    # =====================================================================
    # Phase 1: Train classifier head (base frozen)
    # =====================================================================
    print("\n" + "=" * 60)
    print("Phase 1: Training classifier head (base frozen)")
    print(f"  LR = {config.LEARNING_RATE_PHASE1}, Epochs = {config.EPOCHS_PHASE1}")
    print("=" * 60)

    compile_model(model, learning_rate=config.LEARNING_RATE_PHASE1)

    history_phase1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=config.EPOCHS_PHASE1,
        callbacks=_build_callbacks(phase=1),
    )

    # =====================================================================
    # Phase 2: Fine-tune top layers of base
    # =====================================================================
    print("\n" + "=" * 60)
    print("Phase 2: Fine-tuning top layers of MobileNetV2")
    print(
        f"  Unfreezing top {config.UNFREEZE_LAYERS} layers, "
        f"LR = {config.LEARNING_RATE_PHASE2}, Epochs = {config.EPOCHS_PHASE2}"
    )
    print("=" * 60)

    unfreeze_top_layers(model, num_layers=config.UNFREEZE_LAYERS)
    compile_model(model, learning_rate=config.LEARNING_RATE_PHASE2)

    history_phase2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=config.EPOCHS_PHASE2,
        callbacks=_build_callbacks(phase=2),
    )

    # --- Plot training history -----------------------------------------------
    _plot_history(history_phase1, history_phase2, config.HISTORY_PLOT_PATH)

    # --- Final evaluation on validation set ----------------------------------
    print("\n" + "=" * 60)
    print("Final evaluation on validation set")
    print("=" * 60)
    val_loss, val_acc = model.evaluate(val_gen)
    print(f"  Validation Loss     : {val_loss:.4f}")
    print(f"  Validation Accuracy : {val_acc:.4f}")

    # --- Save final model ----------------------------------------------------
    model.save(config.MODEL_SAVE_PATH)
    print(f"\nFinal model saved to {config.MODEL_SAVE_PATH}")


if __name__ == "__main__":
    train()

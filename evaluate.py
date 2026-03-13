"""
Model evaluation script.

Loads a trained model and the test / validation data, then computes:
  - Top-1 and top-3 accuracy
  - Confusion matrix (top 20 most frequent classes)
  - Classification report

Results are printed and saved to the evaluation directory.

Usage:
    python evaluate.py
"""

import os
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    top_k_accuracy_score,
)
from tensorflow import keras

import config
from preprocessing import create_data_generators


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _top_k_accuracy(y_true: np.ndarray, y_prob: np.ndarray, k: int) -> float:
    """Compute top-k accuracy from one-hot true labels and probability matrix."""
    y_true_indices = np.argmax(y_true, axis=1)
    return float(top_k_accuracy_score(y_true_indices, y_prob, k=k))


def _collect_predictions(model: keras.Model, generator) -> tuple[np.ndarray, np.ndarray]:
    """Run the model over all batches in *generator* and return labels + probs."""
    generator.reset()
    all_labels = []
    all_probs = []
    steps = len(generator)

    for step in range(steps):
        x_batch, y_batch = generator[step]
        probs = model.predict(x_batch, verbose=0)
        all_labels.append(y_batch)
        all_probs.append(probs)

    return np.vstack(all_labels), np.vstack(all_probs)


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------


def evaluate() -> None:
    """Run the full evaluation pipeline."""

    # --- Load model ----------------------------------------------------------
    model_path = config.MODEL_SAVE_PATH
    if not os.path.exists(model_path):
        # Fall back to phase-2 best checkpoint
        model_path = model_path.replace(".keras", "_phase2_best.keras")
    if not os.path.exists(model_path):
        model_path = config.MODEL_SAVE_PATH.replace(".keras", "_phase1_best.keras")

    print(f"Loading model from {model_path} ...")
    model = keras.models.load_model(model_path)

    # --- Load class names ----------------------------------------------------
    class_names_path = config.MODEL_SAVE_PATH.replace(".keras", "_classes.json")
    if os.path.exists(class_names_path):
        with open(class_names_path) as f:
            class_names = json.load(f)
    else:
        class_names = None

    # --- Prepare data --------------------------------------------------------
    print("Preparing validation data ...")
    _, val_gen = create_data_generators()
    val_gen.reset()

    if class_names is None:
        class_names = list(val_gen.class_indices.keys())

    num_classes = len(class_names)

    # --- Collect predictions -------------------------------------------------
    print("Running predictions on validation set ...")
    y_true, y_prob = _collect_predictions(model, val_gen)
    y_true_idx = np.argmax(y_true, axis=1)
    y_pred_idx = np.argmax(y_prob, axis=1)

    # --- Top-1 and Top-3 accuracy --------------------------------------------
    top1_acc = accuracy_score(y_true_idx, y_pred_idx)
    if num_classes >= 3:
        top3_acc = _top_k_accuracy(y_true, y_prob, k=3)
    else:
        top3_acc = top1_acc  # trivial when < 3 classes

    print(f"\nTop-1 Accuracy : {top1_acc:.4f}")
    print(f"Top-3 Accuracy : {top3_acc:.4f}")

    # --- Classification report -----------------------------------------------
    report = classification_report(
        y_true_idx, y_pred_idx, target_names=class_names, zero_division=0
    )
    print(f"\nClassification Report:\n{report}")

    # --- Confusion matrix (top 20 classes by sample count) -------------------
    class_counts = np.bincount(y_true_idx, minlength=num_classes)
    top20_indices = np.argsort(class_counts)[-20:][::-1]
    top20_names = [class_names[i] for i in top20_indices]

    # Filter to only samples belonging to top 20 classes
    mask = np.isin(y_true_idx, top20_indices)
    if mask.any():
        # Re-map to contiguous 0..19 indices
        index_map = {old: new for new, old in enumerate(top20_indices)}
        y_true_filtered = np.array([index_map[y] for y in y_true_idx[mask]])
        y_pred_filtered = np.array(
            [index_map.get(y, -1) for y in y_pred_idx[mask]]
        )
        # Drop any predictions outside the top-20 set
        valid = y_pred_filtered >= 0
        y_true_filtered = y_true_filtered[valid]
        y_pred_filtered = y_pred_filtered[valid]

        cm = confusion_matrix(
            y_true_filtered, y_pred_filtered, labels=list(range(len(top20_names)))
        )
    else:
        cm = np.zeros((len(top20_names), len(top20_names)), dtype=int)

    # --- Save results --------------------------------------------------------
    eval_dir = config.EVALUATION_DIR
    os.makedirs(eval_dir, exist_ok=True)

    # Save metrics
    metrics = {
        "top1_accuracy": round(top1_acc, 4),
        "top3_accuracy": round(top3_acc, 4),
        "num_classes": num_classes,
        "num_samples": int(len(y_true_idx)),
    }
    metrics_path = os.path.join(eval_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")

    # Save classification report
    report_path = os.path.join(eval_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"Classification report saved to {report_path}")

    # Save confusion matrix plot
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=top20_names,
        yticklabels=top20_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (Top 20 Classes)")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    cm_path = os.path.join(eval_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved to {cm_path}")

    print("\nEvaluation complete.")


if __name__ == "__main__":
    evaluate()

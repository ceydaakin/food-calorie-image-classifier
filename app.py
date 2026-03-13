"""
Streamlit web interface for the Food Calorie Image Classifier.

Run with:
    streamlit run app.py

Features:
  - Upload a food image (JPEG, PNG, WebP) or capture via camera
  - Displays the top prediction, calorie estimate, and macronutrient breakdown
  - Shows top-3 predictions with confidence bars
  - Warns when confidence is below the threshold
"""

import os
import json

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image
from tensorflow import keras

import config
from preprocessing import preprocess_single_image, validate_image
from predict import predict_food, get_nutrition_info, is_food_image, load_nutrition_db

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Food Calorie Classifier",
    page_icon="🍽️",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Cached resource loaders
# ---------------------------------------------------------------------------


@st.cache_resource
def load_model() -> keras.Model:
    """Load the trained model (cached across reruns)."""
    model_path = config.MODEL_SAVE_PATH
    if not os.path.exists(model_path):
        model_path = model_path.replace(".keras", "_phase2_best.keras")
    if not os.path.exists(model_path):
        model_path = model_path.replace("_phase2_best.keras", "_phase1_best.keras")
    if not os.path.exists(model_path):
        st.error(
            f"No trained model found at `{config.MODEL_SAVE_PATH}`. "
            "Please train the model first by running `python train.py`."
        )
        st.stop()
    return keras.models.load_model(model_path)


@st.cache_resource
def load_class_names() -> list[str]:
    """Load the class-name list saved during training."""
    path = config.MODEL_SAVE_PATH.replace(".keras", "_classes.json")
    if not os.path.exists(path):
        st.error(
            f"Class names file not found at `{path}`. "
            "Please train the model first."
        )
        st.stop()
    with open(path) as f:
        return json.load(f)


@st.cache_resource
def load_nutrition() -> pd.DataFrame:
    """Load the nutrition database (cached)."""
    return load_nutrition_db(config.NUTRITION_DB_PATH)


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------


def _macronutrient_chart(nutrition: dict) -> go.Figure:
    """Create a horizontal bar chart showing protein / carbs / fat breakdown."""
    macros = {
        "Protein": nutrition.get("protein_g", 0),
        "Carbs": nutrition.get("carbs_g", 0),
        "Fat": nutrition.get("fat_g", 0),
    }
    colors = {"Protein": "#4CAF50", "Carbs": "#2196F3", "Fat": "#FF9800"}

    fig = go.Figure()
    for name, value in macros.items():
        fig.add_trace(
            go.Bar(
                y=["Macronutrients"],
                x=[value],
                name=f"{name} ({value}g)",
                orientation="h",
                marker_color=colors[name],
                text=f"{value}g",
                textposition="inside",
            )
        )

    fig.update_layout(
        barmode="stack",
        height=120,
        margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        xaxis_title="Grams",
        yaxis=dict(visible=False),
    )
    return fig


def _confidence_bar(label: str, confidence: float) -> None:
    """Render a labelled progress bar for a prediction."""
    pct = int(confidence * 100)
    display_name = label.replace("_", " ").title()
    st.markdown(f"**{display_name}** — {pct}%")
    st.progress(confidence)


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------


def main() -> None:
    st.title("Food Calorie Image Classifier")
    st.markdown(
        "Upload or capture a photo of your meal to get a calorie estimate "
        "and macronutrient breakdown."
    )

    # --- Load resources ------------------------------------------------------
    model = load_model()
    class_names = load_class_names()
    nutrition_db = load_nutrition()

    # --- Image input ---------------------------------------------------------
    st.subheader("Upload a food image")

    tab_upload, tab_camera = st.tabs(["Upload File", "Camera"])

    image: Image.Image | None = None

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png", "webp"],
            help="Supported formats: JPEG, PNG, WebP (max 10 MB)",
        )
        if uploaded_file is not None:
            if not validate_image(uploaded_file):
                st.error("Invalid image file. Please upload a valid JPEG, PNG, or WebP image under 10 MB.")
            else:
                uploaded_file.seek(0)
                image = Image.open(uploaded_file).convert("RGB")

    with tab_camera:
        camera_image = st.camera_input("Take a photo")
        if camera_image is not None:
            image = Image.open(camera_image).convert("RGB")

    if image is None:
        st.info("Please upload or capture a food image to get started.")
        _disclaimer()
        return

    # --- Display uploaded image ----------------------------------------------
    st.image(image, caption="Your image", use_container_width=True)

    # --- Prediction ----------------------------------------------------------
    with st.spinner("Analysing image ..."):
        predictions = predict_food(model, image, class_names)

    if not predictions:
        st.error("Could not generate predictions for this image.")
        _disclaimer()
        return

    top_class, top_conf = predictions[0]
    food_detected = is_food_image(predictions)

    # --- Warning if low confidence -------------------------------------------
    if not food_detected:
        st.warning(
            "Unable to confidently identify this food. "
            "The top prediction confidence is below 50 %. "
            "Results shown below may not be accurate."
        )

    # --- Top prediction ------------------------------------------------------
    nutrition = get_nutrition_info(top_class, nutrition_db)
    display_name = nutrition.get("food_name_display", top_class.replace("_", " ").title())

    col1, col2 = st.columns(2)
    with col1:
        st.metric(label="Identified Food", value=display_name)
        st.metric(label="Confidence", value=f"{int(top_conf * 100)}%")
    with col2:
        calories = nutrition.get("calories", "N/A")
        serving = nutrition.get("serving_size", "N/A")
        st.markdown(f"### {calories} kcal")
        st.caption(f"per {serving}")

    # --- Macronutrient breakdown ---------------------------------------------
    st.subheader("Macronutrient Breakdown")
    fig = _macronutrient_chart(nutrition)
    st.plotly_chart(fig, use_container_width=True)

    # Detail table
    detail_cols = ["serving_size", "serving_weight_g", "calories", "protein_g", "carbs_g", "fat_g", "fiber_g"]
    detail_data = {col.replace("_", " ").title(): [nutrition.get(col, "N/A")] for col in detail_cols}
    st.dataframe(pd.DataFrame(detail_data), hide_index=True, use_container_width=True)

    # --- Top-3 predictions ---------------------------------------------------
    with st.expander("Top-3 Predictions", expanded=False):
        for cls_name, conf in predictions:
            _confidence_bar(cls_name, conf)
            pred_nutrition = get_nutrition_info(cls_name, nutrition_db)
            cal = pred_nutrition.get("calories", "N/A")
            srv = pred_nutrition.get("serving_size", "N/A")
            st.caption(f"{cal} kcal per {srv}")
            st.divider()

    _disclaimer()


def _disclaimer() -> None:
    st.markdown("---")
    st.caption(
        "**Disclaimer:** Calorie and nutritional estimates are approximate and "
        "based on standard serving sizes. Actual values may vary depending on "
        "preparation method, portion size, and ingredients. This tool is not a "
        "substitute for professional dietary advice."
    )


if __name__ == "__main__":
    main()

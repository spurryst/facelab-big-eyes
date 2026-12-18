"""
Standalone Interactive Streamlit Previewer for Person 2 (Big Eyes Effect).

Kept strictly OUTSIDE `FaceLab/effects/` in compliance with Common Coding Rule 4
("Do not create separate Streamlit interfaces inside individual effect files").

Allows Person 2 to:
- Upload any portrait photo,
- Independently select and adjust Left Eye and Right Eye centers, radii, and intensities,
- Compare Original vs. Transformed images side by side,
- Download the transformed PNG and record the Demo Video clip.

Run with:
    streamlit run tests/preview_big_eyes.py
"""

from __future__ import annotations

import io
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FACELAB_DIR = PROJECT_ROOT / "FaceLab"
sys.path.insert(0, str(FACELAB_DIR))

from effects.big_eyes import apply_effect  # noqa: E402


def draw_selection_guides(
    rgb_image: np.ndarray,
    left_enabled: bool,
    left_center: tuple[int, int],
    left_radius: int,
    right_enabled: bool,
    right_center: tuple[int, int],
    right_radius: int,
) -> np.ndarray:
    """Draw non-destructive eye selection circles on the original preview image."""
    overlay = rgb_image.copy()
    thickness = max(2, min(overlay.shape[:2]) // 250)
    if left_enabled:
        cv2.circle(overlay, left_center, left_radius, (0, 210, 255), thickness, cv2.LINE_AA)
        cv2.circle(overlay, left_center, max(3, thickness + 1), (0, 210, 255), -1, cv2.LINE_AA)
    if right_enabled:
        cv2.circle(overlay, right_center, right_radius, (255, 140, 0), thickness, cv2.LINE_AA)
        cv2.circle(overlay, right_center, max(3, thickness + 1), (255, 140, 0), -1, cv2.LINE_AA)
    return overlay


def main() -> None:
    st.set_page_config(page_title="FaceLab - Big Eyes Tester (Person 2)", layout="wide")
    st.title("FaceLab - Big Eyes Transformation Preview (Person 2)")
    st.caption(
        "Standalone test bench for `effects/big_eyes.py` (`apply_effect(image, center, radius, strength)`)."
    )

    uploaded = st.file_uploader("Upload a portrait photo (JPG / PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Upload a portrait photo above to interactively test Left & Right Big Eyes transformations.")
        return

    pil_img = Image.open(uploaded).convert("RGB")
    original_rgb = np.array(pil_img, dtype=np.uint8)
    height, width, _ = original_rgb.shape
    default_radius = max(15, int(min(width, height) * 0.10))

    with st.sidebar:
        st.header("Eye Selection & Intensity")
        show_guides = st.checkbox("Show selection circles on Original", value=True)

        st.subheader("Left Eye (Viewer's Left)")
        left_enabled = st.checkbox("Enable Left Eye", value=True)
        left_x = st.slider("Left Eye X", 0, width - 1, int(width * 0.38))
        left_y = st.slider("Left Eye Y", 0, height - 1, int(height * 0.42))
        left_r = st.slider("Left Eye Radius (px)", 5, max(20, min(width, height) // 2), default_radius)
        left_s = st.slider("Left Eye Strength (0-100)", 0, 100, 65)

        st.divider()

        st.subheader("Right Eye (Viewer's Right)")
        right_enabled = st.checkbox("Enable Right Eye", value=True)
        right_x = st.slider("Right Eye X", 0, width - 1, int(width * 0.62))
        right_y = st.slider("Right Eye Y", 0, height - 1, int(height * 0.42))
        right_r = st.slider("Right Eye Radius (px)", 5, max(20, min(width, height) // 2), default_radius)
        right_s = st.slider("Right Eye Strength (0-100)", 0, 100, 65)

    # Apply `apply_effect` sequentially just as Person 4's `app.py` does
    transformed_rgb = original_rgb.copy()
    if left_enabled:
        transformed_rgb = apply_effect(transformed_rgb, (left_x, left_y), left_r, left_s)
    if right_enabled:
        transformed_rgb = apply_effect(transformed_rgb, (right_x, right_y), right_r, right_s)

    left_preview = (
        draw_selection_guides(
            original_rgb,
            left_enabled,
            (left_x, left_y),
            left_r,
            right_enabled,
            (right_x, right_y),
            right_r,
        )
        if show_guides
        else original_rgb
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader(f"Original ({width} x {height})")
        st.image(left_preview, width="stretch")
    with col2:
        st.subheader("Big Eyes Result")
        st.image(transformed_rgb, width="stretch")

    # PNG download
    buf = io.BytesIO()
    Image.fromarray(transformed_rgb).save(buf, format="PNG")
    st.download_button(
        label="Download Transformed PNG",
        data=buf.getvalue(),
        file_name="big_eyes_transformed.png",
        mime="image/png",
    )


if __name__ == "__main__":
    main()

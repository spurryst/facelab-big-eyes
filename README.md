# FaceLab — Big Eyes Transformation (Digital Image Processing)

A classical Digital Image Processing (DIP) module and interactive preview bench for localized, artifact-free **Big Eyes** portrait transformations, built with **Python 3.11**, **OpenCV**, **NumPy**, and **Streamlit** as part of the **CS 4007 Digital Image Processing** *FaceLab – Funny Face Transformation Studio* project (Person 2 contribution).

> **100% Classical Image Processing:** No pretrained generative models or external AI face-editing APIs are used. Every distortion is computed directly from inverse radial geometric mapping, 2D bicubic interpolation, and feathered circular alpha blending.

---

## Visual Results

### Symmetric Big Eyes (`strength = 85`)
![Symmetric Big Eyes Comparison](tests/output/portrait_2_frontal_closeup_comparison.png)

### Independent Left / Right Eye Control (`Left = 95`, `Right = 35`)
![Asymmetric Big Eyes Comparison](tests/output/portrait_2_frontal_asymmetric_eyes_closeup.png)

### Multi-Resolution Verification (`512 × 512` Portrait, `strength = 85`)
![Astronaut Portrait Big Eyes Comparison](tests/output/portrait_1_astronaut_closeup_comparison.png)

---

## Key Features

- **Unified FaceLab Integration Contract:** Implements `apply_effect(image, center, radius, strength)` accepting and returning `(H, W, 3)` `uint8` RGB NumPy arrays without mutating the original image.
- **Smooth $C^\infty$ Radial Lens Magnification:** Magnifies the pupil and iris up to **3.33× linearly (11.1× area)** at `strength = 100` while smoothly compressing the surrounding eyelids and eye socket outward with $C^1$ boundary continuity and guaranteed non-folding monotonicity.
- **2D Bicubic Interpolation:** Uses `cv2.remap(..., interpolation=cv2.INTER_CUBIC)` over a 2-pixel-padded, boundary-clipped region of interest (ROI) so high-resolution portraits update in `< 1 ms` with sharp eyelashes and corneal catchlights.
- **Seamless Feathered Circular Masking:** Uses a cubic Hermite smoothstep alpha mask on the outer 15% rim ($0.85 \le u < 1.0$) to eliminate visible seams and double-edge ghosting while keeping every pixel outside `radius` 100% untouched.
- **Separate Left & Right Eye Transformations:** Sequential `apply_effect` calls (or the `apply_separate_eyes` helper) allow independent centers, radii, and intensities for each eye.
- **Hardened Validation & Boundary Safety:** Handles eyes near or partially outside photo borders, read-only or non-contiguous NumPy views, `NaN`/out-of-range parameters, and invalid image formats cleanly.

---

## Repository Structure

```text
.
├── README.md                          # Project overview, visual showcase, and quick start
├── docs/
│   └── BIG_EYES_ALGORITHM.md          # Mathematical derivation, DIP pipeline, and analysis table
├── FaceLab/
│   ├── requirements.txt               # Shared Python dependencies
│   └── effects/
│       ├── __init__.py                # Package initializer
│       └── big_eyes.py                # Core Big Eyes DIP module (Person 2 deliverable)
├── tests/
│   ├── test_big_eyes.py               # Automated compliance, edge-case, and example generator
│   ├── preview_big_eyes.py            # Standalone Streamlit interactive tester
│   ├── sample_portraits/              # Public-domain portraits used for reproducible testing
│   └── output/                        # Generated original, transformed, and comparison PNGs
└── DIP_Project_Guidelines_2026.pdf    # Course term project specification
```

---

## Quick Start

### 1. Install Dependencies (Python 3.11+)
```bash
pip install -r FaceLab/requirements.txt
```

### 2. Run the Automated Test Suite & Regenerate Sample Outputs
```bash
python tests/test_big_eyes.py --strength 85
```
You can also run it on your own portrait photos:
```bash
python tests/test_big_eyes.py path/to/portrait1.jpg path/to/portrait2.jpg --strength 75
```

### 3. Launch the Interactive Streamlit Previewer
```bash
streamlit run tests/preview_big_eyes.py
```
Upload any portrait photo, adjust the Left and Right Eye `(X, Y, Radius, Strength)` sliders independently, toggle selection guides, compare before/after side by side, and download the transformed PNG.

---

## Python API Usage

```python
import cv2
from FaceLab.effects.big_eyes import apply_effect, apply_separate_eyes

# Load image and convert BGR -> RGB (uint8)
bgr = cv2.imread("tests/sample_portraits/portrait_2_frontal.jpg")
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

# Option 1: Common FaceLab interface (called once per eye)
out = apply_effect(rgb, center=(445, 214), radius=50, strength=85)
out = apply_effect(out, center=(550, 213), radius=50, strength=85)

# Option 2: Convenience helper for independent left/right eye settings
asymmetric = apply_separate_eyes(
    rgb,
    left_center=(445, 214), left_radius=58, left_strength=95,
    right_center=(550, 213), right_radius=42, right_strength=35,
)
```

---

## Technical Documentation

For the full mathematical formulation, monotonicity proof, surrounding eye-region compression analysis, and intensity-vs-magnification table, see **[docs/BIG_EYES_ALGORITHM.md](docs/BIG_EYES_ALGORITHM.md)**.

---

## Sample Image Attribution

The sample portraits in `tests/sample_portraits/` are public-domain U.S. government photographs (NASA official astronaut portrait of Eileen Collins and an official White House portrait) included solely for reproducible image-processing verification.

"""
Automated Verification & Portrait Example Generator for Big Eyes (Person 2).

Covers all Section 6 Testing Requirements:
- Tests multiple image sizes and aspect ratios.
- Tests different effect intensity values (0 to 100).
- Verifies effect is strictly limited to the selected circular region.
- Verifies output dimensions remain unchanged and input array is never mutated.
- Verifies output is an RGB uint8 NumPy array.
- Tests independent left and right eye transformations and boundary edge cases.
- Generates original, transformed, and side-by-side comparison PNG examples
  (supports user portrait photos via CLI arguments or tests/sample_portraits/).

Usage:
    python tests/test_big_eyes.py
    python tests/test_big_eyes.py portrait1.jpg portrait2.jpg --strength 75
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

# Add FaceLab directory to import path so `from effects.big_eyes import apply_effect`
# mirrors how Person 4's `app.py` imports the module.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FACELAB_DIR = PROJECT_ROOT / "FaceLab"
sys.path.insert(0, str(FACELAB_DIR))

from effects.big_eyes import apply_effect, apply_separate_eyes  # noqa: E402


def create_synthetic_portrait(width: int, height: int, seed: int = 42) -> tuple[np.ndarray, dict]:
    """
    Create a detailed synthetic RGB portrait with textured iris, pupil, catchlight,
    eyelids, eyebrows, nose, and mouth for deterministic geometric verification.
    """
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), (232, 238, 245), dtype=np.uint8)

    cx_face, cy_face = width // 2, height // 2
    rx_face, ry_face = int(width * 0.30), int(height * 0.38)

    # Face oval (RGB)
    cv2.ellipse(img, (cx_face, cy_face), (rx_face, ry_face), 0, 0, 360, (235, 195, 168), -1, cv2.LINE_AA)

    eye_y = int(cy_face - ry_face * 0.18)
    eye_dx = int(rx_face * 0.42)
    left_eye = (cx_face - eye_dx, eye_y)
    right_eye = (cx_face + eye_dx, eye_y)
    iris_r = max(8, int(min(width, height) * 0.035))

    for ex, ey in (left_eye, right_eye):
        # Sclera (white of the eye)
        cv2.ellipse(
            img, (ex, ey), (int(iris_r * 1.85), int(iris_r * 1.05)),
            0, 0, 360, (250, 250, 252), -1, cv2.LINE_AA,
        )
        # Iris outer ring and radial texture spokes
        cv2.circle(img, (ex, ey), iris_r, (72, 118, 148), -1, cv2.LINE_AA)
        for angle_deg in range(0, 360, 15):
            rad = np.deg2rad(angle_deg)
            x2 = int(round(ex + np.cos(rad) * iris_r * 0.92))
            y2 = int(round(ey + np.sin(rad) * iris_r * 0.92))
            cv2.line(img, (ex, ey), (x2, y2), (98, 152, 178), 1, cv2.LINE_AA)
        # Pupil & specular catchlight
        cv2.circle(img, (ex, ey), max(3, int(iris_r * 0.42)), (20, 22, 25), -1, cv2.LINE_AA)
        cv2.circle(
            img,
            (ex - max(2, iris_r // 4), ey - max(2, iris_r // 4)),
            max(2, iris_r // 5),
            (255, 255, 255),
            -1,
            cv2.LINE_AA,
        )
        # Eyelid outline & eyebrow
        cv2.ellipse(
            img, (ex, ey), (int(iris_r * 1.85), int(iris_r * 1.05)),
            0, 0, 360, (70, 48, 40), max(1, iris_r // 7), cv2.LINE_AA,
        )
        cv2.ellipse(
            img, (ex, ey - int(iris_r * 1.4)), (int(iris_r * 2.1), int(iris_r * 0.55)),
            0, 195, 345, (65, 45, 35), max(2, iris_r // 4), cv2.LINE_AA,
        )

    # Nose & smile
    cv2.line(
        img,
        (cx_face, eye_y + iris_r),
        (cx_face, cy_face + int(ry_face * 0.18)),
        (195, 148, 122),
        max(2, iris_r // 4),
        cv2.LINE_AA,
    )
    cv2.ellipse(
        img,
        (cx_face, cy_face + int(ry_face * 0.36)),
        (int(rx_face * 0.34), int(ry_face * 0.14)),
        0, 15, 165, (185, 88, 88), max(2, iris_r // 4), cv2.LINE_AA,
    )

    # Subtle natural sensor texture so interpolation behavior is realistic
    noise = rng.integers(-3, 4, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    meta = {
        "left_eye": left_eye,
        "right_eye": right_eye,
        "recommended_radius": int(iris_r * 2.6),
    }
    return img, meta


def run_unit_tests() -> None:
    """Execute strict automated verification tests for effects/big_eyes.py."""
    print("Running Big Eyes unit & compliance tests...")

    # 1. Multi-resolution, RGB uint8 type, immutability, and strict region locality
    resolutions = [(360, 480), (810, 1080), (1440, 1920), (377, 513)]
    for width, height in resolutions:
        img, meta = create_synthetic_portrait(width, height)
        original_backup = img.copy()
        cx, cy = meta["left_eye"]
        radius = meta["recommended_radius"]

        out = apply_effect(img, (cx, cy), radius, strength=65)

        assert isinstance(out, np.ndarray), "Output must be a NumPy ndarray."
        assert out.dtype == np.uint8, f"Expected uint8, got {out.dtype}."
        assert out.shape == img.shape, f"Dimension mismatch: {out.shape} != {img.shape}."
        assert np.array_equal(img, original_backup), "Input image was mutated in place!"

        # Check that pixels strictly outside the selected circular region are untouched
        yy, xx = np.ogrid[:height, :width]
        outside_circle = ((xx - cx) ** 2 + (yy - cy) ** 2) >= (radius ** 2)
        assert np.array_equal(
            out[outside_circle], img[outside_circle]
        ), f"Pixels outside selected radius were modified at resolution {width}x{height}!"
        assert not np.array_equal(
            out[~outside_circle], img[~outside_circle]
        ), "Interior eye pixels should be transformed when strength > 0!"

    print("  [PASS] Output shape, uint8 RGB format, immutability, and strict region locality.")

    # 2. Intensity values sweep (0, 25, 50, 75, 100)
    img, meta = create_synthetic_portrait(600, 750)
    cx, cy = meta["left_eye"]
    radius = meta["recommended_radius"]

    out_zero = apply_effect(img, (cx, cy), radius, strength=0)
    assert np.array_equal(out_zero, img), "strength=0 must return an exact copy of the image."

    prev_diff = 0.0
    for strength in (20, 40, 60, 80, 100):
        out_s = apply_effect(img, (cx, cy), radius, strength=strength)
        mean_diff = float(np.abs(out_s.astype(np.float32) - img.astype(np.float32)).mean())
        assert mean_diff > prev_diff, (
            f"Expected stronger transformation at strength={strength} "
            f"(diff={mean_diff:.4f} <= {prev_diff:.4f})."
        )
        prev_diff = mean_diff

    print("  [PASS] Strength sweep (0..100) monotonic intensity verification.")

    # 3. Separate transformations for left and right eyes (symmetric & asymmetric)
    out_left = apply_effect(img, meta["left_eye"], radius, strength=85)
    out_both = apply_effect(out_left, meta["right_eye"], int(radius * 0.9), strength=45)
    out_helper = apply_separate_eyes(
        img,
        left_center=meta["left_eye"],
        left_radius=radius,
        left_strength=85,
        right_center=meta["right_eye"],
        right_radius=int(radius * 0.9),
        right_strength=45,
    )
    assert np.array_equal(out_both, out_helper), "Sequential left/right calls should match helper."
    print("  [PASS] Independent left-eye and right-eye transformations.")

    # 4. Boundary & invalid selection handling
    border_cases = [
        ((0, 0), 40, 70),
        ((599, 749), 40, 70),
        ((-10, 200), 35, 80),      # Partially overlapping left border
        ((-300, -300), 50, 80),    # Completely outside image
        ((300, 300), 0, 80),       # Zero radius
        ((300, 300), -25, 80),     # Negative radius
        (None, 40, 80),            # Missing center selection
        ((300, 300), 40, -15),     # Clamped below 0 -> unchanged
        ((300, 300), 40, 150),     # Clamped to 100 -> valid image
    ]
    for center, rad, st in border_cases:
        res = apply_effect(img, center, rad, st)
        assert res.shape == img.shape and res.dtype == np.uint8

    # 5. Invalid image dtype/shape raises appropriate errors
    try:
        apply_effect(np.zeros((100, 100), dtype=np.uint8), (50, 50), 20, 50)
        raise AssertionError("2D grayscale array should raise ValueError.")
    except ValueError:
        pass

    try:
        apply_effect(np.zeros((100, 100, 3), dtype=np.float32), (50, 50), 20, 50)
        raise AssertionError("float32 image should raise ValueError.")
    except ValueError:
        pass

    # 6. Additional edge cases: read-only arrays, non-contiguous slices, huge radius,
    #    exact Pythagorean circle boundary, and invalid string/bool parameters.
    ro_img = img.copy()
    ro_img.setflags(write=False)
    ro_out = apply_effect(ro_img, (200, 200), 40, 75)
    assert ro_out.flags.writeable and ro_out.dtype == np.uint8

    non_contig = img[:, ::-1, :]  # negative-stride non-contiguous view
    assert not non_contig.flags["C_CONTIGUOUS"]
    nc_out = apply_effect(non_contig, (200, 200), 40, 75)
    assert nc_out.shape == non_contig.shape and nc_out.dtype == np.uint8

    # Exact Pythagorean boundary: (15^2 + 20^2 == 25^2) must remain strictly untouched
    pyth_out = apply_effect(img, (100, 100), 25, 100)
    assert np.array_equal(pyth_out[120, 115], img[120, 115]), (
        "Exact boundary pixel r == radius must not be modified!"
    )

    # Extreme radius & non-finite numbers must never overflow or crash
    huge_out = apply_effect(img, (300, 300), 1e25, 80)
    assert huge_out.shape == img.shape and huge_out.dtype == np.uint8
    nan_out = apply_effect(img, (float("nan"), 100), 40, 80)
    assert np.array_equal(nan_out, img)

    # Tiny 1x1 and 2x2 valid RGB images
    tiny_1x1 = np.full((1, 1, 3), 128, dtype=np.uint8)
    assert np.array_equal(apply_effect(tiny_1x1, (0, 0), 5, 80), tiny_1x1)

    # Reject string/dict center and boolean parameters
    for bad_args in [
        (img, "12", 30, 50),
        (img, {"x": 10, "y": 20}, 30, 50),
        (img, (True, 20), 30, 50),
        (img, (100, 100), True, 50),
        (img, (100, 100), 30, False),
    ]:
        try:
            apply_effect(*bad_args)
            raise AssertionError(f"Expected TypeError for bad args: {bad_args[1:]}")
        except TypeError:
            pass

    # 7. Simulate Person 4's app.py import styles & keyword/positional calls
    import effects.big_eyes as big_eyes_mod

    sim_pos = big_eyes_mod.apply_effect(img, (220, 260), 45, 70)
    sim_kw = big_eyes_mod.apply_effect(
        image=img, center=[220, 260], radius=45, strength=70
    )
    assert np.array_equal(sim_pos, sim_kw), "Positional and keyword calls must match."

    print("  [PASS] Image boundary safety, non-contiguous/read-only views, and app.py integration checks.")


# Exact eye centers (left_center, right_center, radius) for bundled public-domain sample portraits
KNOWN_PORTRAIT_EYES: dict[str, tuple[tuple[int, int], tuple[int, int], int]] = {
    "portrait_1_astronaut": ((202, 102), (245, 104), 22),
    "portrait_2_frontal": ((445, 214), (550, 213), 50),
}


def detect_eyes_or_fallback(
    rgb_image: np.ndarray, stem: str = ""
) -> tuple[tuple[int, int], tuple[int, int], int]:
    """
    Locate left and right eyes on a portrait for CLI example generation.
    Compatible with both OpenCV 4.x (Haar cascades) and OpenCV 5.x (classical DIP
    YCrCb skin + Difference-of-Gaussians iris locator).
    """
    if stem in KNOWN_PORTRAIT_EYES:
        return KNOWN_PORTRAIT_EYES[stem]

    h, w, _ = rgb_image.shape
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)

    # OpenCV 4.x path if CascadeClassifier is available
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            upper_face = gray[fy : fy + int(fh * 0.65), fx : fx + fw]
            eyes = eye_cascade.detectMultiScale(upper_face, scaleFactor=1.1, minNeighbors=4)
            if len(eyes) >= 2:
                top_two = sorted(eyes, key=lambda b: b[2] * b[3], reverse=True)[:2]
                top_two.sort(key=lambda b: b[0])
                centers = [
                    (int(fx + ex + ew / 2), int(fy + ey + eh / 2))
                    for (ex, ey, ew, eh) in top_two
                ]
                avg_eye_w = 0.5 * (top_two[0][2] + top_two[1][2])
                return centers[0], centers[1], max(15, int(round(avg_eye_w * 0.85)))

    # OpenCV 5.x compatible classical DIP skin-box + DoG dark-iris pair locator
    ycrcb = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2YCrCb)
    skin = cv2.inRange(ycrcb, (50, 133, 77), (255, 173, 127))
    ys, xs = np.where(skin > 0)
    if len(xs) > 200:
        fx0, fx1 = int(np.percentile(xs, 8)), int(np.percentile(xs, 92))
        fy0, fy1 = int(np.percentile(ys, 5)), int(np.percentile(ys, 90))
        fw, fh = max(40, fx1 - fx0), max(40, fy1 - fy0)
        ey0 = max(0, fy0 + int(fh * 0.18))
        ey1 = min(h, fy0 + int(fh * 0.50))
        if ey1 > ey0 + 10 and fx1 > fx0 + 20:
            g_f = gray.astype(np.float32)
            sigma = max(3.0, fw * 0.025)
            dog = cv2.GaussianBlur(g_f, (0, 0), sigma * 2.4) - cv2.GaussianBlur(g_f, (0, 0), sigma)
            band = dog[ey0:ey1, fx0:fx1]
            mid = band.shape[1] // 2
            yl, xl = np.unravel_index(np.argmax(band[:, :mid]), band[:, :mid].shape)
            yr, xr = np.unravel_index(np.argmax(band[:, mid:]), band[:, mid:].shape)
            left_c = (fx0 + int(xl), ey0 + int(yl))
            right_c = (fx0 + mid + int(xr), ey0 + int(yr))
            ipd = max(30.0, float(np.hypot(right_c[0] - left_c[0], right_c[1] - left_c[1])))
            return left_c, right_c, max(15, int(round(ipd * 0.48)))

    # Fallback centered portrait proportions
    return (int(w * 0.38), int(h * 0.42)), (int(w * 0.62), int(h * 0.42)), max(20, int(min(w, h) * 0.10))


def save_rgb_png(path: Path, rgb_image: np.ndarray) -> None:
    """Save an RGB uint8 NumPy image as PNG via OpenCV."""
    bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


def make_side_by_side(original: np.ndarray, transformed: np.ndarray) -> np.ndarray:
    """Create a labeled side-by-side RGB comparison banner."""
    h, w, _ = original.shape
    divider = np.full((h, 6, 3), 255, dtype=np.uint8)
    combined = np.hstack([original, divider, transformed])

    banner_h = max(36, int(h * 0.07))
    banner = np.full((banner_h, combined.shape[1], 3), (30, 34, 42), dtype=np.uint8)
    font_scale = max(0.55, min(1.2, w / 650.0))
    thickness = max(1, int(round(font_scale * 2)))

    cv2.putText(
        banner, "Original", (16, int(banner_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (240, 244, 248), thickness, cv2.LINE_AA,
    )
    cv2.putText(
        banner, "Big Eyes Effect", (w + 22, int(banner_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (120, 220, 255), thickness, cv2.LINE_AA,
    )
    return np.vstack([banner, combined])


def generate_examples(photo_paths: list[Path], strength: float) -> None:
    """Generate original, transformed, and side-by-side PNG files."""
    out_dir = Path(__file__).resolve().parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Always generate two synthetic portraits at different sizes
    for idx, (w, h) in enumerate([(640, 800), (960, 1200)], start=1):
        synth_img, meta = create_synthetic_portrait(w, h, seed=100 + idx)
        rad = meta["recommended_radius"]
        transformed = apply_effect(synth_img, meta["left_eye"], rad, strength=strength)
        transformed = apply_effect(transformed, meta["right_eye"], rad, strength=strength)

        save_rgb_png(out_dir / f"synthetic_portrait_{idx}_original.png", synth_img)
        save_rgb_png(out_dir / f"synthetic_portrait_{idx}_big_eyes.png", transformed)
        save_rgb_png(
            out_dir / f"synthetic_portrait_{idx}_comparison.png",
            make_side_by_side(synth_img, transformed),
        )

    # Also process any real portrait photos supplied via CLI or tests/sample_portraits/
    sample_dir = Path(__file__).resolve().parent / "sample_portraits"
    if not photo_paths and sample_dir.exists():
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            photo_paths.extend(sorted(sample_dir.glob(ext)))

    for p in photo_paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"  [WARN] Could not read image: {p}")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        stem = p.stem
        left_c, right_c, rad = detect_eyes_or_fallback(rgb, stem=stem)
        transformed = apply_effect(rgb, left_c, rad, strength=strength)
        transformed = apply_effect(transformed, right_c, rad, strength=strength)

        save_rgb_png(out_dir / f"{stem}_original.png", rgb)
        save_rgb_png(out_dir / f"{stem}_big_eyes.png", transformed)
        save_rgb_png(
            out_dir / f"{stem}_comparison.png",
            make_side_by_side(rgb, transformed),
        )

        # Also save a close-up face comparison & asymmetric crazy-eyes example
        cx_mid = (left_c[0] + right_c[0]) // 2
        cy_mid = (left_c[1] + right_c[1]) // 2
        half_crop = int(rad * 3.8)
        h_img, w_img, _ = rgb.shape
        x0 = max(0, cx_mid - half_crop)
        x1 = min(w_img, cx_mid + half_crop)
        y0 = max(0, cy_mid - int(half_crop * 0.85))
        y1 = min(h_img, cy_mid + int(half_crop * 1.35))
        if x1 - x0 > 80 and y1 - y0 > 80:
            save_rgb_png(
                out_dir / f"{stem}_closeup_comparison.png",
                make_side_by_side(rgb[y0:y1, x0:x1], transformed[y0:y1, x0:x1]),
            )
            asymmetric = apply_separate_eyes(
                rgb,
                left_center=left_c,
                left_radius=int(rad * 1.15),
                left_strength=95.0,
                right_center=right_c,
                right_radius=int(rad * 0.85),
                right_strength=35.0,
            )
            save_rgb_png(
                out_dir / f"{stem}_asymmetric_eyes_closeup.png",
                make_side_by_side(rgb[y0:y1, x0:x1], asymmetric[y0:y1, x0:x1]),
            )

        print(
            f"  [SAVED] {stem}: eyes={left_c}, {right_c}, radius={rad}, "
            f"strength={strength} -> {out_dir / f'{stem}_comparison.png'}"
        )

    print(f"Example outputs saved to: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test FaceLab Big Eyes effect module.")
    parser.add_argument(
        "photos",
        nargs="*",
        type=Path,
        help="Optional portrait photo paths (.jpg/.png) to transform and compare.",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=75.0,
        help="Effect intensity (0-100) for generated example images (default: 75).",
    )
    args = parser.parse_args()

    run_unit_tests()
    generate_examples(list(args.photos), args.strength)
    print("\nAll Big Eyes tests passed successfully!")


if __name__ == "__main__":
    main()

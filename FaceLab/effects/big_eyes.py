"""
Big Eyes Transformation Module (Person 2) - FaceLab.

Implements localized eye enlargement and surrounding eye-region distortion
using classical Digital Image Processing (DIP) techniques:
1. Inverse (backward) radial geometric mapping with a C-infinity quartic lens profile.
2. 2D bicubic spatial interpolation via OpenCV remap.
3. Smooth Hermite-feathered circular masking and per-pixel alpha blending.

Function Contract (Common FaceLab Standard):
    apply_effect(image, center, radius, strength) -> np.ndarray (RGB, uint8)
    - strength valid range: 0 to 100 (default: 50)
"""

from __future__ import annotations

import cv2
import numpy as np

# Documented effect intensity range and default value
MIN_STRENGTH: float = 0.0
MAX_STRENGTH: float = 100.0
DEFAULT_STRENGTH: float = 50.0

# Maximum radial magnification coefficient k at strength = 100.
# Central linear magnification is M = 1 / (1 - k):
#   strength = 0   -> k = 0.00 -> 1.00x (identity)
#   strength = 50  -> k = 0.35 -> 1.54x linear (~2.37x area)
#   strength = 100 -> k = 0.70 -> 3.33x linear (~11.1x area)
# For all k in [0, 1), the radial mapping is strictly monotonic (no folding).
_MAX_WARP_COEFFICIENT: float = 0.70

# Normalized radius u = r / radius at which smooth mask feathering begins.
# Keeping u = 0.85 ensures full warp clarity across the iris and eyelids while
# smoothly feathering sub-pixel boundary transitions to strictly 0 at r = radius.
_MASK_FEATHER_START: float = 0.85

# Extra pixel padding around the ROI bounding box so 4x4 bicubic interpolation
# has true neighboring image pixels right up to the circular effect boundary.
_INTERPOLATION_PAD: int = 2


def _validate_rgb_image(image: np.ndarray) -> None:
    """Validate that the input image is a non-empty 3-channel uint8 RGB NumPy array."""
    if not isinstance(image, np.ndarray):
        raise TypeError(
            f"Input 'image' must be a NumPy ndarray, got {type(image).__name__}."
        )
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Input 'image' must have shape (H, W, 3) in RGB format, got {image.shape}."
        )
    if image.dtype != np.uint8:
        raise ValueError(
            f"Input 'image' must have data type uint8, got {image.dtype}."
        )
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("Input 'image' height and width must both be positive.")


def apply_effect(
    image: np.ndarray,
    center: tuple[float, float] | list[float] | np.ndarray,
    radius: float,
    strength: float = DEFAULT_STRENGTH,
) -> np.ndarray:
    """
    Enlarge a selected eye region and smoothly compress the surrounding eye area.

    To transform the left and right eyes separately with independent sizes or
    intensities, call this function once for the left eye and once for the right
    eye on the returned image (or use ``apply_separate_eyes``).

    Parameters
    ----------
    image : np.ndarray
        Input portrait image in RGB format with shape ``(H, W, 3)`` and dtype ``uint8``.
    center : tuple[float, float]
        Selected eye center coordinates in ``(x, y)`` pixel order (column, row)
        referring to the original image dimensions.
    radius : float
        Radius of the circular affected eye region in pixels.
    strength : float, optional
        Intensity of the eye enlargement effect in the range ``[0, 100]``.
        ``0`` produces no change; ``50`` (default) produces strong comical
        enlargement; ``100`` produces extreme bulging eyes. Values outside
        ``[0, 100]`` are safely clamped.

    Returns
    -------
    np.ndarray
        Processed RGB image (``uint8``) with the exact same ``(H, W, 3)`` dimensions
        as ``image``. The input ``image`` is never modified in place.
    """
    # 1. Validate input image dimensions and data type, then copy immediately
    _validate_rgb_image(image)
    result = image.copy()

    # Safely handle missing selection parameters without crashing the UI
    if center is None or radius is None or strength is None:
        return result

    # Validate and unpack center coordinates in (x, y) order
    if isinstance(center, (str, bytes, dict)):
        raise TypeError(
            "Parameter 'center' must be a 2-element sequence in (x, y) format."
        )
    try:
        if len(center) != 2:
            raise ValueError(
                "Parameter 'center' must contain exactly 2 coordinates: (x, y)."
            )
        if isinstance(center[0], bool) or isinstance(center[1], bool):
            raise TypeError("Coordinates in 'center' must be numeric, not bool.")
        cx = float(center[0])
        cy = float(center[1])
    except TypeError as exc:
        raise TypeError(
            "Parameter 'center' must be a 2-element sequence in (x, y) format."
        ) from exc

    if isinstance(radius, bool):
        raise TypeError("Parameter 'radius' must be a numeric value, not bool.")
    try:
        r = float(radius)
    except (TypeError, ValueError) as exc:
        raise TypeError("Parameter 'radius' must be a numeric value.") from exc

    if isinstance(strength, bool):
        raise TypeError("Parameter 'strength' must be a numeric value, not bool.")
    try:
        s = float(strength)
    except (TypeError, ValueError) as exc:
        raise TypeError("Parameter 'strength' must be a numeric value.") from exc

    # Safely ignore non-finite values, non-positive radii, or zero strength
    if not (np.isfinite(cx) and np.isfinite(cy) and np.isfinite(r) and np.isfinite(s)):
        return result
    if r <= 1.0:
        return result

    s = float(np.clip(s, MIN_STRENGTH, MAX_STRENGTH))
    if s == 0.0:
        return result

    height, width, _ = result.shape

    # 2. Compute ROI bounding box clipped safely to image boundaries.
    # Padding by 2 pixels gives 4x4 bicubic interpolation true neighbor samples.
    x_min = max(0, int(np.floor(cx - r)) - _INTERPOLATION_PAD)
    x_max = max(0, min(width, int(np.ceil(cx + r)) + 1 + _INTERPOLATION_PAD))
    y_min = max(0, int(np.floor(cy - r)) - _INTERPOLATION_PAD)
    y_max = max(0, min(height, int(np.ceil(cy + r)) + 1 + _INTERPOLATION_PAD))

    # Selection circle does not intersect the image at all
    if x_min >= x_max or y_min >= y_max:
        return result

    # 3. Build local coordinate grid in full-image (x, y) pixel space (float64
    # prevents float32 overflow on very large radii and keeps circle boundaries exact)
    x_coords = np.arange(x_min, x_max, dtype=np.float64)
    y_coords = np.arange(y_min, y_max, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(x_coords, y_coords)

    dx = grid_x - cx
    dy = grid_y - cy
    dist_sq = dx * dx + dy * dy
    radius_sq = r * r

    inside_mask = dist_sq < radius_sq
    if not np.any(inside_mask):
        return result

    # 4. Backward (Inverse) Radial Geometric Mapping:
    # For each destination pixel at normalized radius u = r_d / R in [0, 1),
    # sample from source normalized radius:
    #     u_s(u) = u * (1 - k * (1 - u^2)^2)
    # Near u = 0 (pupil/iris), scale is (1 - k) < 1, magnifying the eye by 1/(1 - k).
    # For 0.45 < u < 1.0 (eyelids/eye socket), du_s/du > 1, smoothly compressing
    # the surrounding eye region outward toward u = 1 with C^1 boundary continuity.
    norm_dist_sq = np.zeros_like(dist_sq, dtype=np.float64)
    norm_dist_sq[inside_mask] = dist_sq[inside_mask] / radius_sq

    warp_coeff = (s / MAX_STRENGTH) * _MAX_WARP_COEFFICIENT
    falloff = 1.0 - norm_dist_sq

    radial_scale = np.ones_like(dist_sq, dtype=np.float64)
    radial_scale[inside_mask] = 1.0 - warp_coeff * (falloff[inside_mask] ** 2)

    # Convert source coordinates into float32 local ROI coordinates for cv2.remap
    map_x = ((cx + radial_scale * dx) - x_min).astype(np.float32)
    map_y = ((cy + radial_scale * dy) - y_min).astype(np.float32)

    # 5. Spatial Interpolation (2D Bicubic Interpolation):
    # cv2.remap interpolates each color channel independently at (map_x, map_y),
    # preserving RGB channel order without requiring BGR conversion.
    roi = result[y_min:y_max, x_min:x_max]
    warped_roi = cv2.remap(
        roi,
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # 6. Circular Feathered Mask & Alpha Blending:
    # - Core eye region (u <= 0.85): weight = 1.0 (crisp magnification, zero ghosting)
    # - Outer boundary rim (0.85 < u < 1.0): smooth cubic Hermite falloff 1.0 -> 0.0
    # - Outside radius (u >= 1.0): weight = 0.0 (strictly untouched exterior pixels)
    norm_dist = np.sqrt(norm_dist_sq)
    mask = np.zeros((y_max - y_min, x_max - x_min), dtype=np.float64)

    core_region = inside_mask & (norm_dist <= _MASK_FEATHER_START)
    mask[core_region] = 1.0

    feather_region = inside_mask & (norm_dist > _MASK_FEATHER_START)
    t = (norm_dist[feather_region] - _MASK_FEATHER_START) / (
        1.0 - _MASK_FEATHER_START
    )
    mask[feather_region] = 1.0 - (t * t * (3.0 - 2.0 * t))

    alpha = mask[:, :, np.newaxis]
    blended_roi = (
        alpha * warped_roi.astype(np.float64)
        + (1.0 - alpha) * roi.astype(np.float64)
    )

    result[y_min:y_max, x_min:x_max] = np.clip(
        np.rint(blended_roi), 0, 255
    ).astype(np.uint8)

    return result


def apply_separate_eyes(
    image: np.ndarray,
    left_center: tuple[float, float] | None = None,
    left_radius: float = 0.0,
    left_strength: float = DEFAULT_STRENGTH,
    right_center: tuple[float, float] | None = None,
    right_radius: float = 0.0,
    right_strength: float = DEFAULT_STRENGTH,
) -> np.ndarray:
    """
    Convenience helper to apply independent Big Eyes transformations to the
    left and right eyes with separate centers, radii, and intensities.

    Parameters
    ----------
    image : np.ndarray
        Input RGB portrait image (``uint8``, shape ``(H, W, 3)``).
    left_center, right_center : tuple[float, float] or None
        ``(x, y)`` center coordinates for each eye. Pass ``None`` to skip an eye.
    left_radius, right_radius : float
        Effect radius in pixels for each eye.
    left_strength, right_strength : float
        Effect intensity in ``[0, 100]`` for each eye.

    Returns
    -------
    np.ndarray
        Processed RGB ``uint8`` image with independent left/right eye enlargements.
    """
    _validate_rgb_image(image)
    result = image.copy()

    if left_center is not None:
        result = apply_effect(result, left_center, left_radius, left_strength)

    if right_center is not None:
        result = apply_effect(result, right_center, right_radius, right_strength)

    return result

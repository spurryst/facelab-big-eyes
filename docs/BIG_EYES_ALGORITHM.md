# Technical Documentation — Big Eyes Transformation (`FaceLab/effects/big_eyes.py`)

This document details the Digital Image Processing (DIP) pipeline, mathematical model, and numerical safeguards implemented in `FaceLab/effects/big_eyes.py`.

---

## 1. Processing Pipeline

```mermaid
flowchart LR
    A["Input RGB Image (H×W×3, uint8)"] --> B["Validate & Copy + Clip Padded ROI"]
    B --> C["Backward Radial Lens Mapping (float64)"]
    C --> D["2D Bicubic Interpolation (cv2.remap)"]
    D --> E["Cubic Hermite Feathered Mask & Alpha Blend"]
    E --> F["Output RGB Image (H×W×3, uint8)"]
```

---

## 2. Stage-by-Stage Algorithm Design

### Stage 1 — Validation, Non-Destructive Copy, and Padded ROI Clipping
1. Input `image` is validated to be a non-empty `(H, W, 3)` `np.uint8` array and immediately copied (`result = image.copy()`), guaranteeing the caller's image is never mutated and read-only/non-contiguous views are safely materialized.
2. Instead of warping the entire image, processing is restricted to the tight bounding box around `center = (cx, cy)` with radius $R$, padded by 2 pixels on each side (giving the $4 \times 4$ bicubic interpolation kernel true neighboring samples right up to $r = R$) and clipped safely to `[0, width) × [0, height)`.
3. If `strength == 0`, `radius <= 1`, or the circle does not intersect the image, `result` is returned unchanged.

### Stage 2 — Backward (Inverse) Radial Geometric Mapping
Forward warping (pushing source pixels outward) leaves unmapped pixel holes under magnification. Instead, **backward mapping** evaluates a source coordinate $(x_s, y_s)$ for every destination pixel $(x_d, y_d)$ inside the disk $r_d < R$.

Let $\Delta x = x_d - c_x$, $\Delta y = y_d - c_y$, $r_d = \sqrt{\Delta x^2 + \Delta y^2}$, and normalized radius $u = r_d / R \in [0, 1)$. Using double-precision (`float64`) geometry to avoid `float32` overflow and preserve exact integer boundary checks, the source normalized radius is:

$$u_s(u) = u \cdot \left(1 - k \left(1 - u^2\right)^2\right), \qquad k = 0.70 \cdot \frac{\text{strength}}{100}$$

In Cartesian coordinates:

$$(x_s, y_s) = (c_x, c_y) + \left[1 - k \left(1 - \frac{\Delta x^2 + \Delta y^2}{R^2}\right)^2\right] (\Delta x, \Delta y)$$

#### Mathematical Properties
- **Uniform Central Magnification (No Pinhole Smearing):** Near $u = 0$, $u_s(u) \approx (1 - k) u$, giving a finite, isotropic magnification factor $M_{\text{center}} = \frac{1}{1 - k}$. Unlike power-law warps ($u_s = u^\gamma$), this avoids infinite magnification at the single center pixel.
- **$C^\infty$ Smoothness at the Center:** Because $(1 - u^2)^2$ is a polynomial in $u^2$, there is no square-root cusp across $(c_x, c_y)$.
- **Natural Surrounding Eye-Region Compression:** Differentiating $u_s(u)$ gives:
  $$\frac{du_s}{du} = 1 - k\left(1 - u^2\right)\left(1 - 5u^2\right)$$
  - For $0 \le u < \frac{1}{\sqrt{5}} \approx 0.447$ (pupil, iris, inner eyelids): $\frac{du_s}{du} < 1$ (enlargement).
  - For $0.447 < u < 1.0$ (outer eyelids, eyelashes, eye socket): $\frac{du_s}{du} > 1$, peaking at $1 + 0.8k \le 1.56$ at $u = \sqrt{3/5} \approx 0.775$ (smooth outward compression).
  - At $u = 1.0$: $u_s(1) = 1$ and $\left.\frac{du_s}{du}\right|_{u=1} = 1$ ($C^1$ continuity with the untouched exterior).
- **Strict Monotonicity (No Image Folding):** On $u \in [0, 1]$, $(1 - u^2)(1 - 5u^2) \le 1$, so $\frac{du_s}{du} \ge 1 - k \ge 0.30 > 0$ for all $k \in [0, 0.70]$.

### Stage 3 — 2D Bicubic Spatial Interpolation
The local ROI coordinates `(map_x, map_y)` are cast to `float32` and resampled via `cv2.remap(..., interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)`. Because `cv2.remap` interpolates each channel independently at the same spatial coordinates, RGB channel ordering is preserved directly without unnecessary BGR conversions.

### Stage 4 — Feathered Circular Mask & Alpha Blending
To strictly confine all pixel modifications to $r_d < R$ while preventing ghosting on shifted eyebrows/eyelashes, a cubic Hermite smoothstep feathering mask $M(u) \in [0, 1]$ is applied over the outer 15% rim ($0.85 < u < 1.0$), where geometric displacement has already decayed below $\sim 1.5\text{ px}$:

$$M(u) = \begin{cases} 1, & 0 \le u \le 0.85 \\ 1 - \left(3t^2 - 2t^3\right), & 0.85 < u < 1.0,\quad t = \dfrac{u - 0.85}{0.15} \\ 0, & u \ge 1.0 \end{cases}$$

$$I_{\text{out}}(x, y) = \text{clip}\!\left(\text{round}\!\left(M(x, y)\, I_{\text{warped}}(x, y) + \left(1 - M(x, y)\right) I_{\text{orig}}(x, y)\right),\, 0,\, 255\right)$$

---

## 3. Intensity vs. Magnification Analysis

| Strength ($S$) | Warp Coeff ($k$) | Central Linear Mag. $M = \frac{1}{1-k}$ | Central Area Mag. ($M^2$) | Max Outer Compression Slope ($1 + 0.8k$ at $u \approx 0.775$) | Visual Result |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `0` | `0.000` | `1.00×` | `1.00×` | `1.00×` | Identity (exact original image) |
| `25` | `0.175` | `1.21×` | `1.47×` | `1.14×` | Subtle expressive enlargement |
| `50` | `0.350` | `1.54×` | `2.37×` | `1.28×` | Classic funny photo-booth big eyes (default) |
| `75` | `0.525` | `2.11×` | `4.43×` | `1.42×` | Exaggerated cartoon bug-eyes |
| `100` | `0.700` | `3.33×` | `11.11×` | `1.56×` | Extreme bulging eyes without folding |

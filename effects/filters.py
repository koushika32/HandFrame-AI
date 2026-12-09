"""
Every filter here is (BGR frame) -> (BGR frame of the same size). Adding a
new visual style = writing one function and adding one tuple to FILTERS --
nothing else in the codebase needs to change.
"""

import cv2
import numpy as np


def f_none(frame):
    return frame


def f_sepia(frame):
    # Matrix is in BGR order (OpenCV), so rows/columns are B, G, R.
    kernel = np.array([
        [0.131, 0.534, 0.272],
        [0.168, 0.686, 0.349],
        [0.189, 0.769, 0.393],
    ], dtype=np.float32)
    out = cv2.transform(frame.astype(np.float32), kernel)
    return np.clip(out, 0, 255).astype(np.uint8)


def f_sketch(frame):
    # pencilSketch returns (grayscale_sketch, color_sketch) -- we want the
    # grayscale one here, converted back to 3 channels so every filter
    # function has a consistent BGR return type.
    gray_sketch, _color_sketch = cv2.pencilSketch(frame, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
    return cv2.cvtColor(gray_sketch, cv2.COLOR_GRAY2BGR)


def f_thermal(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET)


_GRID = {}          # cached dot-distance grids
_STATE = {"count": 0, "held": None, "prev": None}

# Classic print screen angles (degrees) per ink
_ANGLES = {"c": 15, "m": 75, "y": 0, "k": 45}


def _dist_grid(h, w, cell, angle):
    key = (h, w, cell, angle)
    if key not in _GRID:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        a = np.deg2rad(angle)
        u = xx * np.cos(a) - yy * np.sin(a)
        v = xx * np.sin(a) + yy * np.cos(a)
        fu = (u % cell) - cell / 2.0
        fv = (v % cell) - cell / 2.0
        _GRID[key] = np.sqrt(fu * fu + fv * fv)
    return _GRID[key]


def _coverage(value, dist, cell):
    """Ink coverage 0..1: dot area is proportional to the ink amount."""
    radius = np.sqrt(np.clip(value, 0, 1)) * cell * 0.72
    return np.clip(radius - dist + 0.5, 0, 1)   # +0.5 = slight anti-aliasing


def f_spiderverse_cmyk(frame, cell=6, misregister=2, hold=2, ghost=True):
    """Spider-Verse style filter with true CMYK halftone printing, ink outlines,
    on-twos frame hold, and multiverse ghost echo."""
    h, w = frame.shape[:2]

    # --- animate "on twos": recompute only every `hold` frames -------------
    _STATE["count"] += 1
    held = _STATE["held"]
    if held is not None and held.shape == frame.shape and _STATE["count"] % hold:
        return held.copy()

    # --- 1) punchy base colours -------------------------------------------
    smooth = cv2.bilateralFilter(frame, 7, 50, 50)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.5, 0, 255)
    hsv[:, :, 2] = np.clip((hsv[:, :, 2] - 128) * 1.15 + 128, 0, 255)
    base = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0

    # --- 2) RGB -> CMYK -----------------------------------------------------
    b, g, r = base[:, :, 0], base[:, :, 1], base[:, :, 2]
    k = 1.0 - np.maximum(np.maximum(r, g), b)
    inv = np.maximum(1.0 - k, 1e-3)
    c = (1.0 - r - k) / inv
    m = (1.0 - g - k) / inv
    y = (1.0 - b - k) / inv

    # --- 3) print each ink with its own screen angle (subtractive mixing) ---
    cov_c = _coverage(c, _dist_grid(h, w, cell, _ANGLES["c"]), cell)
    cov_m = _coverage(m, _dist_grid(h, w, cell, _ANGLES["m"]), cell)
    cov_y = _coverage(y, _dist_grid(h, w, cell, _ANGLES["y"]), cell)
    cov_k = _coverage(k, _dist_grid(h, w, cell, _ANGLES["k"]), cell)

    # Misregistration: shift ink plates slightly, like a cheap print run
    cov_c = np.roll(cov_c, misregister, axis=1)
    cov_m = np.roll(cov_m, -misregister, axis=0)
    cov_y = np.roll(cov_y, -misregister, axis=1)

    paper = np.array([0.96, 0.97, 0.98], dtype=np.float32)  # warm off-white (BGR)
    out = np.empty((h, w, 3), dtype=np.float32)
    out[:, :, 2] = paper[2] * (1 - cov_c)   # cyan absorbs red
    out[:, :, 1] = paper[1] * (1 - cov_m)   # magenta absorbs green
    out[:, :, 0] = paper[0] * (1 - cov_y)   # yellow absorbs blue
    out *= (1 - cov_k)[:, :, None]          # black absorbs everything

    # --- 4) bold ink outlines ----------------------------------------------
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 70, 150)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
    out[edges > 0] = (0.06, 0.04, 0.04)

    # --- 5) multiverse glitch: ghosted, offset echo of previous frame -------
    result = np.clip(out * 255, 0, 255).astype(np.uint8)
    prev = _STATE["prev"]
    if ghost and prev is not None and prev.shape == result.shape:
        echo = np.roll(prev, 10, axis=1)
        echo[:, :, 1] = 0   # keep only blue + red -> magenta glitch
        result = cv2.addWeighted(result, 1.0, echo, 0.22, 0)

    _STATE["prev"] = result.copy()
    _STATE["held"] = result.copy()
    return result


def f_invert(frame):
    return cv2.bitwise_not(frame)


# Order here is the cycle order for the manual 'n' test key.
FILTERS = [
    ("none", f_none),
    ("sepia", f_sepia),
    ("sketch", f_sketch),
    ("thermal", f_thermal),
    ("spiderverse", f_spiderverse_cmyk),
    ("invert", f_invert),
]

_NAME_TO_INDEX = {name: i for i, (name, _fn) in enumerate(FILTERS)}


def get_filter(name: str):
    """Look up a filter function by name, e.g. get_filter('sepia')."""
    return FILTERS[_NAME_TO_INDEX[name]][1]


def index_of(name: str) -> int:
    return _NAME_TO_INDEX[name]

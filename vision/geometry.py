"""
Pure math, no OpenCV-app state and no MediaPipe imports. Every function here
takes plain numbers/arrays in and returns plain numbers/arrays out, so each
one can be unit-tested in isolation with hand-built numpy arrays.
"""

import cv2
import numpy as np


def landmark_xy(landmark, w: int, h: int) -> np.ndarray:
    """Convert a MediaPipe normalized landmark to pixel coordinates."""
    return np.array([landmark.x * w, landmark.y * h], dtype=np.float32)


def dist2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def order_quad(points) -> np.ndarray:
    """Order 4 points consistently as [TL, TR, BR, BL] so the perspective
    warp produces a deterministic, correctly-oriented image without
    unexpected flips or rotations."""
    pts = np.array(points, dtype=np.float32).reshape((4, 2))

    # Sort by y-coordinate to separate into top two and bottom two points
    y_sorted = pts[np.argsort(pts[:, 1])]
    top_pts = y_sorted[:2]
    bottom_pts = y_sorted[2:]

    # Top-Left has smaller x, Top-Right has larger x
    tl, tr = top_pts[np.argsort(top_pts[:, 0])]

    # Bottom-Left has smaller x, Bottom-Right has larger x
    bl, br = bottom_pts[np.argsort(bottom_pts[:, 0])]

    return np.array([tl, tr, br, bl], dtype=np.float32)


def order_quad_cyclic(points) -> np.ndarray:
    """Order 4 points cyclically by polar angle around their centroid so the quad
    never self-intersects, even when hands are rotated into arbitrary orientations (e.g. L -> 7)."""
    pts = np.array(points, dtype=np.float32).reshape((4, 2))
    c = np.mean(pts, axis=0)
    angles = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    order = np.argsort(angles)
    return pts[order]



def triangle_area(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Computes the 2D area of triangle formed by vertices a, b, c."""
    return 0.5 * float(abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])))


def compute_hourglass_intersection(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray):
    """Checks if segment (p0, p1) and segment (p3, p2) cross between left and right hand sides.
    Returns (is_intersecting: bool, intersection_pt: Optional[np.ndarray])."""
    dx_A, dy_A = p1[0] - p0[0], p1[1] - p0[1]
    dx_B, dy_B = p2[0] - p3[0], p2[1] - p3[1]
    dx_03, dy_03 = p3[0] - p0[0], p3[1] - p0[1]

    D = dy_A * dx_B - dx_A * dy_B
    if abs(D) < 1e-6:
        return False, None

    t = (-dx_03 * dy_B + dy_03 * dx_B) / D
    u = (dx_A * dy_03 - dy_A * dx_03) / D

    # Intersection strictly within internal spans (between hands)
    if 0.05 <= t <= 0.95 and 0.05 <= u <= 0.95:
        intersection_pt = p0 + t * np.array([dx_A, dy_A], dtype=np.float32)
        return True, intersection_pt

    return False, None


def check_frame_shape(points):
    """Analyzes a 4-point frame array [p0, p1, p2, p3] and classifies its geometry.
    Returns (shape_type: str, intersection_pt: Optional[np.ndarray], area: float)
    where shape_type is 'quadrilateral', 'hourglass', or 'invalid'."""
    if points is None:
        return "invalid", None, 0.0
    try:
        pts = np.array(points, dtype=np.float32).reshape((4, 2))
        if pts.shape != (4, 2) or np.isnan(pts).any() or np.isinf(pts).any():
            return "invalid", None, 0.0

        p0, p1, p2, p3 = pts[0], pts[1], pts[2], pts[3]

        # 1. Check for horizontal hourglass (diagonals crossing between left & right hands)
        is_hg, inter_pt = compute_hourglass_intersection(p0, p1, p2, p3)
        if is_hg and inter_pt is not None:
            # Area is sum of left and right triangular lobes
            area = triangle_area(p0, inter_pt, p3) + triangle_area(p1, inter_pt, p2)
            return "hourglass", inter_pt, area

        # 2. Check for standard convex quadrilateral
        if cv2.isContourConvex(pts.astype(np.int32)):
            area = float(cv2.contourArea(pts))
            return "quadrilateral", None, area

        return "invalid", None, 0.0
    except Exception:
        return "invalid", None, 0.0


def is_valid_frame(points, min_area: float = 1200.0) -> bool:
    """Returns True if points form a non-degenerate, valid quadrilateral OR
    horizontal hourglass frame with area >= min_area."""
    shape_type, _, area = check_frame_shape(points)
    return shape_type in ("quadrilateral", "hourglass") and area >= min_area


def is_valid_quad(points, min_area: float = 1200.0) -> bool:
    """Returns True if points form a non-degenerate, convex 4-point polygon
    with area >= min_area."""
    if points is None:
        return False
    try:
        pts = np.array(points, dtype=np.float32).reshape((4, 2))
        if pts.shape != (4, 2) or np.isnan(pts).any() or np.isinf(pts).any():
            return False

        # Check area
        area = cv2.contourArea(pts)
        if area < min_area:
            return False

        # Check convexity
        if not cv2.isContourConvex(pts.astype(np.int32)):
            return False

        return True
    except Exception:
        return False


def vector_angle(v1: np.ndarray, v2: np.ndarray) -> float:
    """Compute the angle in degrees between two 2D vectors."""
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_theta = np.dot(v1, v2) / (n1 * n2)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def warp_into_quad(content_frame: np.ndarray, dst_quad_pts: np.ndarray, canvas_shape):
    """Warp content_frame (treated as a full rectangle) into dst_quad_pts on
    a canvas of canvas_shape. Returns (warped_bgr, mask_uint8)."""
    ch, cw = content_frame.shape[:2]
    src = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], dtype=np.float32)
    dst = np.array(dst_quad_pts, dtype=np.float32)

    H = cv2.getPerspectiveTransform(src, dst)
    out_h, out_w = canvas_shape[:2]
    warped = cv2.warpPerspective(content_frame, H, (out_w, out_h))

    mask = np.zeros((out_h, out_w), dtype=np.uint8)
    cv2.fillPoly(mask, [dst.astype(np.int32)], 255)
    return warped, mask



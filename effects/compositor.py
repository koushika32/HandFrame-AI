"""
Compositor handles in-place filtering inside hand-drawn quads (default)
and optional perspective-warped alternate video compositing (--alt mode).
"""

from typing import Optional
import cv2
import numpy as np

from config import MIN_QUAD_AREA
from vision.geometry import warp_into_quad, is_valid_frame


class Compositor:
    def render(
        self,
        base_frame: np.ndarray,
        quad_pts: Optional[np.ndarray],
        pending_filter_fn,
        live_frame: Optional[np.ndarray] = None,
        alt_frame: Optional[np.ndarray] = None,
        alpha: float = 1.0,
        outline_color: tuple = (0, 255, 255),
        outline_thickness: int = 2,
    ) -> np.ndarray:
        """Composites the pending filter into quad_pts on base_frame.

        By default (in-place mode):
          Applies pending_filter_fn to live_frame, rasterizes quad_pts to a binary mask,
          and copies filtered pixels in-place onto base_frame (zero warp or squeeze).
          Supports both convex quadrilaterals and horizontal hourglass frames.

        Legacy alt mode (when alt_frame is provided):
          Perspective-warps the filtered alt_frame into quad_pts.

        Returns base_frame unchanged if quad_pts is None or fails is_valid_frame.
        """
        if quad_pts is None or not is_valid_frame(quad_pts, min_area=MIN_QUAD_AREA):
            return base_frame

        if live_frame is None:
            live_frame = base_frame

        alpha = float(np.clip(alpha, 0.0, 1.0))
        if alpha <= 0.0:
            return base_frame

        h, w = base_frame.shape[:2]

        if alt_frame is not None:
            # Legacy --alt mode: perspective warp content into quad
            content_filtered = pending_filter_fn(alt_frame)
            warped, mask = warp_into_quad(content_filtered, quad_pts, (h, w))
            mask_3ch = (cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) / 255.0) * alpha
            blended = (base_frame * (1.0 - mask_3ch) + warped * mask_3ch).astype(np.uint8)
        else:
            # Default in-place mode: rasterize quad and apply filter in-place without warping
            content_filtered = pending_filter_fn(live_frame)
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [quad_pts.astype(np.int32)], 255)
            mask_3ch = (cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) / 255.0) * alpha
            blended = (base_frame * (1.0 - mask_3ch) + content_filtered * mask_3ch).astype(np.uint8)

        # Draw quad contour outline
        if alpha >= 0.99:
            cv2.polylines(blended, [quad_pts.astype(np.int32)], True, outline_color, outline_thickness)
        elif alpha > 0.05:
            overlay = blended.copy()
            cv2.polylines(overlay, [quad_pts.astype(np.int32)], True, outline_color, outline_thickness)
            blended = cv2.addWeighted(overlay, alpha, blended, 1.0 - alpha, 0)

        return blended

    def render_frozen(
        self,
        base_frame: np.ndarray,
        frozen_quad: Optional[np.ndarray],
        frozen_frame: Optional[np.ndarray],
        badge_text: str = "[FROZEN]",
        outline_color: tuple = (255, 235, 120),  # Bright icy cyan/gold
        outline_thickness: int = 2,
    ) -> np.ndarray:
        """Composites a static frozen still patch onto base_frame inside frozen_quad,
        with an ice-cyan outline and badge."""
        if frozen_quad is None or frozen_frame is None or not is_valid_frame(frozen_quad, min_area=MIN_QUAD_AREA):
            return base_frame

        h, w = base_frame.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [frozen_quad.astype(np.int32)], 255)
        mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) / 255.0

        # Copy frozen pixels in-place
        blended = (base_frame * (1.0 - mask_3ch) + frozen_frame * mask_3ch).astype(np.uint8)

        # Draw ice border
        cv2.polylines(blended, [frozen_quad.astype(np.int32)], True, outline_color, outline_thickness)

        # Draw badge near highest vertex
        if badge_text:
            top_pt = frozen_quad[np.argmin(frozen_quad[:, 1])]
            bx = int(np.clip(top_pt[0] - 10, 10, w - 120))
            by = int(np.clip(top_pt[1] - 8, 20, h - 10))
            cv2.putText(blended, badge_text, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.44, outline_color, 1, cv2.LINE_AA)

        return blended



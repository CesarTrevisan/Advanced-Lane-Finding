"""Bird's-eye perspective transform.

The original notebook recomputed ``cv2.getPerspectiveTransform`` on every
call by passing the four corner points around as plain tuples. This wraps
that in a small class that computes the forward/inverse matrices once and
reuses them for every frame.
"""

from __future__ import annotations

import cv2
import numpy as np

Point = tuple[float, float]


class PerspectiveTransformer:
    """Warps an image to bird's-eye view and back using fixed source points."""

    def __init__(
        self,
        image_size: tuple[int, int],
        top_right: Point = (725, 455),
        top_left: Point = (555, 455),
        bottom_right: Point = (1280, 680),
        bottom_left: Point = (0, 680),
    ) -> None:
        w, h = image_size
        src = np.float32([top_right, top_left, bottom_right, bottom_left])
        dst = np.float32([[w, 0], [0, 0], [w, h], [0, h]])
        self.image_size = image_size
        self.M = cv2.getPerspectiveTransform(src, dst)
        self.Minv = cv2.getPerspectiveTransform(dst, src)

    def warp(self, img: np.ndarray) -> np.ndarray:
        return cv2.warpPerspective(img, self.M, self.image_size, flags=cv2.INTER_LINEAR)

    def unwarp(self, img: np.ndarray) -> np.ndarray:
        return cv2.warpPerspective(img, self.Minv, self.image_size, flags=cv2.INTER_LINEAR)

"""Top-level lane-finding pipeline.

Replaces the notebook's `binary()` / `fitlines()` / `curvatures()` /
`draw_lane()` / `pipeline()` functions - which relied on six module-level
globals and recalibrated the camera every frame - with a single stateful
``LaneFinder`` object that owns the calibration, perspective transform, and
per-line tracking, and exposes ``process_image``/``process_video``.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from lane_finding.calibration import CameraCalibrator
from lane_finding.lane import (
    Line,
    search_around_poly,
    sliding_window_search,
    vehicle_offset_meters,
)
from lane_finding.perspective import PerspectiveTransformer
from lane_finding.threshold import combined_threshold


class LaneFinder:
    """Stateful end-to-end pipeline: undistort -> threshold -> warp ->
    fit lane lines -> draw lane back onto the original image."""

    def __init__(
        self,
        calibrator: CameraCalibrator,
        perspective: PerspectiveTransformer,
        history: int = 8,
    ) -> None:
        self.calibrator = calibrator
        self.perspective = perspective
        self.left_line = Line(history=history)
        self.right_line = Line(history=history)

    def process_image(self, img: np.ndarray) -> np.ndarray:
        undistorted = self.calibrator.undistort(img)
        binary = combined_threshold(undistorted)
        binary_warped = self.perspective.warp(binary)

        if self.left_line.detected and self.right_line.detected:
            leftx, lefty, rightx, righty = search_around_poly(
                binary_warped, self.left_line.best_fit, self.right_line.best_fit
            )
        else:
            leftx, lefty, rightx, righty = sliding_window_search(binary_warped)

        left_ok = self.left_line.update(leftx, lefty, binary_warped.shape[0])
        right_ok = self.right_line.update(rightx, righty, binary_warped.shape[0])

        # If either line's new fit was rejected, force a full re-search next frame.
        if not (left_ok and right_ok):
            self.left_line.detected = False
            self.right_line.detected = False

        if self.left_line.best_fit is None or self.right_line.best_fit is None:
            return undistorted

        return self._draw_lane(undistorted, binary_warped.shape)

    def _draw_lane(self, undistorted: np.ndarray, warped_shape: tuple[int, int]) -> np.ndarray:
        ploty = np.linspace(0, warped_shape[0] - 1, warped_shape[0])
        left_fitx = self.left_line.fitx(ploty)
        right_fitx = self.right_line.fitx(ploty)

        color_warp = np.zeros((warped_shape[0], warped_shape[1], 3), dtype=np.uint8)
        pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
        pts_right = np.array([np.flipud(np.transpose(np.vstack([right_fitx, ploty])))])
        pts = np.hstack((pts_left, pts_right))
        cv2.fillPoly(color_warp, np.int_([pts]), (0, 255, 0))

        new_warp = self.perspective.unwarp(color_warp)
        result = cv2.addWeighted(undistorted, 1, new_warp, 0.3, 0)

        offset = vehicle_offset_meters(
            self.left_line.best_fit, self.right_line.best_fit, undistorted.shape
        )
        self._draw_text(result, offset)
        return result

    def _draw_text(self, img: np.ndarray, offset_m: float) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        side = "right" if offset_m > 0 else "left"
        lines = [
            f"Left  curvature: {int(self.left_line.radius_of_curvature)} m",
            f"Right curvature: {int(self.right_line.radius_of_curvature)} m",
            f"Vehicle is {abs(offset_m):.2f} m {side} of center",
        ]
        for i, text in enumerate(lines):
            cv2.putText(
                img, text, (50, 50 + i * 45), font, 1.2, (255, 255, 255), 2, cv2.LINE_AA
            )

    def reset(self) -> None:
        """Clear tracked state, e.g. before processing an unrelated clip."""
        self.left_line.reset()
        self.right_line.reset()

    def process_video(self, input_path: str | Path, output_path: str | Path) -> None:
        from moviepy import VideoFileClip  # moviepy >= 2.0 API

        self.reset()
        clip = VideoFileClip(str(input_path))
        out_clip = clip.image_transform(self.process_image)
        out_clip.write_videofile(str(output_path), audio=False)

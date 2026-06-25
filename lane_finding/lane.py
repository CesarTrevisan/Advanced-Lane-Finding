"""Lane-line pixel search and per-line state tracking.

The original notebook ran a full sliding-window search from scratch on
every single video frame and kept no memory between frames - no smoothing,
no sanity checking, and no use of the previous fit to narrow the search
(even though a "search around poly" snippet existed unused in the
notebook). ``Line`` fixes that: it keeps a short history of recent
polynomial fits, smooths them, and flags a frame as undetected if the new
fit isn't sane, so the pipeline can fall back to a full sliding-window
search on the next frame instead of drawing a glitchy lane.
"""

from __future__ import annotations

from collections import deque

import numpy as np

# Meters per pixel, from the original calibration against the project video.
YM_PER_PIX = 30 / 720
XM_PER_PIX = 3.7 / 730


class Line:
    """Tracks one lane line's polynomial fit across video frames."""

    def __init__(self, history: int = 8) -> None:
        self.history = history
        self.recent_fits: deque[np.ndarray] = deque(maxlen=history)
        self.best_fit: np.ndarray | None = None
        self.current_fit: np.ndarray | None = None
        self.radius_of_curvature: float | None = None
        self.detected: bool = False

    def update(self, x: np.ndarray, y: np.ndarray, img_height: int, min_points: int = 50) -> bool:
        """Fit a 2nd order polynomial to the given pixel coordinates.

        Returns whether the fit was accepted. On rejection, ``best_fit``
        keeps its previous value so callers can still render the last good
        lane instead of nothing.
        """
        if len(x) < min_points:
            self.detected = False
            return False

        fit = np.polyfit(y, x, 2)

        if self.best_fit is not None and not self._is_sane(fit, img_height):
            self.detected = False
            return False

        self.current_fit = fit
        self.recent_fits.append(fit)
        self.best_fit = np.mean(self.recent_fits, axis=0)
        self.radius_of_curvature = self._curvature_meters(x, y, img_height)
        self.detected = True
        return True

    def _is_sane(self, fit: np.ndarray, img_height: int, max_x_jump: float = 120.0) -> bool:
        """Reject fits whose base position jumped implausibly from the last."""
        prev_x = self.best_fit[0] * img_height ** 2 + self.best_fit[1] * img_height + self.best_fit[2]
        new_x = fit[0] * img_height ** 2 + fit[1] * img_height + fit[2]
        return abs(new_x - prev_x) <= max_x_jump

    @staticmethod
    def _curvature_meters(x: np.ndarray, y: np.ndarray, img_height: int) -> float:
        fit_cr = np.polyfit(y * YM_PER_PIX, x * XM_PER_PIX, 2)
        y_eval = img_height * YM_PER_PIX
        return ((1 + (2 * fit_cr[0] * y_eval + fit_cr[1]) ** 2) ** 1.5) / np.absolute(2 * fit_cr[0])

    def fitx(self, ploty: np.ndarray) -> np.ndarray | None:
        if self.best_fit is None:
            return None
        return self.best_fit[0] * ploty ** 2 + self.best_fit[1] * ploty + self.best_fit[2]

    def reset(self) -> None:
        self.recent_fits.clear()
        self.best_fit = None
        self.current_fit = None
        self.detected = False


def sliding_window_search(
    binary_warped: np.ndarray,
    nwindows: int = 9,
    margin: int = 100,
    minpix: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Full histogram + sliding-window pixel search (used for the first
    frame, or whenever tracking is lost)."""
    histogram = np.sum(binary_warped[binary_warped.shape[0] // 2 :, :], axis=0)
    midpoint = histogram.shape[0] // 2
    leftx_current = int(np.argmax(histogram[:midpoint]))
    rightx_current = int(np.argmax(histogram[midpoint:]) + midpoint)

    window_height = int(binary_warped.shape[0] // nwindows)
    nonzero = binary_warped.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])

    left_lane_inds = []
    right_lane_inds = []

    for window in range(nwindows):
        win_y_low = binary_warped.shape[0] - (window + 1) * window_height
        win_y_high = binary_warped.shape[0] - window * window_height
        win_xleft_low = leftx_current - margin
        win_xleft_high = leftx_current + margin
        win_xright_low = rightx_current - margin
        win_xright_high = rightx_current + margin

        good_left_inds = (
            (nonzeroy >= win_y_low)
            & (nonzeroy < win_y_high)
            & (nonzerox >= win_xleft_low)
            & (nonzerox < win_xleft_high)
        ).nonzero()[0]
        good_right_inds = (
            (nonzeroy >= win_y_low)
            & (nonzeroy < win_y_high)
            & (nonzerox >= win_xright_low)
            & (nonzerox < win_xright_high)
        ).nonzero()[0]

        left_lane_inds.append(good_left_inds)
        right_lane_inds.append(good_right_inds)

        if len(good_left_inds) > minpix:
            leftx_current = int(np.mean(nonzerox[good_left_inds]))
        if len(good_right_inds) > minpix:
            rightx_current = int(np.mean(nonzerox[good_right_inds]))

    left_lane_inds = np.concatenate(left_lane_inds)
    right_lane_inds = np.concatenate(right_lane_inds)

    leftx = nonzerox[left_lane_inds]
    lefty = nonzeroy[left_lane_inds]
    rightx = nonzerox[right_lane_inds]
    righty = nonzeroy[right_lane_inds]
    return leftx, lefty, rightx, righty


def search_around_poly(
    binary_warped: np.ndarray,
    left_fit: np.ndarray,
    right_fit: np.ndarray,
    margin: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Search a narrow band around the previous frame's fit instead of
    re-running the full sliding window - cheaper and more stable frame to
    frame."""
    nonzero = binary_warped.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])

    left_curve = left_fit[0] * nonzeroy ** 2 + left_fit[1] * nonzeroy + left_fit[2]
    right_curve = right_fit[0] * nonzeroy ** 2 + right_fit[1] * nonzeroy + right_fit[2]

    left_lane_inds = (nonzerox > left_curve - margin) & (nonzerox < left_curve + margin)
    right_lane_inds = (nonzerox > right_curve - margin) & (nonzerox < right_curve + margin)

    leftx = nonzerox[left_lane_inds]
    lefty = nonzeroy[left_lane_inds]
    rightx = nonzerox[right_lane_inds]
    righty = nonzeroy[right_lane_inds]
    return leftx, lefty, rightx, righty


def vehicle_offset_meters(
    left_fit: np.ndarray, right_fit: np.ndarray, img_shape: tuple[int, int]
) -> float:
    """Positive offset means the vehicle is right of lane center."""
    height, width = img_shape[:2]
    left_x = left_fit[0] * height ** 2 + left_fit[1] * height + left_fit[2]
    right_x = right_fit[0] * height ** 2 + right_fit[1] * height + right_fit[2]
    lane_center = (left_x + right_x) / 2
    image_center = width / 2
    return (image_center - lane_center) * XM_PER_PIX

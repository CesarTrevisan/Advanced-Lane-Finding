"""Gradient and color-space thresholding to produce a binary lane mask.

Includes the original Sobel/HLS techniques from the notebook (kept for
reference and experimentation) plus ``combined_threshold``, a more robust
default that adds the L channel (less sensitive to shadows than plain
grayscale) and a LAB B-channel yellow mask, which generalizes better to the
challenge videos than the original gray+S-channel-only combination.
"""

from __future__ import annotations

import cv2
import numpy as np


def _scaled_sobel(channel: np.ndarray, orient: str, sobel_kernel: int) -> np.ndarray:
    if orient == "x":
        sobel = cv2.Sobel(channel, cv2.CV_64F, 1, 0, ksize=sobel_kernel)
    else:
        sobel = cv2.Sobel(channel, cv2.CV_64F, 0, 1, ksize=sobel_kernel)
    abs_sobel = np.absolute(sobel)
    max_val = np.max(abs_sobel)
    if max_val == 0:
        return np.zeros_like(channel, dtype=np.uint8)
    return np.uint8(255 * abs_sobel / max_val)


def abs_sobel_thresh(
    img: np.ndarray,
    orient: str = "x",
    sobel_kernel: int = 3,
    thresh: tuple[int, int] = (0, 255),
) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    scaled = _scaled_sobel(gray, orient, sobel_kernel)
    binary_output = np.zeros_like(scaled)
    binary_output[(scaled >= thresh[0]) & (scaled <= thresh[1])] = 1
    return binary_output


def mag_thresh(
    img: np.ndarray, sobel_kernel: int = 3, thresh: tuple[int, int] = (0, 255)
) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=sobel_kernel)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=sobel_kernel)
    magnitude = np.sqrt(sobelx ** 2 + sobely ** 2)
    max_val = np.max(magnitude)
    scaled = np.uint8(255 * magnitude / max_val) if max_val else np.zeros_like(gray, dtype=np.uint8)
    binary_output = np.zeros_like(scaled)
    binary_output[(scaled >= thresh[0]) & (scaled <= thresh[1])] = 1
    return binary_output


def dir_threshold(
    img: np.ndarray, sobel_kernel: int = 3, thresh: tuple[float, float] = (0, np.pi / 2)
) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=sobel_kernel)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=sobel_kernel)
    direction = np.arctan2(np.absolute(sobely), np.absolute(sobelx))
    binary_output = np.zeros_like(gray, dtype=np.uint8)
    binary_output[(direction >= thresh[0]) & (direction <= thresh[1])] = 1
    return binary_output


def hls_select(img: np.ndarray, thresh: tuple[int, int] = (0, 255)) -> np.ndarray:
    hls = cv2.cvtColor(img, cv2.COLOR_RGB2HLS)
    s_channel = hls[:, :, 2]
    binary_output = np.zeros_like(s_channel)
    binary_output[(s_channel > thresh[0]) & (s_channel <= thresh[1])] = 1
    return binary_output


def color_and_gradient_threshold(img: np.ndarray) -> np.ndarray:
    """The original notebook's gray Sobel-x + S-channel combination."""
    hls = cv2.cvtColor(img, cv2.COLOR_RGB2HLS)
    s_channel = hls[:, :, 2]
    sx_binary = abs_sobel_thresh(img, orient="x", thresh=(20, 100))
    s_binary = np.zeros_like(s_channel)
    s_binary[(s_channel >= 170) & (s_channel <= 255)] = 1
    combined = np.zeros_like(sx_binary)
    combined[(s_binary == 1) | (sx_binary == 1)] = 1
    return combined


def combined_threshold(
    img: np.ndarray,
    sx_thresh: tuple[int, int] = (20, 100),
    s_thresh: tuple[int, int] = (170, 255),
    b_thresh: tuple[int, int] = (155, 200),
) -> np.ndarray:
    """Robust binary mask combining an L-channel gradient, S-channel color
    threshold, and a LAB B-channel yellow mask.

    Using the HLS L channel for the gradient (instead of plain grayscale)
    is less affected by shadows on the road, and the LAB B channel reliably
    isolates yellow lane markings independent of brightness - both common
    failure modes for the original gray + S-channel-only combination on the
    challenge videos.
    """
    hls = cv2.cvtColor(img, cv2.COLOR_RGB2HLS)
    l_channel = hls[:, :, 1]
    s_channel = hls[:, :, 2]
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    b_channel = lab[:, :, 2]

    sx_binary = np.zeros_like(l_channel, dtype=np.uint8)
    scaled_sobel = _scaled_sobel(l_channel, "x", sobel_kernel=3)
    sx_binary[(scaled_sobel >= sx_thresh[0]) & (scaled_sobel <= sx_thresh[1])] = 1

    s_binary = np.zeros_like(s_channel, dtype=np.uint8)
    s_binary[(s_channel >= s_thresh[0]) & (s_channel <= s_thresh[1])] = 1

    b_binary = np.zeros_like(b_channel, dtype=np.uint8)
    b_binary[(b_channel >= b_thresh[0]) & (b_channel <= b_thresh[1])] = 1

    combined = np.zeros_like(sx_binary)
    combined[(sx_binary == 1) | (s_binary == 1) | (b_binary == 1)] = 1
    return combined

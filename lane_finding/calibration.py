"""Camera calibration.

The original notebook called ``cv2.calibrateCamera`` from inside the
per-frame ``binary()`` function, so every single video frame re-ran the
full chessboard calibration. ``CameraCalibrator`` calibrates once (and can
cache the result to disk), then reuses the matrix/distortion coefficients
for every ``undistort()`` call.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import cv2
import numpy as np


class CameraCalibrationError(RuntimeError):
    """Raised when no chessboard corners could be detected in any image."""


class CameraCalibrator:
    """Computes and applies camera calibration from chessboard images."""

    def __init__(self, nx: int = 9, ny: int = 6) -> None:
        self.nx = nx
        self.ny = ny
        self.camera_matrix: np.ndarray | None = None
        self.dist_coeffs: np.ndarray | None = None

    @property
    def is_calibrated(self) -> bool:
        return self.camera_matrix is not None and self.dist_coeffs is not None

    def calibrate(self, image_paths: list[str], image_size: tuple[int, int]) -> "CameraCalibrator":
        """Calibrate from a list of chessboard image paths.

        ``image_size`` is ``(width, height)`` of the images being calibrated
        against (and later undistorted).
        """
        objp = np.zeros((self.nx * self.ny, 3), np.float32)
        objp[:, :2] = np.mgrid[0 : self.nx, 0 : self.ny].T.reshape(-1, 2)

        objpoints: list[np.ndarray] = []
        imgpoints: list[np.ndarray] = []

        for path in image_paths:
            img = cv2.imread(path)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, (self.nx, self.ny), None)
            if found:
                objpoints.append(objp)
                imgpoints.append(corners)

        if not objpoints:
            raise CameraCalibrationError(
                "No chessboard corners detected in any calibration image."
            )

        _, mtx, dist, _, _ = cv2.calibrateCamera(
            objpoints, imgpoints, image_size, None, None
        )
        self.camera_matrix = mtx
        self.dist_coeffs = dist
        return self

    def undistort(self, img: np.ndarray) -> np.ndarray:
        if not self.is_calibrated:
            raise RuntimeError("Calibrator must be calibrated (or loaded) before use.")
        return cv2.undistort(img, self.camera_matrix, self.dist_coeffs, None, self.camera_matrix)

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            pickle.dump({"mtx": self.camera_matrix, "dist": self.dist_coeffs}, f)

    @classmethod
    def load(cls, path: str | Path, nx: int = 9, ny: int = 6) -> "CameraCalibrator":
        with open(path, "rb") as f:
            data = pickle.load(f)
        calibrator = cls(nx=nx, ny=ny)
        calibrator.camera_matrix = data["mtx"]
        calibrator.dist_coeffs = data["dist"]
        return calibrator

    @classmethod
    def from_cache_or_calibrate(
        cls,
        cache_path: str | Path,
        image_paths: list[str],
        image_size: tuple[int, int],
        nx: int = 9,
        ny: int = 6,
    ) -> "CameraCalibrator":
        """Load a cached calibration if present, otherwise calibrate and cache it."""
        cache_path = Path(cache_path)
        if cache_path.exists():
            return cls.load(cache_path, nx=nx, ny=ny)
        calibrator = cls(nx=nx, ny=ny).calibrate(image_paths, image_size)
        calibrator.save(cache_path)
        return calibrator

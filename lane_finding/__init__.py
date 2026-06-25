"""Advanced lane finding: camera calibration, thresholding, perspective
transform and polynomial lane fitting, packaged as reusable, testable code.

This package supersedes the exploratory logic that originally lived only
inside ``Project 4.ipynb``. The notebook is kept as the original learning
artifact; this package is the maintained, importable implementation.
"""

from lane_finding.calibration import CameraCalibrator
from lane_finding.perspective import PerspectiveTransformer
from lane_finding.pipeline import LaneFinder

__all__ = ["CameraCalibrator", "PerspectiveTransformer", "LaneFinder"]

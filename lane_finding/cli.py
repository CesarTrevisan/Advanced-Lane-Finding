"""Command-line entry point.

Usage::

    python -m lane_finding.cli image test_images/test1.jpg -o output_images/test1.jpg
    python -m lane_finding.cli video project_video.mp4 -o out_project_video.mp4
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import cv2

from lane_finding.calibration import CameraCalibrator
from lane_finding.perspective import PerspectiveTransformer
from lane_finding.pipeline import LaneFinder

DEFAULT_CAL_GLOB = "camera_cal/calibration*.jpg"
DEFAULT_CAL_CACHE = "camera_cal/calibration.pkl"


def _build_lane_finder(image_size: tuple[int, int], cal_glob: str, cal_cache: str) -> LaneFinder:
    calibration_images = sorted(glob.glob(cal_glob))
    calibrator = CameraCalibrator.from_cache_or_calibrate(
        cal_cache, calibration_images, image_size
    )
    perspective = PerspectiveTransformer(image_size)
    return LaneFinder(calibrator, perspective)


def run_image(args: argparse.Namespace) -> int:
    img_bgr = cv2.imread(args.input)
    if img_bgr is None:
        print(f"Could not read image: {args.input}", file=sys.stderr)
        return 1
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    image_size = (img_rgb.shape[1], img_rgb.shape[0])

    finder = _build_lane_finder(image_size, args.cal_glob, args.cal_cache)
    result_rgb = finder.process_image(img_rgb)
    result_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), result_bgr)
    print(f"Wrote {output_path}")
    return 0


def run_video(args: argparse.Namespace) -> int:
    from moviepy import VideoFileClip

    with VideoFileClip(args.input) as clip:
        image_size = clip.size

    finder = _build_lane_finder(image_size, args.cal_glob, args.cal_cache)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    finder.process_video(args.input, output_path)
    print(f"Wrote {output_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Advanced lane finding pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name, func, default_out in (
        ("image", run_image, "output_images/result.jpg"),
        ("video", run_video, "out_video.mp4"),
    ):
        sub = subparsers.add_parser(name, help=f"process a single {name}")
        sub.add_argument("input", help=f"path to the input {name}")
        sub.add_argument("-o", "--output", default=default_out, help="path to write the result")
        sub.add_argument(
            "--cal-glob", default=DEFAULT_CAL_GLOB, help="glob for chessboard calibration images"
        )
        sub.add_argument(
            "--cal-cache", default=DEFAULT_CAL_CACHE, help="path to cache calibration coefficients"
        )
        sub.set_defaults(func=func)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

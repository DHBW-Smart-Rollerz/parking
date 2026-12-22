"""Extracts preprocessed frames from a rosbag for the annotation in CVAT.

The raw images are processed in the same way as in the camera_preprocessing node
(grayscale, downscale, brightness, undistortion, bird's eye view) with the
calibration installed in the camera_preprocessing package.

Views:
    bev:          bird's eye view of camera_preprocessing (800 x 640)
    undistorted:  undistorted camera image
    parking_bev:  larger bird's eye view of the parking package
                  (section parking_bev of config/model.yaml)

Usage:
    python3 src/parking/tools/extract_frames.py <bag> <output dir> \
        [--every 5] [--view bev|undistorted|parking_bev] [--topic /camera/image/raw] \
        [--prefix <name>]

The images are named <prefix>_<index>.png (index of the message in the bag, prefix:
name of the bag folder by default).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import rosbag2_py
import yaml
from camera_preprocessing.transformation.birds_eyed_view import Birdseye
from camera_preprocessing.transformation.calibration import Calibration
from camera_preprocessing.transformation.coordinate_transform import (
    CoordinateTransform,
)
from camera_preprocessing.transformation.distortion import Distortion
from cv_bridge import CvBridge
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image

from parking.perception.view import ParkingBevView

PACKAGE_DIR = Path(__file__).resolve().parents[1]
TARGET_BRIGHTNESS = 50  # Same value as in the camera_preprocessing node


def adjust_brightness(image: np.ndarray, target_brightness: float) -> np.ndarray:
    """Scales the image to the target mean brightness (as camera_preprocessing).

    Args:
        image: Grayscale image
        target_brightness: Target mean value [0, 255]

    Returns:
        Adjusted image
    """
    return cv2.convertScaleAbs(image, alpha=target_brightness / np.mean(image))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bag", type=Path, help="Path to the rosbag directory")
    parser.add_argument("output", type=Path, help="Output directory of the images")
    parser.add_argument("--every", type=int, default=5, help="Keep every n-th frame")
    parser.add_argument(
        "--view", choices=["bev", "undistorted", "parking_bev"], default="bev"
    )
    parser.add_argument("--topic", default="/camera/image/raw")
    parser.add_argument(
        "--prefix", default=None, help="Image name prefix, default: bag folder name"
    )
    parser.add_argument(
        "--calibration",
        default=None,
        help="parking_bev: calibration of the session of the rosbag (relative to the "
        "share directory of camera_preprocessing, default: calibration_file of "
        "config/model.yaml), e.g. config/parking_bev/calib_2026-10-28.bin",
    )
    args = parser.parse_args()

    calibration = Calibration()
    calibration.setup()
    distortion = Distortion(calibration)
    birdseye = Birdseye(calibration, distortion)
    if args.view == "parking_bev":
        with (PACKAGE_DIR / "config" / "model.yaml").open() as file:
            config = yaml.safe_load(file)["parking_bev"]
        if args.calibration:
            config = {**config, "calibration_file": args.calibration}
        # One remap from the raw image like camera_preprocessing (source "raw")
        parking_view = ParkingBevView(CoordinateTransform(calib=calibration), config)
    bridge = CvBridge()

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(args.bag)),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    reader.set_filter(rosbag2_py.StorageFilter(topics=[args.topic]))

    args.output.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix or args.bag.name
    index = 0
    saved = 0
    while reader.has_next():
        _, data, _ = reader.read_next()
        if index % args.every == 0:
            msg = deserialize_message(data, Image)
            image = bridge.imgmsg_to_cv2(msg, desired_encoding="mono8")
            if args.view == "parking_bev":
                cv2.imwrite(
                    str(args.output / f"{prefix}_{index:06d}.png"),
                    parking_view.from_raw(image),
                )
                saved += 1
                index += 1
                continue
            image = calibration.downscale_image(image)
            image = adjust_brightness(image, TARGET_BRIGHTNESS)
            image = distortion.undistort_image(image)
            if args.view == "bev":
                image = birdseye.transform_img(image)

            cv2.imwrite(str(args.output / f"{prefix}_{index:06d}.png"), image)
            saved += 1
        index += 1

    print(f"Saved {saved} of {index} frames to {args.output}")


if __name__ == "__main__":
    main()

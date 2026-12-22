"""Converts the parking bird's eye view datasets to a new calibration.

The images of data/BEV_PARKING were computed with the old pipeline of
camera_preprocessing (calibration config/legacy/calib_2026-10-29.bin: downscale,
undistortion with the principal point moved to the image center by
cv2.initUndistortRectifyMap, warp). The new parking view is one remap of the raw image
with its own calibration (camera_preprocessing calibrate_bev_view). Both differ by
about 10 px, so the images are extracted again from the rosbags and every annotated
point is converted exactly over the raw image:

    old view px -> undistorted px (old homography) -> raw px (old undistortion map)
    raw px -> ground (new calibration) -> new view px

The image names stay the same (<bag>_<index>.png, index of the message in the bag),
the annotations are written as CVAT XML with the converted points, so the export and
the training work unchanged on the new folder.

Usage:
    python3 src/parking/tools/convert_dataset_calibration.py \
        src/parking/data/BEV_PARKING/BEV_Dataset_v* \
        --bags ~/Downloads/ROS_Bags_2026-10-28_parking \
        --calibration config/parking_bev/calib_2026-10-28.bin \
        --output src/parking/data/BEV_PARKING_calib_2026-10-28
"""

from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import rosbag2_py
import yaml
from ament_index_python.packages import get_package_share_directory
from camera_preprocessing.transformation.bev_calibration import load_calibration_file
from camera_preprocessing.transformation.coordinate_transform import (
    CoordinateTransform,
)
from camera_preprocessing.transformation.region_birdseye import RegionBirdseye
from cv_bridge import CvBridge
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image

from parking.perception.view import ParkingBevView

PACKAGE_DIR = Path(__file__).resolve().parents[1]
LEGACY_CALIBRATION = PACKAGE_DIR / "config" / "legacy" / "calib_2026-10-29.bin"


class LegacyView:
    """Old parking bird's eye view: pixel of the view -> pixel of the raw image."""

    def __init__(self, calibration_file: Path, config_file: Path, region: dict):
        """Initialize the LegacyView.

        Args:
            calibration_file: Calibration the old images were computed with.
            config_file: config.yaml of camera_preprocessing.
            region: x_range, y_range and resolution of the view.
        """
        calibration = load_calibration_file(calibration_file, config_file)
        distortion = calibration._calib_distortion
        self.camera_matrix = np.asarray(distortion["new_camera_matrix"], float)
        self.dist_coeffs = np.asarray(distortion["dist_coeffs"], float)
        self.target_size = tuple(int(v) for v in calibration.config["target_size"])
        # cv2.initUndistortRectifyMap without new camera matrix centers the
        # principal point (Distortion.precompute_undistortion_map)
        self.undistorted_matrix = cv2.getDefaultNewCameraMatrix(
            self.camera_matrix, self.target_size, centerPrincipalPoint=True
        )
        self.view = RegionBirdseye(
            CoordinateTransform(calib=calibration),
            x_range=tuple(region["x_range"]),
            y_range=tuple(region["y_range"]),
            resolution=float(region["resolution"]),
        )

    def to_raw(
        self, pixels: np.ndarray, raw_size: tuple[int, int]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert pixels of the old view (N, 2) to pixels of the raw image.

        Returns:
            Pixels of the raw image (N, 2) and whether each point lies in the
            undistorted image (N,): outside (black area of the view) the distortion
            model is extrapolated and the result is not usable.
        """
        h = np.hstack([pixels, np.ones((len(pixels), 1))]) @ self.view.homography.T
        undistorted = h[:, :2] / h[:, 2:]
        valid = (
            (h[:, 2] > 0)
            & (undistorted[:, 0] >= 0)
            & (undistorted[:, 0] <= self.target_size[0] - 1)
            & (undistorted[:, 1] >= 0)
            & (undistorted[:, 1] <= self.target_size[1] - 1)
        )
        normalized = (
            np.hstack([undistorted, np.ones((len(undistorted), 1))])
            @ np.linalg.inv(self.undistorted_matrix).T
        )
        distorted, _ = cv2.projectPoints(
            normalized.reshape(-1, 1, 3),
            np.zeros(3),
            np.zeros(3),
            self.camera_matrix,
            self.dist_coeffs,
        )
        scale = np.array(raw_size, float) / np.array(self.target_size, float)
        return (distorted.reshape(-1, 2) + 0.5) * scale - 0.5, valid


class Converter:
    """Conversion of points from the old to the new view."""

    def __init__(self, legacy: LegacyView, view: ParkingBevView):
        """Initialize the Converter.

        Args:
            legacy: Old view.
            view: New view.
        """
        self.legacy = legacy
        self.view = view
        self._fallback: dict[tuple[int, int], np.ndarray] = {}

    def fallback(self, raw_size: tuple[int, int]) -> np.ndarray:
        """Homography old -> new view, fitted in the field of view of the camera.

        Used for points outside of the field of view (corners guessed by the
        annotator in the black area), where the exact conversion is not defined.
        """
        if raw_size not in self._fallback:
            width, height = self.legacy.view.size
            u, v = np.meshgrid(np.arange(0, width, 10.0), np.arange(0, height, 10.0))
            grid = np.stack([u.ravel(), v.ravel()], axis=1)
            raw, valid = self.legacy.to_raw(grid, raw_size)
            new = raw_to_view(self.view, raw[valid], raw_size)
            homography, _ = cv2.findHomography(grid[valid], new, cv2.LMEDS)
            self._fallback[raw_size] = homography
        return self._fallback[raw_size]

    def convert(self, pixels: np.ndarray, raw_size: tuple[int, int]) -> np.ndarray:
        """Convert pixels of the old view (N, 2) to pixels of the new view."""
        raw, valid = self.legacy.to_raw(pixels, raw_size)
        new = np.empty_like(pixels, dtype=float)
        if valid.any():
            new[valid] = raw_to_view(self.view, raw[valid], raw_size)
        if not valid.all():
            h = np.hstack([pixels[~valid], np.ones(((~valid).sum(), 1))])
            h = h @ self.fallback(raw_size).T
            new[~valid] = h[:, :2] / h[:, 2:]
        return new


def raw_to_view(
    view: ParkingBevView, pixels: np.ndarray, raw_size: tuple[int, int]
) -> np.ndarray:
    """Convert pixels of the raw image (N, 2) to pixels of the new view."""
    calibration = view.calibration
    distortion = calibration._calib_distortion
    target_size = np.array(calibration.config["target_size"], float)
    target = (pixels + 0.5) * target_size / np.array(raw_size, float) - 0.5
    normalized = cv2.undistortPoints(
        target.reshape(-1, 1, 2).astype(np.float64),
        np.asarray(distortion["new_camera_matrix"], float),
        np.asarray(distortion["dist_coeffs"], float),
    ).reshape(-1, 2)
    w_t_c = np.asarray(calibration._calib_extrinsic["wTc"], float)
    rotation, translation = w_t_c[:3, :3], w_t_c[:3, 3]
    center = -rotation.T @ translation
    rays = np.hstack([normalized, np.ones((len(normalized), 1))]) @ rotation
    ground = center + rays * (-center[2] / rays[:, 2])[:, None]
    return view.birdseye.nominal_to_pixel(ground[:, :2] * 1000)


def read_frames(bag: Path, indices: set[int], topic: str) -> dict[int, np.ndarray]:
    """Read the raw images with the given message indices from a rosbag."""
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag)),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    bridge = CvBridge()
    frames: dict[int, np.ndarray] = {}
    index = 0
    while reader.has_next() and len(frames) < len(indices):
        _, data, _ = reader.read_next()
        if index in indices:
            frames[index] = bridge.imgmsg_to_cv2(
                deserialize_message(data, Image), desired_encoding="mono8"
            )
        index += 1
    return frames


def split_name(name: str) -> tuple[str, int]:
    """Split an image name <bag>_<index>.png into the bag and the message index."""
    stem = Path(name).stem
    bag, index = stem.rsplit("_", 1)
    return bag, int(index)


def convert_dataset(
    dataset: Path,
    *,
    output: Path,
    bags: Path,
    converter: Converter,
    topic: str,
) -> list[float]:
    """Convert one CVAT export (annotations*.xml and images) to the new view.

    Returns:
        Shift of the annotated points between the old and the new view (px).
    """
    shifts: list[float] = []
    for xml_file in sorted(dataset.glob("annotations*.xml")):
        tree = ET.parse(xml_file)  # noqa: S314 - own CVAT exports
        images = list(tree.getroot().iter("image"))
        by_bag: dict[str, set[int]] = {}
        for image in images:
            bag, index = split_name(image.get("name"))
            by_bag.setdefault(bag, set()).add(index)

        for bag, indices in by_bag.items():
            frames = read_frames(bags / bag, indices, topic)
            missing = indices - frames.keys()
            if missing:
                raise RuntimeError(f"{len(missing)} images not in the rosbag {bag}")
            for image in images:
                name_bag, index = split_name(image.get("name"))
                if name_bag != bag:
                    continue
                raw = frames[index]
                raw_size = (raw.shape[1], raw.shape[0])
                path = output / image.get("name")
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(path), converter.view.from_raw(raw))
                for polygon in image.iter("polygon"):
                    old = np.array(
                        [p.split(",") for p in polygon.get("points").split(";")],
                        dtype=float,
                    )
                    new = converter.convert(old, raw_size)
                    shifts.extend(np.linalg.norm(new - old, axis=1).tolist())
                    polygon.set("points", ";".join(f"{x:.2f},{y:.2f}" for x, y in new))
        output.mkdir(parents=True, exist_ok=True)
        tree.write(output / xml_file.name, encoding="utf-8", xml_declaration=True)
    return shifts


def main() -> None:
    """Convert the datasets."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", type=Path, nargs="+", help="CVAT export folders")
    parser.add_argument("--bags", type=Path, required=True, help="Folder of the bags")
    parser.add_argument(
        "--calibration",
        required=True,
        help="New calibration, relative to the share directory of camera_preprocessing",
    )
    parser.add_argument("--legacy-calibration", type=Path, default=LEGACY_CALIBRATION)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--topic", default="/camera/image/raw")
    args = parser.parse_args()

    with (PACKAGE_DIR / "config" / "model.yaml").open() as file:
        region = yaml.safe_load(file)["parking_bev"]
    config_file = (
        Path(get_package_share_directory("camera_preprocessing"))
        / "config"
        / "config.yaml"
    )
    legacy = LegacyView(args.legacy_calibration, config_file, region)
    view = ParkingBevView(None, {**region, "calibration_file": args.calibration})

    for dataset in args.datasets:
        shifts = convert_dataset(
            dataset,
            output=args.output / dataset.name,
            bags=args.bags,
            converter=Converter(legacy, view),
            topic=args.topic,
        )
        if (dataset / "README.md").exists():
            shutil.copy2(dataset / "README.md", args.output / dataset.name)
        print(
            f"{dataset.name}: {len(shifts)} points, shift median "
            f"{np.median(shifts):.1f} px, p90 {np.percentile(shifts, 90):.1f} px"
        )


if __name__ == "__main__":
    main()

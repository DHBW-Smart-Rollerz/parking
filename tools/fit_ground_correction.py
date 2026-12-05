"""Fits the ground correction of the parking bird's eye view to the annotations.

The bird's eye view is computed with the calibration of camera_preprocessing. If the
calibration is inaccurate (camera pitch, height, ...), the ground in the view is
distorted by a homography: parallel lines diverge, rectangles become trapezoids and
the spots appear too large at the side. This tool estimates the homography from the
nominal frame of the view to the real vehicle frame, so that the annotated parking
spots become rectangles with the size of the regulations (config/planning.yaml):

- every corner angle 90 deg
- perpendicular spots: length x width of spot_geometry
- parallel spots: width (depth) of spot_geometry, the length varies

Only spots with all corners known are used (no corner on the image border). The
rotation and translation of the correction are not observable from the shapes, they
are fixed so that an anchor point in front of the vehicle and the driving direction
there stay unchanged (the calibration is most accurate near the calibration pattern).

The images, annotations and trained models stay valid, only the conversion between
pixels and mm changes (RegionBirdseye.pixel_to_world). The rosbag of the test set is
left out by default, the result is reported for both.

Usage:
    python3 src/parking/tools/fit_ground_correction.py src/parking/data/BEV_PARKING \
        [--test-bag rosbag2_2026_10_28-13_36_43] [--write]

--write stores the result as parking_bev.ground_correction in config/model.yaml.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import yaml
from camera_preprocessing.transformation.coordinate_transform import (
    CoordinateTransform,
)
from camera_preprocessing.transformation.region_birdseye import (
    RegionBirdseye,
    apply_homography,
)
from scipy.optimize import least_squares

from parking.training.dataset import cvat_labels, load_cvat_xml
from parking.training.yolo_export import ESTIMATED, corner_visibility

PACKAGE_DIR = Path(__file__).resolve().parents[1]
MODEL_CONFIG = PACKAGE_DIR / "config" / "model.yaml"
NUM_CORNERS = 4
# Point (mm, nominal frame) whose position and driving direction stay unchanged
ANCHOR = np.array([400.0, 0.0])
# Weight of the corner angles (cosine) relative to the relative size errors
ANGLE_WEIGHT = 3.0
# Scale of the robust loss (soft L1), larger residuals count less (outliers)
LOSS_SCALE = 0.1

Spot = tuple[bool, np.ndarray]  # perpendicular, corners in the nominal frame (mm)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", type=Path, help="Folder of the dataset folders")
    parser.add_argument(
        "--test-bag",
        default="rosbag2_2026_10_28-13_36_43",
        help="Datasets of this rosbag are only used for the report",
    )
    parser.add_argument("--write", action="store_true", help="Write model.yaml")
    args = parser.parse_args()

    with MODEL_CONFIG.open() as file:
        config = yaml.safe_load(file)
    with (PACKAGE_DIR / "config" / "planning.yaml").open() as file:
        geometry = yaml.safe_load(file)["spot_geometry"]
    birdseye = RegionBirdseye.from_config(CoordinateTransform(), config["parking_bev"])

    fit_spots: list[Spot] = []
    test_spots: list[Spot] = []
    for dataset in sorted(d for d in args.datasets.iterdir() if d.is_dir()):
        spots = load_spots(dataset, birdseye)
        (test_spots if args.test_bag in dataset.name else fit_spots).extend(spots)
    print(f"Spots with all corners known: {len(fit_spots)} fit, {len(test_spots)} test")

    solution = least_squares(
        residuals,
        np.zeros(8),
        args=(fit_spots, geometry),
        loss="soft_l1",
        f_scale=LOSS_SCALE,
    )
    correction = fix_gauge(homography(solution.x))

    for name, spots in (("fit", fit_spots), ("test", test_spots)):
        print(f"\n{name} set")
        print(f"  current:   {describe(np.eye(3), spots)}")
        print(f"  corrected: {describe(correction, spots)}")
    print("\nVehicle frame points (mm), nominal -> corrected:")
    for point in ([0, 0], [400, 0], [1500, 0], [500, 800], [500, -800], [1500, 800]):
        corrected = apply_homography(correction, np.array([point], float))[0]
        print(f"  {point} -> [{corrected[0]:.0f}, {corrected[1]:.0f}]")

    values = [[round(float(v), 9) for v in row] for row in correction]
    print(f"\nground_correction: {values}")
    if args.write:
        write_config(values)
        print(f"Written to {MODEL_CONFIG}")


def load_spots(dataset: Path, birdseye: RegionBirdseye) -> list[Spot]:
    """Loads the annotated spots with all corners known, in the nominal frame."""
    spots = []
    for xml_path in sorted(dataset.glob("annotations*.xml")):
        classes = cvat_labels(xml_path)
        for sample in load_cvat_xml(xml_path, dataset, classes):
            image = cv2.imread(str(sample.image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            for spot in sample.spots:
                if min(corner_visibility(spot.corners, image)) < ESTIMATED:
                    continue  # a corner on the image border, its position is unknown
                spots.append(
                    (
                        "_90_" in classes[spot.class_id],
                        birdseye.pixel_to_nominal(spot.corners),
                    )
                )
    return spots


def homography(parameters: np.ndarray) -> np.ndarray:
    """Homography from 8 parameters (scaled to similar magnitudes), 0 = identity."""
    p = parameters
    return np.array(
        [
            [1 + p[0], p[1], 100 * p[2]],
            [p[3], 1 + p[4], 100 * p[5]],
            [1e-4 * p[6], 1e-4 * p[7], 1.0],
        ]
    )


def shape(corners: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Cosines of the corner angles, mean long and mean short side."""
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges, axis=1)
    cosines = np.array(
        [
            np.dot(edges[i], edges[(i + 1) % NUM_CORNERS])
            / (lengths[i] * lengths[(i + 1) % NUM_CORNERS])
            for i in range(NUM_CORNERS)
        ]
    )
    first, second = (lengths[0] + lengths[2]) / 2, (lengths[1] + lengths[3]) / 2
    return cosines, max(first, second), min(first, second)


def residuals(parameters: np.ndarray, spots: list[Spot], geometry: dict) -> np.ndarray:
    """Deviation of the corrected spots from rectangles of the regulations."""
    matrix = homography(parameters)
    values = []
    for perpendicular, corners in spots:
        cosines, long, short = shape(apply_homography(matrix, corners))
        values += list(ANGLE_WEIGHT * cosines)
        nominal = geometry["perpendicular" if perpendicular else "parallel"]
        values.append(short / nominal["width"] - 1)
        if perpendicular:
            values.append(long / nominal["length"] - 1)
    return np.array(values)


def fix_gauge(matrix: np.ndarray) -> np.ndarray:
    """Adds the rigid motion that keeps ANCHOR and the driving direction there."""
    anchor, ahead = apply_homography(
        matrix, np.array([ANCHOR, ANCHOR + np.array([1.0, 0.0])])
    )
    angle = np.arctan2(*(ahead - anchor)[::-1])
    cos, sin = np.cos(-angle), np.sin(-angle)
    rotation = np.array([[cos, -sin], [sin, cos]])
    rigid = np.eye(3)
    rigid[:2, :2] = rotation
    rigid[:2, 2] = ANCHOR - rotation @ anchor
    result = rigid @ matrix
    return result / result[2, 2]


def describe(matrix: np.ndarray, spots: list[Spot]) -> str:
    """Median sizes and corner angle error of the spots with a correction."""
    sizes: dict[bool, list[tuple[float, float]]] = {True: [], False: []}
    angle_errors = []
    for perpendicular, corners in spots:
        cosines, long, short = shape(apply_homography(matrix, corners))
        sizes[perpendicular].append((long, short))
        angle_errors += list(np.degrees(np.arcsin(np.clip(np.abs(cosines), 0, 1))))
    parts = []
    for perpendicular, name in ((True, "90 deg"), (False, "parallel")):
        values = np.array(sizes[perpendicular])
        if len(values):
            median = np.median(values, axis=0)
            spread = np.std(values, axis=0)
            parts.append(
                f"{name} {median[0]:.0f}x{median[1]:.0f} mm "
                f"(sd {spread[0]:.0f}/{spread[1]:.0f})"
            )
    if angle_errors:
        parts.append(
            f"angle error median {np.median(angle_errors):.1f} deg, "
            f"P90 {np.percentile(angle_errors, 90):.1f} deg"
        )
    return ", ".join(parts)


def write_config(values: list[list[float]]) -> None:
    """Stores the correction in the parking_bev section of config/model.yaml."""
    text = MODEL_CONFIG.read_text()
    line = f"  ground_correction: {values}\n"
    if "ground_correction:" in text:
        text = re.sub(r"  ground_correction: .*\n", line, text)
    else:
        comment = (
            "  # Homography nominal -> real vehicle frame (mm), corrects the\n"
            "  # calibration, fitted by tools/fit_ground_correction.py\n"
        )
        text = re.sub(
            r"(  resolution: .*\n)", lambda m: m.group(1) + comment + line, text
        )
    MODEL_CONFIG.write_text(text)


if __name__ == "__main__":
    main()

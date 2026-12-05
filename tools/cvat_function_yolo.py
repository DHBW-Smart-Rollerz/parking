"""CVAT auto-annotation function with the trained YOLO pose model.

Same as cvat_function.py, but with the model of notebooks/train_yolo_pose.ipynb.

Usage:
    cvat-cli --server-host http://localhost --server-port 8080 --auth <user> \
        task auto-annotate <task id> \
        --function-file src/parking/tools/cvat_function_yolo.py \
        -p model_path=str:src/parking/models/yolo_pose.pt \
        [-p image_size=int:864] [-p complete_corners=bool:true] \
        --conf-threshold 0.3 --allow-unmatched-labels

image_size: Input size of the network (default 640). For images of the parking bird's
eye view (3 mm/px) with a model trained on the view of camera_preprocessing
(~2.2 mm/px), use 864, so the parking spots have the same size as in the training.

complete_corners: Only for the parking bird's eye view and models trained with the
corner visibility of yolo_export (their keypoint confidence marks unknown corners).
Corners with a low confidence are completed from the reliable ones: with three, the
fourth completes a parallelogram; with the two corners at the road of a perpendicular
spot, the spot is extended away from the vehicle with the aspect ratio of the
regulations. The long sides keep the direction of the network if it is plausible,
else they follow the separating lines in the image (the bird's eye view is distorted,
they are not perpendicular to the opening). Corners outside of the image are set on
the image border. Spots with a reliable corner on the image border stay unchanged
(cut off edge). Saves most of the manual work on corners outside of the image.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import cvat_sdk.auto_annotation as cvataa
import numpy as np
import yaml
from ultralytics import YOLO

if TYPE_CHECKING:
    import PIL.Image

DEFAULT_CONF_THRESHOLD = 0.3
IMAGE_SIZE = 640
# Keypoint confidence below which a corner counts as unknown
KEYPOINT_THRESHOLD = 0.5
# Depth / width of perpendicular spots (regulations: 500 x 350 mm)
PERPENDICULAR_ASPECT = 500 / 350
NUM_CORNERS = 4
# Distance of a corner to the image border (px) below which it lies on the border
BORDER = 3
# Maximum angle (deg) between a long side of a perpendicular spot and the normal of
# its opening (distortion of the bird's eye view): for the direction predicted by the
# network and for the search of the separating line. The search uses a narrower fan,
# so it does not follow the diagonal stripes of blocked spots.
MAX_SKEW = 25
LINE_SKEW = 12
# Search of the separating line: ray from RAY_START to RAY_LENGTH px, at least
# MIN_RAY_SAMPLES samples in the camera area, and the line must be LINE_CONTRAST
# times brighter than the median of all rays
RAY_START = 12.0
RAY_LENGTH = 120.0
MIN_RAY_SAMPLES = 15
LINE_CONTRAST = 1.3
PACKAGE_DIR = Path(__file__).resolve().parents[1]


class ParkingSpotFunction:
    """Detection function for cvat-cli."""

    def __init__(
        self,
        model_path: str,
        image_size: int = IMAGE_SIZE,
        *,
        complete_corners: bool = False,
    ):
        """Loads the trained network.

        Args:
            model_path: Path to yolo_pose.pt of the training notebook
            image_size: Input size of the network
            complete_corners: Complete the corners with a low confidence
        """
        self.network = YOLO(model_path, task="pose")
        self.image_size = image_size
        self.complete_corners = complete_corners
        # Position of the vehicle (origin of the vehicle frame) in the parking bird's
        # eye view, the image is a linear map of the ground (config/model.yaml)
        with (PACKAGE_DIR / "config" / "model.yaml").open() as file:
            bev = yaml.safe_load(file)["parking_bev"]
        self.vehicle_px = np.array(
            [
                bev["y_range"][1] / bev["resolution"],
                bev["x_range"][1] / bev["resolution"],
            ]
        )
        self.spec = cvataa.DetectionFunctionSpec(
            labels=[
                cvataa.label_spec(name, class_id, type="polygon")
                for class_id, name in self.network.names.items()
            ]
        )

    def detect(
        self, context: cvataa.DetectionFunctionContext, image: PIL.Image.Image
    ) -> list:
        """Detects the parking spots in one image of the task.

        Args:
            context: Context of CVAT with the confidence threshold
            image: Image of the task

        Returns:
            One polygon per parking spot
        """
        # Same input as in the training: grayscale image as BGR
        gray = np.asarray(image.convert("L"))
        bgr = np.asarray(image.convert("L").convert("RGB"))[:, :, ::-1]
        result = self.network.predict(
            np.ascontiguousarray(bgr),
            imgsz=self.image_size,
            conf=context.conf_threshold or DEFAULT_CONF_THRESHOLD,
            verbose=False,
        )[0]
        if result.keypoints is None:
            return []

        keypoints = result.keypoints
        corner_conf = (
            keypoints.conf.cpu().numpy()
            if self.complete_corners and keypoints.conf is not None
            else [None] * len(keypoints)
        )
        polygons = []
        for class_id, corners, conf in zip(
            result.boxes.cls.int().tolist(),
            keypoints.xy.cpu().numpy(),
            corner_conf,
            strict=True,
        ):
            if conf is not None:
                perpendicular = "_90_" in self.network.names[class_id]
                corners = complete(  # noqa: PLW2901
                    corners,
                    conf >= KEYPOINT_THRESHOLD,
                    perpendicular,
                    self.vehicle_px,
                    gray,
                )
            polygons.append(cvataa.polygon(class_id, corners.flatten().tolist()))
        return polygons


def complete(
    corners: np.ndarray,
    reliable: np.ndarray,
    perpendicular: bool,
    vehicle: np.ndarray,
    image: np.ndarray,
) -> np.ndarray:
    """Replaces the unreliable corners by a geometric completion (image px).

    Args:
        corners: Corners with shape (4, 2), in order along the outline
        reliable: Shape (4,), the corner is reliable
        perpendicular: The spot is a perpendicular spot
        vehicle: Position of the vehicle in the image (px)
        image: Grayscale image, used to follow the lines of the spot

    Returns:
        The completed corners, unchanged if no rule applies
    """
    corners = corners.astype(float).copy()
    height, width = image.shape
    # A reliable corner on the image border is no real corner (the spot continues
    # outside of the image), the completion would use a cut off edge
    on_border = (
        (corners[:, 0] < BORDER)
        | (corners[:, 1] < BORDER)
        | (corners[:, 0] > width - 1 - BORDER)
        | (corners[:, 1] > height - 1 - BORDER)
    )
    if np.any(reliable & on_border):
        return corners

    hidden = np.flatnonzero(~reliable)
    if len(hidden) == 1:
        # Parallelogram: the hidden corner is opposite to the middle visible corner
        h = int(hidden[0])
        corners[h] = (
            corners[(h - 1) % NUM_CORNERS]
            + corners[(h + 1) % NUM_CORNERS]
            - corners[(h + 2) % NUM_CORNERS]
        )
    elif len(hidden) == NUM_CORNERS - 2 and perpendicular:
        visible = np.flatnonzero(reliable)
        first, second = int(visible[0]), int(visible[1])
        if (second - first) % NUM_CORNERS == NUM_CORNERS - 1:
            first, second = second, first  # e.g. corners 3 and 0
        if (second - first) % NUM_CORNERS != 1:
            return corners  # diagonal corners
        # The opening at the road, the spot lies on the side away from the vehicle
        edge = corners[second] - corners[first]
        normal = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
        middle = (corners[first] + corners[second]) / 2
        if np.dot(normal, middle - vehicle) < 0:
            normal = -normal
        # The long sides are not perpendicular to the opening, the bird's eye view is
        # distorted. Direction of each side: as predicted by the network if plausible,
        # else along the separating line in the image, else the other side or the
        # normal.
        sides = (
            (first, (first - 1) % NUM_CORNERS),
            (second, (second + 1) % NUM_CORNERS),
        )
        directions = [
            side_direction(corners[near], corners[far], normal, image)
            for near, far in sides
        ]
        found = [d for d in directions if d is not None]
        fallback = found[0] if found else normal
        directions = [fallback if d is None else d for d in directions]
        depth = np.linalg.norm(edge) * PERPENDICULAR_ASPECT
        for (near, far), direction in zip(sides, directions, strict=True):
            # Corners outside of the image are set on the image border
            # (annotation rule), along the long side
            corners[far] = clip_to_image(
                corners[near], corners[near] + direction * depth, width, height
            )
    return corners


def side_direction(
    near: np.ndarray, far: np.ndarray, normal: np.ndarray, image: np.ndarray
) -> np.ndarray | None:
    """Direction of a long side of a perpendicular spot from its corner at the road.

    Args:
        near: Reliable corner at the road (px)
        far: Outer corner predicted by the network (px)
        normal: Normal of the opening, away from the vehicle
        image: Grayscale image

    Returns:
        Unit direction, None if neither the network nor the image gives one
    """
    delta = far - near
    length = float(np.linalg.norm(delta))
    if length > 1.0 and np.dot(delta, normal) / length >= np.cos(np.radians(MAX_SKEW)):
        return delta / length
    return line_direction(image, near, normal)


def clip_to_image(
    start: np.ndarray, end: np.ndarray, width: int, height: int
) -> np.ndarray:
    """Moves the end of a segment that starts in the image onto the image border.

    Args:
        start: Start point inside of the image (px)
        end: End point (px)
        width: Image width
        height: Image height

    Returns:
        The end point, or the point where the segment leaves the image
    """
    delta = end - start
    scale = 1.0
    for axis, limit in ((0, width - 1), (1, height - 1)):
        if end[axis] < 0:
            scale = min(scale, -start[axis] / delta[axis])
        elif end[axis] > limit:
            scale = min(scale, (limit - start[axis]) / delta[axis])
    return start + max(scale, 0.0) * delta


def line_direction(
    image: np.ndarray, start: np.ndarray, normal: np.ndarray
) -> np.ndarray | None:
    """Finds the direction of a bright line that starts at a corner.

    Rays in a fan of +-LINE_SKEW around the normal are sampled; the ray with the
    highest mean brightness on the camera area is the separating line.

    Args:
        image: Grayscale image
        start: Corner in px
        normal: Expected direction (perpendicular to the opening)

    Returns:
        Unit direction, None if no line stands out
    """
    height, width = image.shape
    base = np.arctan2(normal[1], normal[0])
    distances = np.arange(RAY_START, RAY_LENGTH, 2.0)
    scores = []
    angles = np.radians(np.arange(-LINE_SKEW, LINE_SKEW + 1, 1.0)) + base
    for angle in angles:
        points = start + distances[:, None] * [np.cos(angle), np.sin(angle)]
        x, y = np.round(points).astype(int).T
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        values = image[y[inside], x[inside]].astype(float)
        values = values[values > 0]  # only the camera area, not the black area
        scores.append(values.mean() if len(values) >= MIN_RAY_SAMPLES else 0.0)
    scores = np.array(scores)
    if scores.max() <= 0 or scores.max() < LINE_CONTRAST * np.median(scores):
        return None
    angle = angles[int(np.argmax(scores))]
    return np.array([np.cos(angle), np.sin(angle)])


def create(
    model_path: str, image_size: int = IMAGE_SIZE, *, complete_corners: bool = False
) -> ParkingSpotFunction:
    """Factory called by cvat-cli with the -p parameters.

    Args:
        model_path: Path to yolo_pose.pt of the training notebook
        image_size: Input size of the network
        complete_corners: Complete the corners with a low confidence

    Returns:
        The detection function
    """
    return ParkingSpotFunction(
        model_path, image_size, complete_corners=complete_corners
    )

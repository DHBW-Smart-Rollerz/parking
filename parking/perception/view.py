"""Image views of the detection and their conversion between px and the vehicle frame.

The detector runs on one of three views, selected with the ROS parameter "view":

- bev:         bird's eye view of camera_preprocessing (/camera/image/bev)
- undistorted: undistorted camera image (/camera/image/undistorted)
- parking_bev: larger bird's eye view for parking, one of the additional bird's eye
               views of camera_preprocessing (RegionBirdseye). Its name (bev_view)
               and region (x_range, y_range, resolution) are the section
               parking_bev of config/model.yaml, the topic is computed from the name
               (bev_topic_name): bev_view "wide" -> /camera/image/bev_wide.
               camera_preprocessing has to publish a view with the same name and
               values.

The model has to be trained on the same view. Every view knows the topic of its
image (topic), the node subscribes to it unless image_subscriber is set.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from ament_index_python.packages import get_package_share_directory
from camera_preprocessing.transformation.bev_calibration import load_calibration_file
from camera_preprocessing.transformation.coordinate_transform import (
    CoordinateTransform,
    Unit,
)
from camera_preprocessing.transformation.region_birdseye import (
    RegionBirdseye,
    bev_topic_name,
    brightness_factor,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from camera_preprocessing.transformation.calibration import Calibration

VIEWS = ("bev", "undistorted", "parking_bev")

# Topics of the views of camera_preprocessing (parking_bev: computed from the region)
TOPICS = {"bev": "/camera/image/bev", "undistorted": "/camera/image/undistorted"}


def camera_area(image: np.ndarray, border: int = 8) -> np.ndarray:
    """Return the mask of the image area with camera content.

    The bird's eye views are black outside of the field of view of the camera. The
    mask is eroded by the border, closer to the black area nothing is reliable.

    Args:
        image: Grayscale image of camera_preprocessing.
        border: Distance to the black area and the image border in px.

    Returns:
        Mask (uint8, 1: camera content) with the shape of the image.
    """
    mask = (image > 0).astype(np.uint8)
    # Close small black spots inside the image (e.g. dark tar)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    mask = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    return cv2.erode(mask, np.ones((2 * border + 1,) * 2, np.uint8))[1:-1, 1:-1]


class ImageView:
    """View of camera_preprocessing (bird's eye view or undistorted image)."""

    # Images until the mask of the camera area is computed again (camera_area). The
    # black area of the views is fixed by the calibration, recomputing the
    # morphology of the whole image for every image costs about 1 ms.
    AREA_REFRESH = 30
    _area: tuple[tuple, np.ndarray] | None = None  # (key, mask) of camera_area
    _area_age = 0

    def __init__(self, transform: CoordinateTransform, *, birds_eye: bool):
        """Initialize the ImageView.

        Args:
            transform: Transformation of camera_preprocessing (calibration).
            birds_eye: Bird's eye view of camera_preprocessing instead of the
                undistorted image.
        """
        self.transform = transform
        self.birds_eye = birds_eye
        self.name = "bev" if birds_eye else "undistorted"
        self.topic = TOPICS[self.name]

    def prepare(self, image: np.ndarray) -> np.ndarray:
        """Turn the subscribed image into the input image of the detector."""
        return image

    def camera_area(self, image: np.ndarray, border: int = 8) -> np.ndarray:
        """Return the mask of the camera area (camera_area), cached.

        Computed again after AREA_REFRESH images or for another image size.

        Args:
            image: Image of this view (after prepare).
            border: Distance to the black area and the image border in px.

        Returns:
            Mask (uint8, 1: camera content) with the shape of the image.
        """
        key = (image.shape, border)
        if (
            self._area is None
            or self._area[0] != key
            or self._area_age >= (self.AREA_REFRESH)
        ):
            self._area = (key, camera_area(image, border))
            self._area_age = 0
        self._area_age += 1
        return self._area[1]

    def field_of_view(
        self, image: np.ndarray, border: int = 8
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Return a test whether points of the vehicle frame are visible in the image.

        Used by the tracker: a parking spot that is not completely visible (e.g.
        next to the vehicle) is hidden, missing detections do not count.

        Args:
            image: Image of this view (after prepare).
            border: Distance to the black area and the image border in px.

        Returns:
            Function of points (N, 2) in mm returning a bool array (N,).
        """
        height, width = image.shape[:2]
        masks: list[np.ndarray] = []  # Computed on the first call (only with tracks)

        def visible(points: np.ndarray) -> np.ndarray:
            if not masks:
                masks.append(self.camera_area(image, border))
            mask = masks[0]
            pixels = self.world_to_image(np.asarray(points, dtype=float))
            if pixels is None:
                return np.ones(len(points), bool)  # Not calibrated: no information
            pixels = np.asarray(pixels, dtype=float)
            inside = np.isfinite(pixels).all(axis=1)
            u = np.where(inside, pixels[:, 0], -1).round().astype(int)
            v = np.where(inside, pixels[:, 1], -1).round().astype(int)
            inside &= (u >= 0) & (u < width) & (v >= 0) & (v < height)
            inside[inside] = mask[v[inside], u[inside]] > 0
            return inside

        return visible

    def image_to_world(self, pixels: np.ndarray) -> np.ndarray | None:
        """Convert pixels of the view to the vehicle frame.

        Args:
            pixels: Points in px with shape (N, 2).

        Returns:
            Points in mm with shape (N, 2), None if the camera is not calibrated.
        """
        if self.birds_eye:
            points = self.transform.bird_to_world(pixels)
        else:
            points = self.transform.camera_to_world(pixels)
        if points is None:
            return None
        return np.asarray(points, dtype=float)[:, :2]

    def world_to_image(self, points: np.ndarray) -> np.ndarray | None:
        """Convert points of the vehicle frame to pixels of the view.

        Args:
            points: Points in mm with shape (N, 2).

        Returns:
            Points in px with shape (N, 2), None if the camera is not calibrated.
        """
        points_3d = np.hstack([points, np.zeros((len(points), 1))])
        if self.birds_eye:
            pixels = self.transform.world_to_bird(points_3d, Unit.MILLIMETERS)
        else:
            pixels = self.transform.world_to_camera(points_3d, Unit.MILLIMETERS)
        if pixels is None:
            return None
        return np.asarray(pixels, dtype=float).reshape(-1, 2)


def load_view_calibration(calibration_file: str | Path) -> Calibration:
    """Load the own calibration of a bird's eye view of camera_preprocessing.

    Args:
        calibration_file: Path relative to the share directory of
            camera_preprocessing (e.g. config/parking_bev/calib_2026-11-26.bin) or
            absolute.

    Returns:
        The calibration (read only).
    """
    share = Path(get_package_share_directory("camera_preprocessing"))
    path = Path(calibration_file)
    if not path.is_absolute():
        path = share / path
    return load_calibration_file(path, share / "config" / "config.yaml")


class ParkingBevView(ImageView):
    """Parking bird's eye view, an additional bird's eye view of camera_preprocessing.

    The topic is computed from the name of the view in camera_preprocessing
    (bev_view, e.g. "wide" -> /camera/image/bev_wide). With calibration_file in the
    config, the view uses the own calibration of the view (the same file as
    bev_view.<name>.calibration_file of camera_preprocessing), otherwise the
    calibration of the given transform.
    """

    def __init__(self, transform: CoordinateTransform, config: dict):
        """Initialize the ParkingBevView.

        Args:
            transform: Transformation of camera_preprocessing (calibration).
            config: Section parking_bev of config/model.yaml.
        """
        if config.get("calibration_file"):
            transform = CoordinateTransform(
                calib=load_view_calibration(config["calibration_file"])
            )
        super().__init__(transform, birds_eye=True)
        self.name = "parking_bev"
        self.calibration: Calibration = transform._calib
        self.birdseye = RegionBirdseye.from_config(transform, config)
        self.topic = bev_topic_name(config["bev_view"])
        self._raw_maps: tuple[np.ndarray, np.ndarray] | None = None
        self._raw_size: tuple[int, int] | None = None

    def prepare(self, image: np.ndarray) -> np.ndarray:
        """Check the size of the received parking bird's eye view.

        Raises:
            ValueError: If the image does not have the size of the configured region
                (wrong topic or region different from camera_preprocessing).
        """
        height, width = image.shape[:2]
        if (width, height) != self.birdseye.size:
            expected = f"{self.birdseye.size[0]}x{self.birdseye.size[1]}"
            raise ValueError(
                f"Image of {width}x{height} px, the section parking_bev of "
                f"config/model.yaml expects {expected} px. image_subscriber has to "
                f'be "" (computed: {self.topic}).'
            )
        return image

    def from_raw(self, raw: np.ndarray) -> np.ndarray:
        """Compute the view from the raw camera image like camera_preprocessing.

        One remap from the raw image (source "raw" of camera_preprocessing) and the
        same brightness scaling. For tools reading rosbags with the raw image.

        Args:
            raw: Raw grayscale camera image.

        Returns:
            The parking bird's eye view.
        """
        raw_size = (raw.shape[1], raw.shape[0])
        if self._raw_maps is None or raw_size != self._raw_size:
            distortion = self.calibration._calib_distortion
            self._raw_maps = self.birdseye.raw_maps(
                distortion["new_camera_matrix"],
                distortion["dist_coeffs"],
                tuple(int(v) for v in self.calibration.config["target_size"]),
                raw_size,
            )
            self._raw_size = raw_size
        view = RegionBirdseye.warp_raw(raw, self._raw_maps)
        return cv2.convertScaleAbs(view, alpha=brightness_factor(raw), beta=0)

    def from_undistorted(self, undistorted: np.ndarray) -> np.ndarray:
        """Compute the view from the undistorted image like camera_preprocessing.

        For tools reading rosbags with only the raw camera image.
        """
        return self.birdseye.warp(undistorted)

    def image_to_world(self, pixels: np.ndarray) -> np.ndarray | None:
        """Convert pixels of the view to the vehicle frame (mm)."""
        return self.birdseye.pixel_to_world(pixels)

    def world_to_image(self, points: np.ndarray) -> np.ndarray | None:
        """Convert points of the vehicle frame (mm) to pixels of the view."""
        return self.birdseye.world_to_pixel(points)


def create_view(
    name: str, transform: CoordinateTransform, model_config: dict
) -> ImageView:
    """Create the view with the given name.

    Args:
        name: "bev", "undistorted" or "parking_bev".
        transform: Transformation of camera_preprocessing (calibration).
        model_config: Content of config/model.yaml.

    Returns:
        The view.
    """
    if name == "parking_bev":
        return ParkingBevView(transform, model_config["parking_bev"])
    if name in VIEWS:
        return ImageView(transform, birds_eye=name == "bev")
    raise ValueError(f"Unknown view '{name}', expected one of {VIEWS}")

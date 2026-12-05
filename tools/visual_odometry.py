"""Visual odometry on the bird's eye view, replaces the pose_estimation offline.

The rosbags only contain the camera image, so the pose_estimation (IMU, velocity,
steering angle) is not available and the spots would be tracked in the vehicle frame,
whose rotation the tracker can not predict. In the bird's eye view the ground is a
metric plane, so the ego motion between two frames is the rigid transformation of
the ground features: ORB features are matched, converted to the vehicle frame (mm)
and the rotation and translation are estimated with RANSAC. Features on walls and
obstacles do not lie on the ground and are rejected as outliers.

Only for the offline evaluation (tools/run_pipeline_on_bag.py). On the vehicle the
parking node uses the pose of the pose_estimation (/pose_estimation/pose).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from parking.perception.geometry import Pose2D, fit_rigid_transform

if TYPE_CHECKING:
    from parking.perception.view import ImageView

MIN_INLIERS = 10  # Fewer RANSAC inliers: the motion is predicted
DECAY = 0.5  # Predicted motion: share of the last motion (vehicle slows down)
RANSAC_THRESHOLD = 15.0  # mm
MAX_STEP = 400.0  # mm per frame, larger motions are wrong matches
MAX_SCALE_ERROR = 0.1  # Estimated scale must be close to 1 (rigid motion)
RATIO_TEST = 0.8  # Lowe's ratio test of the matches
NEIGHBORS = 2  # Best and second best match for the ratio test


class VisualOdometry:
    """Integrates the ego motion of the bird's eye view to a pose in a fixed frame."""

    def __init__(
        self, view: ImageView, vehicle_outline: np.ndarray, num_features: int = 1500
    ):
        """Initialize the VisualOdometry.

        Args:
            view: View of the bird's eye view images (px <-> vehicle frame mm).
            vehicle_outline: Outline of the own vehicle in the vehicle frame (mm),
                it moves with the camera and is masked out.
            num_features: Maximum number of ORB features per image.
        """
        self.view = view
        self.vehicle_outline = vehicle_outline
        self.orb = cv2.ORB_create(num_features, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        self.pose = Pose2D()  # Vehicle in the frame of the first image
        self.step = Pose2D()  # Last motion of the vehicle (in its previous frame)
        self.inliers = 0  # RANSAC inliers of the last frame (0: motion predicted)
        self._previous: tuple[np.ndarray, np.ndarray] | None = None

    def update(self, image: np.ndarray) -> Pose2D:
        """Estimate the motion since the last image and return the new pose.

        Args:
            image: Grayscale bird's eye view.

        Returns:
            Pose of the vehicle in the frame of the first image.
        """
        points, descriptors = self._features(image)
        step = self._estimate_step(points, descriptors)
        if step is None:
            # The matching fails mostly while slowing down in front of a wall
            self.inliers = 0
            step = Pose2D(
                DECAY * self.step.x, DECAY * self.step.y, DECAY * self.step.yaw
            )
        self.step = step
        self.pose = self.pose.compose(step)
        self._previous = (points, descriptors)
        return self.pose

    def _features(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Detect the ORB features and convert them to the vehicle frame."""
        mask = (image > 0).astype(np.uint8)  # Black: outside of the camera view
        mask = cv2.erode(mask, np.ones((15, 15), np.uint8))
        outline = self.view.world_to_image(self.vehicle_outline)
        if outline is not None:
            vehicle = np.zeros_like(mask)
            cv2.fillPoly(vehicle, [outline.round().astype(np.int32)], 1)
            vehicle = cv2.dilate(vehicle, np.ones((41, 41), np.uint8))
            mask[vehicle > 0] = 0
        keypoints, descriptors = self.orb.detectAndCompute(
            self.clahe.apply(image), mask
        )
        if descriptors is None or not keypoints:
            return np.empty((0, 2)), np.empty((0, 32), np.uint8)
        pixels = np.array([kp.pt for kp in keypoints])
        points = self.view.image_to_world(pixels)
        if points is None:
            return np.empty((0, 2)), np.empty((0, 32), np.uint8)
        return points, descriptors

    def _estimate_step(
        self, points: np.ndarray, descriptors: np.ndarray
    ) -> Pose2D | None:
        """Estimate the vehicle motion from the previous to the current image."""
        if self._previous is None:
            return Pose2D()
        previous_points, previous_descriptors = self._previous
        if len(points) < MIN_INLIERS or len(previous_points) < MIN_INLIERS:
            return None

        pairs = self.matcher.knnMatch(previous_descriptors, descriptors, k=NEIGHBORS)
        matches = [
            m[0]
            for m in pairs
            if len(m) == NEIGHBORS and m[0].distance < RATIO_TEST * m[1].distance
        ]
        if len(matches) < MIN_INLIERS:
            return None
        source = previous_points[[m.queryIdx for m in matches]]
        target = points[[m.trainIdx for m in matches]]

        # Ground points: previous vehicle frame -> current vehicle frame
        affine, inliers = cv2.estimateAffinePartial2D(
            source,
            target,
            method=cv2.RANSAC,
            ransacReprojThreshold=RANSAC_THRESHOLD,
            maxIters=3000,
            confidence=0.995,
        )
        if (
            affine is None
            or int(inliers.sum()) < MIN_INLIERS
            or abs(float(np.hypot(affine[0, 0], affine[1, 0])) - 1) > MAX_SCALE_ERROR
        ):
            return None
        inliers = inliers.ravel().astype(bool)
        points_motion = fit_rigid_transform(source[inliers], target[inliers])
        if np.hypot(points_motion.x, points_motion.y) > MAX_STEP:
            return None
        self.inliers = int(inliers.sum())
        # The ground moves inversely to the vehicle
        return points_motion.inverse()

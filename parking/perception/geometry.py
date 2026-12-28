"""2D poses and the fit of a rectangle with known size to detected corners.

The rectangle fit is a least squares registration of the nominal parking spot
(template) onto the four detected corners with 3 degrees of freedom (x, y, yaw), i.e.
the 2D case of the Kabsch/Umeyama algorithm. The network then only has to provide the
position of the parking spot, the shape is known from the track.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np


def normalize_angle(angle: float) -> float:
    """Normalize an angle to [-pi, pi).

    Args:
        angle: Angle in rad.

    Returns:
        Normalized angle in rad.
    """
    return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass(frozen=True)
class Pose2D:
    """Position (mm) and orientation (rad) of a frame in its parent frame."""

    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0

    @property
    def position(self) -> np.ndarray:
        """Return the position as array with shape (2,)."""
        return np.array([self.x, self.y])

    @property
    def heading(self) -> np.ndarray:
        """Return the unit vector of the orientation with shape (2,)."""
        return np.array([math.cos(self.yaw), math.sin(self.yaw)])

    def rotation(self) -> np.ndarray:
        """Return the rotation matrix with shape (2, 2)."""
        cos, sin = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([[cos, -sin], [sin, cos]])

    def to_parent(self, points: np.ndarray) -> np.ndarray:
        """Transform points from this frame into the parent frame.

        Args:
            points: Points with shape (N, 2).

        Returns:
            Points in the parent frame with shape (N, 2).
        """
        return np.asarray(points, dtype=float) @ self.rotation().T + self.position

    def to_local(self, points: np.ndarray) -> np.ndarray:
        """Transform points from the parent frame into this frame.

        Args:
            points: Points with shape (N, 2).

        Returns:
            Points in this frame with shape (N, 2).
        """
        return (np.asarray(points, dtype=float) - self.position) @ self.rotation()

    def compose(self, other: Pose2D) -> Pose2D:
        """Return the pose `other` (given in this frame) in the parent frame."""
        x, y = self.to_parent(other.position[None])[0]
        return Pose2D(x, y, normalize_angle(self.yaw + other.yaw))

    def inverse(self) -> Pose2D:
        """Return the pose of the parent frame in this frame."""
        x, y = self.to_local(np.zeros((1, 2)))[0]
        return Pose2D(x, y, normalize_angle(-self.yaw))


@dataclass(frozen=True)
class RectangleFit:
    """Result of the rectangle fit.

    The yaw is the direction of the long side (local x axis) and is ambiguous by
    180 deg, it is normalized to [-90, 90) deg.
    """

    pose: Pose2D  # Center and orientation of the rectangle
    length: float  # Nominal length (long side) in mm
    width: float  # Nominal width (short side) in mm
    residual: float  # RMS distance between the fitted and the detected corners in mm
    measured_length: float  # Length of the detected corners along the long side
    measured_width: float  # Width of the detected corners along the short side

    def corners(self, *, measured: bool = False) -> np.ndarray:
        """Return the corners of the rectangle in the parent frame.

        Args:
            measured: Use the measured instead of the nominal size.

        Returns:
            Corners with shape (4, 2), counterclockwise.
        """
        if measured:
            return self.pose.to_parent(
                rectangle_template(self.measured_length, self.measured_width)
            )
        return self.pose.to_parent(rectangle_template(self.length, self.width))


def rectangle_template(length: float, width: float) -> np.ndarray:
    """Return the corners of a rectangle centered at the origin.

    Args:
        length: Size along the x axis.
        width: Size along the y axis.

    Returns:
        Corners with shape (4, 2), counterclockwise starting at front-left.
    """
    half_length, half_width = length / 2, width / 2
    return np.array(
        [
            [half_length, half_width],
            [-half_length, half_width],
            [-half_length, -half_width],
            [half_length, -half_width],
        ]
    )


def fit_rectangle(
    corners: np.ndarray,
    length: float,
    width: float,
    visible: np.ndarray | None = None,
    refine_iterations: int = 0,
) -> RectangleFit:
    """Fit a rectangle with known size to four detected corners (least squares).

    The order of the detected corners is unknown in relation to the rectangle (the
    detector sorts them in the image and the transformation into the vehicle frame
    mirrors the order). Therefore all 8 assignments (4 start corners, 2 directions)
    are fitted and the one with the smallest residual is used.

    For a fixed assignment, the optimal translation is the difference of the
    weighted centroids and the optimal rotation follows in closed form from the
    weighted cross covariance (Kabsch 1976, Umeyama 1991). Three visible corners
    already determine the rectangle. Corners that are not visible (cut off at the
    image border, the detector guesses them) therefore get a low weight, and with
    three visible corners the size is measured from the two visible edges.

    Args:
        corners: Detected corners with shape (4, 2) in mm, order along the outline.
        length: Nominal length (long side) in mm.
        width: Nominal width (short side) in mm.
        visible: Shape (4,), corners that are not visible get a low weight
            (default: all visible).
        refine_iterations: Number of refits with the measured instead of the
            nominal size, if all corners are visible. With refinement the residual
            only measures how rectangular the corners are, the size is checked
            separately.

    Returns:
        The best fit (length and width stay the nominal size). The residual only
        considers the visible corners.
    """
    corners = np.asarray(corners, dtype=float)
    visible = np.ones(len(corners), bool) if visible is None else np.asarray(visible)

    fit = _fit_rectangle(corners, length, width, visible)
    if visible.sum() == len(corners) - 1:
        # Size from the two edges at the corner opposite to the hidden one
        hidden = int(np.flatnonzero(~visible)[0])
        middle = corners[(hidden + 2) % 4]
        edges = [
            float(np.linalg.norm(corners[(hidden + offset) % 4] - middle))
            for offset in (1, 3)
        ]
        refined = _fit_rectangle(corners, max(edges), min(edges), visible)
        return replace(
            refined,
            length=length,
            width=width,
            measured_length=max(edges),
            measured_width=min(edges),
        )
    if not visible.all():
        # The guessed corners are no measurement of the size
        return replace(fit, measured_length=length, measured_width=width)
    for _ in range(refine_iterations):
        # The long side always stays the local x axis
        refined = _fit_rectangle(
            corners,
            max(fit.measured_length, fit.measured_width),
            min(fit.measured_length, fit.measured_width),
            visible,
        )
        fit = replace(refined, length=length, width=width)
    return fit


def rectangle_from_edge(
    first: np.ndarray, second: np.ndarray, depth: float, toward: np.ndarray
) -> RectangleFit:
    """Construct a rectangle from one known edge and the known depth.

    Used for perpendicular parking spots with only two neighboring corners visible,
    while the other corners lie outside of the image: the spot extends by its
    nominal depth from the visible edge to the side of the other corners.

    Args:
        first: First corner of the edge in mm with shape (2,).
        second: Second corner of the edge in mm with shape (2,).
        depth: Depth of the rectangle perpendicular to the edge in mm.
        toward: Point on the side the rectangle extends to (e.g. the mean of the
            corners the detector guessed outside of the image).

    Returns:
        The rectangle; its long side (local x axis) is the depth, the measured width
        is the length of the edge, the residual is 0 (no redundancy).
    """
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    edge = second - first
    normal = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
    middle = (first + second) / 2
    if np.dot(normal, np.asarray(toward, dtype=float) - middle) < 0:
        normal = -normal
    center = middle + normal * depth / 2
    yaw = normalize_angle(2 * math.atan2(normal[1], normal[0])) / 2
    width = float(np.linalg.norm(edge))
    return RectangleFit(
        pose=Pose2D(float(center[0]), float(center[1]), yaw),
        length=depth,
        width=width,
        residual=0.0,
        measured_length=depth,
        measured_width=width,
    )


def fit_rigid_transform(
    source: np.ndarray, target: np.ndarray, weights: np.ndarray | None = None
) -> Pose2D:
    """Find the rotation and translation that maps source onto target (least squares).

    2D case of the Kabsch/Umeyama algorithm: The optimal translation maps the
    weighted centroids onto each other, the optimal rotation is the angle of the
    weighted sums of the cross and dot products of the centered points.

    Args:
        source: Points with shape (N, 2).
        target: Corresponding points with shape (N, 2).
        weights: Weights of the points with shape (N,) (default: equal).

    Returns:
        The transformation as pose, target = pose.to_parent(source).
    """
    weights = np.ones(len(source)) if weights is None else np.asarray(weights)
    weights = weights / weights.sum()
    source_center = weights @ source
    target_center = weights @ target
    source_centered = source - source_center
    target_centered = target - target_center
    cross = weights @ (
        source_centered[:, 0] * target_centered[:, 1]
        - source_centered[:, 1] * target_centered[:, 0]
    )
    dot = weights @ np.sum(source_centered * target_centered, axis=1)
    rotation = Pose2D(yaw=math.atan2(float(cross), float(dot)))
    x, y = target_center - rotation.rotation() @ source_center
    return Pose2D(float(x), float(y), rotation.yaw)


# Weight of a corner that is not visible in the rectangle fit
HIDDEN_CORNER_WEIGHT = 0.01
# With fewer visible corners, the guessed corners select the corner assignment
MIN_CORNERS_FOR_ASSIGNMENT = 3
# The 8 assignments of the detected corners to the template corners (2 directions,
# 4 start corners), in the order of the former loop: index of the detected corner
# of every template corner
ASSIGNMENTS = np.array(
    [
        np.roll(np.arange(4)[::direction], -shift)
        for direction in (1, -1)
        for shift in range(4)
    ]
)


def _fit_rigid_batch(
    source: np.ndarray, targets: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """fit_rigid_transform for a batch of targets of the same source points.

    Args:
        source: Points with shape (N, 2).
        targets: Corresponding points with shape (B, N, 2).
        weights: Weights with shape (B, N).

    Returns:
        Yaw (B,), translation (B, 2) and the transformed source points (B, N, 2).
    """
    weights = weights / weights.sum(axis=1, keepdims=True)
    source_center = weights @ source  # (B, 2)
    target_center = np.sum(weights[..., None] * targets, axis=1)
    source_centered = source[None] - source_center[:, None]
    target_centered = targets - target_center[:, None]
    cross = np.sum(
        weights
        * (
            source_centered[..., 0] * target_centered[..., 1]
            - source_centered[..., 1] * target_centered[..., 0]
        ),
        axis=1,
    )
    dot = np.sum(weights * np.sum(source_centered * target_centered, axis=2), axis=1)
    yaw = np.arctan2(cross, dot)
    cos, sin = np.cos(yaw), np.sin(yaw)
    # Rotation R = [[cos, -sin], [sin, cos]] written out (tiny arrays: fewer calls)
    translation = target_center - np.stack(
        [
            cos * source_center[:, 0] - sin * source_center[:, 1],
            sin * source_center[:, 0] + cos * source_center[:, 1],
        ],
        axis=1,
    )
    cos, sin = cos[:, None], sin[:, None]
    fitted = np.stack(
        [
            cos * source[:, 0] - sin * source[:, 1] + translation[:, :1],
            sin * source[:, 0] + cos * source[:, 1] + translation[:, 1:],
        ],
        axis=2,
    )
    return yaw, translation, fitted


def _fit_rectangle(
    corners: np.ndarray, length: float, width: float, visible: np.ndarray
) -> RectangleFit:
    """Fit a rectangle with a fixed size, see fit_rectangle."""
    template = rectangle_template(length, width)
    weights = np.where(visible, 1.0, HIDDEN_CORNER_WEIGHT)
    # The residual only considers the visible corners
    residual_weights = visible / visible.sum()
    # Two visible corners fit any side of the template, the assignment would only
    # depend on the length of the visible edge (e.g. a short side enlarged by the
    # bird's eye view fits the long side better and the rectangle turns by 90 deg
    # into the road). Then the corners guessed by the detector decide which side it
    # is and to which side the rectangle extends: the assignment is selected by the
    # residual of all corners.
    select_by_all = int(visible.sum()) < MIN_CORNERS_FOR_ASSIGNMENT

    # All 8 assignments at once: detected corner of every template corner
    targets = corners[ASSIGNMENTS]  # (8, 4, 2)
    yaw, translation, fitted = _fit_rigid_batch(template, targets, weights[ASSIGNMENTS])
    errors = np.sum((fitted - targets) ** 2, axis=2)  # (8, 4)
    residuals = np.sqrt(np.sum(residual_weights[ASSIGNMENTS] * errors, axis=1))
    selection = residuals
    if select_by_all:
        _, _, all_fitted = _fit_rigid_batch(
            template, targets, np.ones(ASSIGNMENTS.shape)
        )
        selection = np.sqrt(np.mean(np.sum((all_fitted - targets) ** 2, axis=2), 1))
    best = int(np.argmin(selection))  # First minimum, like the former loop
    residual = float(residuals[best])
    target = targets[best]
    # The rectangle is symmetric, use the yaw in [-90, 90) deg
    pose = Pose2D(
        float(translation[best, 0]),
        float(translation[best, 1]),
        normalize_angle(2 * float(yaw[best])) / 2,
    )
    local = pose.to_local(target)
    return RectangleFit(
        pose=pose,
        length=length,
        width=width,
        residual=residual,
        measured_length=2 * float(np.mean(np.abs(local[:, 0]))),
        measured_width=2 * float(np.mean(np.abs(local[:, 1]))),
    )


def points_in_convex_polygon(
    points: np.ndarray, polygon: np.ndarray, margin: float = 0.0
) -> bool:
    """Check whether all points lie inside a convex polygon.

    Args:
        points: Points with shape (N, 2).
        polygon: Corners of the convex polygon with shape (M, 2), counterclockwise.
        margin: Minimum distance of the points to the edges.

    Returns:
        True if all points are inside with at least the given margin.
    """
    return bool(min_distance_to_edges(points, polygon) >= margin)


def min_distance_to_edges(points: np.ndarray, polygon: np.ndarray) -> float:
    """Return the minimum signed distance of the points to the edges of a polygon.

    Args:
        points: Points with shape (N, 2).
        polygon: Corners of the convex polygon with shape (M, 2), counterclockwise.

    Returns:
        Minimum distance in mm, positive inside and negative outside of the polygon.
    """
    edges = np.roll(polygon, -1, axis=0) - polygon
    # Inward normals of a counterclockwise polygon
    normals = np.stack([-edges[:, 1], edges[:, 0]], axis=1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    distances = np.einsum("nmk,mk->nm", points[:, None, :] - polygon[None], normals)
    return float(distances.min())

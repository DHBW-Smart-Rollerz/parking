"""Tracking of the parking spots with Kalman filters (KalmanSpotTracker).

Adapts the concept of the tracking package (object_tracking_node: Kalman filter,
Mahalanobis gating, Hungarian assignment, distance dependent measurement noise) to
the static parking spots. The parameter names match config/tracking_params.yaml of
the tracking package, so the spot tracker can be moved there later.

Per track:

- State: center (x, y) with a 2x2 covariance, direction of the long side (yaw) and
  the size (length, width), each with a variance. The parts are filtered separately,
  their errors are hardly correlated.
- Motion model: static. In the global frame of the pose_estimation the spots do not
  move, only the uncertainty grows with q_* (drift of the pose). In the moving
  vehicle frame (no pose) all spots move with the same estimated motion: a
  translation and, with predict_rotation, a rotation about the origin of the vehicle
  frame, estimated from the yaw change of the assigned spots (measured to about
  1 deg, more stable than a rotation from a few spot centers).
- Measurement: pose and size of the rectangle fit. The noise grows with the distance
  to the camera (like the tracking package), the residual of the fit and with fewer
  visible corners. The yaw is ambiguous by 180 deg, its innovation is wrapped to
  [-90, 90) deg.
- Association: Hungarian algorithm on the Mahalanobis distance of (x, y, yaw), per
  kind (perpendicular/parallel). Not per status: free/occupied/blocked changes from
  frame to frame and votes for the status of the track instead.
- Status: probability of free/occupied/blocked from the score weighted detections
  with exponential forgetting.
- Duplicates: two tracks of the same kind are merged if their centers are closer
  than duplicate_distance or their rectangles overlap by more than
  duplicate_overlap of the smaller one. The second case mostly is a spot first
  seen cut off and later completely: the merged track takes the new geometry.
- Lifecycle: a track is confirmed after min_hits detections (min_valid_hits with a
  reliable geometry). Missed detections only count while the spot lies completely in
  the field of view. A hidden spot (e.g. next to the vehicle during the maneuver) is
  kept for max_hidden_time seconds or until it is farther than max_x/max_y from the
  vehicle.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from itertools import count
from typing import TYPE_CHECKING

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from parking.perception.geometry import Pose2D, rectangle_template

if TYPE_CHECKING:
    from collections.abc import Callable

    from parking.perception.tracker import Measurement

# Cost of a pair outside of the gate (never assigned)
NOT_ASSIGNABLE = 1e9
# Time step limits in s (e.g. paused rosbag, first frame)
MIN_DT, MAX_DT = 1e-3, 5.0
# Measurement noise factors for unreliable measurements
INVALID_NOISE = 3.0  # Cut off, not rectangular or wrong size (only associated)
EDGE_FIT_NOISE = 2.0  # Perpendicular spot constructed from its two corners
THREE_CORNER_SIZE_NOISE = 2.0  # Size from two edges at one corner
FULL_CORNERS = 4
# Fraction of r_pos that remains at the camera (floor of the distance scaling, like
# compute_r_at_distance of the tracking package)
MIN_NOISE_FRACTION = 0.1


def inverse_2x2(matrix: np.ndarray) -> np.ndarray:
    """Return the inverse of a 2x2 matrix in closed form.

    np.linalg.inv/solve call LAPACK, which can wait for the threads of OpenBLAS: with
    a busy CPU single calls took up to 10 ms instead of 20 us.

    Args:
        matrix: Invertible matrix with shape (2, 2) (here: covariances).

    Returns:
        The inverse with shape (2, 2).
    """
    (a, b), (c, d) = matrix
    return np.array([[d, -b], [-c, a]]) / (a * d - b * c)


def half_turn(angle: float) -> float:
    """Wrap an angle to [-pi/2, pi/2) (rectangles are symmetric by 180 deg).

    Args:
        angle: Angle in rad.

    Returns:
        Wrapped angle in rad.
    """
    return (angle + math.pi / 2) % math.pi - math.pi / 2


@dataclass
class KalmanTrack:
    """A parking spot tracked with Kalman filters (in the frame of the tracker)."""

    id: int
    kind: str
    position: np.ndarray  # Center (x, y) in mm
    position_cov: np.ndarray  # Covariance of the center (2, 2) in mm^2
    yaw: float  # Direction of the long side in rad, in [-pi/2, pi/2)
    yaw_var: float  # rad^2
    length: float  # Long side in mm
    length_var: float  # mm^2
    width: float  # Short side in mm
    width_var: float  # mm^2
    status_weights: dict[str, float]
    hits: int = 1  # Associated detections
    valid_hits: int = 1  # Thereof with a reliable geometry
    misses: int = 0  # Frames without detection while the spot was in view
    age: int = 0  # Frames since the creation
    time_since_update: float = 0.0  # Seconds since the last detection
    hidden: bool = False  # Not completely in the field of view in the last frame
    scores: deque[float] = field(default_factory=lambda: deque(maxlen=10))

    @property
    def pose(self) -> Pose2D:
        """Return the center and direction of the long side."""
        return Pose2D(float(self.position[0]), float(self.position[1]), self.yaw)

    @property
    def status(self) -> str:
        """Return the most probable status (free, occupied or blocked)."""
        return max(self.status_weights, key=self.status_weights.__getitem__)

    @property
    def status_probability(self) -> float:
        """Return the probability of the current status."""
        total = sum(self.status_weights.values())
        return self.status_weights[self.status] / total if total > 0 else 0.0

    @property
    def score(self) -> float:
        """Return the mean score of the last detections."""
        return float(np.mean(self.scores)) if self.scores else 0.0

    @property
    def position_uncertainty(self) -> float:
        """Return the mean standard deviation of the center in mm."""
        return float(np.mean(np.sqrt(np.diag(self.position_cov))))

    def corners(self) -> np.ndarray:
        """Return the corners of the spot in the frame of the tracker (4, 2)."""
        return self.pose.to_parent(rectangle_template(self.length, self.width))


@dataclass(frozen=True)
class MeasurementNoise:
    """Measurement noise of one detection (standard deviations)."""

    position: float  # mm
    yaw: float  # rad
    size: float  # mm


class KalmanSpotTracker:
    """Tracks parking spots with Kalman filters and Hungarian assignment."""

    def __init__(
        self,
        *,
        dt: float = 0.1,
        max_age: int = 10,
        min_hits: int = 3,
        min_valid_hits: int = 2,
        max_distance: float = 3.4,
        max_x: float = 3000.0,
        max_y: float = 2000.0,
        max_hidden_time: float = 15.0,
        q_pos: float = 20.0,
        q_yaw: float = 2.0,
        q_size: float = 5.0,
        q_motion: float = 0.3,
        r_pos: float = 40.0,
        r_dist_ref: float = 1000.0,
        r_yaw: float = 5.0,
        r_size: float = 30.0,
        sigma_pos_init: float = 100.0,
        sigma_yaw_init: float = 10.0,
        sigma_size_init: float = 60.0,
        status_forgetting: float = 0.85,
        min_status_probability: float = 0.6,
        duplicate_distance: float = 150.0,
        duplicate_overlap: float = 0.0,
        predict_motion: bool = True,
        predict_rotation: bool = False,
        motion_smoothing: float = 0.4,
    ):
        """Initialize the KalmanSpotTracker.

        Angles in deg, lengths in mm, times in s (see config/planning.yaml).

        Args:
            dt: Time step if no time stamp is given (first frame, tests).
            max_age: Frames without detection while in view until deletion.
            min_hits: Detections until a track is confirmed.
            min_valid_hits: Thereof with a reliable geometry.
            max_distance: Gate of the Mahalanobis distance of (x, y, yaw), 3.37: chi^2
                99 % with 3 degrees of freedom.
            max_x: Tracks farther from the vehicle in x are deleted.
            max_y: Tracks farther from the vehicle in y are deleted.
            max_hidden_time: Tracks out of view longer than this are deleted.
            q_pos: Process noise of the center per sqrt(s) (drift of the pose).
            q_yaw: Process noise of the yaw per sqrt(s).
            q_size: Process noise of length and width per sqrt(s).
            q_motion: Uncertainty of the common motion relative to its length (only
                in the vehicle frame).
            r_pos: Measurement noise of the center at the distance r_dist_ref, scales
                linearly with the distance (at least 10 %).
            r_dist_ref: Reference distance of r_pos.
            r_yaw: Measurement noise of the yaw.
            r_size: Measurement noise of length and width (all corners visible).
            sigma_pos_init: Initial uncertainty of the center.
            sigma_yaw_init: Initial uncertainty of the yaw.
            sigma_size_init: Initial uncertainty of length and width.
            status_forgetting: Weight of the old status votes per detection (0, 1].
            min_status_probability: Minimum probability of the status "free" for a
                target (used by the planner).
            duplicate_distance: Tracks of the same kind closer than this are merged
                (0: off).
            duplicate_overlap: Tracks of the same kind whose rectangles overlap by
                more than this share of the smaller one are merged (0: off).
            predict_motion: Predict the common motion of all spots in the vehicle
                frame (no pose).
            predict_rotation: Also predict the rotation of the vehicle frame from the
                yaw change of the assigned spots (only with predict_motion).
            motion_smoothing: Weight of a new motion estimate (0, 1].
        """
        self.dt = dt
        self.max_age = max_age
        self.min_hits = min_hits
        self.min_valid_hits = min_valid_hits
        self.max_distance = max_distance
        self.max_x = max_x
        self.max_y = max_y
        self.max_hidden_time = max_hidden_time
        self.q_pos = q_pos
        self.q_yaw = math.radians(q_yaw)
        self.q_size = q_size
        self.q_motion = q_motion
        self.r_pos = r_pos
        self.r_dist_ref = r_dist_ref
        self.r_yaw = math.radians(r_yaw)
        self.r_size = r_size
        self.sigma_pos_init = sigma_pos_init
        self.sigma_yaw_init = math.radians(sigma_yaw_init)
        self.sigma_size_init = sigma_size_init
        self.status_forgetting = status_forgetting
        self.min_status_probability = min_status_probability
        self.duplicate_distance = duplicate_distance
        self.duplicate_overlap = duplicate_overlap
        self.predict_motion = predict_motion
        self.predict_rotation = predict_rotation
        self.motion_smoothing = motion_smoothing

        self.tracks: list[KalmanTrack] = []
        self.motion = np.zeros(2)  # Common motion of all spots per frame
        self.rotation = 0.0  # Common rotation of all spots per frame (rad)
        self._ids = count()

    def reset(self) -> None:
        """Delete all tracks."""
        self.tracks = []
        self.motion = np.zeros(2)
        self.rotation = 0.0

    def confirmed(self, track: KalmanTrack) -> bool:
        """Return whether the track was detected often enough."""
        return track.hits >= self.min_hits and track.valid_hits >= self.min_valid_hits

    def update(
        self,
        measurements: list[Measurement],
        *,
        dt: float | None = None,
        vehicle: Pose2D | None = None,
        field_of_view: Callable[[np.ndarray], np.ndarray] | None = None,
        moving_frame: bool = False,
    ) -> list[KalmanTrack]:
        """Update the tracks with the measurements of a new frame.

        Args:
            measurements: Detected parking spots in the frame of the tracker.
            dt: Time since the last frame in s, None: the parameter dt.
            vehicle: Pose of the vehicle in the frame of the tracker (deletion of far
                away tracks), None: the origin.
            field_of_view: Returns for points (N, 2) in the frame of the tracker
                whether they lie in the camera image, None: everything is visible.
            moving_frame: The tracker frame moves with the vehicle (no pose).

        Returns:
            All current tracks.
        """
        dt = self.dt if dt is None else min(max(dt, MIN_DT), MAX_DT)
        previous = {
            track.id: (track.position.copy(), track.yaw) for track in self.tracks
        }
        self._predict(dt, moving_frame=moving_frame)
        self._update_visibility(field_of_view)

        noise = [self._noise(m) for m in measurements]
        assignment = self._associate(measurements, noise)
        moved = []  # (previous pose of the track, its measurement)
        for i, j in assignment:
            track, measurement = self.tracks[j], measurements[i]
            if measurement.valid and track.id in previous:
                moved.append((*previous[track.id], measurement))
            self._update_track(track, measurement, noise[i])

        if moving_frame and self.predict_motion:
            self._update_motion(moved)

        assigned_tracks = {j for _, j in assignment}
        for j, track in enumerate(self.tracks):
            if j not in assigned_tracks and not track.hidden:
                track.misses += 1
        self._delete_tracks(vehicle or Pose2D())

        # A measurement with unreliable geometry only votes for an existing track, as
        # a new track its possibly wrong pose could take over the real spot
        assigned_measurements = {i for i, _ in assignment}
        for i, measurement in enumerate(measurements):
            if i not in assigned_measurements and measurement.valid:
                self.tracks.append(self._new_track(measurement, noise[i]))

        if self.duplicate_distance > 0 or self.duplicate_overlap > 0:
            self._merge_duplicates()
        return self.tracks

    # ---------------------------------------------------------------------------
    # Steps of the update
    # ---------------------------------------------------------------------------

    def _predict(self, dt: float, *, moving_frame: bool) -> None:
        """Predict all tracks by dt (static model, the uncertainty grows)."""
        moving = moving_frame and self.predict_motion
        motion = self.motion if moving else np.zeros(2)
        turn = self.rotation if moving else 0.0
        rotation = rotation_matrix(turn)
        motion_var = (self.q_motion * float(np.linalg.norm(motion))) ** 2
        turn_var = (self.q_motion * turn) ** 2  # rad^2
        for track in self.tracks:
            track.position = rotation @ track.position + motion
            # The uncertainty of the rotation moves far spots more
            distance_sq = float(track.position @ track.position)
            track.position_cov = rotation @ track.position_cov @ rotation.T + np.eye(
                2
            ) * (self.q_pos**2 * dt + motion_var + turn_var * distance_sq)
            track.yaw = half_turn(track.yaw + turn)
            track.yaw_var += self.q_yaw**2 * dt + turn_var
            track.length_var += self.q_size**2 * dt
            track.width_var += self.q_size**2 * dt
            track.age += 1
            track.time_since_update += dt

    def _update_visibility(
        self, field_of_view: Callable[[np.ndarray], np.ndarray] | None
    ) -> None:
        """Mark the tracks that do not lie completely in the field of view."""
        for track in self.tracks:
            if field_of_view is None:
                track.hidden = False
                continue
            points = np.vstack([track.corners(), track.position])
            track.hidden = not bool(np.all(field_of_view(points)))

    def _noise(self, measurement: Measurement) -> MeasurementNoise:
        """Return the measurement noise of a detection.

        The noise of the center grows linearly with the distance to the camera (like
        the tracking package) and adds the residual of the rectangle fit.
        """
        position = self.r_pos * max(
            MIN_NOISE_FRACTION, measurement.distance / self.r_dist_ref
        )
        position = math.hypot(position, measurement.fit.residual)
        yaw = self.r_yaw
        size = self.r_size
        if measurement.visible_corners < FULL_CORNERS:
            size *= THREE_CORNER_SIZE_NOISE
        if measurement.edge_fit:
            position *= EDGE_FIT_NOISE
            yaw *= EDGE_FIT_NOISE
        if not measurement.valid:
            position *= INVALID_NOISE
            yaw *= INVALID_NOISE
        return MeasurementNoise(position=position, yaw=yaw, size=size)

    def _associate(
        self, measurements: list[Measurement], noise: list[MeasurementNoise]
    ) -> list[tuple[int, int]]:
        """Assign measurements to tracks (Hungarian algorithm per kind).

        Returns:
            Pairs (measurement index, track index).
        """
        pairs = []
        for kind in {m.kind for m in measurements}:
            rows = [i for i, m in enumerate(measurements) if m.kind == kind]
            cols = [j for j, t in enumerate(self.tracks) if t.kind == kind]
            if not rows or not cols:
                continue
            cost = np.array(
                [
                    [
                        self._distance(measurements[i], noise[i], self.tracks[j])
                        for j in cols
                    ]
                    for i in rows
                ]
            )
            for r, c in zip(*linear_sum_assignment(cost), strict=True):
                if cost[r, c] <= self.max_distance:
                    pairs.append((rows[r], cols[c]))
        return pairs

    def _distance(
        self, measurement: Measurement, noise: MeasurementNoise, track: KalmanTrack
    ) -> float:
        """Return the Mahalanobis distance of a measurement to a track.

        d^2 = y^T S^-1 y with the innovation y = (dx, dy, dyaw) and S = Sigma + R.
        Outside of the gate NOT_ASSIGNABLE.
        """
        pose = measurement.fit.pose
        innovation = pose.position - track.position
        s_position = track.position_cov + np.eye(2) * noise.position**2
        d_squared = float(innovation @ inverse_2x2(s_position) @ innovation)
        d_yaw = half_turn(pose.yaw - track.yaw)
        d_squared += d_yaw**2 / (track.yaw_var + noise.yaw**2)
        distance = math.sqrt(max(d_squared, 0.0))
        return distance if distance <= self.max_distance else NOT_ASSIGNABLE

    def _update_track(
        self, track: KalmanTrack, measurement: Measurement, noise: MeasurementNoise
    ) -> None:
        """Merge an assigned measurement into a track."""
        track.hits += 1
        track.misses = 0
        track.time_since_update = 0.0
        track.scores.append(measurement.score)
        self._vote(track, measurement)

        # Unreliable geometry (e.g. cut off) only counts for the status and keeps the
        # track alive, every track starts with a reliable pose
        if not measurement.valid:
            return
        track.valid_hits += 1
        fit = measurement.fit

        # Center: 2D Kalman update with H = I
        s = track.position_cov + np.eye(2) * noise.position**2
        gain = track.position_cov @ inverse_2x2(s)
        track.position = track.position + gain @ (fit.pose.position - track.position)
        track.position_cov = (np.eye(2) - gain) @ track.position_cov

        track.yaw, track.yaw_var = _scalar_update(
            track.yaw,
            track.yaw_var,
            track.yaw + half_turn(fit.pose.yaw - track.yaw),
            noise.yaw**2,
        )
        track.yaw = half_turn(track.yaw)
        # The two corner fit takes the depth from the nominal size, it measures only
        # the opening (width)
        if not measurement.edge_fit:
            track.length, track.length_var = _scalar_update(
                track.length, track.length_var, fit.measured_length, noise.size**2
            )
        track.width, track.width_var = _scalar_update(
            track.width, track.width_var, fit.measured_width, noise.size**2
        )

    def _vote(self, track: KalmanTrack, measurement: Measurement) -> None:
        """Add the status of a detection, weighted with its score."""
        for status in track.status_weights:
            track.status_weights[status] *= self.status_forgetting
        track.status_weights[measurement.status] = track.status_weights.get(
            measurement.status, 0.0
        ) + max(measurement.score, 1e-3)

    def _update_motion(
        self, moved: list[tuple[np.ndarray, float, Measurement]]
    ) -> None:
        """Estimate the common motion of the spots since the last frame.

        Rotation (predict_rotation): median of the yaw changes of the assigned spots
        with a full rectangle fit, the rotation from a few noisy spot centers was too
        unstable. Translation: median of the offsets after the rotation about the
        origin. Both robust against wrong assignments and smoothed.

        Args:
            moved: Previous center and yaw of each assigned track and its
                measurement (reliable geometry) in this frame.
        """
        alpha = self.motion_smoothing
        turn = 0.0
        if self.predict_rotation:
            turns = [
                half_turn(m.fit.pose.yaw - yaw) for _, yaw, m in moved if not m.edge_fit
            ]
            turn = float(np.median(turns)) if turns else 0.0
            self.rotation = (1 - alpha) * self.rotation + alpha * turn
        rotation = rotation_matrix(turn)
        offsets = [
            m.fit.pose.position - rotation @ position for position, _, m in moved
        ]
        offset = np.median(offsets, axis=0) if offsets else np.zeros(2)
        self.motion = (1 - alpha) * self.motion + alpha * offset

    def _delete_tracks(self, vehicle: Pose2D) -> None:
        """Delete lost, long hidden and far away tracks."""

        def keep(track: KalmanTrack) -> bool:
            if track.misses > self.max_age:
                return False
            if track.hidden and track.time_since_update > self.max_hidden_time:
                return False
            x, y = vehicle.to_local(track.position[None])[0]
            return abs(x) <= self.max_x and abs(y) <= self.max_y

        self.tracks = [track for track in self.tracks if keep(track)]

    def _new_track(
        self, measurement: Measurement, noise: MeasurementNoise
    ) -> KalmanTrack:
        """Create a track from an unassigned measurement with reliable geometry."""
        fit = measurement.fit
        sigma_pos = max(self.sigma_pos_init, noise.position)
        sigma_size = max(self.sigma_size_init, noise.size)
        track = KalmanTrack(
            id=next(self._ids),
            kind=measurement.kind,
            position=fit.pose.position.astype(float),
            position_cov=np.eye(2) * sigma_pos**2,
            yaw=half_turn(fit.pose.yaw),
            yaw_var=max(self.sigma_yaw_init, noise.yaw) ** 2,
            length=fit.measured_length,
            length_var=sigma_size**2,
            width=fit.measured_width,
            width_var=sigma_size**2,
            status_weights={measurement.status: max(measurement.score, 1e-3)},
        )
        track.scores.append(measurement.score)
        return track

    def _same_spot(self, a: KalmanTrack, b: KalmanTrack) -> str | None:
        """Return why two tracks of the same kind describe the same spot.

        Returns:
            "distance" (centers closer than duplicate_distance), "overlap"
            (rectangles overlap by more than duplicate_overlap of the smaller one)
            or None (different spots).
        """
        if (
            self.duplicate_distance > 0
            and np.linalg.norm(a.position - b.position) < self.duplicate_distance
        ):
            return "distance"
        if self.duplicate_overlap > 0 and overlap(a, b) > self.duplicate_overlap:
            return "overlap"
        return None

    def _merge_duplicates(self) -> None:
        """Merge two tracks of the same kind that describe the same spot.

        Track level non-maximum suppression like the tracking package: the track
        with more detections wins, then the one with the lower uncertainty.

        Duplicates by overlap mostly come from a spot first seen cut off (too short,
        center shifted) and later completely: the detection is out of the gate of
        the old track and starts a new one. The winner keeps its id and hits, takes
        the status votes of the other track and, if only the other one was measured
        in this frame with a larger rectangle, its geometry (otherwise the spot
        keeps the wrong size).
        """
        ranked = sorted(
            self.tracks, key=lambda t: (-t.hits, t.position_uncertainty, t.id)
        )
        kept: list[KalmanTrack] = []
        for track in ranked:
            for other in kept:
                if other.kind != track.kind:
                    continue
                reason = self._same_spot(other, track)
                if reason == "overlap":
                    _absorb(other, track)
                if reason is not None:
                    break
            else:
                kept.append(track)
        kept_ids = {track.id for track in kept}
        self.tracks = [track for track in self.tracks if track.id in kept_ids]


def _absorb(winner: KalmanTrack, other: KalmanTrack) -> None:
    """Merge the status votes and a more complete geometry of a duplicate.

    The geometry of the duplicate is taken if only it was measured in this frame and
    its rectangle is larger: a cut off view of a spot is always too small, a single
    worse measurement of an already complete spot is not taken.
    """
    for status, weight in other.status_weights.items():
        winner.status_weights[status] = winner.status_weights.get(status, 0.0) + weight
    if (
        other.time_since_update == 0.0
        and winner.time_since_update > 0.0
        and other.length * other.width > winner.length * winner.width
    ):
        winner.position = other.position.copy()
        winner.position_cov = other.position_cov.copy()
        winner.yaw, winner.yaw_var = other.yaw, other.yaw_var
        winner.length, winner.length_var = other.length, other.length_var
        winner.width, winner.width_var = other.width, other.width_var
        winner.time_since_update = 0.0
        winner.misses = 0
        winner.hidden = other.hidden


def rotation_matrix(angle: float) -> np.ndarray:
    """Return the 2D rotation matrix of an angle in rad."""
    cos, sin = math.cos(angle), math.sin(angle)
    return np.array([[cos, -sin], [sin, cos]])


def overlap(a: KalmanTrack, b: KalmanTrack) -> float:
    """Return the intersection of two track rectangles over the smaller area.

    Returns:
        Share in [0, 1], 0 without intersection.
    """
    reach = (max(a.length, a.width) + max(b.length, b.width)) / 2
    if np.linalg.norm(a.position - b.position) >= reach:
        return 0.0  # Too far apart to intersect
    smaller = min(a.length * a.width, b.length * b.width)
    if smaller <= 0:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(
        cv2.convexHull(a.corners().astype(np.float32)),
        cv2.convexHull(b.corners().astype(np.float32)),
    )
    return float(intersection) / smaller


def _scalar_update(
    mean: float, variance: float, measurement: float, noise_variance: float
) -> tuple[float, float]:
    """Kalman update of a scalar state measured directly.

    Args:
        mean: Predicted state.
        variance: Predicted variance.
        measurement: Measured value.
        noise_variance: Variance of the measurement.

    Returns:
        Updated state and variance.
    """
    gain = variance / (variance + noise_variance)
    return mean + gain * (measurement - mean), (1 - gain) * variance

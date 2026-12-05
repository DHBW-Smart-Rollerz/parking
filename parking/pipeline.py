"""Parking pipeline after the detection, independent of ROS.

ParkingSpot (vehicle frame)
  -> rectangle fit with the known geometry        (perception.geometry)
  -> tracking in the global or vehicle frame      (perception.tracker,
                                                   perception.kalman_tracker)
  -> checks: class, footprint, L_min              (planning.target)
  -> goal pose and path                           (planning.planner)
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import yaml

from parking.perception.geometry import Pose2D, fit_rectangle, rectangle_from_edge
from parking.perception.tracker import Measurement, create_tracker
from parking.planning.target import PERPENDICULAR, ParkingCandidate, ParkingPlanner
from parking.planning.vehicle import VehicleGeometry

if TYPE_CHECKING:
    from collections.abc import Callable

    from parking.perception.geometry import RectangleFit
    from parking.perception.parking_spot import ParkingSpot

# Reliable corners needed to construct a perpendicular spot from its opening
EDGE_CORNERS = 2

GLOBAL_FRAME = "global"
VEHICLE_FRAME = "vehicle"


@dataclass
class ParkingResult:
    """Result of one frame, everything in the vehicle frame."""

    measurements: list[Measurement] = field(default_factory=list)
    candidates: list[ParkingCandidate] = field(default_factory=list)
    target: ParkingCandidate | None = None
    frame: str = VEHICLE_FRAME  # Frame of the tracker


class ParkingPipeline:
    """Turns the detected parking spots into a target spot and a path."""

    def __init__(self, config: dict):
        """Initialize the ParkingPipeline.

        Args:
            config: Planning config (config/planning.yaml).
        """
        self.config = config
        self.classes: dict[str, dict] = config["classes"]
        self.vehicle = VehicleGeometry.from_config(config["vehicle"])
        self.tracker = create_tracker(config["tracker"])
        self.planner = ParkingPlanner(self.vehicle, self.tracker, config["planner"])
        self.frame: str | None = None
        self.last_stamp: float | None = None  # Time stamp of the last frame in s

    @classmethod
    def from_file(cls, path: str | Path) -> ParkingPipeline:
        """Create the pipeline from a planning config file."""
        with Path(path).open() as file:
            return cls(yaml.safe_load(file))

    def reset(self) -> None:
        """Delete all tracked parking spots."""
        self.tracker.reset()
        self.planner.target_id = None
        self.frame = None
        self.last_stamp = None

    def measure(self, spot: ParkingSpot) -> Measurement | None:
        """Fit the rectangle to a detected parking spot and check its geometry.

        Args:
            spot: Detected parking spot in the vehicle frame.

        Returns:
            The measurement in the vehicle frame, None for an unknown class.
        """
        if spot.label not in self.classes:
            return None
        kind = self.classes[spot.label]["kind"]
        geometry = self.config["spot_geometry"][kind]
        fit_config = self.config["rectangle_fit"]
        visible = np.ones(4, bool) if spot.visible is None else spot.visible
        fit = fit_rectangle(
            spot.corners,
            geometry["length"],
            geometry["width"],
            visible=visible,
            refine_iterations=fit_config["refine_iterations"],
        )

        reason = ""
        tolerance = fit_config["size_tolerance"]
        edge_fit = self._fit_opening(spot.corners, visible, kind, geometry, fit_config)
        if edge_fit is not None:
            # Perpendicular spot from its two corners at the road and the known depth
            fit = replace(edge_fit, length=geometry["length"], width=geometry["width"])
        elif visible.sum() < fit_config["min_visible_corners"]:
            reason = f"cut off ({visible.sum()} corners visible)"
        elif fit.residual > fit_config["max_residual"]:
            reason = f"not rectangular ({fit.residual:.0f} mm)"
        elif (
            not self._length_ok(fit.measured_length, geometry, tolerance)
            or abs(fit.measured_width / fit.width - 1) > tolerance
        ):
            reason = (
                f"wrong size ({fit.measured_length:.0f}x{fit.measured_width:.0f} mm)"
            )

        return Measurement(
            kind=kind,
            status=self.classes[spot.label]["status"],
            score=spot.score,
            fit=fit,
            valid=not reason,
            visible_corners=int(visible.sum()),
            reason=reason,
            distance=float(np.linalg.norm(fit.pose.position)),
            edge_fit=edge_fit is not None,
        )

    @staticmethod
    def _fit_opening(
        corners: np.ndarray,
        visible: np.ndarray,
        kind: str,
        geometry: dict,
        fit_config: dict,
    ) -> RectangleFit | None:
        """Construct a perpendicular spot from its two visible corners.

        The outer corners of the perpendicular spots on the left often lie outside of
        the bird's eye view. If exactly two neighboring corners are reliable, they are
        one short side of the spot and the long sides lead to the side of the two
        corners guessed by the detector. Their position is unreliable, but their side
        is: usually the visible edge is the opening at the road and the spot lies
        away from the vehicle, but when the vehicle stands in a spot, the neighboring
        spots only show their back corners at the wall, and the spot lies behind
        them (towards the vehicle). The spot is completed to the side of the guessed
        corners.

        The depth is the nominal depth, scaled with the ratio of the measured to the
        nominal opening (depth_from_opening). So the rectangle keeps the aspect ratio
        of the regulations in the bird's eye view, which currently enlarges the side
        regions (calibration). With a correct calibration the opening is the nominal
        width and the depth the nominal depth.

        Returns:
            The rectangle, or None if the case does not apply.
        """
        if kind != PERPENDICULAR or not fit_config.get("two_corner_fit", False):
            return None
        indices = np.flatnonzero(visible)
        if len(indices) != EDGE_CORNERS or (indices[1] - indices[0]) % 2 == 0:
            return None  # not exactly two corners, or diagonal ones
        first, second = corners[indices[0]], corners[indices[1]]
        ratio = float(np.linalg.norm(second - first)) / geometry["width"]
        low, high = fit_config.get("opening_range", (0.7, 2.0))
        if not low <= ratio <= high:
            return None  # implausible opening, e.g. a wrong detection
        # Side of the spot: the guessed corners must lie clearly beside the edge
        guessed = corners[~visible].mean(axis=0)
        edge = second - first
        normal = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
        offset = abs(float(np.dot(normal, guessed - (first + second) / 2)))
        if offset < fit_config.get("min_guessed_offset", 0.5) * geometry["width"]:
            return None  # the side of the spot is unknown
        depth = geometry["length"]
        if fit_config.get("depth_from_opening", True):
            depth *= ratio
        return rectangle_from_edge(first, second, depth, guessed)

    @staticmethod
    def _length_ok(length: float, geometry: dict, tolerance: float) -> bool:
        """Check the measured length against the spot geometry of the config.

        Spots with a variable length (parallel spots) only need the minimum length,
        the others must have the nominal length within the tolerance.
        """
        if geometry.get("variable_length", False):
            return length >= geometry["min_length"]
        return abs(length / geometry["length"] - 1) <= tolerance

    def update(
        self,
        spots: list[ParkingSpot],
        vehicle_pose: Pose2D | None = None,
        *,
        stamp: float | None = None,
        field_of_view: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> ParkingResult:
        """Process the detected parking spots of a new frame.

        Args:
            spots: Detected parking spots in the vehicle frame.
            vehicle_pose: Pose of the vehicle in the global frame of the
                pose_estimation. Without a pose the spots are tracked in the vehicle
                frame, which only works while the vehicle moves slowly.
            stamp: Time stamp of the image in s (time step of the tracker), None:
                the time step dt of the tracker config.
            field_of_view: Returns for points (N, 2) in the vehicle frame whether
                they lie in the camera image (ImageView.field_of_view). Spots outside
                are hidden and not deleted for missing detections. None: everything
                is visible.

        Returns:
            Measurements, checked candidates and target in the vehicle frame.
        """
        frame = VEHICLE_FRAME if vehicle_pose is None else GLOBAL_FRAME
        if frame != self.frame:
            self.reset()
            self.frame = frame
        vehicle_to_tracker = vehicle_pose or Pose2D()
        tracker_to_vehicle = vehicle_to_tracker.inverse()

        dt = None
        last = self.last_stamp
        if stamp is not None and last is not None and stamp > last:
            dt = stamp - last
        if stamp is not None:
            self.last_stamp = stamp

        def tracker_field_of_view(points: np.ndarray) -> np.ndarray:
            return field_of_view(tracker_to_vehicle.to_parent(points))  # type: ignore[misc]

        measurements = [m for m in map(self.measure, spots) if m is not None]
        tracks = self.tracker.update(
            [
                replace(
                    m, fit=replace(m.fit, pose=vehicle_to_tracker.compose(m.fit.pose))
                )
                for m in measurements
            ],
            dt=dt,
            vehicle=vehicle_to_tracker,
            field_of_view=None if field_of_view is None else tracker_field_of_view,
            moving_frame=frame == VEHICLE_FRAME,
        )

        candidates = [self.planner.evaluate(t, tracker_to_vehicle) for t in tracks]
        return ParkingResult(
            measurements=measurements,
            candidates=candidates,
            target=self.planner.select(candidates),
            frame=frame,
        )

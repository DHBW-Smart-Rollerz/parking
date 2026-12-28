"""Tests of the KalmanSpotTracker and its integration into the pipeline."""

import math
from pathlib import Path

import numpy as np
import pytest

from parking.config import load_config
from parking.perception.geometry import Pose2D, fit_rectangle, rectangle_template
from parking.perception.kalman_tracker import KalmanSpotTracker, half_turn
from parking.perception.parking_spot import ParkingSpot
from parking.perception.tracker import Measurement, SpotTracker, create_tracker
from parking.perception.view import ImageView, camera_area
from parking.pipeline import ParkingPipeline

CONFIG = Path(__file__).resolve().parents[1] / "config" / "planning.yaml"
PERPENDICULAR = (500, 350)
PARALLEL = (700, 300)


def measurement(
    x,
    y,
    status="free",
    *,
    yaw=0.0,
    kind="perpendicular",
    valid=True,
    score=0.9,
    distance=1000.0,
    corners=4,
):
    length, width = PERPENDICULAR if kind == "perpendicular" else PARALLEL
    fit = fit_rectangle(
        Pose2D(x, y, yaw).to_parent(rectangle_template(length, width)), length, width
    )
    return Measurement(
        kind,
        status,
        score,
        fit,
        valid,
        visible_corners=corners,
        distance=distance,
    )


def tracker(**overrides):
    config = load_config(CONFIG)["tracker"]["kalman"]
    return KalmanSpotTracker(**{**config, **overrides})


def run(spot_tracker, frames, **kwargs):
    tracks = []
    for frame in frames:
        tracks = spot_tracker.update(frame, **kwargs)
    return tracks


# --- Filter ---------------------------------------------------------------------


def test_half_turn_wraps_to_quarter_turns():
    assert half_turn(math.radians(100)) == pytest.approx(math.radians(-80))
    assert half_turn(math.radians(-91)) == pytest.approx(math.radians(89))
    assert half_turn(0.3) == pytest.approx(0.3)


def test_static_spot_is_confirmed_and_converges():
    rng = np.random.default_rng(0)
    spot_tracker = tracker()
    frames = [
        [measurement(1000 + rng.normal(0, 30), -400 + rng.normal(0, 30))]
        for _ in range(20)
    ]
    tracks = spot_tracker.update(frames[0])
    first_uncertainty = tracks[0].position_uncertainty
    assert not spot_tracker.confirmed(tracks[0])
    tracks = run(spot_tracker, frames[1:])
    assert len(tracks) == 1
    assert spot_tracker.confirmed(tracks[0])
    # Weighted mean of all detections, the uncertainty shrinks
    np.testing.assert_allclose(tracks[0].position, [1000, -400], atol=20)
    assert tracks[0].position_uncertainty < first_uncertainty / 2


def test_far_detection_counts_less_than_near_one():
    near, far = tracker(), tracker()
    near.update([measurement(1000, -400, distance=500)])
    far.update([measurement(1000, -400, distance=2500)])
    near_track = near.update([measurement(1060, -400, distance=500)])[0]
    far_track = far.update([measurement(1060, -400, distance=2500)])[0]
    # The near detection pulls the track more towards itself
    assert near_track.position[0] > far_track.position[0]


def test_yaw_is_ambiguous_by_half_turn():
    spot_tracker = tracker()
    spot_tracker.update([measurement(1000, -400, yaw=math.radians(88))])
    tracks = spot_tracker.update([measurement(1000, -400, yaw=math.radians(-88))])
    assert len(tracks) == 1
    # Mean of 88 and -88 deg across the half turn is 90 deg, not 0
    assert abs(half_turn(tracks[0].yaw - math.pi / 2)) < math.radians(3)


# --- Association ----------------------------------------------------------------


def test_neighbors_keep_their_tracks():
    # Perpendicular spots side by side, 350 mm apart
    spot_tracker = tracker()
    both = [measurement(1000, -400), measurement(1000, -750)]
    tracks = run(spot_tracker, [both] * 4)
    ids = {round(t.position[1]): t.id for t in tracks}
    # Only the second one is detected, its track takes the detection
    tracks = spot_tracker.update([measurement(1000, -750)])
    assert len(tracks) == 2
    second = next(t for t in tracks if t.id == ids[-750])
    first = next(t for t in tracks if t.id == ids[-400])
    assert second.misses == 0
    assert first.misses == 1
    np.testing.assert_allclose(first.position, [1000, -400], atol=1)


def test_status_change_keeps_the_track_and_votes():
    spot_tracker = tracker()
    statuses = ["free", "free", "occupied", "free", "free"]
    tracks = run(spot_tracker, [[measurement(1000, -400, s)] for s in statuses])
    assert len(tracks) == 1
    assert tracks[0].status == "free"
    assert 0.6 < tracks[0].status_probability < 1.0


def test_kinds_are_associated_separately():
    spot_tracker = tracker()
    spot_tracker.update([measurement(1000, -400, kind="perpendicular")])
    tracks = spot_tracker.update([measurement(1000, -400, kind="parallel")])
    assert sorted(t.kind for t in tracks) == ["parallel", "perpendicular"]


def test_unreliable_geometry_only_votes():
    spot_tracker = tracker()
    assert spot_tracker.update([measurement(1000, -400, valid=False)]) == []
    spot_tracker.update([measurement(1000, -400)])
    tracks = spot_tracker.update([measurement(1080, -400, "occupied", valid=False)])
    assert len(tracks) == 1
    assert tracks[0].hits == 2
    assert tracks[0].valid_hits == 1
    np.testing.assert_allclose(tracks[0].position, [1000, -400])
    assert tracks[0].status_weights["occupied"] > 0


def test_duplicates_are_merged():
    spot_tracker = tracker(max_distance=0.1)  # No association: every frame a track
    spot_tracker.update([measurement(1000, -400)])
    tracks = spot_tracker.update([measurement(1080, -400)])
    assert len(tracks) == 1
    # Equal hits: the lower uncertainty wins (the old track was predicted once)
    assert tracks[0].id == 1


def test_duplicates_shifted_by_half_a_spot_are_merged_by_overlap():
    # 175 mm apart (half a perpendicular spot): not merged by the center distance
    frames = [[measurement(1000, -400)], [measurement(1000, -225)]]
    without = run(tracker(max_distance=0.1, duplicate_overlap=0.0), frames)
    assert len(without) == 2
    merged = run(tracker(max_distance=0.1, duplicate_overlap=0.3), frames)
    assert len(merged) == 1


def test_merged_duplicate_takes_the_newer_geometry():
    # First seen cut off (400 mm long, center shifted), then completely: the new
    # detection is out of the gate, the merged track keeps its id and takes the size
    spot_tracker = tracker(duplicate_overlap=0.3)
    short = measurement(1000, -400)
    short = Measurement(
        short.kind,
        short.status,
        short.score,
        fit_rectangle(
            Pose2D(1050, -400, 0.0).to_parent(rectangle_template(400, 350)), 500, 350
        ),
        short.valid,
        visible_corners=4,
        distance=1000.0,
    )
    for _ in range(4):
        spot_tracker.update([short])
    tracks = spot_tracker.update([measurement(820, -400)])
    assert len(tracks) == 1
    assert tracks[0].id == 0
    assert tracks[0].position[0] == pytest.approx(820, abs=5)
    assert tracks[0].length == pytest.approx(500, abs=5)


def test_neighbors_are_not_merged_by_overlap():
    # Neighboring perpendicular spots share an edge, no overlap
    tracks = run(
        tracker(duplicate_overlap=0.3),
        [[measurement(1000, -400), measurement(1000, -750)]] * 3,
    )
    assert len(tracks) == 2


# --- Lifecycle ------------------------------------------------------------------


def test_visible_spot_without_detection_is_deleted():
    spot_tracker = tracker(max_age=2)
    spot_tracker.update([measurement(1000, -400)])
    tracks = run(spot_tracker, [[]] * 3, field_of_view=lambda p: np.ones(len(p), bool))
    assert tracks == []


def test_hidden_spot_is_kept_until_max_hidden_time():
    spot_tracker = tracker(max_age=2, max_hidden_time=1.0)
    spot_tracker.update([measurement(1000, -400)])
    hidden = {"field_of_view": lambda p: np.zeros(len(p), bool), "dt": 0.1}
    tracks = run(spot_tracker, [[]] * 9, **hidden)
    assert len(tracks) == 1
    assert tracks[0].hidden
    assert tracks[0].misses == 0
    tracks = run(spot_tracker, [[]] * 3, **hidden)
    assert tracks == []


def test_far_away_spot_is_deleted():
    spot_tracker = tracker(max_x=3000)
    spot_tracker.update([measurement(1000, -400)])
    hidden = lambda p: np.zeros(len(p), bool)  # noqa: E731
    # The vehicle drove on, the spot is 3500 mm behind it
    tracks = spot_tracker.update([], vehicle=Pose2D(4500, 0, 0), field_of_view=hidden)
    assert tracks == []


def test_common_motion_in_vehicle_frame():
    # Without a pose the spots move through the vehicle frame (150 mm per frame)
    spot_tracker = tracker()
    tracks = run(
        spot_tracker,
        [[measurement(2000 - 150 * i, -400)] for i in range(8)],
        moving_frame=True,
    )
    assert len(tracks) == 1
    assert tracks[0].id == 0
    assert spot_tracker.motion[0] == pytest.approx(-150, abs=30)


def test_common_rotation_in_vehicle_frame():
    # The vehicle turns by 3 deg per frame: static spots rotate the other way about
    # the origin of the vehicle frame
    step = math.radians(-3)
    spots = [(1500, -400), (1500, 400), (1500, -750)]

    def frame(i):
        angle = step * i
        rotation = np.array(
            [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
        )
        return [
            measurement(*(rotation @ np.array(center)), yaw=angle) for center in spots
        ]

    spot_tracker = tracker(predict_rotation=True)
    tracks = run(spot_tracker, [frame(i) for i in range(10)], moving_frame=True)
    assert len(tracks) == 3
    assert spot_tracker.rotation == pytest.approx(step, abs=math.radians(0.5))
    assert np.linalg.norm(spot_tracker.motion) < 30


# --- Integration ----------------------------------------------------------------


def test_create_tracker_selects_method():
    config = load_config(CONFIG)["tracker"]
    assert isinstance(create_tracker(config), KalmanSpotTracker)
    assert isinstance(create_tracker({**config, "method": "ema"}), SpotTracker)
    with pytest.raises(ValueError, match="Unknown tracker"):
        create_tracker({**config, "method": "sort"})


def test_pipeline_uses_time_stamps():
    corners = Pose2D(900, -380, 0).to_parent(rectangle_template(700, 300))
    spot = ParkingSpot(corners, 0.9, "Parking_Parallel_Frei")
    uncertainty = {}
    for gap in (0.1, 5.0):
        pipeline = ParkingPipeline.from_file(CONFIG)
        pipeline.update([spot], stamp=10.0)
        result = pipeline.update([], stamp=10.0 + gap)
        track = result.candidates[0].track
        assert track.time_since_update == pytest.approx(gap)
        uncertainty[gap] = track.position_uncertainty
    # The uncertainty grows with the time without detection (q_pos per sqrt(s))
    assert uncertainty[5.0] > uncertainty[0.1]


def test_pipeline_keeps_hidden_target():
    pipeline = ParkingPipeline.from_file(CONFIG)
    corners = Pose2D(700, -380, 0.02).to_parent(rectangle_template(700, 300))
    spot = ParkingSpot(corners, 0.9, "Parking_Parallel_Frei")
    for i in range(3):
        result = pipeline.update([spot], stamp=float(i))
    target_id = result.target.track.id
    # The spot is next to the vehicle, out of view: no detection, but kept
    out_of_view = lambda points: np.zeros(len(points), bool)  # noqa: E731
    for i in range(30):
        result = pipeline.update([], stamp=3.0 + 0.1 * i, field_of_view=out_of_view)
    assert result.target is not None
    assert result.target.track.id == target_id
    assert result.target.track.hidden


def test_planner_rejects_uncertain_status():
    config = load_config(CONFIG)
    config["tracker"]["kalman"]["min_status_probability"] = 0.9
    pipeline = ParkingPipeline(config)
    corners = Pose2D(700, -380, 0.02).to_parent(rectangle_template(700, 300))
    labels = ["Parking_Parallel_Frei"] * 3 + ["Parking_Parallel_Besetzt"]
    for label in [*labels, "Parking_Parallel_Frei"]:
        result = pipeline.update([ParkingSpot(corners, 0.9, label)])
    candidate = result.candidates[0]
    # Free (2.57) against occupied (0.77) after the forgetting: p = 0.77 < 0.9
    assert candidate.track.status == "free"
    assert candidate.track.status_probability == pytest.approx(0.771, abs=0.01)
    assert candidate.reason.startswith("status uncertain")
    assert result.target is None


# --- Field of view --------------------------------------------------------------


class PlainView(ImageView):
    """View with 1 px = 10 mm, x up, y left, origin at the bottom center."""

    def __init__(self):
        self.name = "test"

    def world_to_image(self, points):
        points = np.asarray(points, dtype=float)
        return np.stack([50 - points[:, 1] / 10, 100 - points[:, 0] / 10], axis=1)


def test_camera_area_excludes_black_region():
    image = np.full((100, 100), 120, np.uint8)
    image[:, :30] = 0  # Outside of the camera image
    mask = camera_area(image, border=2)
    assert not mask[50, 20]
    assert not mask[50, 31]  # Within the border
    assert mask[50, 60]


def test_field_of_view_of_view():
    image = np.full((100, 100), 120, np.uint8)
    image[:, :30] = 0
    visible = PlainView().field_of_view(image, border=2)
    points = np.array([[500, 0], [500, 300], [-100, 0], [500, -400]])
    # Center, black area (left), behind the image, inside on the right
    np.testing.assert_array_equal(visible(points), [True, False, False, True])

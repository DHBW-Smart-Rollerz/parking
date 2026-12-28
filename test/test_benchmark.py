"""Tests of the benchmark metrics, score and gates (parking/evaluation/benchmark.py)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from parking.evaluation.benchmark import (
    BenchSpot,
    FrameResult,
    SystemFrame,
    aggregate_frames,
    bootstrap_score,
    check_gates,
    classify_target,
    evaluate_frame,
    match_spots,
    polygon_iou,
    rating,
    score,
    system_metrics,
    tracks_at_spots,
)

CONFIG = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "config" / "benchmark.yaml").read_text()
)


def rectangle(cx, cy, length=500.0, width=350.0):
    return np.array(
        [
            [cx - length / 2, cy - width / 2],
            [cx + length / 2, cy - width / 2],
            [cx + length / 2, cy + width / 2],
            [cx - length / 2, cy + width / 2],
        ]
    )


def spot(cx, cy, status="free", kind="perpendicular", *, fit=True, yaw=0.0):
    label = f"{kind}_{status}"
    return BenchSpot(
        label=label,
        kind=kind,
        status=status,
        corners=rectangle(cx, cy),
        center=np.array([cx, cy]) if fit else None,
        yaw=yaw if fit else None,
    )


# --- Matching --------------------------------------------------------------------


def test_polygon_iou():
    a = rectangle(0, 0)
    assert polygon_iou(a, a) == pytest.approx(1.0)
    assert polygon_iou(a, rectangle(2000, 0)) == 0.0
    # Shifted by half the length: overlap 1/2 of each, IoU = 1/3
    assert polygon_iou(a, rectangle(250, 0)) == pytest.approx(1 / 3, rel=1e-3)
    # Corner order does not matter
    assert polygon_iou(a, a[[2, 0, 3, 1]]) == pytest.approx(1.0)


def test_match_requires_same_kind_and_iou():
    annotations = [spot(1000, 0), spot(1000, 800, kind="parallel")]
    detections = [spot(1000, 800, kind="perpendicular"), spot(1010, 0)]
    # The perpendicular detection at y=800 must not take the parallel annotation
    assert match_spots(annotations, detections, 0.5) == [(0, 1)]


# --- L1 / L2 ---------------------------------------------------------------------


def test_wrong_status_counts_for_both_classes():
    result = evaluate_frame(
        [spot(1000, 0, "free")], [spot(1005, 0, "occupied")], CONFIG
    )
    assert result.tp == {}
    assert result.fn["perpendicular_free"] == 1
    assert result.fp["perpendicular_occupied"] == 1
    # Geometry is still evaluated for the matched pair
    assert result.center_errors == [pytest.approx(5.0)]


def test_located_tolerances():
    annotation = spot(1000, 0)
    loose_only = spot(1030, 0, yaw=np.radians(8))  # 30 mm, 8 deg
    result = evaluate_frame([annotation], [loose_only], CONFIG)
    assert result.located["loose"] == 1
    assert result.located["strict"] == 0


def test_yaw_is_ambiguous_by_half_turn():
    result = evaluate_frame(
        [spot(1000, 0, yaw=0.0)], [spot(1000, 0, yaw=np.pi)], CONFIG
    )
    assert result.yaw_errors == [pytest.approx(0.0, abs=1e-9)]


def test_aggregate_macro_f1_and_gate_metric():
    frames = [
        evaluate_frame([spot(1000, 0)], [spot(1000, 0)], CONFIG),
        evaluate_frame([spot(1000, 0, "blocked")], [], CONFIG),
    ]
    metrics = aggregate_frames(frames, CONFIG)
    assert metrics["classes"]["perpendicular_free"]["f1"] == pytest.approx(1.0)
    assert metrics["classes"]["perpendicular_blocked"]["recall"] == 0.0
    assert metrics["macro_f1"] == pytest.approx(0.5)  # rare class counts as much
    assert metrics["min_class_recall"] == 0.0


# --- L3 --------------------------------------------------------------------------


def test_classify_target():
    annotations = [spot(1000, -400, "free"), spot(1000, 400, "occupied")]
    assert classify_target(
        np.array([1010, 390]), "perpendicular", annotations, 200
    ) == ("occupied")
    # Out of view (no annotation near): not verifiable
    assert (
        classify_target(np.array([0, -900]), "perpendicular", annotations, 200) is None
    )


def test_system_metrics():
    sequence = [
        SystemFrame(0.0, free_annotated=True, target_id=None, target_status=None),
        SystemFrame(0.5, free_annotated=True, target_id=1, target_status="free"),
        SystemFrame(1.0, free_annotated=True, target_id=2, target_status="occupied"),
        SystemFrame(1.5, free_annotated=False, target_id=2, target_status=None),
    ]
    metrics = system_metrics([sequence])
    assert metrics["target_coverage"] == pytest.approx(2 / 3)
    assert metrics["wrong_target_rate"] == pytest.approx(0.5)
    assert metrics["target_switches_per_100"] == pytest.approx(25.0)
    assert metrics["time_to_first_target_s"] == pytest.approx(0.5)


def test_tracks_at_spots_counts_duplicates_once():
    annotations = [spot(1000, -400), spot(1000, -750), spot(1000, 400, kind="parallel")]
    tracks = [
        (np.array([1000, -400]), "perpendicular"),
        (np.array([1000, -560]), "perpendicular"),  # duplicate, nearer to the first
        (np.array([1000, -750]), "perpendicular"),
        (np.array([1000, 400]), "perpendicular"),  # other kind: not counted
        (np.array([0, -2000]), "perpendicular"),  # no annotation near
    ]
    assert tracks_at_spots(tracks, annotations, 200) == (2, 1)


def test_system_metrics_of_duplicate_tracks():
    sequence = [
        SystemFrame(
            0.0,
            free_annotated=False,
            target_id=None,
            target_status=None,
            spot_tracks=(1, 2),
        ),
        SystemFrame(
            0.5,
            free_annotated=False,
            target_id=None,
            target_status=None,
            spot_tracks=(1, 1),
        ),
    ]
    metrics = system_metrics([sequence])
    assert metrics["tracks_per_tracked_spot"] == pytest.approx(1.25)
    assert metrics["duplicate_spot_rate"] == pytest.approx(0.25)


# --- Score and gates ---------------------------------------------------------------


def test_score_normalizes_clips_and_renormalizes():
    config = {
        "score": [
            {"metric": "a", "bad": 0.0, "good": 1.0, "weight": 1},
            {"metric": "b", "bad": 100.0, "good": 0.0, "weight": 1},
            {"metric": "c", "bad": 0.0, "good": 1.0, "weight": 2},
        ]
    }
    result = score({"a": 2.0, "b": 50.0, "c": None}, config)
    # a clipped to 1, b = 0.5, c not measured -> weights of a and b only
    assert result["score"] == pytest.approx(75.0)
    assert result["missing"] == ["c"]


def test_gates():
    passed = check_gates(
        {"wrong_target_rate": 0.0, "latency_p95_ms": 80.0, "min_class_recall": 0.9},
        CONFIG,
    )
    assert passed["passed"]
    assert passed["complete"]
    failed = check_gates(
        {"wrong_target_rate": 0.1, "latency_p95_ms": None, "min_class_recall": 0.9},
        CONFIG,
    )
    assert not failed["passed"]
    assert [g["state"] for g in failed["gates"]] == ["failed", "not measured", "passed"]


def test_rating():
    assert rating(90.0, CONFIG) == "einsatzbereit"
    assert rating(10.0, CONFIG) == "nicht ausreichend"
    assert rating(None, CONFIG) == "-"


def test_bootstrap_is_reproducible_and_brackets_the_score():
    rng = np.random.default_rng(1)
    sequence = []
    for _ in range(60):
        shift = rng.normal(0, 20)
        status = "free" if rng.random() > 0.2 else "occupied"
        sequence.append(
            evaluate_frame([spot(1000, 0)], [spot(1000 + shift, 0, status)], CONFIG)
        )
    fixed = {"latency_p95_ms": 60.0, "target_coverage": 0.8}
    point = score({**aggregate_frames(sequence, CONFIG), **fixed}, CONFIG)["score"]
    first = bootstrap_score([sequence], fixed, CONFIG)
    assert first == bootstrap_score([sequence], fixed, CONFIG)
    assert first[0] <= point <= first[1]
    assert bootstrap_score([[]], fixed, CONFIG) is None


def test_empty_frames():
    metrics = aggregate_frames([FrameResult()], CONFIG)
    assert metrics["macro_f1"] is None
    assert metrics["center_error_median"] is None

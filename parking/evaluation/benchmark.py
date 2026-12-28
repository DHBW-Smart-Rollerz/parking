"""Benchmark of the parking spot detection: metrics, score and gates (without ROS).

Minimum viable version of the benchmark concept (chapter 11 of the paper). It rates a
model together with the classical pipeline on annotated test sequences:

- L1 detection: precision, recall and F1 per class. Detections and annotations are
  matched by the IoU of their quadrilaterals in mm (same kind, Hungarian). A matched
  pair with the wrong status counts as a false positive of the detected class and a
  false negative of the annotated class.
- L2 geometry: corner error in mm (visible / estimated corners, PCK), error of the
  rectangle fit (center, yaw) and the share of detections with a reliable fit; the
  located rate at a loose and a strict tolerance, like the parking slot literature
  (12 px / 10 deg and 6 px / 5 deg there, here in mm).
- L3 system: the pipeline (fit, tracking, planning) runs over each sequence. Rated
  are the coverage (frames with a target while a free spot is annotated), wrong
  targets (target on an annotated occupied or blocked spot), target switches and the
  time to the first target.
- L4 latency: detector + pipeline per frame (median, p95) on the measuring machine.

A model is rated only if it passes all gates; the score (0-100) is the weighted sum
of the metrics, each mapped linearly between a bad and a good reference value
(config/benchmark.yaml). Metrics that are not measured are left out and the weights
renormalized. A block bootstrap over consecutive frames gives a confidence interval
of the score (L1 and L2 resampled, L3 and L4 fixed).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

FREE = "free"
NOT_ASSIGNABLE = 1e3
NUM_CORNERS = 4


@dataclass
class BenchSpot:
    """An annotated or detected parking spot of one frame (vehicle frame, mm)."""

    label: str
    kind: str  # "perpendicular" or "parallel"
    status: str  # "free", "occupied" or "blocked"
    corners: np.ndarray  # Shape (4, 2) in mm, any order around the spot
    # Result of the rectangle fit, None if the geometry is not reliable
    center: np.ndarray | None = None
    yaw: float | None = None
    # Annotations only: corner position known (visible or estimated) / visible
    known: np.ndarray | None = None
    visible: np.ndarray | None = None


@dataclass
class FrameResult:
    """L1 and L2 values of one frame."""

    tp: Counter = field(default_factory=Counter)  # per label
    fp: Counter = field(default_factory=Counter)
    fn: Counter = field(default_factory=Counter)
    corner_errors: dict[str, list[float]] = field(
        default_factory=lambda: {"visible": [], "estimated": []}
    )
    center_errors: list[float] = field(default_factory=list)
    yaw_errors: list[float] = field(default_factory=list)
    reference_fits: int = 0  # Matched annotations with a reliable fit
    located: Counter = field(default_factory=Counter)  # tolerance name -> count
    fits_valid: int = 0  # Detections with a reliable fit
    fits_total: int = 0


@dataclass
class SystemFrame:
    """L3 values of one frame of a sequence."""

    stamp: float  # s
    free_annotated: bool  # A free spot is annotated in this frame
    target_id: int | None  # Track id of the target, None: no target
    target_status: str | None  # Annotated status at the target, None: not verifiable
    # Confirmed tracks per annotated spot that has at least one (duplicate tracks: >1)
    spot_tracks: tuple[int, ...] = ()


# -------------------------------------------------------------------------------
# Matching
# -------------------------------------------------------------------------------


def polygon_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Return the intersection over union of two convex quadrilaterals.

    Args:
        a: Corners with shape (4, 2), any order.
        b: Corners with shape (4, 2), any order.

    Returns:
        IoU in [0, 1].
    """
    hull_a = cv2.convexHull(np.asarray(a, dtype=np.float32))
    hull_b = cv2.convexHull(np.asarray(b, dtype=np.float32))
    area_a, area_b = cv2.contourArea(hull_a), cv2.contourArea(hull_b)
    if area_a <= 0 or area_b <= 0:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(hull_a, hull_b)
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0 else 0.0


def match_spots(
    annotations: list[BenchSpot], detections: list[BenchSpot], min_iou: float
) -> list[tuple[int, int]]:
    """Match detections to annotations of the same kind by the polygon IoU.

    Args:
        annotations: Annotated spots.
        detections: Detected spots.
        min_iou: Minimum IoU of a match.

    Returns:
        Pairs (annotation index, detection index).
    """
    if not annotations or not detections:
        return []
    cost = np.full((len(annotations), len(detections)), NOT_ASSIGNABLE)
    for i, annotation in enumerate(annotations):
        for j, detection in enumerate(detections):
            if annotation.kind == detection.kind:
                cost[i, j] = 1.0 - polygon_iou(annotation.corners, detection.corners)
    rows, cols = linear_sum_assignment(cost)
    return [
        (int(i), int(j))
        for i, j in zip(rows, cols, strict=True)
        if cost[i, j] <= 1.0 - min_iou
    ]


def corner_errors(annotation: BenchSpot, detection: BenchSpot) -> np.ndarray:
    """Return the error of each annotated corner in mm (NaN where unknown).

    The corner order of detection and annotation may differ, the cyclic shift and
    direction with the smallest error of the known corners is used.
    """
    known = np.ones(NUM_CORNERS, bool) if annotation.known is None else annotation.known
    if not known.any():
        return np.full(NUM_CORNERS, np.nan)
    candidates = [
        np.roll(order, shift, axis=0)
        for order in (detection.corners, detection.corners[::-1])
        for shift in range(NUM_CORNERS)
    ]
    best = min(
        candidates,
        key=lambda c: np.linalg.norm(
            c[known] - annotation.corners[known], axis=1
        ).sum(),
    )
    errors = np.linalg.norm(best - annotation.corners, axis=1)
    errors[~known] = np.nan
    return errors


def half_turn_deg(angle: float) -> float:
    """Return the absolute angle difference of rectangles (symmetric by 180 deg)."""
    return abs(math.degrees((angle + math.pi / 2) % math.pi - math.pi / 2))


# -------------------------------------------------------------------------------
# L1 and L2 per frame
# -------------------------------------------------------------------------------


def evaluate_frame(
    annotations: list[BenchSpot], detections: list[BenchSpot], config: dict
) -> FrameResult:
    """Collect the L1 and L2 values of one frame.

    Args:
        annotations: Annotated spots.
        detections: Detected spots.
        config: Benchmark config (config/benchmark.yaml).

    Returns:
        The values of the frame.
    """
    result = FrameResult()
    for detection in detections:
        result.fits_total += 1
        result.fits_valid += detection.center is not None

    pairs = match_spots(annotations, detections, config["matching"]["min_iou"])
    matched_annotations = {i for i, _ in pairs}
    matched_detections = {j for _, j in pairs}
    for i, annotation in enumerate(annotations):
        if i not in matched_annotations:
            result.fn[annotation.label] += 1
    for j, detection in enumerate(detections):
        if j not in matched_detections:
            result.fp[detection.label] += 1

    for i, j in pairs:
        annotation, detection = annotations[i], detections[j]
        if annotation.label == detection.label:
            result.tp[annotation.label] += 1
        else:
            result.fn[annotation.label] += 1
            result.fp[detection.label] += 1

        errors = corner_errors(annotation, detection)
        visible = (
            np.ones(NUM_CORNERS, bool)
            if annotation.visible is None
            else annotation.visible
        )
        for k in range(NUM_CORNERS):
            if not np.isnan(errors[k]):
                group = "visible" if visible[k] else "estimated"
                result.corner_errors[group].append(float(errors[k]))

        if annotation.center is None:
            continue
        result.reference_fits += 1
        if detection.center is None:
            continue
        center_error = float(np.linalg.norm(detection.center - annotation.center))
        yaw_error = half_turn_deg(detection.yaw - annotation.yaw)
        result.center_errors.append(center_error)
        result.yaw_errors.append(yaw_error)
        for name, tolerance in config["tolerances"].items():
            if center_error <= tolerance["center"] and yaw_error <= tolerance["yaw"]:
                result.located[name] += 1
    return result


def classify_target(
    target_center: np.ndarray,
    target_kind: str,
    annotations: list[BenchSpot],
    gate: float,
) -> str | None:
    """Return the annotated status at the target, None if it is not verifiable.

    Args:
        target_center: Center of the target spot in the vehicle frame (mm).
        target_kind: Kind of the target spot.
        annotations: Annotated spots of the frame.
        gate: Maximum distance to an annotated spot (mm).

    Returns:
        Status of the nearest annotated spot of the same kind within the gate, None
        if there is none (e.g. the target is next to the vehicle, out of view).
    """
    best, status = gate, None
    for annotation in annotations:
        if annotation.kind != target_kind:
            continue
        center = (
            annotation.center
            if annotation.center is not None
            else annotation.corners.mean(axis=0)
        )
        distance = float(np.linalg.norm(center - target_center))
        if distance <= best:
            best, status = distance, annotation.status
    return status


# -------------------------------------------------------------------------------
# Aggregation
# -------------------------------------------------------------------------------


def _median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _percentile(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def aggregate_frames(frames: list[FrameResult], config: dict) -> dict:
    """Aggregate the L1 and L2 metrics over frames.

    Args:
        frames: Values of the frames.
        config: Benchmark config.

    Returns:
        Metrics: per class precision/recall/F1 and the scalar metrics.
    """
    tp, fp, fn = Counter(), Counter(), Counter()
    corners: dict[str, list[float]] = {"visible": [], "estimated": []}
    center, yaw = [], []
    reference, fits_valid, fits_total = 0, 0, 0
    located = Counter()
    for frame in frames:
        tp.update(frame.tp)
        fp.update(frame.fp)
        fn.update(frame.fn)
        for group, values in frame.corner_errors.items():
            corners[group] += values
        center += frame.center_errors
        yaw += frame.yaw_errors
        reference += frame.reference_fits
        fits_valid += frame.fits_valid
        fits_total += frame.fits_total
        located.update(frame.located)

    classes = {}
    for label in sorted(set(tp) | set(fp) | set(fn)):
        precision = _ratio(tp[label], tp[label] + fp[label])
        recall = _ratio(tp[label], tp[label] + fn[label])
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision and recall
            else 0.0
        )
        classes[label] = {
            "annotated": tp[label] + fn[label],
            "detected": tp[label] + fp[label],
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    # Macro average over the annotated classes: rare classes count as much as
    # frequent ones
    annotated = [c for c in classes.values() if c["annotated"] > 0]
    known_corners = corners["visible"] + corners["estimated"]
    metrics = {
        "classes": classes,
        "macro_f1": float(np.mean([c["f1"] for c in annotated])) if annotated else None,
        "min_class_recall": min((c["recall"] for c in annotated), default=None),
        "precision": _ratio(sum(tp.values()), sum(tp.values()) + sum(fp.values())),
        "recall": _ratio(sum(tp.values()), sum(tp.values()) + sum(fn.values())),
        "corner_error_visible_median": _median(corners["visible"]),
        "corner_error_estimated_median": _median(corners["estimated"]),
        "center_error_median": _median(center),
        "center_error_p90": _percentile(center, 90),
        "yaw_error_median": _median(yaw),
        "valid_fit_rate": _ratio(fits_valid, fits_total),
    }
    for threshold in config["pck_thresholds"]:
        metrics[f"pck_{threshold}mm"] = _ratio(
            sum(e <= threshold for e in known_corners), len(known_corners)
        )
    for name in config["tolerances"]:
        metrics[f"located_{name}"] = _ratio(located[name], reference)
    return metrics


def tracks_at_spots(
    tracks: list[tuple[np.ndarray, str]],
    annotations: list[BenchSpot],
    gate: float,
) -> tuple[int, ...]:
    """Count the confirmed tracks at each annotated spot (duplicate tracks).

    Every track is assigned to the nearest annotated spot of the same kind within the
    gate, so a track between two spots counts once.

    Args:
        tracks: Center (vehicle frame, mm) and kind of the confirmed tracks.
        annotations: Annotated spots of the frame.
        gate: Maximum distance of a track center to the annotated center (mm).

    Returns:
        Number of tracks of each annotated spot that has at least one track.
    """
    centers = [
        a.center if a.center is not None else a.corners.mean(axis=0)
        for a in annotations
    ]
    counts = [0] * len(annotations)
    for position, kind in tracks:
        best, nearest = gate, None
        for index, annotation in enumerate(annotations):
            if annotation.kind != kind:
                continue
            distance = float(np.linalg.norm(centers[index] - position))
            if distance <= best:
                best, nearest = distance, index
        if nearest is not None:
            counts[nearest] += 1
    return tuple(c for c in counts if c > 0)


def system_metrics(sequences: list[list[SystemFrame]]) -> dict:
    """Return the L3 metrics of the sequences.

    Args:
        sequences: Frames of each sequence in time order.

    Returns:
        Coverage, wrong target rate, switches per 100 frames, time to the first
        target (mean over the sequences that reach one), confirmed tracks per
        tracked annotated spot and the share of these spots with duplicate tracks
        (not in the score, see config/benchmark.yaml).
    """
    spot_tracks = [c for sequence in sequences for f in sequence for c in f.spot_tracks]
    with_free, covered, targets, wrong, verified, switches, frames = 0, 0, 0, 0, 0, 0, 0
    first_times = []
    for sequence in sequences:
        last_id, first_free = None, None
        for frame in sequence:
            frames += 1
            if frame.free_annotated:
                with_free += 1
                covered += frame.target_id is not None
                if first_free is None:
                    first_free = frame.stamp
            if frame.target_id is None:
                continue
            targets += 1
            if frame.target_status is not None:
                verified += 1
                wrong += frame.target_status != FREE
            if last_id is not None and frame.target_id != last_id:
                switches += 1
            last_id = frame.target_id
        if first_free is not None:
            first_target = next(
                (
                    f.stamp
                    for f in sequence
                    if f.target_id is not None and f.stamp >= first_free
                ),
                None,
            )
            if first_target is not None:
                first_times.append(first_target - first_free)
    return {
        "target_coverage": _ratio(covered, with_free),
        "wrong_target_rate": _ratio(wrong, verified),
        "wrong_target_frames": wrong,
        "verified_target_frames": verified,
        "target_frames": targets,
        "target_switches_per_100": _ratio(100 * switches, frames),
        "time_to_first_target_s": float(np.mean(first_times)) if first_times else None,
        "tracks_per_tracked_spot": _mean(spot_tracks),
        "duplicate_spot_rate": _ratio(
            sum(c > 1 for c in spot_tracks), len(spot_tracks)
        ),
    }


def latency_metrics(latencies_ms: list[float]) -> dict:
    """Return the median and p95 latency in ms."""
    return {
        "latency_median_ms": _median(latencies_ms),
        "latency_p95_ms": _percentile(latencies_ms, 95),
    }


# -------------------------------------------------------------------------------
# Score and gates
# -------------------------------------------------------------------------------


def score(metrics: dict, config: dict) -> dict:
    """Weighted score 0-100 of the measured metrics.

    Each metric is mapped linearly from its bad (0) to its good (1) reference value
    and clipped. Metrics that are not measured are left out, the weights of the
    others are renormalized.

    Args:
        metrics: All metrics.
        config: Benchmark config.

    Returns:
        Score, parts per metric and the metrics that were not measured.
    """
    parts, missing = [], []
    for item in config["score"]:
        value = metrics.get(item["metric"])
        if value is None:
            missing.append(item["metric"])
            continue
        bad, good = item["bad"], item["good"]
        normalized = float(np.clip((value - bad) / (good - bad), 0.0, 1.0))
        parts.append({**item, "value": value, "normalized": normalized})
    total_weight = sum(p["weight"] for p in parts)
    total = (
        100.0 * sum(p["weight"] * p["normalized"] for p in parts) / total_weight
        if total_weight
        else None
    )
    return {"score": total, "parts": parts, "missing": missing}


def check_gates(metrics: dict, config: dict) -> dict:
    """Check the minimum requirements.

    Args:
        metrics: All metrics.
        config: Benchmark config (gates with "metric" and "max" or "min").

    Returns:
        Result per gate ("passed", "failed" or "not measured") and whether all
        measured gates passed.
    """
    results = []
    for gate in config["gates"]:
        value = metrics.get(gate["metric"])
        if value is None:
            state = "not measured"
        elif "max" in gate:
            state = "passed" if value <= gate["max"] else "failed"
        else:
            state = "passed" if value >= gate["min"] else "failed"
        results.append({**gate, "value": value, "state": state})
    return {
        "gates": results,
        "passed": all(r["state"] != "failed" for r in results),
        "complete": all(r["state"] != "not measured" for r in results),
    }


def rating(value: float | None, config: dict) -> str:
    """Return the rating label of a score (config "ratings", highest first)."""
    if value is None:
        return "-"
    for item in config["ratings"]:
        if value >= item["min"]:
            return item["label"]
    return config["ratings"][-1]["label"]


def bootstrap_score(
    sequences: list[list[FrameResult]], fixed_metrics: dict, config: dict
) -> tuple[float, float] | None:
    """Confidence interval of the score by a block bootstrap over the frames.

    Consecutive frames are strongly correlated, so blocks of consecutive frames are
    drawn with replacement (per sequence). The L3 and L4 metrics stay fixed.

    Args:
        sequences: L1/L2 values of the frames of each sequence, in time order.
        fixed_metrics: L3 and L4 metrics.
        config: Benchmark config ("bootstrap": block_size, samples, confidence,
            seed).

    Returns:
        Lower and upper bound of the score, None without frames.
    """
    settings = config["bootstrap"]
    size = settings["block_size"]
    blocks = [
        sequence[start : start + size]
        for sequence in sequences
        for start in range(0, len(sequence), size)
    ]
    if not blocks:
        return None
    rng = np.random.default_rng(settings["seed"])
    scores = []
    for _ in range(settings["samples"]):
        drawn = rng.integers(0, len(blocks), len(blocks))
        frames = [frame for index in drawn for frame in blocks[index]]
        metrics = {**aggregate_frames(frames, config), **fixed_metrics}
        value = score(metrics, config)["score"]
        if value is not None:
            scores.append(value)
    if not scores:
        return None
    alpha = (1 - settings["confidence"]) / 2 * 100
    return (
        float(np.percentile(scores, alpha)),
        float(np.percentile(scores, 100 - alpha)),
    )

"""Evaluates the YOLO pose model on a test set of the parking bird's eye view.

The test set are CVAT exports that were not used in the training (TEST_BAGS of
notebooks/train_yolo_pose.ipynb, currently BEV_Dataset_v4 = rosbag 13_36_43). The
detector and the rectangle fit are the same as in the ROS node.

Metrics:

1. Detection (per class): detections and annotations are matched per image by the
   distance of their centers in mm (Hungarian, independent of the class, GATE).
   - found: annotated spot with a matched detection (any class)
   - recall: found with the correct class / annotated spots
   - precision: matched with the correct class / detections of the class
   - confusion matrix of the matched pairs, missed spots, false detections
   Also split by the annotation: fully visible (4 corners in the camera area) or
   partially visible.
2. Corner error in mm and px of the matched pairs, per visibility of the annotated
   corner (visible / estimated in the black area). Corners on the image border have
   no known position and are left out.
3. Rectangle fit (pipeline.measure, config/planning.yaml): share of the detections
   with a reliable geometry (valid), reasons for invalid ones, and for matched pairs
   where detection and annotation give a valid fit: error of the center (mm) and of
   the orientation (deg). The fit of the annotation is the reference.
4. Optional (--map): mAP of Ultralytics (box and pose) on the test set, comparable
   with the validation of the training.

The results are written as Markdown report and as JSON (for the comparison of models).

Usage:
    python3 src/parking/tools/evaluate_model.py \
        src/parking/data/BEV_PARKING/BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 \
        [--model src/parking/models/yolo_pose_parking_bev.pt] [--map] \
        [--report evaluation.md] [--json evaluation.json]
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml
from camera_preprocessing.transformation.coordinate_transform import (
    CoordinateTransform,
)
from parking.perception import model
from parking.perception.parking_spot import ParkingSpot
from parking.perception.view import create_view
from parking.pipeline import ParkingPipeline
from parking.training.dataset import (
    canonical_corner_order,
    cvat_labels,
    load_cvat_xml,
)
from parking.training.yolo_export import (
    ESTIMATED,
    VISIBLE,
    corner_visibility,
    export_yolo_pose,
)
from scipy.optimize import linear_sum_assignment

PACKAGE_DIR = Path(__file__).resolve().parents[1]
VIEW = "parking_bev"
NUM_CORNERS = 4
# Maximum distance of the centers of a detection and an annotation (mm)
GATE = 300.0
MISSED = "(missed)"
FALSE = "(false detection)"
PERCENTILE = 90
# Corner error below which a corner was not moved after the pre-annotation (px)
UNCHANGED = 0.5


@dataclass
class Spot:
    """An annotated or detected parking spot of one image."""

    label: str
    corners_px: np.ndarray  # Canonical order (bottom-left, ...), shape (4, 2)
    corners_mm: np.ndarray
    visibility: list[int]  # Annotation: yolo_export visibility, detection: unused
    visible: np.ndarray  # Reliable corners for the rectangle fit
    score: float = 1.0

    @property
    def center(self) -> np.ndarray:
        """Return the center in mm."""
        return self.corners_mm.mean(axis=0)

    @property
    def fully_visible(self) -> bool:
        """Return whether all corners lie in the camera area."""
        return self.visibility == [VISIBLE] * NUM_CORNERS


@dataclass
class Results:
    """Collected values of all images."""

    images: int = 0
    annotated: Counter = field(default_factory=Counter)
    detected: Counter = field(default_factory=Counter)
    found: Counter = field(default_factory=Counter)
    correct: Counter = field(default_factory=Counter)
    # Same, split by the visibility of the annotation ("full" / "partial")
    annotated_by_visibility: Counter = field(default_factory=Counter)
    correct_by_visibility: Counter = field(default_factory=Counter)
    found_by_visibility: Counter = field(default_factory=Counter)
    confusion: Counter = field(default_factory=Counter)  # (annotated, detected)
    corner_mm: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    corner_px: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    fit_valid: Counter = field(default_factory=Counter)  # kind -> valid detections
    fit_total: Counter = field(default_factory=Counter)
    fit_reasons: Counter = field(default_factory=Counter)
    reference_valid: Counter = field(default_factory=Counter)  # annotations
    reference_total: Counter = field(default_factory=Counter)
    center_error: dict[str, list[float]] = field(
        default_factory=lambda: defaultdict(list)
    )
    yaw_error: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", type=Path, nargs="+", help="Test dataset folders")
    parser.add_argument("--model", type=Path, help="Default: model of model.yaml")
    parser.add_argument("--model-config", default="config/model.yaml")
    parser.add_argument("--planning-config", default="config/planning.yaml")
    parser.add_argument("--map", action="store_true", help="Also Ultralytics mAP")
    parser.add_argument("--report", type=Path, default=Path("evaluation.md"))
    parser.add_argument("--json", type=Path, default=Path("evaluation.json"))
    args = parser.parse_args()

    with (PACKAGE_DIR / args.model_config).open() as file:
        view = create_view(VIEW, CoordinateTransform(), yaml.safe_load(file))
    detector = model.create_model(str(PACKAGE_DIR), args.model_config, view)
    if args.model:
        detector._load_model(args.model.resolve())
    model_path = args.model or PACKAGE_DIR / detector.detector_config["model_path"]
    pipeline = ParkingPipeline.from_file(PACKAGE_DIR / args.planning_config)
    kinds = {name: c["kind"] for name, c in pipeline.classes.items()}

    samples = []
    classes: list[str] = []
    for dataset in args.datasets:
        for xml_path in sorted(dataset.glob("annotations*.xml")):
            classes = cvat_labels(xml_path)
            samples += load_cvat_xml(xml_path, dataset, classes)

    results = Results()
    for sample in samples:
        image = cv2.imread(str(sample.image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(sample.image_path)
        annotations = []
        for annotation in sample.spots:
            visibility = corner_visibility(annotation.corners, image)
            annotations.append(
                Spot(
                    classes[annotation.class_id],
                    annotation.corners,
                    view.image_to_world(annotation.corners),
                    visibility,
                    # Annotated corners in the black area are estimated by the
                    # annotator from the lines, only border corners are unknown
                    np.array(visibility) >= ESTIMATED,
                )
            )
        detections = []
        for spot in detector.predict(image):
            corners_px = view.world_to_image(spot.corners)
            order = canonical_order(corners_px)
            detections.append(
                Spot(
                    spot.label,
                    corners_px[order],
                    spot.corners[order],
                    [],
                    np.ones(NUM_CORNERS, bool)
                    if spot.visible is None
                    else spot.visible[order],
                    spot.score,
                )
            )
        evaluate_image(results, annotations, detections, pipeline, kinds)

    kind_names = sorted(set(kinds.values()))
    lines = report(results, model_path, args.datasets, kind_names)
    summary = summarize(results, kind_names)
    if args.map:
        metrics = ultralytics_map(model_path, samples, classes, detector)
        summary["ultralytics"] = metrics
        lines += ["## Ultralytics mAP", ""]
        lines += [f"- {name}: {value:.3f}" for name, value in metrics.items()]
        lines.append("")
    summary["model"] = str(model_path)
    args.report.write_text("\n".join(lines) + "\n")
    args.json.write_text(json.dumps(summary, indent=2))
    print("\n".join(lines[: lines.index("## Confusion matrix")]))
    print(f"Report: {args.report.resolve()}")
    print(f"JSON: {args.json.resolve()}")


def canonical_order(corners: np.ndarray) -> np.ndarray:
    """Returns the indices that sort the corners like canonical_corner_order."""
    indices = np.arange(NUM_CORNERS, dtype=float)[:, None]
    tagged = np.hstack([corners, indices])
    ordered = canonical_corner_order(tagged[:, :2])
    return np.array(
        [int(np.flatnonzero((tagged[:, :2] == p).all(axis=1))[0]) for p in ordered]
    )


def evaluate_image(
    results: Results,
    annotations: list[Spot],
    detections: list[Spot],
    pipeline: ParkingPipeline,
    kinds: dict[str, str],
) -> None:
    """Matches the detections with the annotations of one image and collects."""
    results.images += 1
    for spot in annotations:
        results.annotated[spot.label] += 1
        results.annotated_by_visibility[visibility_group(spot)] += 1
        measurement = measure(pipeline, spot)
        results.reference_total[kinds[spot.label]] += 1
        results.reference_valid[kinds[spot.label]] += measurement.valid
    for spot in detections:
        results.detected[spot.label] += 1

    pairs = match(annotations, detections)
    matched_annotations = {i for i, _ in pairs}
    matched_detections = {j for _, j in pairs}
    for i, spot in enumerate(annotations):
        if i not in matched_annotations:
            results.confusion[spot.label, MISSED] += 1
    for j, spot in enumerate(detections):
        if j not in matched_detections:
            results.confusion[FALSE, spot.label] += 1
        kind = kinds[spot.label]
        measurement = measure(pipeline, spot)
        results.fit_total[kind] += 1
        results.fit_valid[kind] += measurement.valid
        if not measurement.valid:
            results.fit_reasons[kind, measurement.reason.split(" (")[0]] += 1

    for i, j in pairs:
        annotation, detection = annotations[i], detections[j]
        group = visibility_group(annotation)
        results.confusion[annotation.label, detection.label] += 1
        results.found[annotation.label] += 1
        results.found_by_visibility[group] += 1
        if annotation.label == detection.label:
            results.correct[annotation.label] += 1
            results.correct_by_visibility[group] += 1
        collect_corner_errors(results, annotation, detection)

        reference = measure(pipeline, annotation)
        measurement = measure(pipeline, detection)
        kind = kinds[annotation.label]
        if reference.valid and measurement.valid and kind == kinds[detection.label]:
            delta = measurement.fit.pose.position - reference.fit.pose.position
            results.center_error[kind].append(float(np.linalg.norm(delta)))
            yaw = measurement.fit.pose.yaw - reference.fit.pose.yaw
            # The orientation of a rectangle is ambiguous by 180 deg
            yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
            results.yaw_error[kind].append(abs(math.degrees(yaw)))


def visibility_group(spot: Spot) -> str:
    """Returns "full" or "partial"."""
    return "full" if spot.fully_visible else "partial"


def measure(pipeline: ParkingPipeline, spot: Spot):  # noqa: ANN201
    """Rectangle fit of the pipeline for a spot in the vehicle frame."""
    return pipeline.measure(
        ParkingSpot(
            corners=spot.corners_mm,
            score=spot.score,
            label=spot.label,
            visible=spot.visible,
        )
    )


def match(annotations: list[Spot], detections: list[Spot]) -> list[tuple[int, int]]:
    """Optimal assignment by the distance of the centers, within GATE."""
    if not annotations or not detections:
        return []
    cost = np.array(
        [[np.linalg.norm(a.center - d.center) for d in detections] for a in annotations]
    )
    rows, columns = linear_sum_assignment(cost)
    return [
        (int(i), int(j))
        for i, j in zip(rows, columns, strict=True)
        if cost[i, j] < GATE
    ]


def collect_corner_errors(results: Results, annotation: Spot, detection: Spot) -> None:
    """Corner errors of a matched pair, per visibility of the annotated corner.

    Both are in canonical order. For nearly square spots this order can differ by a
    rotation, so the cyclic shift with the smallest error is used.
    """
    known = np.array([v in {VISIBLE, ESTIMATED} for v in annotation.visibility])
    if not known.any():
        return
    best = min(
        range(NUM_CORNERS),
        key=lambda s: np.linalg.norm(
            np.roll(detection.corners_mm, s, axis=0)[known]
            - annotation.corners_mm[known],
            axis=1,
        ).sum(),
    )
    corners_mm = np.roll(detection.corners_mm, best, axis=0)
    corners_px = np.roll(detection.corners_px, best, axis=0)
    for k, visibility in enumerate(annotation.visibility):
        if visibility == VISIBLE:
            name = "visible"
        elif visibility == ESTIMATED:
            name = "estimated"
        else:
            continue
        results.corner_mm[name].append(
            float(np.linalg.norm(corners_mm[k] - annotation.corners_mm[k]))
        )
        results.corner_px[name].append(
            float(np.linalg.norm(corners_px[k] - annotation.corners_px[k]))
        )


def ratio(numerator: float, denominator: float) -> float | None:
    """Returns the ratio, None for a zero denominator."""
    return numerator / denominator if denominator else None


def statistics(values: list[float]) -> dict[str, float | int]:
    """Count, mean, median and 90th percentile."""
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        f"p{PERCENTILE}": float(np.percentile(values, PERCENTILE)),
    }


def summarize(results: Results, kinds: list[str]) -> dict:
    """Collects the metrics for the JSON file."""
    labels = sorted(results.annotated | results.detected)
    total_annotated = sum(results.annotated.values())
    total_detected = sum(results.detected.values())
    total_correct = sum(results.correct.values())
    return {
        "images": results.images,
        "detection": {
            label: {
                "annotated": results.annotated[label],
                "detected": results.detected[label],
                "found": ratio(results.found[label], results.annotated[label]),
                "recall": ratio(results.correct[label], results.annotated[label]),
                "precision": ratio(results.correct[label], results.detected[label]),
            }
            for label in labels
        },
        "total": {
            "annotated": total_annotated,
            "detected": total_detected,
            "found": ratio(sum(results.found.values()), total_annotated),
            "recall": ratio(total_correct, total_annotated),
            "precision": ratio(total_correct, total_detected),
        },
        "by_visibility": {
            group: {
                "annotated": results.annotated_by_visibility[group],
                "found": ratio(
                    results.found_by_visibility[group],
                    results.annotated_by_visibility[group],
                ),
                "recall": ratio(
                    results.correct_by_visibility[group],
                    results.annotated_by_visibility[group],
                ),
            }
            for group in ("full", "partial")
        },
        "corner_error_mm": {k: statistics(v) for k, v in results.corner_mm.items()},
        "corner_error_px": {k: statistics(v) for k, v in results.corner_px.items()},
        "corners_unchanged": {
            k: ratio(sum(e < UNCHANGED for e in v), len(v))
            for k, v in results.corner_px.items()
        },
        "rectangle_fit": {
            kind: {
                "valid_detections": ratio(
                    results.fit_valid[kind], results.fit_total[kind]
                ),
                "valid_annotations": ratio(
                    results.reference_valid[kind], results.reference_total[kind]
                ),
                "center_error_mm": statistics(results.center_error[kind]),
                "yaw_error_deg": statistics(results.yaw_error[kind]),
            }
            for kind in kinds
        },
    }


def percent(value: float | None) -> str:
    """Formats a ratio as percent."""
    return "-" if value is None else f"{100 * value:.1f} %"


def stats_cell(values: dict[str, float | int]) -> str:
    """Formats the statistics as table cells."""
    if not values["n"]:
        return "0 | - | - | -"
    return (
        f"{values['n']} | {values['mean']:.1f} | {values['median']:.1f} | "
        f"{values[f'p{PERCENTILE}']:.1f}"
    )


def report(
    results: Results, model_path: Path, datasets: list[Path], kinds: list[str]
) -> list[str]:
    """Formats the results as Markdown."""
    summary = summarize(results, kinds)
    lines = [
        "# Evaluation of the parking spot detection",
        "",
        f"- Model: `{model_path}`",
        f"- Test set: {', '.join(d.name for d in datasets)} ({results.images} images)",
        f"- Matching: centers within {GATE:.0f} mm",
        "",
        "## Detection",
        "",
        "| Class | Annotated | Detected | Found | Recall | Precision |",
        "|---|---|---|---|---|---|",
    ]
    for label, values in [*summary["detection"].items(), ("all", summary["total"])]:
        lines.append(
            f"| {label} | {values['annotated']} | {values['detected']} | "
            f"{percent(values['found'])} | {percent(values['recall'])} | "
            f"{percent(values['precision'])} |"
        )
    lines += [
        "",
        "Found: matched with any class. Recall and precision: with the correct class.",
        "",
        "| Annotation | Spots | Found | Recall |",
        "|---|---|---|---|",
    ]
    for group, values in summary["by_visibility"].items():
        lines.append(
            f"| {group} visible | {values['annotated']} | "
            f"{percent(values['found'])} | {percent(values['recall'])} |"
        )
    lines += [
        "",
        "## Corner error",
        "",
        "| Annotated corner | n | Mean mm | Median mm "
        f"| P{PERCENTILE} mm | Median px | Unchanged |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in ("visible", "estimated"):
        if name in summary["corner_error_mm"]:
            px = summary["corner_error_px"][name]
            lines.append(
                f"| {name} | {stats_cell(summary['corner_error_mm'][name])} | "
                f"{px['median']:.1f} | "
                f"{percent(summary['corners_unchanged'][name])} |"
            )
    lines += [
        "",
        f"Unchanged: error < {UNCHANGED} px. If the test set was pre-annotated with "
        "the evaluated model, these corners were accepted without correction and the "
        "error is optimistic.",
        "",
        "## Rectangle fit",
        "",
        "| Kind | Valid detections | Valid annotations | Center error mm "
        f"(n, mean, median, P{PERCENTILE}) | Yaw error deg "
        f"(n, mean, median, P{PERCENTILE}) |",
        "|---|---|---|---|---|",
    ]
    for kind, values in summary["rectangle_fit"].items():
        lines.append(
            f"| {kind} | {percent(values['valid_detections'])} | "
            f"{percent(values['valid_annotations'])} | "
            f"{stats_cell(values['center_error_mm']).replace(' | ', ', ')} | "
            f"{stats_cell(values['yaw_error_deg']).replace(' | ', ', ')} |"
        )
    lines += ["", "Reasons for invalid detections:", ""]
    lines += [
        f"- {kind}: {reason}: {count}"
        for (kind, reason), count in results.fit_reasons.most_common()
    ] or ["- none"]
    lines += ["", "## Confusion matrix", ""]
    rows = [*sorted({a for a, _ in results.confusion} - {FALSE}), FALSE]
    columns = [*sorted({d for _, d in results.confusion} - {MISSED}), MISSED]
    lines.append("| Annotated \\ Detected | " + " | ".join(columns) + " |")
    lines.append("|---" * (len(columns) + 1) + "|")
    for row in rows:
        cells = [str(results.confusion[row, c] or "") for c in columns]
        lines.append(f"| {row} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def ultralytics_map(
    model_path: Path, samples: list, classes: list[str], detector: object
) -> dict[str, float]:
    """Computes the mAP of Ultralytics on the test set (temporary YOLO export)."""
    from ultralytics import YOLO  # noqa: PLC0415 (only needed with --map)

    with tempfile.TemporaryDirectory() as directory:
        data = export_yolo_pose({"val": samples}, classes, directory)
        # Ultralytics requires a train split in data.yaml, it is not used by val
        content = yaml.safe_load(data.read_text())
        content["train"] = content["val"]
        data.write_text(yaml.safe_dump(content, sort_keys=False))
        metrics = YOLO(model_path, task="pose").val(
            data=str(data),
            imgsz=detector.detector_config["image_size"],
            split="val",
            plots=False,
            verbose=False,
        )
    return {
        "box_mAP50": float(metrics.box.map50),
        "box_mAP50-95": float(metrics.box.map),
        "pose_mAP50": float(metrics.pose.map50),
        "pose_mAP50-95": float(metrics.pose.map),
    }


if __name__ == "__main__":
    main()

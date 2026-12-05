"""Checks the CVAT annotations of the parking bird's eye view for likely mistakes.

Per dataset (folder with annotations*.xml and the images) it reports:

- shape: polygons without 4 points (skipped by the training), self-intersecting or
  degenerate polygons
- size: fully visible spots whose size in mm differs strongly from the median of
  their kind in the same dataset
- class change: the same spot has a different class in two consecutive frames
- missing: a spot is annotated in the frames before and after, but not in between
- model (optional, --model): confident detections without annotation and
  annotations without detection

Every finding names the frame number of the CVAT task (the image id of the export),
so it can be opened directly in CVAT. The report is written as Markdown.

Usage:
    python3 src/parking/tools/check_annotations.py src/parking/data/BEV_PARKING \
        [--model src/parking/models/yolo_pose_parking_bev.pt] [--report report.md]
"""

from __future__ import annotations

import argparse
import itertools
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml
from camera_preprocessing.transformation.coordinate_transform import (
    CoordinateTransform,
)
from camera_preprocessing.transformation.region_birdseye import RegionBirdseye

from parking.training.yolo_export import VISIBLE, corner_visibility

PACKAGE_DIR = Path(__file__).resolve().parents[1]
NUM_CORNERS = 4
# Maximum distance of the centers of the same spot in consecutive frames (mm)
GATE = 300.0
# Relative deviation from the median size of the kind that is reported
SIZE_TOLERANCE = 0.35
# Minimum area of a parking spot polygon (mm^2)
MIN_AREA = 20000.0
# Minimum score of a detection that should be annotated (--model)
MODEL_SCORE = 0.8


@dataclass
class Spot:
    """An annotated parking spot."""

    label: str
    corners_px: np.ndarray
    corners_mm: np.ndarray

    @property
    def kind(self) -> str:
        """Return "90" or "parallel"."""
        return "90" if "_90_" in self.label else "parallel"

    @property
    def center(self) -> np.ndarray:
        """Return the center in mm."""
        return self.corners_mm.mean(axis=0)


@dataclass
class Frame:
    """An annotated image of a CVAT task."""

    frame: int  # Image id = frame number in the CVAT task
    path: Path
    spots: list[Spot]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", type=Path, help="Folder of the dataset folders")
    parser.add_argument("--model", type=Path, help="YOLO model for the comparison")
    parser.add_argument("--image-size", type=int, default=800)
    parser.add_argument("--report", type=Path, default=Path("annotation_report.md"))
    args = parser.parse_args()

    with (PACKAGE_DIR / "config" / "model.yaml").open() as file:
        birdseye = RegionBirdseye.from_config(
            CoordinateTransform(), yaml.safe_load(file)["parking_bev"]
        )
    network = None
    if args.model:
        from ultralytics import YOLO  # noqa: PLC0415 (only needed with --model)

        network = YOLO(args.model, task="pose")

    lines = ["# Annotation check", ""]
    total: dict[str, int] = defaultdict(int)
    for dataset in sorted(d for d in args.datasets.iterdir() if d.is_dir()):
        for xml_path in sorted(dataset.glob("annotations*.xml")):
            frames, shape_findings = load(xml_path, dataset, birdseye)
            findings = {
                "shape": shape_findings,
                "size": check_sizes(frames),
                "class change": check_class_changes(frames),
                "missing": check_missing(frames),
            }
            if network is not None:
                findings["model"] = check_model(
                    frames, network, birdseye, args.image_size
                )
            lines += report_section(dataset.name, xml_path.name, frames, findings)
            for name, items in findings.items():
                total[name] += len(items)

    args.report.write_text("\n".join(lines) + "\n")
    print(f"Findings: {dict(total)}")
    print(f"Report: {args.report.resolve()}")


def load(
    xml_path: Path, dataset: Path, birdseye: RegionBirdseye
) -> tuple[list[Frame], list[str]]:
    """Loads a CVAT export, the polygons without 4 points become findings."""
    frames = []
    findings = []
    root = ET.parse(xml_path).getroot()  # noqa: S314 (own annotation files)
    for image in root.iter("image"):
        frame = int(image.get("id", "0"))
        path = dataset / image.get("name", "")
        spots = []
        for polygon in image.iter("polygon"):
            label = polygon.get("label", "")
            points = np.array(
                [p.split(",") for p in polygon.get("points", "").split(";")],
                dtype=float,
            )
            if len(points) != NUM_CORNERS:
                findings.append(
                    f"frame {frame}: {label} has {len(points)} points "
                    "(the image is skipped in the training)"
                )
                continue
            spot = Spot(label, points, birdseye.pixel_to_world(points))
            problem = shape_problem(spot)
            if problem:
                findings.append(f"frame {frame}: {label} {problem}")
            spots.append(spot)
        frames.append(Frame(frame, path, spots))
    return sorted(frames, key=lambda f: f.frame), findings


def shape_problem(spot: Spot) -> str:
    """Returns a description if the polygon is self-intersecting or degenerate."""
    corners = spot.corners_mm
    x, y = corners[:, 0], corners[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))
    if area < MIN_AREA:
        return f"is degenerate ({area / 1e4:.1f} cm^2)"
    # Opposite edges must not cross (bow tie)
    for i in range(2):
        if segments_intersect(
            corners[i], corners[i + 1], corners[i + 2], corners[(i + 3) % 4]
        ):
            return "is self-intersecting (corner order mixed up)"
    return ""


def segments_intersect(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray
) -> bool:
    """Checks whether the segments ab and cd cross each other."""

    def side(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0


def check_sizes(frames: list[Frame]) -> list[str]:
    """Reports fully visible spots whose size differs from the median of the kind."""
    sizes: dict[str, list[tuple[int, str, float, float]]] = defaultdict(list)
    for frame in frames:
        image = cv2.imread(str(frame.path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        for spot in frame.spots:
            if corner_visibility(spot.corners_px, image) != [VISIBLE] * NUM_CORNERS:
                continue
            edges = np.linalg.norm(
                np.roll(spot.corners_mm, -1, axis=0) - spot.corners_mm, axis=1
            )
            a, b = (edges[0] + edges[2]) / 2, (edges[1] + edges[3]) / 2
            sizes[spot.kind].append((frame.frame, spot.label, max(a, b), min(a, b)))

    findings = []
    for values in sizes.values():
        length = np.median([v[2] for v in values])
        width = np.median([v[3] for v in values])
        for frame, label, a, b in values:
            if (
                abs(a / length - 1) > SIZE_TOLERANCE
                or abs(b / width - 1) > SIZE_TOLERANCE
            ):
                findings.append(
                    f"frame {frame}: {label} is {a:.0f} x {b:.0f} mm, "
                    f"median of the kind {length:.0f} x {width:.0f} mm"
                )
    return findings


def match(first: list[Spot], second: list[Spot], gate: float) -> list[tuple[int, int]]:
    """Greedy nearest neighbor matching of spots of the same kind."""
    pairs = sorted(
        (float(np.linalg.norm(a.center - b.center)), i, j)
        for i, a in enumerate(first)
        for j, b in enumerate(second)
        if a.kind == b.kind
    )
    used_first: set[int] = set()
    used_second: set[int] = set()
    result = []
    for distance, i, j in pairs:
        if distance > gate:
            break
        if i in used_first or j in used_second:
            continue
        used_first.add(i)
        used_second.add(j)
        result.append((i, j))
    return result


def check_class_changes(frames: list[Frame]) -> list[str]:
    """Reports spots whose class changes between two consecutive frames."""
    findings = []
    for previous, current in itertools.pairwise(frames):
        for i, j in match(previous.spots, current.spots, GATE):
            if previous.spots[i].label != current.spots[j].label:
                findings.append(
                    f"frames {previous.frame} -> {current.frame}: "
                    f"{previous.spots[i].label} -> {current.spots[j].label}"
                )
    return findings


def check_missing(frames: list[Frame]) -> list[str]:
    """Reports spots annotated in the frames before and after, but not in between."""
    findings = []
    for before, frame, after in zip(frames, frames[1:], frames[2:], strict=False):
        for i, j in match(before.spots, after.spots, 2 * GATE):
            expected = (before.spots[i].center + after.spots[j].center) / 2
            present = any(
                s.kind == before.spots[i].kind
                and np.linalg.norm(s.center - expected) < GATE
                for s in frame.spots
            )
            if not present:
                findings.append(
                    f"frame {frame.frame}: {before.spots[i].label} annotated in "
                    f"frames {before.frame} and {after.frame}, missing here"
                )
    return findings


def check_model(
    frames: list[Frame], network: object, birdseye: RegionBirdseye, image_size: int
) -> list[str]:
    """Compares the annotations with the detections of a trained model."""
    findings = []
    for frame in frames:
        image = cv2.imread(str(frame.path))
        if image is None:
            continue
        result = network.predict(image, imgsz=image_size, conf=0.3, verbose=False)[0]
        detections = []
        if result.keypoints is not None:
            for class_id, score, corners in zip(
                result.boxes.cls.int().tolist(),
                result.boxes.conf.tolist(),
                result.keypoints.xy.cpu().numpy(),
                strict=True,
            ):
                label = result.names[class_id]
                spot = Spot(label, corners, birdseye.pixel_to_world(corners))
                detections.append((spot, score))
        matched = match(frame.spots, [d[0] for d in detections], GATE)
        matched_annotations = {i for i, _ in matched}
        matched_detections = {j for _, j in matched}
        for j, (spot, score) in enumerate(detections):
            if j not in matched_detections and score >= MODEL_SCORE:
                findings.append(
                    f"frame {frame.frame}: model sees {spot.label} ({score:.2f}) "
                    "without annotation"
                )
        for i, spot in enumerate(frame.spots):
            if i not in matched_annotations:
                findings.append(
                    f"frame {frame.frame}: annotation {spot.label} without detection"
                )
        for i, j in matched:
            if frame.spots[i].label != detections[j][0].label:
                findings.append(
                    f"frame {frame.frame}: annotated {frame.spots[i].label}, "
                    f"model sees {detections[j][0].label} ({detections[j][1]:.2f})"
                )
    return findings


def report_section(
    dataset: str, xml_name: str, frames: list[Frame], findings: dict[str, list[str]]
) -> list[str]:
    """Formats the findings of one CVAT export as Markdown."""
    spots = sum(len(f.spots) for f in frames)
    lines = [
        f"## {dataset} ({xml_name})",
        "",
        f"{len(frames)} frames, {spots} parking spots, "
        f"{sum(not f.spots for f in frames)} frames without spots",
        "",
    ]
    for name, items in findings.items():
        lines.append(f"### {name}: {len(items)}")
        lines.append("")
        lines += [f"- {item}" for item in items] or ["- none"]
        lines.append("")
    return lines


if __name__ == "__main__":
    main()

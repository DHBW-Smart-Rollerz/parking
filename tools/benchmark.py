"""Benchmark of a parking spot model together with the classical pipeline.

Runs the detector and the complete pipeline (rectangle fit, tracking, planning) over
annotated test sequences of the parking bird's eye view (CVAT exports in
data/BEV_PARKING) and rates it with the metrics, gates and score of
config/benchmark.yaml (parking/evaluation/benchmark.py, chapter 11 of the paper):

- L1 detection, L2 geometry: per annotated frame
- L3 system: pipeline over each dataset as one sequence, in the vehicle frame (the
  test sets have no pose); time stamps from the frame number in the file name / fps.
  Like on the vehicle with --odometry (pose of tools/visual_odometry.py in place of
  the pose_estimation) and --field-of-view (spots out of the camera image are kept
  hidden, like the parking node). Both are off by default, so the leaderboard stays
  comparable. Also reported, not scored: confirmed tracks per annotated spot
  (duplicate tracks).
- L4 latency: detector + pipeline per frame on THIS machine (for the gate G2 it has
  to be measured on the NUC)

Writes per run a Markdown report and a JSON file to <out>/results/ and regenerates
<out>/leaderboard.md from all JSON files (sorted by score, failed gates last).

Usage:
    python3 src/parking/tools/benchmark.py \
        src/parking/data/BEV_PARKING/BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43 \
        [--model src/parking/models/yolo_pose_parking_bev.pt] [--name yolo26n_800] \
        [--fps 30] [--max-images 50] [--out src/parking/docs/benchmark] \
        [--odometry] [--field-of-view]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

# Like the node (launch file): NumPy without OpenBLAS threads, before importing it
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
import yaml
from camera_preprocessing.transformation.coordinate_transform import (
    CoordinateTransform,
)

from parking.evaluation.benchmark import (
    FREE,
    BenchSpot,
    SystemFrame,
    aggregate_frames,
    bootstrap_score,
    check_gates,
    classify_target,
    evaluate_frame,
    latency_metrics,
    rating,
    score,
    system_metrics,
    tracks_at_spots,
)
from parking.perception import model
from parking.perception.geometry import Pose2D
from parking.perception.parking_spot import ParkingSpot
from parking.perception.view import create_view
from parking.pipeline import ParkingPipeline
from parking.training.dataset import cvat_labels, load_cvat_xml
from parking.training.yolo_export import ESTIMATED, VISIBLE, corner_visibility

PACKAGE_DIR = Path(__file__).resolve().parents[1]
VIEW = "parking_bev"
FRAME_NUMBER = re.compile(r"_(\d+)\.png$")


def main() -> None:  # noqa: PLR0915 - linear script
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", type=Path, nargs="+", help="Test dataset folders")
    parser.add_argument("--model", type=Path, help="Default: model of model.yaml")
    parser.add_argument("--name", help="Name of the run, default: model file name")
    parser.add_argument("--model-config", default="config/model.yaml")
    parser.add_argument("--planning-config", default="config/planning.yaml")
    parser.add_argument("--benchmark-config", default="config/benchmark.yaml")
    parser.add_argument(
        "--fps", type=float, default=30.0, help="Frame rate of the source rosbag"
    )
    parser.add_argument("--max-images", type=int, default=0, help="0: all")
    parser.add_argument("--out", type=Path, default=PACKAGE_DIR / "docs" / "benchmark")
    parser.add_argument(
        "--odometry",
        action="store_true",
        help="Track with the pose of the visual odometry (like with pose_estimation)",
    )
    parser.add_argument(
        "--field-of-view",
        action="store_true",
        help="Keep spots out of the camera image hidden (like the parking node)",
    )
    args = parser.parse_args()
    for dataset in args.datasets:
        if not any(dataset.glob("annotations*.xml")):
            parser.error(
                f"no annotations*.xml in {dataset.resolve()} "
                f"({'folder exists' if dataset.is_dir() else 'folder not found'})"
            )

    config = yaml.safe_load((PACKAGE_DIR / args.benchmark_config).read_text())
    planning = yaml.safe_load((PACKAGE_DIR / args.planning_config).read_text())
    with (PACKAGE_DIR / args.model_config).open() as file:
        view = create_view(VIEW, CoordinateTransform(), yaml.safe_load(file))
    detector = model.create_model(str(PACKAGE_DIR), args.model_config, view)
    if args.model:
        detector._load_model(args.model.resolve())
    model_path = (
        args.model.resolve()
        if args.model
        else PACKAGE_DIR / detector.detector_config["model_path"]
    )
    name = args.name or model_path.stem
    classes = planning["classes"]
    border = int(
        yaml.safe_load((PACKAGE_DIR / args.model_config).read_text()).get(
            "visibility_border", 8
        )
    )
    if args.odometry:
        from visual_odometry import VisualOdometry  # noqa: PLC0415 - tools/

    frame_results, frame_sequences, system_sequences, latencies = [], [], [], []
    warmed_up = False
    for dataset in args.datasets:
        samples = []
        for xml_path in sorted(dataset.glob("annotations*.xml")):
            samples += load_cvat_xml(xml_path, dataset, cvat_labels(xml_path))
        samples.sort(key=frame_number)
        if args.max_images:
            samples = samples[: args.max_images]
        labels = cvat_labels(next(iter(sorted(dataset.glob("annotations*.xml")))))
        pipeline = ParkingPipeline(planning)  # one sequence: fresh tracker
        odometry = None
        if args.odometry:
            outline = pipeline.vehicle.footprint(
                Pose2D(pipeline.vehicle.rear_axle_x, 0, 0)
            )
            odometry = VisualOdometry(view, outline)
        frames, system = [], []
        for sample in samples:
            image = cv2.imread(str(sample.image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(sample.image_path)
            if not warmed_up:  # first inference loads and compiles the network
                detector.predict(image)
                warmed_up = True

            # On the vehicle the pose comes from the pose_estimation: not timed
            vehicle_pose = None if odometry is None else odometry.update(image)
            start = time.perf_counter()
            spots = detector.predict(image)
            result = pipeline.update(
                spots,
                vehicle_pose,
                stamp=frame_number(sample) / args.fps,
                field_of_view=view.field_of_view(image, border)
                if args.field_of_view
                else None,
            )
            latencies.append(1000 * (time.perf_counter() - start))

            annotations = [
                annotated_spot(pipeline, view, image, labels[a.class_id], a.corners)
                for a in sample.spots
                if labels[a.class_id] in classes
            ]
            detections = [detected_spot(pipeline, spot) for spot in spots]
            frames.append(evaluate_frame(annotations, detections, config))

            target = result.target
            system.append(
                SystemFrame(
                    stamp=frame_number(sample) / args.fps,
                    free_annotated=any(a.status == FREE for a in annotations),
                    target_id=None if target is None else target.track.id,
                    target_status=None
                    if target is None
                    else classify_target(
                        target.spot.position,
                        target.track.kind,
                        annotations,
                        config["matching"]["target_gate"],
                    ),
                    spot_tracks=tracks_at_spots(
                        [
                            (c.spot.position, c.track.kind)
                            for c in result.candidates
                            if pipeline.tracker.confirmed(c.track)
                        ],
                        annotations,
                        config["matching"]["target_gate"],
                    ),
                )
            )
        frame_sequences.append(frames)
        frame_results += frames
        system_sequences.append(system)
        print(f"{dataset.name}: {len(frames)} frames")

    fixed = {**system_metrics(system_sequences), **latency_metrics(latencies)}
    metrics = {**aggregate_frames(frame_results, config), **fixed}
    scored = score(metrics, config)
    gates = check_gates(metrics, config)
    interval = bootstrap_score(frame_sequences, fixed, config)
    run = {
        "name": name,
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "benchmark_version": config["version"],
        "model": str(model_path),
        "model_sha256": file_hash(model_path),
        "datasets": [d.name for d in args.datasets],
        "frames": len(frame_results),
        "machine": cpu_name(),
        "commit": git_commit(),
        "pipeline": {
            "planning_config": args.planning_config,
            "odometry": args.odometry,
            "field_of_view": args.field_of_view,
        },
        "score": scored["score"],
        "score_interval": interval,
        "rating": rating(scored["score"], config)
        if gates["passed"]
        else "nicht gewertet",
        "score_parts": scored["parts"],
        "not_measured": scored["missing"],
        "gates": gates,
        "metrics": metrics,
    }

    results_dir = args.out / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"{name}.json").write_text(json.dumps(run, indent=2, default=float))
    report = run_report(run, config)
    (results_dir / f"{name}.md").write_text(report)
    (args.out / "leaderboard.md").write_text(leaderboard(results_dir))
    print(report)
    print(f"Report: {(results_dir / f'{name}.md').resolve()}")
    print(f"Leaderboard: {(args.out / 'leaderboard.md').resolve()}")


# -------------------------------------------------------------------------------
# Spots
# -------------------------------------------------------------------------------


def frame_number(sample: object) -> int:
    """Frame number of the source rosbag from the image name (..._000485.png)."""
    found = FRAME_NUMBER.search(sample.image_path.name)
    return int(found.group(1)) if found else 0


def annotated_spot(
    pipeline: ParkingPipeline,
    view: object,
    image: np.ndarray,
    label: str,
    corners_px: np.ndarray,
) -> BenchSpot:
    """Annotation in the vehicle frame with its rectangle fit as reference."""
    visibility = np.array(corner_visibility(corners_px, image))
    corners = np.asarray(view.image_to_world(corners_px), dtype=float)
    known = visibility >= ESTIMATED  # corners on the image border are unknown
    measurement = pipeline.measure(
        ParkingSpot(corners=corners, label=label, visible=known)
    )
    return bench_spot(
        pipeline,
        label,
        corners,
        measurement,
        known=known,
        visible=visibility == VISIBLE,
    )


def detected_spot(pipeline: ParkingPipeline, spot: ParkingSpot) -> BenchSpot:
    """Detection in the vehicle frame with its rectangle fit."""
    measurement = pipeline.measure(spot)
    return bench_spot(pipeline, spot.label, spot.corners, measurement)


def bench_spot(
    pipeline: ParkingPipeline,
    label: str,
    corners: np.ndarray,
    measurement: object,
    *,
    known: np.ndarray | None = None,
    visible: np.ndarray | None = None,
) -> BenchSpot:
    """Create a BenchSpot, with the fitted pose if the geometry is reliable."""
    reliable = measurement is not None and measurement.valid
    pose = measurement.fit.pose if reliable else None
    return BenchSpot(
        label=label,
        kind=pipeline.classes[label]["kind"],
        status=pipeline.classes[label]["status"],
        corners=np.asarray(corners, dtype=float),
        center=None if pose is None else pose.position,
        yaw=None if pose is None else pose.yaw,
        known=known,
        visible=visible,
    )


# -------------------------------------------------------------------------------
# Run information
# -------------------------------------------------------------------------------


def file_hash(path: Path) -> str:
    """First 12 characters of the SHA-256 of the model file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12] if path.is_file() else "-"


def cpu_name() -> str:
    """CPU of the measuring machine (latency is only comparable on the same one)."""
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def git_commit() -> str:
    """Commit of the parking package, with "+dirty" for uncommitted changes."""
    try:
        commit = subprocess.run(
            ["git", "describe", "--always", "--dirty=+dirty"],  # noqa: S607
            cwd=PACKAGE_DIR,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "-"
    return commit


# -------------------------------------------------------------------------------
# Reports
# -------------------------------------------------------------------------------


def fmt(value: float | None, unit: str = "", digits: int = 1) -> str:
    """Format a value, "-" if not measured."""
    if value is None:
        return "-"
    return f"{value:.{digits}f}{unit}"


def pct(value: float | None) -> str:
    """Format a share as percent."""
    return "-" if value is None else f"{100 * value:.1f} %"


def run_report(run: dict, config: dict) -> str:
    """Markdown report of one run."""
    m = run["metrics"]
    interval = run["score_interval"]
    ci = (
        ""
        if interval is None
        else f" (95 %-Intervall {interval[0]:.1f} bis {interval[1]:.1f})"
    )
    lines = [
        f"# Benchmark: {run['name']}",
        "",
        f"**Score {fmt(run['score'])}{ci}: {run['rating']}**",
        "",
        "| Steckbrief | |",
        "| --- | --- |",
        f"| Datum | {run['date']} |",
        f"| Benchmark-Version | {run['benchmark_version']} |",
        f"| Modell | `{run['model']}` (SHA-256 {run['model_sha256']}) |",
        f"| Commit parking | {run['commit']} |",
        f"| Testdaten | {', '.join(run['datasets'])} ({run['frames']} Bilder) |",
        f"| Messrechner | {run['machine']} |",
        f"| Pipeline | {pipeline_options(run)} |",
        "",
        "## Gates",
        "",
        "| Gate | Metrik | Grenze | Wert | Ergebnis |",
        "| --- | --- | --- | --- | --- |",
    ]
    for gate in run["gates"]["gates"]:
        limit = f"<= {gate['max']}" if "max" in gate else f">= {gate['min']}"
        lines.append(
            f"| {gate['name']} | {gate['metric']} | {limit} | "
            f"{fmt(gate['value'], digits=3)} | {gate['state']} |"
        )
    lines += [
        "",
        "## Score",
        "",
        "| Metrik | Wert | schlecht -> gut | normiert | Gewicht |",
        "| --- | --- | --- | --- | --- |",
    ]
    for part in run["score_parts"]:
        lines.append(
            f"| {part['metric']} | {fmt(part['value'], digits=3)} | "
            f"{part['bad']} -> {part['good']} | {part['normalized']:.2f} | "
            f"{part['weight']} |"
        )
    if run["not_measured"]:
        lines += [
            "",
            "Nicht gemessen (Gewicht auf die anderen verteilt): "
            + ", ".join(run["not_measured"]),
        ]
    lines += [
        "",
        "## L1 Detektion",
        "",
        "| Klasse | annotiert | erkannt | Precision | Recall | F1 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for label, c in m["classes"].items():
        lines.append(
            f"| {label} | {c['annotated']} | {c['detected']} | {pct(c['precision'])} "
            f"| {pct(c['recall'])} | {fmt(c['f1'], digits=3)} |"
        )
    lines += [
        f"| **alle** | | | {pct(m['precision'])} | {pct(m['recall'])} | "
        f"Macro-F1 {fmt(m['macro_f1'], digits=3)} |",
        "",
        f"Zuordnung: Polygon-IoU >= {config['matching']['min_iou']} bei gleicher Art; "
        "falscher Status = Fehler beider Klassen.",
        "",
        "## L2 Geometrie",
        "",
        "| Metrik | Wert |",
        "| --- | --- |",
        "| Eckenfehler sichtbar, Median | "
        f"{fmt(m['corner_error_visible_median'], ' mm')} |",
        f"| Eckenfehler geschaetzt, Median | "
        f"{fmt(m['corner_error_estimated_median'], ' mm')} |",
    ]
    for threshold in config["pck_thresholds"]:
        lines.append(
            f"| Ecken innerhalb {threshold} mm | {pct(m[f'pck_{threshold}mm'])} |"
        )
    lines += [
        f"| Mittelpunktfehler Median / P90 | {fmt(m['center_error_median'], ' mm')} / "
        f"{fmt(m['center_error_p90'], ' mm')} |",
        f"| Winkelfehler Median | {fmt(m['yaw_error_median'], ' deg')} |",
        f"| Anteil zuverlaessiger Fits | {pct(m['valid_fit_rate'])} |",
    ]
    for name, tolerance in config["tolerances"].items():
        lines.append(
            f"| Lokalisiert ({name}: {tolerance['center']} mm / "
            f"{tolerance['yaw']} deg) | {pct(m[f'located_{name}'])} |"
        )
    lines += [
        "",
        "## L3 System (Pipeline ueber jede Sequenz, Fahrzeug-KS)",
        "",
        "| Metrik | Wert |",
        "| --- | --- |",
        f"| Zielabdeckung (Bilder mit Ziel, wenn ein freier Platz annotiert ist) | "
        f"{pct(m['target_coverage'])} |",
        "| Fehlziele (Ziel auf besetztem/gesperrtem Platz) | "
        f"{m['wrong_target_frames']} "
        f"von {m['verified_target_frames']} pruefbaren Zielbildern "
        f"({pct(m['wrong_target_rate'])}) |",
        f"| Zielwechsel je 100 Bilder | {fmt(m['target_switches_per_100'])} |",
        f"| Zeit bis zum ersten Ziel | {fmt(m['time_to_first_target_s'], ' s')} |",
        "| Bestaetigte Tracks je annotiertem Platz mit Track (nicht im Score) | "
        f"{fmt(m.get('tracks_per_tracked_spot'))} |",
        "| Plaetze mit doppeltem Track (nicht im Score) | "
        f"{pct(m.get('duplicate_spot_rate'))} |",
        "",
        "## L4 Laufzeit (Detektor + Pipeline, dieser Rechner)",
        "",
        f"Median {fmt(m['latency_median_ms'], ' ms')}, "
        f"p95 {fmt(m['latency_p95_ms'], ' ms')}",
        "",
    ]
    return "\n".join(lines)


def pipeline_options(run: dict) -> str:
    """Settings of the pipeline of a run (older runs: the defaults)."""
    options = run.get("pipeline", {})
    frame = (
        "Pose der visuellen Odometrie"
        if options.get("odometry")
        else "Fahrzeug-KS ohne Pose"
    )
    view = ", Sichtfeld wie im Node" if options.get("field_of_view") else ""
    return f"{options.get('planning_config', 'config/planning.yaml')}, {frame}{view}"


def leaderboard(results_dir: Path) -> str:
    """Markdown leaderboard of all runs (gates passed first, then by score)."""
    runs = [json.loads(p.read_text()) for p in sorted(results_dir.glob("*.json"))]
    runs.sort(key=lambda r: (not r["gates"]["passed"], -(r["score"] or 0)))
    lines = [
        "# Benchmark-Rangliste",
        "",
        "Nur Laeufe derselben Benchmark-Version und desselben Messrechners sind "
        "direkt vergleichbar. Laeufe mit nicht bestandenem Gate stehen unten.",
        "",
        "| Rang | Lauf | Score (95 %) | Bewertung | Gates | Macro-F1 | Mittelpunkt "
        "Median | Zielabdeckung | Fehlziele | p95-Latenz | Version | Datum |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, run in enumerate(runs, 1):
        m, interval = run["metrics"], run["score_interval"]
        ci = "" if interval is None else f" ({interval[0]:.0f}-{interval[1]:.0f})"
        failed = [g["name"] for g in run["gates"]["gates"] if g["state"] == "failed"]
        lines.append(
            f"| {rank} | {run['name']} | {fmt(run['score'])}{ci} | {run['rating']} | "
            f"{'ok' if not failed else ', '.join(failed)} | "
            f"{fmt(m['macro_f1'], digits=3)} "
            f"| {fmt(m['center_error_median'], ' mm')} | {pct(m['target_coverage'])} | "
            f"{m['wrong_target_frames']} | {fmt(m['latency_p95_ms'], ' ms')} | "
            f"{run['benchmark_version']} | {run['date'][:10]} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()

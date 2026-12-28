"""Side-by-side video: hand annotation (left) and the model with the pipeline (right).

Left: the annotated spots in the colour of their status (green free, red occupied,
orange blocked) with their class. Right: the same image through the detector and
the complete pipeline (fit, tracking, planning) exactly like tools/benchmark.py,
drawn like tools/compare_models_video.py (magenta raw detections, tracks, target
and path, red frame on a wrong target). Below the right tile the live matching
against the annotation (TP/FP/FN) like in the benchmark.

Usage:
    python3 src/parking/tools/annotation_vs_model_video.py \
        src/parking/data/BEV_PARKING_calib_2026-10-28/<dataset> \
        --output src/parking/runs/videos/annotation_vs_model.mp4 \
        [--model <.pt|OpenVINO folder|.hef>] [--benchmark <results/name.json>] \
        [--planning-config <yaml>] [--odometry] [--field-of-view]

--odometry and --field-of-view run the pipeline like on the vehicle (see
tools/benchmark.py), use the same options as the benchmark run of --benchmark.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from camera_preprocessing.transformation.coordinate_transform import (
    CoordinateTransform,
)

from parking.perception import model
from parking.perception.geometry import Pose2D
from parking.perception.view import create_view
from parking.pipeline import ParkingPipeline
from parking.training.dataset import cvat_labels, load_cvat_xml

PACKAGE_DIR = Path(__file__).resolve().parents[1]
STATUS_COLORS = {
    "free": (0, 200, 0),
    "occupied": (0, 0, 255),
    "blocked": (0, 165, 255),
}
LEGEND = (
    "links: Annotation (gruen frei, rot besetzt, orange gesperrt) | rechts: magenta "
    "Netz, Tracks, dick gruen Ziel + Pfad, roter Rahmen Fehlziel"
)


def _load_tool(name: str) -> object:
    """Import a script of tools/ (not a package)."""
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).with_name(f"{name}.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # needed by its dataclasses
    spec.loader.exec_module(module)
    return module


videos = _load_tool("compare_models_video")


def annotation_tile(
    image: np.ndarray,
    sample: object,
    labels: list[str],
    classes: dict,
    *,
    width: int,
    title: str,
) -> np.ndarray:
    """Draw the annotated spots of one image in a tile of the video layout.

    Returns:
        The tile (header, image, footer) like the model tile.
    """
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    overlay = canvas.copy()
    counts = dict.fromkeys(STATUS_COLORS, 0)
    for spot in sample.spots:
        label = labels[spot.class_id]
        status = classes.get(label, {}).get("status", "blocked")
        counts[status] += 1
        color = STATUS_COLORS[status]
        corners = spot.corners.round().astype(np.int32)
        cv2.fillPoly(overlay, [corners], color)
        cv2.polylines(canvas, [corners], isClosed=True, color=color, thickness=2)
    canvas = cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0)
    for spot in sample.spots:
        text = labels[spot.class_id].replace("Parking_", "")
        x, y = spot.corners.mean(axis=0).astype(int)
        cv2.putText(canvas, text, (x - 40, y), videos.FONT, 0.45, videos.WHITE, 1)

    height = round(canvas.shape[0] * width / canvas.shape[1])
    canvas = cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA)
    out = np.zeros((videos.HEADER + height + videos.FOOTER, width, 3), np.uint8)
    out[videos.HEADER : videos.HEADER + height] = canvas
    cv2.putText(out, title, (6, 16), videos.FONT, 0.5, videos.WHITE, 1)
    cv2.putText(
        out,
        "von Hand annotiert (Referenz)",
        (6, 32),
        videos.FONT,
        0.4,
        videos.GRAY,
        1,
    )
    live = (
        f"Bild: {len(sample.spots)} Plaetze | frei {counts['free']} besetzt "
        f"{counts['occupied']} gesperrt {counts['blocked']}"
    )
    cv2.putText(
        out, live, (6, videos.HEADER + height + 16), videos.FONT, 0.4, videos.WHITE, 1
    )
    return out


def main() -> None:  # noqa: PLR0915 - linear script
    """Render the video."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="CVAT export (images + XML)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="Default: model of model.yaml")
    parser.add_argument("--name", default="Modell + Pipeline", help="Right title")
    parser.add_argument(
        "--benchmark", type=Path, help="Result JSON of tools/benchmark.py (header)"
    )
    parser.add_argument("--model-config", default="config/model.yaml")
    parser.add_argument("--planning-config", default="config/planning.yaml")
    parser.add_argument("--benchmark-config", default="config/benchmark.yaml")
    parser.add_argument("--fps", type=float, default=3.0, help="Video frame rate")
    parser.add_argument("--source-fps", type=float, default=30.0)
    parser.add_argument("--tile-width", type=int, default=720)
    parser.add_argument(
        "--odometry", action="store_true", help="Pose of the visual odometry"
    )
    parser.add_argument(
        "--field-of-view", action="store_true", help="Field of view like the node"
    )
    args = parser.parse_args()

    model_config = yaml.safe_load((PACKAGE_DIR / args.model_config).read_text())
    planning = yaml.safe_load((PACKAGE_DIR / args.planning_config).read_text())
    benchmark_config = yaml.safe_load((PACKAGE_DIR / args.benchmark_config).read_text())
    view = create_view(videos.VIEW, CoordinateTransform(), model_config)
    detector = model.create_model(str(PACKAGE_DIR), args.model_config, view)
    model_path = (
        args.model.resolve()
        if args.model
        else PACKAGE_DIR / detector.detector_config["model_path"]
    )
    if args.model:
        detector._load_model(model_path)
    summary = (
        videos.benchmark_summary(
            {"benchmark": args.benchmark.stem}, model_path, args.benchmark.parent
        )
        if args.benchmark
        else [(model_path.name, videos.GRAY)]
    )
    tile = videos.Tile(
        name=args.name,
        detector=detector,
        pipeline=ParkingPipeline(planning),
        summary=summary,
    )
    config = {
        "show": {"ground_truth": False, "detections": True, "pipeline": True},
        "video": {"tile_width": args.tile_width, "source_fps": args.source_fps},
    }

    xml_files = sorted(args.dataset.glob("annotations*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No annotations*.xml in {args.dataset}")
    labels = cvat_labels(xml_files[0])
    samples = [s for f in xml_files for s in load_cvat_xml(f, args.dataset, labels)]
    samples.sort(key=videos.bench.frame_number)

    border = int(model_config.get("visibility_border", 8))
    odometry = None
    if args.odometry:
        from visual_odometry import VisualOdometry  # noqa: PLC0415 - tools/

        vehicle = tile.pipeline.vehicle
        odometry = VisualOdometry(
            view, vehicle.footprint(Pose2D(vehicle.rear_axle_x, 0, 0))
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for index, sample in enumerate(samples):
        image = cv2.imread(str(sample.image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(sample.image_path)
        right = videos.draw_tile(
            tile,
            image,
            sample,
            labels,
            view,
            config=config,
            benchmark_config=benchmark_config,
            vehicle_pose=None if odometry is None else odometry.update(image),
            field_of_view=view.field_of_view(image, border)
            if args.field_of_view
            else None,
        )
        left = annotation_tile(
            image,
            sample,
            labels,
            planning["classes"],
            width=args.tile_width,
            title="Haendische Annotation",
        )
        title = (
            f"{args.dataset.name} | Bild {index + 1}/{len(samples)} "
            f"({sample.image_path.name})"
        )
        frame = videos.compose([left, right], 2, title)
        frame[18 : videos.TOP] = 0  # replace the legend of compare_models_video
        cv2.putText(frame, LEGEND, (6, 29), videos.FONT, 0.4, videos.GRAY, 1)
        if writer is None:
            size = (frame.shape[1], frame.shape[0])
            writer = cv2.VideoWriter(
                str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, size
            )
            if not writer.isOpened():
                raise RuntimeError(f"Cannot write the video {args.output}")
        writer.write(frame)
    if writer is not None:
        writer.release()
    counts = tile.counts
    print(
        f"{len(samples)} Bilder | TP {counts['tp']} FP {counts['fp']} FN "
        f"{counts['fn']} | Fehlziele {tile.wrong}/{tile.targets}"
    )
    print(f"Video: {args.output}")


if __name__ == "__main__":
    main()

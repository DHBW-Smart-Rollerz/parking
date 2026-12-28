"""Comparison video of several parking spot models on the same dataset.

Every model gets one tile of a grid. In each tile the images of the dataset run
through the detector and the complete pipeline (rectangle fit, tracking, planning),
exactly like in tools/benchmark.py. Above each tile its benchmark result
(docs/benchmark/results/<name>.json), below it the live values of the current image.

What is drawn (switch it in the config, section show):
- thin white: annotated spots (ground truth)
- magenta: raw detections of the network with class and score
- green/red/orange: tracked spots (free/occupied/blocked), thick if confirmed
- thick green + yellow/magenta line: target spot and planned path
- red frame "FEHLZIEL": the target lies on an annotated occupied/blocked spot

Everything (dataset, models, layout) is set in config/compare_video.yaml; copy it to
compare other models or datasets.

Usage:
    python3 src/parking/tools/compare_models_video.py \
        [--config src/parking/config/compare_video.yaml] [--output video.mp4] \
        [--max-images 60]
"""

from __future__ import annotations

import argparse
import importlib.util
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml
from camera_preprocessing.transformation.coordinate_transform import (
    CoordinateTransform,
)

from parking.evaluation.benchmark import FREE, classify_target, evaluate_frame
from parking.perception import model, visualization
from parking.perception.view import create_view
from parking.pipeline import ParkingPipeline
from parking.training.dataset import cvat_labels, load_cvat_xml

PACKAGE_DIR = Path(__file__).resolve().parents[1]
VIEW = "parking_bev"
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
GRAY = (170, 170, 170)
RED = (0, 0, 255)
GREEN = (0, 200, 0)
ORANGE = (0, 165, 255)
HEADER = 66  # px above each tile: name and benchmark result
FOOTER = 24  # px below each tile: values of the current image
TOP = 34  # px above the grid: dataset, image and legend
LEGEND = (
    "weiss: Annotation | magenta: Netz | gruen/rot/orange: Track frei/besetzt/gesperrt"
    " | dick gruen: Ziel | roter Rahmen: Fehlziel"
)


def _load_benchmark_tool() -> object:
    """Import tools/benchmark.py (not a package) for its spot helpers."""
    spec = importlib.util.spec_from_file_location(
        "benchmark_tool", Path(__file__).with_name("benchmark.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = _load_benchmark_tool()


@dataclass
class Tile:
    """One model of the video with its own pipeline and running counters."""

    name: str
    detector: object
    pipeline: ParkingPipeline
    summary: list[tuple[str, tuple]]  # Header lines (text, color)
    targets: int = 0
    wrong: int = 0
    counts: dict = field(default_factory=lambda: {"tp": 0, "fp": 0, "fn": 0})


def resolve(path: str | Path) -> Path:
    """Path relative to the package directory (absolute paths stay)."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else PACKAGE_DIR / path


def benchmark_summary(entry: dict, model_path: Path, results: Path) -> list:
    """Header lines of a tile from its benchmark result.

    Returns:
        Lines as (text, color): score and gates, detection, geometry and targets.
    """
    name = entry.get("benchmark")
    if not name:
        return [("kein Benchmark angegeben", GRAY)]
    path = results / f"{name}.json"
    if not path.is_file():
        return [(f"kein Benchmark: {name}.json fehlt", GRAY)]
    run = yaml.safe_load(path.read_text())  # JSON is valid YAML
    metrics = run["metrics"]
    failed = [
        g["name"].split()[0] for g in run["gates"]["gates"] if g["state"] != "passed"
    ]
    gates = "Gates ok" if not failed else "Gates nicht bestanden: " + ",".join(failed)
    blocked = metrics["classes"].get("Parking_90_gesperrt", {})
    lines = [
        (f"Score {run['score']:.1f} | {gates}", GREEN if not failed else ORANGE),
        (
            f"Macro-F1 {metrics['macro_f1']:.3f} | 90 gesperrt R "
            f"{blocked.get('recall', 0):.0%} P {blocked.get('precision', 0):.0%}",
            WHITE,
        ),
        (
            f"Mitte {metrics['center_error_median']:.1f} mm | Fehlziele "
            f"{metrics['wrong_target_frames']}/{metrics['target_frames']}",
            WHITE if metrics["wrong_target_frames"] == 0 else ORANGE,
        ),
    ]
    if run.get("model_sha256") not in {None, "-", bench.file_hash(model_path)}:
        lines[0] = (lines[0][0] + " (anderes Modell!)", RED)
    return lines


def create_tiles(config: dict, view: object) -> list[Tile]:
    """Load the models of the config, each with its own pipeline."""
    planning = yaml.safe_load(resolve(config["planning_config"]).read_text())
    results = resolve(config["benchmark_results"])
    tiles = []
    for entry in config["models"]:
        model_path = resolve(entry["path"])
        if not model_path.exists():
            raise FileNotFoundError(f"Model of {entry['name']}: {model_path}")
        detector = model.create_model(
            str(PACKAGE_DIR), str(config["model_config"]), view
        )
        detector._load_model(model_path)
        tiles.append(
            Tile(
                name=entry["name"],
                detector=detector,
                pipeline=ParkingPipeline(planning),
                summary=benchmark_summary(entry, model_path, results),
            )
        )
        print(f"Loaded {entry['name']}: {model_path}")
    return tiles


def draw_tile(
    tile: Tile,
    image: np.ndarray,
    sample: object,
    labels: list[str],
    view: object,
    *,
    config: dict,
    benchmark_config: dict,
    vehicle_pose: object = None,
    field_of_view: object = None,
) -> np.ndarray:
    """Run the model and the pipeline on one image and draw the tile.

    vehicle_pose and field_of_view are passed to ParkingPipeline.update (None: vehicle
    frame without pose, everything visible).
    """
    show = config["show"]
    stamp = bench.frame_number(sample) / config["video"]["source_fps"]
    spots = tile.detector.predict(image)
    result = tile.pipeline.update(
        spots, vehicle_pose, stamp=stamp, field_of_view=field_of_view
    )
    classes = tile.pipeline.classes

    if show["pipeline"]:
        canvas = visualization.draw_parking(image, result, view, tile.pipeline.vehicle)
    else:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if show["ground_truth"]:
        for annotation in sample.spots:
            corners = annotation.corners.round().astype(np.int32)
            cv2.polylines(canvas, [corners], isClosed=True, color=WHITE, thickness=1)
    if show["detections"]:
        visualization.draw_detections(canvas, spots, view)

    # Live values like in the benchmark: matching and status at the target
    annotations = [
        bench.annotated_spot(tile.pipeline, view, image, labels[a.class_id], a.corners)
        for a in sample.spots
        if labels[a.class_id] in classes
    ]
    detections = [bench.detected_spot(tile.pipeline, spot) for spot in spots]
    frame = evaluate_frame(annotations, detections, benchmark_config)
    for key in ("tp", "fp", "fn"):
        tile.counts[key] += sum(getattr(frame, key).values())
    status = None
    if result.target is not None:
        tile.targets += 1
        status = classify_target(
            result.target.spot.position,
            result.target.track.kind,
            annotations,
            benchmark_config["matching"]["target_gate"],
        )
    wrong = status is not None and status != FREE
    tile.wrong += wrong

    width = config["video"]["tile_width"]
    height = round(canvas.shape[0] * width / canvas.shape[1])
    canvas = cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA)
    if wrong:
        cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), RED, 6)
        cv2.putText(
            canvas, f"FEHLZIEL ({status})", (12, height - 14), FONT, 0.7, RED, 2
        )

    out = np.zeros((HEADER + height + FOOTER, width, 3), np.uint8)
    out[HEADER : HEADER + height] = canvas
    cv2.putText(out, tile.name, (6, 16), FONT, 0.5, WHITE, 1)
    for row, (text, color) in enumerate(tile.summary):
        cv2.putText(out, text, (6, 32 + 15 * row), FONT, 0.4, color, 1)
    counts = tile.counts
    live = (
        f"Bild: TP {sum(frame.tp.values())} FP {sum(frame.fp.values())} "
        f"FN {sum(frame.fn.values())} | bisher TP {counts['tp']} FP {counts['fp']} "
        f"FN {counts['fn']} | Fehlziele {tile.wrong}/{tile.targets}"
    )
    cv2.putText(
        out, live, (6, HEADER + height + 16), FONT, 0.4, RED if wrong else WHITE, 1
    )
    return out


def compose(tiles: list[np.ndarray], columns: int, title: str) -> np.ndarray:
    """Arrange the tiles in a grid below a title bar."""
    tile_h, tile_w = tiles[0].shape[:2]
    rows = math.ceil(len(tiles) / columns)
    grid = np.zeros((TOP + rows * tile_h, columns * tile_w, 3), np.uint8)
    for index, tile in enumerate(tiles):
        row, column = divmod(index, columns)
        y, x = TOP + row * tile_h, column * tile_w
        grid[y : y + tile_h, x : x + tile_w] = tile
        cv2.rectangle(grid, (x, y), (x + tile_w - 1, y + tile_h - 1), (60, 60, 60), 1)
    cv2.putText(grid, title, (6, 14), FONT, 0.45, WHITE, 1)
    cv2.putText(grid, LEGEND, (6, 29), FONT, 0.4, GRAY, 1)
    return grid


def main() -> None:
    """Render the comparison video."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=PACKAGE_DIR / "config" / "compare_video.yaml"
    )
    parser.add_argument("--output", type=Path, help="Default: output of the config")
    parser.add_argument("--max-images", type=int, help="Default: from the config")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    video = config["video"]
    if args.max_images is not None:
        video["max_images"] = args.max_images
    benchmark_config = yaml.safe_load(resolve(config["benchmark_config"]).read_text())
    model_config = yaml.safe_load(resolve(config["model_config"]).read_text())
    view = create_view(VIEW, CoordinateTransform(), model_config)
    tiles = create_tiles(config, view)

    dataset = resolve(config["dataset"])
    xml_files = sorted(dataset.glob("annotations*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No annotations*.xml in {dataset}")
    labels = cvat_labels(xml_files[0])
    samples = [s for f in xml_files for s in load_cvat_xml(f, dataset, labels)]
    samples.sort(key=bench.frame_number)
    if video["max_images"]:
        samples = samples[: video["max_images"]]

    output = resolve(args.output or config["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for index, sample in enumerate(samples):
        image = cv2.imread(str(sample.image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(sample.image_path)
        rendered = [
            draw_tile(
                tile,
                image,
                sample,
                labels,
                view,
                config=config,
                benchmark_config=benchmark_config,
            )
            for tile in tiles
        ]
        if index % video["every"]:
            continue  # The pipelines have seen the image (tracking), not the video
        title = (
            f"{dataset.name} | Bild {index + 1}/{len(samples)} "
            f"({sample.image_path.name})"
        )
        grid = compose(rendered, video["columns"], title)
        if writer is None:
            size = (grid.shape[1], grid.shape[0])
            writer = cv2.VideoWriter(
                str(output), cv2.VideoWriter_fourcc(*"mp4v"), video["fps"], size
            )
            if not writer.isOpened():
                raise RuntimeError(f"Cannot write the video {output}")
        writer.write(grid)
        if (index + 1) % 25 == 0:
            print(f"{index + 1}/{len(samples)} images")
    if writer is not None:
        writer.release()

    print("\nFehlziele / Bilder mit Ziel in diesem Video:")
    for tile in tiles:
        print(f"  {tile.name}: {tile.wrong}/{tile.targets}")
    print(f"Video: {output}")


if __name__ == "__main__":
    main()

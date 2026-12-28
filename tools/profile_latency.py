"""Latency of the parking perception per stage, like the node, on a test drive.

Runs the detector and the pipeline (incl. the field of view of the tracker, as
parking_perception_node does) on the images of a dataset folder and prints median,
p95 and maximum per stage:

- network:  the Hailo-8 (HEF) or, for the other backends, the whole predict call
- decode:   decoding, NMS and scaling of the Hailo outputs (CPU)
- spots:    px -> vehicle frame and visibility of the corners
- pipeline: rectangle fit, tracking, checks and path planning
- total:    image -> path (without ROS transport and camera_preprocessing)

    source install/setup.zsh
    python3 src/parking/tools/profile_latency.py \
        src/parking/data/BEV_PARKING_calib_2026-10-28/<test drive folder> \
        --model src/parking/models/yolo_pose_parking_bev_2026-12-20.hef

--fake-chip <model>.onnx runs a .hef without Hailo (e.g. on a laptop): the front
part of the ONNX model (up to the 9 head convolutions) is computed once per image
with OpenVINO and cached, so "network" is only a lookup and the other stages show
the CPU time of this machine. The pipeline runs without the vehicle pose, like the
benchmark. Use the same Python and OPENBLAS_NUM_THREADS=1 as the node.
"""

from __future__ import annotations

import argparse
import os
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

from parking.perception import model
from parking.perception.view import create_view
from parking.pipeline import ParkingPipeline

PACKAGE_DIR = Path(__file__).resolve().parents[1]
VIEW = "parking_bev"
# Outputs of the 9 head convolutions (tools/hailo/compile_hef.py)
END_NODES = [
    name
    for scale in range(3)
    for name in (
        f"/model.23/cv2.{scale}/cv2.{scale}.2/Conv",
        f"/model.23/cv3.{scale}/cv3.{scale}.2/Conv",
        f"/model.23/cv4_kpts.{scale}/Conv",
    )
]


class FakeChip:
    """Front part of the ONNX model with OpenVINO in place of the Hailo-8, cached."""

    def __init__(self, onnx_path: Path) -> None:
        """Cuts the ONNX model at the head convolutions and compiles it.

        Args:
            onnx_path (Path): full ONNX model of the HEF (1 or 3 input channels)
        """
        import onnx  # noqa: PLC0415 - only for this option
        import openvino as ov  # noqa: PLC0415

        graph = onnx.load(onnx_path).graph
        outputs = {n.name: n.output[0] for n in graph.node}
        front = Path("/tmp") / f"{onnx_path.stem}_front.onnx"  # noqa: S108 - cache
        onnx.utils.extract_model(
            str(onnx_path), str(front), ["images"], [outputs[n] for n in END_NODES]
        )
        self._model = ov.Core().compile_model(str(front), "CPU")
        self.channels = graph.input[0].type.tensor_type.shape.dim[1].dim_value
        self._cache: dict[bytes, list[np.ndarray]] = {}

    def __call__(self, image: np.ndarray) -> list[np.ndarray]:
        """Outputs (H, W, C) for a letterboxed uint8 image (H, W, channels)."""
        key = image[::7, ::7].tobytes()
        if key not in self._cache:
            tensor = image.transpose(2, 0, 1)[None].astype(np.float32) / 255
            self._cache[key] = [
                o[0].transpose(1, 2, 0).copy() for o in self._model(tensor).values()
            ]
        return self._cache[key]


class TimedRunner:
    """Measures the calls of the Hailo runner."""

    def __init__(self, runner: object) -> None:
        """Wraps the runner."""
        self.runner = runner
        self.channels = getattr(runner, "channels", 3)
        self.last = 0.0

    def __call__(self, image: np.ndarray) -> list[np.ndarray]:
        """Runs the wrapped runner and stores its time in ms."""
        start = time.perf_counter()
        outputs = self.runner(image)  # type: ignore[operator]
        self.last = 1000 * (time.perf_counter() - start)
        return outputs


def main() -> None:  # noqa: PLR0915 - linear script
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="Folder with the PNG images")
    parser.add_argument("--model", type=Path, help="Default: model of model.yaml")
    parser.add_argument("--model-config", default="config/model.yaml")
    parser.add_argument("--planning-config", default="config/planning.yaml")
    parser.add_argument(
        "--fake-chip", type=Path, help="ONNX model in place of the Hailo-8 (cached)"
    )
    parser.add_argument("--repeat", type=int, default=2, help="Passes over the data")
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()

    model_config = yaml.safe_load((PACKAGE_DIR / args.model_config).read_text())
    planning = yaml.safe_load((PACKAGE_DIR / args.planning_config).read_text())
    view = create_view(VIEW, CoordinateTransform(), model_config)
    if args.fake_chip:  # Replace the Hailo device before the model is loaded
        from parking.perception import hailo_network  # noqa: PLC0415

        chip = FakeChip(args.fake_chip.resolve())
        hailo_network.HailoRunner = lambda _path: chip  # type: ignore[assignment]
    detector = model.create_model(str(PACKAGE_DIR), args.model_config, view)
    if args.model:
        detector._load_model(args.model.resolve())
    network = detector.network
    hailo = hasattr(network, "detect")
    if hailo:
        network._runner = TimedRunner(network._runner)
    border = int(model_config.get("visibility_border", 8))

    images = [
        cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        for path in sorted(args.dataset.rglob("*.png"))
    ]
    if not images:
        parser.error(f"no PNG images in {args.dataset}")
    # Warm-up (first inference compiles/configures), the fake chip computes and
    # caches the outputs of every image
    for image in images if args.fake_chip else images[:5]:
        detector.predict(image)

    times: dict[str, list[float]] = {
        k: [] for k in ("network", "decode", "spots", "pipeline", "total")
    }
    for _ in range(args.repeat):
        pipeline = ParkingPipeline(planning)
        for index, image in enumerate(images):
            start = time.perf_counter()
            if hailo:
                detections = network.detect(image, conf=detector.cfg["score_threshold"])
                detected = time.perf_counter()
                chip_ms = network._runner.last
                spots = detector.to_spots(image, detections)
            else:
                spots = detector.predict(image)
            converted = time.perf_counter()
            pipeline.update(
                spots,
                stamp=index / args.fps,
                field_of_view=view.field_of_view(image, border),
            )
            end = time.perf_counter()
            if hailo:
                times["network"].append(chip_ms)
                times["decode"].append(1000 * (detected - start) - chip_ms)
                times["spots"].append(1000 * (converted - detected))
            else:
                times["network"].append(1000 * (converted - start))
            times["pipeline"].append(1000 * (end - converted))
            times["total"].append(1000 * (end - start))

    print(f"{len(images)} images x {args.repeat}, model {args.model or 'model.yaml'}")
    if args.fake_chip:
        print("network = cached outputs of the fake chip (not the Hailo-8)")
    print(f"{'stage':10s} {'median':>8s} {'p95':>8s} {'max':>8s}  (ms)")
    for stage, values in times.items():
        if values:
            print(
                f"{stage:10s} {np.median(values):8.2f} "
                f"{np.percentile(values, 95):8.2f} {np.max(values):8.2f}"
            )


if __name__ == "__main__":
    main()

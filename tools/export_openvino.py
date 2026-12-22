"""Exports a trained YOLO pose model to OpenVINO for the CPU/iGPU of the NUC.

The parking_perception_node loads the exported folder like a .pt file (Ultralytics
selects the OpenVINO backend), set yolo_pose.parking_bev.model_path in
config/model.yaml to the folder and image_size to the size of the export.

The parking bird's eye view is 800 x 717 px. A static export of 736 x 800 (height x
width, multiple of 32) needs about 8 % less computation than 800 x 800.

Usage:
    python3 src/parking/tools/export_openvino.py \
        src/parking/models/yolo_pose_parking_bev.pt [--imgsz 736 800] [--half] \
        [--int8 --data <data.yaml>]

Then compare with the benchmark (tools/benchmark.py --model <folder>).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    """Export the model."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path, help="Trained model (best.pt)")
    parser.add_argument(
        "--imgsz",
        type=int,
        nargs="+",
        default=[736, 800],
        help="Input size: one value (square) or height width",
    )
    parser.add_argument("--half", action="store_true", help="FP16 weights")
    parser.add_argument(
        "--int8",
        action="store_true",
        help="INT8 quantization (needs nncf and --data for the calibration images)",
    )
    parser.add_argument("--data", type=Path, help="data.yaml of the YOLO export")
    args = parser.parse_args()

    imgsz = args.imgsz[0] if len(args.imgsz) == 1 else args.imgsz
    exported = YOLO(str(args.model), task="pose").export(
        format="openvino",
        imgsz=imgsz,
        half=args.half,
        int8=args.int8,
        data=str(args.data) if args.data else None,
        dynamic=False,
    )
    size = "x".join(str(v) for v in args.imgsz)
    print(f"Exported to {exported} (input {size}), set image_size: {args.imgsz}")


if __name__ == "__main__":
    main()

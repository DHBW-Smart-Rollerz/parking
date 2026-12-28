"""Compiles a 1-channel (gray) YOLO pose ONNX model to a Hailo-8 HEF.

Like compile_hef.py (same end nodes, decoding model, 16 bit keypoint branch), but for
the ONNX of export_onnx_1ch.py: the HEF takes the gray bird's eye view directly
(UINT8 NHWC (H, W, 1), normalization /255 on the chip), letterboxed to the input
size of the ONNX. The calibration images are preprocessed the same way.

    PYTHONPATH= ~/hailo_dfc/bin/python3 tools/hailo/compile_hef_1ch.py \
        models/yolo_pose_parking_bev_2026-12-20_576x640_1ch.onnx \
        data/yolo/parking_bev_2026-12-20/images/val

Writes <model>_kpt16.hef (with --kpt-16bit none <model>.hef, or --out) and its
<hef>_hailo_decode.onnx next to the ONNX model, the .har files into
runs/hailo/<hef name>/. --script adds lines to the model script (e.g.
"performance_param(compiler_optimization_level=max)").
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compile_hef import (
    END_NODES,
    compile_hef,
    decode_path,
    export_decode,
    keypoint_layers,
    letterbox,
)


def calibration_set_gray(
    folder: Path, height: int, width: int, count: int, seed: int
) -> np.ndarray:
    """Loads calibration images as the 1-channel network sees them (0-255, NHWC).

    Args:
        folder (Path): folder with the images of the validation split
        height (int): network input height in px
        width (int): network input width in px
        count (int): number of images (random subset, 0: all)
        seed (int): seed of the random subset

    Returns:
        np.ndarray: float32 array of shape (count, height, width, 1)
    """
    paths = sorted(p for p in folder.iterdir() if p.suffix in {".png", ".jpg"})
    if not paths:
        raise FileNotFoundError(f"no images in {folder}")
    if 0 < count < len(paths):
        rng = np.random.default_rng(seed)
        paths = [paths[i] for i in sorted(rng.choice(len(paths), count, replace=False))]
    data = np.empty((len(paths), height, width, 1), np.float32)
    for i, path in enumerate(paths):
        # Same subset and letterbox as compile_hef.py, one of the 3 equal channels
        image = cv2.cvtColor(
            cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR
        )
        data[i, ..., 0] = letterbox(image, height, width)[..., 0]
    return data


def main() -> None:
    """Parses, quantizes and compiles the model."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("onnx", type=Path, help="1-channel ONNX (export_onnx_1ch.py)")
    parser.add_argument("calib_images", type=Path, help="Folder with validation images")
    parser.add_argument("--hw-arch", default="hailo8")
    parser.add_argument("--calib-size", type=int, default=128, help="0: all images")
    parser.add_argument("--optimization-level", type=int, default=1)
    parser.add_argument(
        "--kpt-16bit", choices=("none", "output", "branch"), default="branch"
    )
    parser.add_argument("--script", action="append", default=[], help="Script line")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--from-har", type=Path, help="Compile a quantized HAR")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="HEF path")
    args = parser.parse_args()

    name = args.onnx.stem
    suffix = "_kpt16" if args.kpt_16bit == "branch" else ""
    hef_path = args.out or args.onnx.with_name(f"{name}{suffix}.hef")
    work = Path(__file__).resolve().parents[2] / "runs" / "hailo" / hef_path.stem
    work.mkdir(parents=True, exist_ok=True)
    export_decode(args.onnx, decode_path(hef_path))

    import onnx  # noqa: PLC0415 - only needed here
    from hailo_sdk_client import ClientRunner  # noqa: PLC0415 - only in the DFC venv

    shape = [
        d.dim_value
        for d in onnx.load(args.onnx).graph.input[0].type.tensor_type.shape.dim
    ]
    _, channels, height, width = shape
    if channels != 1:
        raise ValueError(f"expected a 1-channel model, input is {shape}")
    print(f"input {shape}, end nodes {len(END_NODES)}, HEF {hef_path}")

    if args.from_har:
        runner = ClientRunner(har=str(args.from_har), hw_arch=args.hw_arch)
        if args.script:
            # Allocation commands only (append works only on a native model)
            runner.load_model_script("\n".join(args.script) + "\n")
        compile_hef(runner, hef_path, work / f"{hef_path.stem}_compiled.har")
        return

    runner = ClientRunner(hw_arch=args.hw_arch)
    runner.translate_onnx_model(
        str(args.onnx),
        name,
        start_node_names=["images"],
        end_node_names=END_NODES,
        net_input_shapes={"images": shape},
    )
    runner.save_har(str(work / f"{hef_path.stem}_parsed.har"))

    # Normalization (/255) runs on the chip, the HEF takes gray uint8 images
    script = (
        "normalization1 = normalization([0.0], [255.0])\n"
        f"model_optimization_flavor(optimization_level={args.optimization_level}, "
        "compression_level=0)\n"
    )
    if args.kpt_16bit != "none":
        layers = keypoint_layers(runner.get_hn_dict()["layers"], args.kpt_16bit)
        script += f"quantization_param([{', '.join(layers)}], precision_mode=a16_w16)\n"
    script += "".join(f"{line}\n" for line in args.script)
    print(script)
    runner.load_model_script(script)
    calib = calibration_set_gray(
        args.calib_images, height, width, args.calib_size, args.seed
    )
    print(f"calibration set {calib.shape}")
    runner.optimize(calib)
    runner.save_har(str(work / f"{hef_path.stem}_quantized.har"))
    if args.no_compile:
        return

    compile_hef(runner, hef_path, work / f"{hef_path.stem}_compiled.har")


if __name__ == "__main__":
    main()

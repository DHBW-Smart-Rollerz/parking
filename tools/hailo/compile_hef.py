"""Compiles the YOLO pose ONNX model to a Hailo-8 HEF.

Runs in the virtual environment of the Hailo Dataflow Compiler (not in the ROS
Python): the network is cut before the YOLO decoding (9 head convolutions: box,
class and keypoint output per scale), quantized to INT8 with images of the
validation split and compiled for Hailo-8. The decoding runs on the CPU.

    source ~/hailo_dfc/bin/activate
    python3 tools/hailo/compile_hef.py \
        models/yolo_pose_parking_bev_2026-12-20.onnx \
        data/yolo/parking_bev_2026-12-20/images/val

Writes <model>.hef next to the ONNX model and the intermediate .har files into
runs/hailo/<model>/. Measure on the NUC with `hailortcli benchmark <model>.hef`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

# Outputs of the YOLO pose head before the decoding, per scale (stride 8, 16, 32):
# box (4), class scores (classes), keypoints (4 corners x 3)
END_NODES = [
    name
    for scale in range(3)
    for name in (
        f"/model.23/cv2.{scale}/cv2.{scale}.2/Conv",
        f"/model.23/cv3.{scale}/cv3.{scale}.2/Conv",
        f"/model.23/cv4_kpts.{scale}/Conv",
    )
]
PAD_VALUE = 114  # letterbox colour of Ultralytics


def letterbox(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Scales and pads an image like Ultralytics LetterBox (centre, value 114).

    Args:
        image (np.ndarray): BGR image
        height (int): network input height in px
        width (int): network input width in px

    Returns:
        np.ndarray: BGR image of shape (height, width, 3)
    """
    h, w = image.shape[:2]
    scale = min(height / h, width / w)
    new_w, new_h = round(w * scale), round(h * scale)
    if (new_w, new_h) != (w, h):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = (width - new_w) / 2, (height - new_h) / 2
    top, bottom = round(pad_h - 0.1), round(pad_h + 0.1)
    left, right = round(pad_w - 0.1), round(pad_w + 0.1)
    return cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3
    )


def calibration_set(
    folder: Path, height: int, width: int, count: int, seed: int
) -> np.ndarray:
    """Loads calibration images as the network sees them (RGB, 0-255, NHWC).

    Args:
        folder (Path): folder with the images of the validation split
        height (int): network input height in px
        width (int): network input width in px
        count (int): number of images (random subset, 0: all)
        seed (int): seed of the random subset

    Returns:
        np.ndarray: float32 array of shape (count, height, width, 3)
    """
    paths = sorted(p for p in folder.iterdir() if p.suffix in {".png", ".jpg"})
    if not paths:
        raise FileNotFoundError(f"no images in {folder}")
    if 0 < count < len(paths):
        rng = np.random.default_rng(seed)
        paths = [paths[i] for i in sorted(rng.choice(len(paths), count, replace=False))]
    data = np.empty((len(paths), height, width, 3), np.float32)
    for i, path in enumerate(paths):
        # Like the node: grayscale -> BGR, Ultralytics then converts BGR -> RGB
        image = cv2.cvtColor(
            cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR
        )
        data[i] = cv2.cvtColor(letterbox(image, height, width), cv2.COLOR_BGR2RGB)
    return data


def main() -> None:
    """Parses, quantizes and compiles the model."""
    from hailo_sdk_client import ClientRunner  # noqa: PLC0415 - only in the DFC venv

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("onnx", type=Path, help="ONNX model of the Ultralytics export")
    parser.add_argument("calib_images", type=Path, help="Folder with validation images")
    parser.add_argument("--hw-arch", default="hailo8")
    parser.add_argument("--calib-size", type=int, default=128, help="0: all images")
    parser.add_argument(
        "--optimization-level",
        type=int,
        default=1,
        help="0-4; 2 and higher fine-tune and are slow without GPU",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="HEF path (default: next to the ONNX)")
    args = parser.parse_args()

    name = args.onnx.stem
    work = Path(__file__).resolve().parents[2] / "runs" / "hailo" / name
    work.mkdir(parents=True, exist_ok=True)
    hef_path = args.out or args.onnx.with_suffix(".hef")

    import onnx  # noqa: PLC0415 - only needed here

    shape = [
        d.dim_value
        for d in onnx.load(args.onnx).graph.input[0].type.tensor_type.shape.dim
    ]
    _, _, height, width = shape
    print(f"input {shape}, end nodes {len(END_NODES)}")

    runner = ClientRunner(hw_arch=args.hw_arch)
    runner.translate_onnx_model(
        str(args.onnx),
        name,
        start_node_names=["images"],
        end_node_names=END_NODES,
        net_input_shapes={"images": shape},
    )
    runner.save_har(str(work / f"{name}_parsed.har"))

    # Normalization (/255) runs on the chip, the HEF takes RGB uint8 images
    runner.load_model_script(
        "normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])\n"
        f"model_optimization_flavor(optimization_level={args.optimization_level}, "
        "compression_level=0)\n"
    )
    calib = calibration_set(
        args.calib_images, height, width, args.calib_size, args.seed
    )
    print(f"calibration set {calib.shape}")
    runner.optimize(calib)
    runner.save_har(str(work / f"{name}_quantized.har"))

    hef = runner.compile()
    hef_path.write_bytes(hef)
    runner.save_har(str(work / f"{name}_compiled.har"))
    print(f"HEF written to {hef_path}")


if __name__ == "__main__":
    main()

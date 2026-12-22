"""Compiles the YOLO pose ONNX model to a Hailo-8 HEF.

Runs in the virtual environment of the Hailo Dataflow Compiler (not in the ROS
Python): the network is cut before the YOLO decoding (9 head convolutions: box,
class and keypoint output per scale), quantized to INT8 with images of the
validation split and compiled for Hailo-8. The decoding runs on the CPU.

    source ~/hailo_dfc/bin/activate
    python3 tools/hailo/compile_hef.py \
        models/yolo_pose_parking_bev_2026-12-20.onnx \
        data/yolo/parking_bev_2026-12-20/images/val

Writes <model>.hef and <model>_hailo_decode.onnx (the cut-off decoding, run on the
CPU by parking/perception/hailo_network.py, with the class names of the model) next
to the ONNX model and the intermediate .har files into runs/hailo/<model>/. With
--decode-only only the decoding model is written (no Dataflow Compiler needed).
Measure the network alone on the NUC with `hailortcli benchmark <model>.hef`.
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


def decode_path(hef_path: Path) -> Path:
    """Returns the path of the decoding model belonging to a HEF."""
    return hef_path.with_name(f"{hef_path.stem}_hailo_decode.onnx")


def export_decode(onnx_path: Path, out: Path) -> None:
    """Writes the part of the ONNX model after the end nodes (YOLO decoding).

    Inputs are the outputs of the 9 head convolutions (NCHW), output is output0 of
    the full model. The metadata (class names, keypoint shape, ...) is copied.

    Args:
        onnx_path (Path): full ONNX model of the Ultralytics export
        out (Path): path of the decoding model
    """
    import onnx  # noqa: PLC0415 - only needed here

    model = onnx.load(onnx_path)
    outputs = {n.name: n.output[0] for n in model.graph.node}
    onnx.utils.extract_model(
        str(onnx_path), str(out), [outputs[name] for name in END_NODES], ["output0"]
    )
    decode = onnx.load(out)
    decode.metadata_props.extend(model.metadata_props)
    onnx.save(decode, out)
    print(f"decoding model written to {out}")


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


# ONNX name parts and number of the keypoint layers (3 scales)
KPT_LAYERS = {"output": (("/cv4_kpts.",), 3), "branch": (("/cv4_kpts.", "/cv4."), 9)}


def keypoint_layers(layers: dict, part: str) -> list[str]:
    """Returns the Hailo layer names of the keypoint head.

    Args:
        layers (dict): layers of the parsed model (ClientRunner.get_hn_dict)
        part (str): "output" (3 output convolutions) or "branch" (the 3
            convolutions per scale of the keypoint branch)

    Returns:
        list[str]: layer names without the network prefix, e.g. conv64
    """
    keys, count = KPT_LAYERS[part]
    names = [
        name.split("/")[-1]
        for name, layer in layers.items()
        if layer["type"] == "conv"
        and any(key in n for key in keys for n in layer.get("original_names", []))
    ]
    if len(names) != count:
        raise ValueError(f"unexpected keypoint layers for {part}: {names}")
    return names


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


def compile_hef(runner: object, hef_path: Path, har_path: Path) -> None:
    """Compiles the quantized model and writes the HEF and the compiled HAR."""
    hef_path.write_bytes(runner.compile())
    runner.save_har(str(har_path))
    print(f"HEF written to {hef_path}")


def main() -> None:
    """Parses, quantizes and compiles the model."""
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
    parser.add_argument(
        "--kpt-16bit",
        choices=("none", "output", "branch"),
        default="branch",
        help="Keypoint layers computed in 16 bit (none: corner error doubled)",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Stop after the quantization (for tools/hailo/emulate_har.py)",
    )
    parser.add_argument(
        "--from-har",
        type=Path,
        help="Compile an already quantized HAR (skips parsing and quantization)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="HEF path (default: next to the ONNX)")
    parser.add_argument(
        "--decode-only", action="store_true", help="Only write the decoding model"
    )
    args = parser.parse_args()

    name = args.onnx.stem
    hef_path = args.out or args.onnx.with_suffix(".hef")
    work = Path(__file__).resolve().parents[2] / "runs" / "hailo" / hef_path.stem
    work.mkdir(parents=True, exist_ok=True)
    export_decode(args.onnx, decode_path(hef_path))
    if args.decode_only:
        return

    import onnx  # noqa: PLC0415 - only needed here
    from hailo_sdk_client import ClientRunner  # noqa: PLC0415 - only in the DFC venv

    shape = [
        d.dim_value
        for d in onnx.load(args.onnx).graph.input[0].type.tensor_type.shape.dim
    ]
    _, _, height, width = shape
    print(f"input {shape}, end nodes {len(END_NODES)}")

    if args.from_har:
        runner = ClientRunner(har=str(args.from_har), hw_arch=args.hw_arch)
        compile_hef(runner, hef_path, work / f"{name}_compiled.har")
        return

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
    script = (
        "normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])\n"
        f"model_optimization_flavor(optimization_level={args.optimization_level}, "
        "compression_level=0)\n"
    )
    if args.kpt_16bit != "none":
        # In INT8 the keypoint outputs have an SNR of only 13-15 dB (box and class
        # outputs 18-29 dB): the corner error doubles. 16 bit only for these layers.
        layers = keypoint_layers(runner.get_hn_dict()["layers"], args.kpt_16bit)
        script += f"quantization_param([{', '.join(layers)}], precision_mode=a16_w16)\n"
    print(script)
    runner.load_model_script(script)
    calib = calibration_set(
        args.calib_images, height, width, args.calib_size, args.seed
    )
    print(f"calibration set {calib.shape}")
    runner.optimize(calib)
    runner.save_har(str(work / f"{name}_quantized.har"))
    if args.no_compile:
        return

    compile_hef(runner, hef_path, work / f"{name}_compiled.har")


if __name__ == "__main__":
    main()

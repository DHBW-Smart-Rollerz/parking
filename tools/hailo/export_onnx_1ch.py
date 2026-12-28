"""Exports the YOLO pose model to a static 1-channel ONNX (for compile_hef_1ch.py).

The parking bird's eye view is a gray image, the node feeds it as 3 identical
channels. The first convolution then equals a convolution of the gray image with the
weights summed over the 3 input channels, so the 1-channel model is mathematically
the same network with a 3x smaller input (PCIe transfer and host conversion).

Runs in the ROS Python (Ultralytics, YOLO_AUTOINSTALL=false):

    YOLO_AUTOINSTALL=false python3 tools/hailo/export_onnx_1ch.py \
        models/yolo_pose_parking_bev_2026-12-20.pt --imgsz 576 640

Exports like the ONNX of commit 507747d (opset 11, static, simplified, batch 1) to
<model>_<H>x<W>.onnx (3 channels) and <model>_<H>x<W>_1ch.onnx next to the .pt, and
checks with onnxruntime that the outputs of the 9 head convolutions (END_NODES of
compile_hef.py) and output0 of both models are the same for gray images.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compile_hef import END_NODES

RGB = 3  # input channels of the Ultralytics export
MAX_REL_DIFF = 1e-4  # float precision
TEST_DRIVE = (
    "data/BEV_PARKING_calib_2026-10-28/BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43"
)


def export_3ch(model: Path, height: int, width: int, out: Path) -> None:
    """Static ONNX export of Ultralytics, the same arguments as the existing ONNX."""
    import tempfile  # noqa: PLC0415

    from ultralytics import YOLO  # noqa: PLC0415 - not needed for the conversion

    # Ultralytics writes <model>.onnx next to the .pt: export from a copy, so the
    # existing models/<model>.onnx is not overwritten
    tmp = Path(tempfile.mkdtemp())
    copy = tmp / model.name
    shutil.copy(model, copy)
    exported = YOLO(str(copy), task="pose").export(
        format="onnx",
        imgsz=[height, width],
        opset=11,
        simplify=True,
        dynamic=False,
        batch=1,
    )
    shutil.move(exported, out)
    shutil.rmtree(tmp)
    print(f"3-channel ONNX written to {out}")


def to_1ch(src: Path, out: Path) -> None:
    """Replaces the RGB input by a gray input (first conv weights summed).

    Args:
        src (Path): 3-channel ONNX of the Ultralytics export
        out (Path): path of the 1-channel ONNX
    """
    model = onnx.load(src)
    graph = model.graph
    (inp,) = graph.input
    first = [n for n in graph.node if inp.name in n.input]
    if len(first) != 1 or first[0].op_type != "Conv":
        raise ValueError(f"input is not consumed by one Conv: {first}")
    weight_name = first[0].input[1]
    init = next(i for i in graph.initializer if i.name == weight_name)
    weight = numpy_helper.to_array(init)
    if weight.shape[1] != RGB:
        raise ValueError(f"unexpected first conv weight {weight.shape}")
    summed = weight.sum(axis=1, keepdims=True).astype(weight.dtype)
    init.CopyFrom(numpy_helper.from_array(summed, weight_name))
    inp.type.tensor_type.shape.dim[1].dim_value = 1
    for prop in model.metadata_props:
        if prop.key == "channels":
            prop.value = "1"
    onnx.checker.check_model(model)
    onnx.save(model, out)
    print(
        f"1-channel ONNX written to {out} (first conv {weight.shape} -> {summed.shape})"
    )


def with_end_outputs(path: Path) -> bytes:
    """Model with the outputs of the END_NODES added (for the comparison)."""
    model = onnx.load(path)
    outputs = {n.name: n.output[0] for n in model.graph.node}
    for name in END_NODES:
        model.graph.output.append(onnx.ValueInfoProto(name=outputs[name]))
    return model.SerializeToString()


def verify(onnx_3ch: Path, onnx_1ch: Path, images: list[Path]) -> float:
    """Max. relative difference of all outputs of the two models on gray images."""
    import cv2  # noqa: PLC0415
    import onnxruntime as ort  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from compile_hef import letterbox  # noqa: PLC0415

    s3 = ort.InferenceSession(
        with_end_outputs(onnx_3ch), providers=["CPUExecutionProvider"]
    )
    s1 = ort.InferenceSession(
        with_end_outputs(onnx_1ch), providers=["CPUExecutionProvider"]
    )
    _, _, height, width = s1.get_inputs()[0].shape
    worst = 0.0
    for path in images:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        lb = letterbox(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), height, width)[..., 0]
        x1 = (lb.astype(np.float32) / 255.0)[None, None]
        x3 = np.repeat(x1, 3, axis=1)
        o3 = s3.run(None, {"images": x3})
        o1 = s1.run(None, {"images": x1})
        for a, b in zip(o3, o1, strict=True):
            rel = float(np.abs(a - b).max() / max(np.abs(a).max(), 1e-6))
            worst = max(worst, rel)
    print(
        f"{len(images)} images, {len(s1.get_outputs())} outputs: "
        f"max |diff| / max |out| = {worst:.2e}"
    )
    return worst


def main() -> None:
    """Exports and converts the model."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path, help="Trained model (.pt)")
    parser.add_argument("--imgsz", type=int, nargs=2, default=[736, 800], help="H W")
    parser.add_argument(
        "--images",
        type=Path,
        default=Path(__file__).resolve().parents[2] / TEST_DRIVE,
        help="Gray images for the check (first 20 PNGs, recursive)",
    )
    args = parser.parse_args()

    height, width = args.imgsz
    stem = args.model.with_suffix("")
    onnx_3ch = Path(f"{stem}_{height}x{width}.onnx")
    onnx_1ch = Path(f"{stem}_{height}x{width}_1ch.onnx")
    export_3ch(args.model, height, width, onnx_3ch)
    to_1ch(onnx_3ch, onnx_1ch)
    worst = verify(onnx_3ch, onnx_1ch, sorted(args.images.rglob("*.png"))[:20])
    if worst > MAX_REL_DIFF:
        raise SystemExit(f"outputs differ: {worst:.2e}")


if __name__ == "__main__":
    main()

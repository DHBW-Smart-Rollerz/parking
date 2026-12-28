"""Emulates a quantized 1-channel Hailo model (HAR of compile_hef_1ch.py).

Like emulate_har.py, but the network input is the gray letterboxed image
(H, W, 1). Step 1 in the Dataflow Compiler venv, step 2 in the ROS Python:

    PYTHONPATH= ~/hailo_dfc/bin/python3 tools/hailo/emulate_har_1ch.py emulate \
        runs/hailo/<hef>/<hef>_quantized.har <dataset> runs/hailo/<hef>/emu.npz
    python3 tools/hailo/emulate_har_1ch.py benchmark runs/hailo/<hef>/emu.npz \
        models/<hef>.hef <dataset> --name emu_<hef> --out runs/hailo/<hef>/bench

The outputs are looked up by the gray network input (first channel of the image
the runtime passes), so the runtime may pass 1 or 3 channels.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

TOOLS = Path(__file__).resolve().parents[1]


def gray_key(image: np.ndarray) -> str:
    """Key of a letterboxed network input: its first channel."""
    gray = image[..., 0] if image.ndim == 3 else image  # noqa: PLR2004 - HWC
    return hashlib.sha1(np.ascontiguousarray(gray).tobytes()).hexdigest()  # noqa: S324 - no security use


def emulate(har: Path, dataset: Path, out: Path, batch: int) -> None:
    """Runs the quantized emulation on all PNG images of the dataset."""
    from hailo_sdk_client import (  # noqa: PLC0415 - only in the DFC venv
        ClientRunner,
        InferenceContext,
    )

    sys.path.insert(0, str(TOOLS / "hailo"))
    from compile_hef import letterbox  # noqa: PLC0415 - script next to this one

    runner = ClientRunner(har=str(har))
    layers = runner.get_hn_dict()["layers"].values()
    shape = next(layer for layer in layers if layer["type"] == "input_layer")
    height, width, channels = shape["input_shapes"][0][1:4]
    if channels != 1:
        raise ValueError(f"not a 1-channel model: {shape['input_shapes'][0]}")
    paths = sorted(dataset.rglob("*.png"))
    images = []
    for path in paths:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        images.append(letterbox(bgr, height, width)[..., :1])
    data = np.stack(images)
    print(f"{len(images)} images {data.shape}")
    with runner.infer_context(InferenceContext.SDK_QUANTIZED) as context:
        outputs = runner.infer(context, data.astype(np.float32), batch_size=batch)
    store = {}
    for i, image in enumerate(images):
        key = gray_key(image)
        for j, output in enumerate(outputs):
            store[f"{key}/{j}"] = output[i]
    np.savez_compressed(out, **store)
    print(f"outputs written to {out}")


def benchmark(npz: Path, hef: Path, rest: list[str]) -> None:
    """Runs tools/benchmark.py with the emulated outputs in place of the chip."""
    from parking.perception import hailo_network  # noqa: PLC0415 - ROS Python

    if not hef.exists():  # otherwise the benchmark silently uses the default model
        raise FileNotFoundError(f"{hef} missing (any HEF of the same ONNX model works)")

    store = np.load(npz)
    outputs: dict[str, list[tuple[int, np.ndarray]]] = {}
    for name in store.files:
        key, index = name.split("/")
        outputs.setdefault(key, []).append((int(index), store[name]))

    class CachedRunner:
        channels = 1

        def __init__(self, _path: Path) -> None:
            pass

        def __call__(self, image: np.ndarray) -> list[np.ndarray]:
            key = gray_key(image)
            if key not in outputs:
                raise KeyError(
                    f"no emulated output for an input {image.shape}: the letterbox of "
                    "the runtime differs from compile_hef.letterbox"
                )
            return [o for _, o in sorted(outputs[key], key=lambda x: x[0])]

    hailo_network.HailoRunner = CachedRunner
    sys.path.insert(0, str(TOOLS))
    import benchmark as bench  # noqa: PLC0415 - tools/benchmark.py

    sys.argv = ["benchmark.py", *rest, "--model", str(hef)]
    bench.main()


def main() -> None:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    emu = sub.add_parser("emulate")
    emu.add_argument("har", type=Path)
    emu.add_argument("dataset", type=Path)
    emu.add_argument("out", type=Path)
    emu.add_argument("--batch", type=int, default=8)
    bench = sub.add_parser("benchmark")
    bench.add_argument("npz", type=Path)
    bench.add_argument("hef", type=Path, help="HEF path (only its decoding model)")
    args, rest = parser.parse_known_args()
    if args.command == "emulate":
        emulate(args.har, args.dataset, args.out, args.batch)
    else:
        benchmark(args.npz, args.hef, rest)


if __name__ == "__main__":
    main()

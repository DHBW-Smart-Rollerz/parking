"""Emulates a quantized Hailo model (HAR) on the test drive, without a Hailo chip.

Step 1 (Dataflow Compiler venv): runs the bit-exact emulation of the quantized
network on all images of a dataset and stores the outputs:

    PYTHONPATH= ~/hailo_dfc/bin/python3 tools/hailo/emulate_har.py emulate \
        runs/hailo/<model>/<model>_quantized.har <dataset> runs/hailo/<model>/emu.npz

Step 2 (ROS Python): runs tools/benchmark.py with these outputs in place of the
chip (accuracy only, the latency is meaningless):

    python3 tools/hailo/emulate_har.py benchmark runs/hailo/<model>/emu.npz \
        models/<model>.hef <dataset> --name emu_<model> --out runs/hailo/<model>/bench

Lets compare quantization settings in minutes instead of compiling and measuring
on the NUC each time.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

TOOLS = Path(__file__).resolve().parents[1]


def image_key(image: np.ndarray) -> str:
    """Key of a letterboxed RGB network input."""
    return hashlib.sha1(np.ascontiguousarray(image).tobytes()).hexdigest()  # noqa: S324 - no security use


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
    height, width = shape["input_shapes"][0][1:3]
    paths = sorted(dataset.rglob("*.png"))
    images = []
    for path in paths:
        bgr = cv2.cvtColor(
            cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR
        )
        images.append(cv2.cvtColor(letterbox(bgr, height, width), cv2.COLOR_BGR2RGB))
    data = np.stack(images)
    print(f"{len(images)} images {data.shape}")
    with runner.infer_context(InferenceContext.SDK_QUANTIZED) as context:
        outputs = runner.infer(context, data.astype(np.float32), batch_size=batch)
    store = {}
    for i, image in enumerate(images):
        key = image_key(image)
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
    outputs: dict[str, list[np.ndarray]] = {}
    for name in store.files:
        key, index = name.split("/")
        outputs.setdefault(key, []).append((int(index), store[name]))

    class CachedRunner:
        def __init__(self, _path: Path) -> None:
            pass

        def __call__(self, image: np.ndarray) -> list[np.ndarray]:
            return [o for _, o in sorted(outputs[image_key(image)], key=lambda x: x[0])]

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
    bench.add_argument(
        "hef", type=Path, help="HEF path (only its decoding model is used)"
    )
    args, rest = parser.parse_known_args()
    if args.command == "emulate":
        emulate(args.har, args.dataset, args.out, args.batch)
    else:
        benchmark(args.npz, args.hef, rest)


if __name__ == "__main__":
    main()

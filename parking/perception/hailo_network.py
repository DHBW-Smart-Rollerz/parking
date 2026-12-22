"""YOLO pose network on the Hailo-8 (HEF of tools/hailo/compile_hef.py).

The chip runs the network up to the 9 head convolutions. The YOLO decoding (the
cut-off rest of the ONNX graph, <model>_hailo_decode.onnx next to the HEF) runs with
OpenVINO on the CPU; NMS and scaling are the ones of Ultralytics. predict() returns
Ultralytics Results like YOLO.predict, so YoloParkingSpotModel works unchanged.
"""

from __future__ import annotations

import ast
from contextlib import ExitStack
from typing import TYPE_CHECKING

import numpy as np
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.engine.results import Results
from ultralytics.utils import nms, ops

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# Defaults of Ultralytics predict (same postprocessing as the other backends)
IOU_THRESHOLD = 0.7
MAX_DETECTIONS = 300


def decode_path(hef_path: Path) -> Path:
    """Returns the path of the decoding model belonging to a HEF."""
    return hef_path.with_name(f"{hef_path.stem}_hailo_decode.onnx")


class HailoRunner:
    """Runs a HEF on the Hailo device: RGB uint8 image -> outputs (H, W, C)."""

    def __init__(self, hef_path: Path) -> None:
        """Configures the device with the HEF and keeps it active.

        Args:
            hef_path (Path): compiled network
        """
        from hailo_platform import (  # noqa: PLC0415 - only on machines with Hailo
            HEF,
            ConfigureParams,
            FormatType,
            HailoStreamInterface,
            InferVStreams,
            InputVStreamParams,
            OutputVStreamParams,
            VDevice,
        )

        hef = HEF(str(hef_path))
        self._stack = ExitStack()
        device = self._stack.enter_context(VDevice())
        params = ConfigureParams.create_from_hef(
            hef, interface=HailoStreamInterface.PCIe
        )
        network_group = device.configure(hef, params)[0]
        self.input_name = hef.get_input_vstream_infos()[0].name
        self._pipeline = self._stack.enter_context(
            InferVStreams(
                network_group,
                InputVStreamParams.make(network_group, format_type=FormatType.UINT8),
                OutputVStreamParams.make(network_group, format_type=FormatType.FLOAT32),
            )
        )
        self._stack.enter_context(network_group.activate(network_group.create_params()))

    def __call__(self, image: np.ndarray) -> list[np.ndarray]:
        """Runs the network on one letterboxed RGB uint8 image (H, W, 3)."""
        outputs = self._pipeline.infer({self.input_name: image[None]})
        return [output[0] for output in outputs.values()]

    def close(self) -> None:
        """Releases the device."""
        self._stack.close()


class HailoPoseNetwork:
    """YOLO pose network with the interface of ultralytics.YOLO used by the node."""

    def __init__(
        self,
        hef_path: Path,
        runner: Callable[[np.ndarray], list[np.ndarray]] | None = None,
    ) -> None:
        """Loads the decoding model and configures the Hailo device.

        Args:
            hef_path (Path): compiled network; <stem>_hailo_decode.onnx must lie next
                to it
            runner (Callable | None): replaces the Hailo device (tests: same outputs
                from another backend)
        """
        import openvino as ov  # noqa: PLC0415 - only needed for this backend

        decode_file = decode_path(hef_path)
        if not decode_file.exists():
            raise FileNotFoundError(
                f"{decode_file} missing (tools/hailo/compile_hef.py --decode-only)"
            )
        core = ov.Core()
        model = core.read_model(decode_file)
        meta = self._metadata(decode_file)
        self.names: dict[int, str] = meta["names"]
        self.kpt_shape: tuple[int, int] = tuple(meta["kpt_shape"])
        self.imgsz: tuple[int, int] = tuple(meta["imgsz"])
        # Inputs (NCHW) of the decoding model, identified by their shape
        self._inputs = [
            (port.get_any_name(), tuple(port.get_shape())) for port in model.inputs
        ]
        self._decode = core.compile_model(model, "CPU")
        self._letterbox = LetterBox(self.imgsz, auto=False, stride=int(meta["stride"]))
        self._runner = runner or HailoRunner(hef_path)

    @staticmethod
    def _metadata(decode_file: Path) -> dict:
        """Reads the Ultralytics metadata stored in the decoding model."""
        import onnx  # noqa: PLC0415 - only needed for this backend

        props = {p.key: p.value for p in onnx.load(decode_file).metadata_props}
        return {
            key: ast.literal_eval(props[key])
            for key in ("names", "kpt_shape", "imgsz", "stride")
        }

    def raw(self, image: np.ndarray) -> torch.Tensor:
        """Network + decoding: letterboxed RGB uint8 image -> output0 (1, 4+nc+K*3, N).

        Args:
            image (np.ndarray): letterboxed RGB uint8 image (H, W, 3)

        Returns:
            torch.Tensor: same output as the ONNX/OpenVINO model before NMS
        """
        outputs = {}
        for output in self._runner(image):
            nchw = np.ascontiguousarray(output.transpose(2, 0, 1)[None], np.float32)
            name = next(n for n, shape in self._inputs if shape == nchw.shape)
            outputs[name] = nchw
        if len(outputs) != len(self._inputs):
            raise ValueError("outputs of the HEF do not match the decoding model")
        return torch.from_numpy(self._decode(outputs)[0])

    def predict(
        self,
        image: np.ndarray,
        imgsz: list[int] | None = None,  # noqa: ARG002 - fixed by the HEF
        conf: float = 0.25,
        verbose: bool = False,  # noqa: ARG002, FBT002 - YOLO.predict interface
    ) -> list[Results]:
        """Detects parking spots like YOLO.predict for one BGR image.

        Args:
            image (np.ndarray): BGR uint8 image
            imgsz (list[int] | None): ignored, the HEF has a fixed input size
            conf (float): score threshold of the NMS
            verbose (bool): ignored

        Returns:
            list[Results]: one Ultralytics result with boxes and keypoints
        """
        letterboxed = self._letterbox(image=image)
        preds = self.raw(np.ascontiguousarray(letterboxed[..., ::-1]))  # BGR -> RGB
        pred = nms.non_max_suppression(
            preds,
            conf,
            IOU_THRESHOLD,
            max_det=MAX_DETECTIONS,
            nc=len(self.names),
        )[0]
        shape = letterboxed.shape[:2]
        pred[:, :4] = ops.scale_boxes(shape, pred[:, :4], image.shape)
        keypoints = ops.scale_coords(
            shape, pred[:, 6:].view(len(pred), *self.kpt_shape), image.shape
        )
        return [
            Results(
                image, path="", names=self.names, boxes=pred[:, :6], keypoints=keypoints
            )
        ]

"""YOLO pose network on the Hailo-8 (HEF of tools/hailo/compile_hef.py).

The chip runs the network up to the 9 head convolutions. The rest of the YOLO26 pose
head (no DFL, no NMS-free branch) is decoded here with NumPy, only for the anchors
whose best class score is above the threshold (a few dozen of about 12000): box =
anchor -/+ (left, top, right, bottom), corners = (offset + anchor) * stride, scores
and corner confidences = sigmoid. Then the class-aware NMS and the scaling back to
the image work like Ultralytics (non_max_suppression, scale_boxes/scale_coords), so
the detections equal the ones of the ONNX/OpenVINO model.

The decoding model <model>_hailo_decode.onnx next to the HEF (the cut-off rest of
the ONNX graph) only provides the metadata (class names, keypoint shape, input
size); predict() keeps the interface of YOLO.predict for tools and tests.
"""

from __future__ import annotations

import ast
from contextlib import ExitStack
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from ultralytics.engine.results import Results

# Defaults of Ultralytics predict (same postprocessing as the other backends)
IOU_THRESHOLD = 0.7
MAX_DETECTIONS = 300
MAX_WH = 7680  # Offset per class of the class-aware NMS (Ultralytics max_wh)
PAD_VALUE = 114  # Letterbox colour of Ultralytics
STRIDES = (8, 16, 32)

# Class id, score, corners in px of the image (K, 2), confidence per corner (K,)
Detection = tuple[int, float, np.ndarray, np.ndarray]


def decode_path(hef_path: Path) -> Path:
    """Returns the path of the decoding model belonging to a HEF."""
    return hef_path.with_name(f"{hef_path.stem}_hailo_decode.onnx")


class HailoRunner:
    """Runs a HEF on the Hailo device: uint8 image (H, W, C) -> outputs (H, W, C)."""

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
        input_info = hef.get_input_vstream_infos()[0]
        self.input_name = input_info.name
        # Channels of the input: 3 (RGB) or 1 (gray, first convolution folded)
        self.channels = int(input_info.shape[-1])
        self._pipeline = self._stack.enter_context(
            InferVStreams(
                network_group,
                InputVStreamParams.make(network_group, format_type=FormatType.UINT8),
                OutputVStreamParams.make(network_group, format_type=FormatType.FLOAT32),
            )
        )
        self._stack.enter_context(network_group.activate(network_group.create_params()))

    def __call__(self, image: np.ndarray) -> list[np.ndarray]:
        """Runs the network on one letterboxed uint8 image (H, W, channels)."""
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
        keypoint_fusion_iou: float = 0.0,
    ) -> None:
        """Reads the metadata of the decoding model and configures the Hailo device.

        Args:
            hef_path (Path): compiled network; <stem>_hailo_decode.onnx must lie next
                to it
            runner (Callable | None): replaces the Hailo device (tests: same outputs
                from another backend); its attribute "channels" (default 3) is the
                number of input channels
            keypoint_fusion_iou (float): corners of a detection = mean of the
                candidates of the same class overlapping it by more than this IoU,
                weighted with their scores (0: off, the corners of the kept
                candidate). INT8 gives neighbouring anchors the same score but
                corners several px apart, the mean removes most of this noise.
        """
        decode_file = decode_path(hef_path)
        if not decode_file.exists():
            raise FileNotFoundError(
                f"{decode_file} missing (tools/hailo/compile_hef.py --decode-only)"
            )
        meta = self._metadata(decode_file)
        self.names: dict[int, str] = meta["names"]
        self.kpt_shape: tuple[int, int] = tuple(meta["kpt_shape"])
        self.imgsz: tuple[int, int] = tuple(meta["imgsz"])
        self._num_classes = len(self.names)
        num_kpt_channels = self.kpt_shape[0] * self.kpt_shape[1]
        if len({4, self._num_classes, num_kpt_channels}) != 3:  # noqa: PLR2004
            raise ValueError("outputs of the HEF can not be told apart by channels")
        # Output channels -> index of the part (box, classes, keypoints)
        self._parts = {4: 0, self._num_classes: 1, num_kpt_channels: 2}
        self._runner = runner or HailoRunner(hef_path)
        self.channels = int(getattr(self._runner, "channels", 3))
        self._letterbox_cache: dict[tuple[int, int], dict] = {}
        self.keypoint_fusion_iou = float(keypoint_fusion_iou)

    @staticmethod
    def _metadata(decode_file: Path) -> dict:
        """Reads the Ultralytics metadata stored in the decoding model."""
        import onnx  # noqa: PLC0415 - only needed for this backend

        props = {p.key: p.value for p in onnx.load(decode_file).metadata_props}
        return {
            key: ast.literal_eval(props[key]) for key in ("names", "kpt_shape", "imgsz")
        }

    def _letterbox_params(self, shape: tuple[int, int]) -> dict:
        """Size and padding of the letterbox for an image shape, like LetterBox.

        Args:
            shape (tuple[int, int]): height and width of the image

        Returns:
            dict: "size" (width, height) after resizing, "pad" (top, bottom, left,
                right), "gain" (x, y) and "offset" (x, y) of the image in the input
        """
        if shape not in self._letterbox_cache:
            height, width = self.imgsz
            ratio = min(height / shape[0], width / shape[1])
            new_w = max(round(shape[1] * ratio), 1)
            new_h = max(round(shape[0] * ratio), 1)
            dw, dh = (width - new_w) / 2, (height - new_h) / 2
            top, bottom = round(dh - 0.1), round(dh + 0.1)
            left, right = round(dw - 0.1), round(dw + 0.1)
            self._letterbox_cache[shape] = {
                "size": (new_w, new_h),
                "pad": (top, bottom, left, right),
                "gain": (new_w / shape[1], new_h / shape[0]),
                "offset": (left, top),
            }
        return self._letterbox_cache[shape]

    def prepare(self, image: np.ndarray) -> np.ndarray:
        """Letterboxes a grayscale image to the input of the HEF.

        Same pixels as Ultralytics LetterBox (bilinear resize, centered, value 114)
        on the BGR image converted from the gray image, without the copies of the
        three channel image.

        Args:
            image (np.ndarray): grayscale uint8 image (H, W)

        Returns:
            np.ndarray: uint8 input (height, width, channels) of the HEF
        """
        params = self._letterbox_params(image.shape[:2])
        if image.shape[1::-1] != params["size"]:
            image = cv2.resize(image, params["size"], interpolation=cv2.INTER_LINEAR)
        top, bottom, left, right = params["pad"]
        padded = cv2.copyMakeBorder(
            image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=PAD_VALUE
        )
        if self.channels == 1:
            return padded[..., None]
        return cv2.cvtColor(padded, cv2.COLOR_GRAY2RGB)

    def _candidates(
        self, outputs: list[np.ndarray], conf: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Decodes the anchors with a class score above the threshold.

        Args:
            outputs (list[np.ndarray]): the 9 outputs (H, W, C) of the HEF
            conf (float): score threshold

        Returns:
            tuple: boxes (N, 4) xyxy, scores (N,), classes (N,), keypoints (N, K, 3)
                in px of the network input, anchors in the order of the ONNX model
        """
        # (box, classes, keypoints) per scale, sorted by stride (largest grid first)
        scales: dict[int, list] = {}
        for output in outputs:
            parts = scales.setdefault(output.shape[0], [None, None, None])
            parts[self._parts[output.shape[2]]] = output
        logit = np.log(conf / (1 - conf)) if 0 < conf < 1 else -np.inf
        boxes, scores, classes, keypoints = [], [], [], []
        for (_, (box, cls, kpt)), stride in zip(
            sorted(scales.items(), reverse=True), STRIDES, strict=True
        ):
            best = cls.max(axis=2)
            rows, cols = np.nonzero(best > logit)
            if not len(rows):
                continue
            anchor = np.stack([cols, rows], axis=1).astype(np.float32) + 0.5
            ltrb = box[rows, cols]
            boxes.append(
                np.concatenate([anchor - ltrb[:, :2], anchor + ltrb[:, 2:]], 1) * stride
            )
            logits = cls[rows, cols]
            class_ids = logits.argmax(axis=1)
            classes.append(class_ids)
            scores.append(logits[np.arange(len(rows)), class_ids])
            points = kpt[rows, cols].reshape(len(rows), *self.kpt_shape).copy()
            points[..., :2] = (points[..., :2] + anchor[:, None]) * stride
            points[..., 2] = 1 / (1 + np.exp(-points[..., 2]))
            keypoints.append(points)
        if not boxes:
            empty = np.zeros((0, 4), np.float32)
            return empty, np.zeros(0), np.zeros(0, int), np.zeros((0, *self.kpt_shape))
        scores = np.concatenate(scores)
        return (
            np.concatenate(boxes),
            1 / (1 + np.exp(-scores)),
            np.concatenate(classes),
            np.concatenate(keypoints),
        )

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
        """Greedy NMS like torchvision.ops.nms (indices sorted by score)."""
        x1, y1, x2, y2 = boxes.T
        areas = (x2 - x1) * (y2 - y1)
        order = np.argsort(-scores, kind="stable")
        keep = []
        while len(order):
            i, rest = order[0], order[1:]
            keep.append(int(i))
            width = np.clip(
                np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None
            )
            height = np.clip(
                np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None
            )
            inter = width * height
            order = rest[inter / (areas[i] + areas[rest] - inter) <= iou_threshold]
        return keep

    def _fuse_keypoints(
        self,
        class_boxes: np.ndarray,
        scores: np.ndarray,
        keypoints: np.ndarray,
        keep: list[int],
    ) -> np.ndarray:
        """Corners of the kept detections as mean of the overlapping candidates.

        Args:
            class_boxes (np.ndarray): boxes (N, 4) xyxy, offset per class
            scores (np.ndarray): scores (N,)
            keypoints (np.ndarray): keypoints (N, K, 3) of all candidates
            keep (list[int]): indices of the kept detections

        Returns:
            np.ndarray: keypoints (len(keep), K, 3), weighted with the scores
        """
        kept = class_boxes[keep]
        width = np.minimum(kept[:, None, 2], class_boxes[None, :, 2]) - np.maximum(
            kept[:, None, 0], class_boxes[None, :, 0]
        )
        height = np.minimum(kept[:, None, 3], class_boxes[None, :, 3]) - np.maximum(
            kept[:, None, 1], class_boxes[None, :, 1]
        )
        inter = np.clip(width, 0, None) * np.clip(height, 0, None)
        areas = (class_boxes[:, 2] - class_boxes[:, 0]) * (
            class_boxes[:, 3] - class_boxes[:, 1]
        )
        iou = inter / (areas[keep][:, None] + areas[None] - inter)
        # The kept candidate itself always counts (IoU 1)
        weights = np.where(iou > self.keypoint_fusion_iou, scores[None], 0.0)
        weights /= weights.sum(axis=1, keepdims=True)
        return np.einsum("dn,nkc->dkc", weights, keypoints).astype(np.float32)

    def _detect_all(
        self, image: np.ndarray, conf: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Network, decoding, NMS and scaling for one grayscale image.

        Returns:
            tuple: boxes (N, 4) xyxy, scores (N,), classes (N,), keypoints (N, K, 3),
                in px of the image, sorted by score
        """
        outputs = self._runner(self.prepare(image))
        boxes, scores, classes, keypoints = self._candidates(outputs, conf)
        class_boxes = boxes + classes[:, None] * MAX_WH  # Class-aware NMS
        keep = self._nms(class_boxes, scores, IOU_THRESHOLD)[:MAX_DETECTIONS]
        if self.keypoint_fusion_iou > 0 and keep:
            keypoints = self._fuse_keypoints(class_boxes, scores, keypoints, keep)
        else:
            keypoints = keypoints[keep]
        boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
        # Back to the image (Ultralytics scale_boxes / scale_coords, clipped)
        params = self._letterbox_params(image.shape[:2])
        offset = np.array(params["offset"], np.float32)
        gain = np.array(params["gain"], np.float32)
        size = np.array(image.shape[1::-1], np.float32)
        boxes = np.clip((boxes.reshape(-1, 2, 2) - offset) / gain, 0, size).reshape(
            -1, 4
        )
        keypoints[..., :2] = np.clip((keypoints[..., :2] - offset) / gain, 0, size)
        return boxes, scores, classes, keypoints

    def detect(self, image: np.ndarray, conf: float = 0.25) -> list[Detection]:
        """Detects the parking spots in a grayscale image (fast path of the node).

        Args:
            image (np.ndarray): grayscale uint8 image (H, W)
            conf (float): score threshold

        Returns:
            list[Detection]: class id, score, corners (K, 2) in px and confidence
                per corner (K,), sorted by score
        """
        _, scores, classes, keypoints = self._detect_all(image, conf)
        return [
            (int(c), float(s), k[:, :2], k[:, 2])
            for c, s, k in zip(classes, scores, keypoints, strict=True)
        ]

    def predict(
        self,
        image: np.ndarray,
        imgsz: list[int] | None = None,  # noqa: ARG002 - fixed by the HEF
        conf: float = 0.25,
        verbose: bool = False,  # noqa: ARG002, FBT002 - YOLO.predict interface
    ) -> list[Results]:
        """Detects parking spots like YOLO.predict (for tools and tests).

        Args:
            image (np.ndarray): BGR (gray content) or grayscale uint8 image
            imgsz (list[int] | None): ignored, the HEF has a fixed input size
            conf (float): score threshold of the NMS
            verbose (bool): ignored

        Returns:
            list[Results]: one Ultralytics result with boxes and keypoints
        """
        import torch  # noqa: PLC0415 - only for the Ultralytics results
        from ultralytics.engine.results import Results  # noqa: PLC0415

        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # noqa: PLR2004
        boxes, scores, classes, keypoints = self._detect_all(gray, conf)
        data = np.concatenate([boxes, scores[:, None], classes[:, None]], axis=1)
        return [
            Results(
                image,
                path="",
                names=self.names,
                boxes=torch.from_numpy(data.astype(np.float32)),
                keypoints=torch.from_numpy(keypoints.astype(np.float32)),
            )
        ]

"""Hailo backend without Hailo: the chip is replaced by the front part of the ONNX
model (FP32, OpenVINO), the result must equal the OpenVINO export of the model."""

from pathlib import Path

import cv2
import numpy as np
import pytest

ov = pytest.importorskip("openvino")
onnx = pytest.importorskip("onnx")

PACKAGE = Path(__file__).resolve().parents[1]
MODEL = PACKAGE / "models" / "yolo_pose_parking_bev_2026-12-20"
DATASET = (
    PACKAGE
    / "data"
    / "BEV_PARKING_calib_2026-10-28"
    / "BEV_Dataset_v4_rosbag2_2026_10_28-13_36_43"
)
END_NODES = [
    name
    for scale in range(3)
    for name in (
        f"/model.23/cv2.{scale}/cv2.{scale}.2/Conv",
        f"/model.23/cv3.{scale}/cv3.{scale}.2/Conv",
        f"/model.23/cv4_kpts.{scale}/Conv",
    )
]

pytestmark = pytest.mark.skipif(
    not (
        MODEL.with_name(MODEL.name + "_hailo_decode.onnx").exists() and DATASET.exists()
    ),
    reason="model files or test drive missing",
)


@pytest.fixture(scope="module")
def networks(tmp_path_factory):
    from ultralytics import YOLO  # noqa: PLC0415 - after the importorskip checks

    from parking.perception.hailo_network import HailoPoseNetwork  # noqa: PLC0415

    full = MODEL.with_suffix(".onnx")
    graph = onnx.load(full).graph
    outputs = {n.name: n.output[0] for n in graph.node}
    front = tmp_path_factory.mktemp("hailo") / "front.onnx"
    onnx.utils.extract_model(
        str(full), str(front), ["images"], [outputs[n] for n in END_NODES]
    )
    compiled = ov.Core().compile_model(str(front), "CPU")

    def fake_chip(image):  # RGB uint8 (H, W, 3) -> outputs (H, W, C) like HailoRT
        tensor = image.transpose(2, 0, 1)[None].astype(np.float32) / 255
        return [o[0].transpose(1, 2, 0) for o in compiled(tensor).values()]

    hailo = HailoPoseNetwork(MODEL.with_suffix(".hef"), runner=fake_chip)
    reference = YOLO(MODEL.with_name(MODEL.name + "_openvino_model"), task="pose")
    return hailo, reference


def test_same_detections_as_openvino(networks):
    hailo, reference = networks
    images = sorted(DATASET.rglob("*.png"))[::40]
    assert images
    for path in images:
        image = cv2.cvtColor(
            cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR
        )
        got = hailo.predict(image, conf=0.25)[0]
        want = reference.predict(image, imgsz=[736, 800], conf=0.25, verbose=False)[0]
        assert hailo.names == reference.names
        assert got.boxes.cls.tolist() == want.boxes.cls.tolist(), path.name
        np.testing.assert_allclose(got.boxes.conf, want.boxes.conf, atol=1e-3)
        np.testing.assert_allclose(got.keypoints.xy, want.keypoints.xy, atol=0.5)
        np.testing.assert_allclose(got.keypoints.conf, want.keypoints.conf, atol=1e-3)

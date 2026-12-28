"""Helpers of the latency optimization: they must give the former results."""

import numpy as np
import pytest

from parking.perception.geometry import (
    ASSIGNMENTS,
    _fit_rigid_batch,
    fit_rigid_transform,
    rectangle_template,
)
from parking.perception.hailo_network import HailoPoseNetwork
from parking.perception.kalman_tracker import inverse_2x2
from parking.perception.view import ImageView, camera_area


def test_assignments_are_the_former_loop():
    expected = [
        np.roll(np.arange(4)[::direction], -shift)
        for direction in (1, -1)
        for shift in range(4)
    ]
    np.testing.assert_array_equal(ASSIGNMENTS, expected)


def test_fit_rigid_batch_equals_single_fits():
    rng = np.random.default_rng(1)
    template = rectangle_template(500, 350)
    targets = template[ASSIGNMENTS] + rng.normal(0, 30, (8, 4, 2)) + [800, -200]
    weights = rng.uniform(0.01, 1, (8, 4))
    yaw, translation, fitted = _fit_rigid_batch(template, targets, weights)
    for i in range(8):
        pose = fit_rigid_transform(template, targets[i], weights[i])
        assert yaw[i] == pytest.approx(pose.yaw)
        np.testing.assert_allclose(translation[i], [pose.x, pose.y])
        np.testing.assert_allclose(fitted[i], pose.to_parent(template))


def test_inverse_2x2():
    matrix = np.array([[1600.0, 25.0], [25.0, 900.0]])
    np.testing.assert_allclose(inverse_2x2(matrix), np.linalg.inv(matrix))


def test_camera_area_is_cached_and_refreshed():
    view = ImageView.__new__(ImageView)  # Only the cache, no calibration needed
    image = np.full((60, 80), 120, np.uint8)
    image[:, :20] = 0
    first = view.camera_area(image, 2)
    np.testing.assert_array_equal(first, camera_area(image, 2))
    assert view.camera_area(np.zeros_like(image), 2) is first  # Cached
    for _ in range(ImageView.AREA_REFRESH):
        mask = view.camera_area(np.zeros_like(image), 2)
    assert not mask.any()  # Computed again


class FakeChip:
    """Outputs (H, W, C) of the 9 head convolutions with one strong anchor."""

    channels = 1

    def __init__(self, imgsz, num_classes, kpt_channels):
        self.inputs = []
        self.outputs = []
        for stride in (8, 16, 32):
            shape = (imgsz[0] // stride, imgsz[1] // stride)
            box = np.full((*shape, 4), 1.0, np.float32)
            cls = np.full((*shape, num_classes), -10.0, np.float32)
            kpt = np.zeros((*shape, kpt_channels), np.float32)
            if stride == 16:
                cls[3, 5, 2] = 3.0  # Class 2 at row 3, column 5
                kpt[3, 5] = np.tile([1.0, -1.0, 4.0], kpt_channels // 3)
            self.outputs += [cls, kpt, box]  # Order of the outputs does not matter

    def __call__(self, image):
        self.inputs.append(image)
        return self.outputs


def test_hailo_decoding_of_one_anchor(monkeypatch, tmp_path):
    meta = {
        "names": {i: f"c{i}" for i in range(6)},
        "kpt_shape": (4, 3),
        "imgsz": (64, 96),
    }
    monkeypatch.setattr(HailoPoseNetwork, "_metadata", staticmethod(lambda _: meta))
    hef = tmp_path / "net.hef"
    hef.with_name("net_hailo_decode.onnx").touch()
    chip = FakeChip(meta["imgsz"], 6, 12)
    network = HailoPoseNetwork(hef, runner=chip)

    image = np.full((60, 96), 50, np.uint8)  # Letterbox: 2 px padding at the top
    detections = network.detect(image, conf=0.5)
    assert chip.inputs[0].shape == (64, 96, 1)
    assert chip.inputs[0][0, 0, 0] == 114
    assert chip.inputs[0][10, 10, 0] == 50
    assert len(detections) == 1
    class_id, score, corners, corner_conf = detections[0]
    assert class_id == 2
    assert score == pytest.approx(1 / (1 + np.exp(-3)))
    # (offset + anchor) * stride - padding: x (1 + 5.5) * 16, y (-1 + 3.5) * 16 - 2
    np.testing.assert_allclose(corners, [[96.0, 38.0]] * 4)  # x clipped to width
    np.testing.assert_allclose(corner_conf, 1 / (1 + np.exp(-4.0)))
    assert network.detect(image, conf=0.99) == []


def test_keypoint_fusion_weights_overlapping_candidates():
    network = HailoPoseNetwork.__new__(HailoPoseNetwork)
    network.keypoint_fusion_iou = 0.5
    boxes = np.array(
        [[0, 0, 10, 10], [0, 0, 10, 11], [50, 50, 60, 60]], dtype=np.float32
    )
    scores = np.array([0.6, 0.3, 0.9])
    keypoints = np.zeros((3, 4, 3), np.float32)
    keypoints[:, :, 0] = [[3], [6], [100]]
    keypoints[:, :, 2] = [[0.9], [0.6], [0.5]]
    fused = network._fuse_keypoints(boxes, scores, keypoints, [0, 2])
    np.testing.assert_allclose(fused[0, :, 0], 4.0)  # (0.6 * 3 + 0.3 * 6) / 0.9
    np.testing.assert_allclose(fused[0, :, 2], 0.8)
    np.testing.assert_allclose(fused[1], keypoints[2])  # Nothing overlaps

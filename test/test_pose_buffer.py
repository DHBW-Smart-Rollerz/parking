import math

import pytest

from parking.perception.geometry import Pose2D
from parking.perception.pose_buffer import PoseBuffer


def test_empty_buffer_returns_none():
    assert PoseBuffer().at(1.0) is None


def test_interpolates_between_poses():
    buffer = PoseBuffer()
    buffer.add(1.0, Pose2D(0.0, 0.0, 0.0))
    buffer.add(2.0, Pose2D(100.0, -50.0, 0.2))
    pose = buffer.at(1.25)
    assert pose.x == pytest.approx(25.0)
    assert pose.y == pytest.approx(-12.5)
    assert pose.yaw == pytest.approx(0.05)


def test_clamps_outside_of_the_buffer():
    buffer = PoseBuffer()
    buffer.add(1.0, Pose2D(1.0, 0.0, 0.0))
    buffer.add(2.0, Pose2D(2.0, 0.0, 0.0))
    assert buffer.at(0.0).x == pytest.approx(1.0)
    assert buffer.at(5.0).x == pytest.approx(2.0)


def test_yaw_interpolation_takes_the_short_way():
    buffer = PoseBuffer()
    buffer.add(0.0, Pose2D(0.0, 0.0, math.pi - 0.1))
    buffer.add(1.0, Pose2D(0.0, 0.0, -math.pi + 0.1))
    yaw = buffer.at(0.5).yaw
    assert abs(math.atan2(math.sin(yaw), math.cos(yaw))) == pytest.approx(math.pi)


def test_drops_old_and_out_of_order_poses():
    buffer = PoseBuffer(duration=1.0)
    for stamp in (0.0, 0.5, 1.0, 1.6):
        buffer.add(stamp, Pose2D(stamp, 0.0, 0.0))
    buffer.add(1.2, Pose2D(99.0, 0.0, 0.0))  # older than the newest: ignored
    assert len(buffer) == 2  # 1.0 and 1.6
    assert buffer.latest().x == pytest.approx(1.6)

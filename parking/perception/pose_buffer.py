"""Buffer of the vehicle poses to look up the pose at the time of an image.

/pose_estimation/pose is a geometry_msgs/Pose without header, the poses are stored
with their receive time. The detection of an image takes about 100 ms, the pose at
the end of the detection is not the pose at which the image was taken. The buffer
interpolates the pose at the time of the image (receive time of the image minus the
latency of the camera and the preprocessing, or the time stamp of the image if it is
in the same clock).
"""

from __future__ import annotations

import bisect
import math
from collections import deque

from parking.perception.geometry import Pose2D


def _interpolate_angle(a: float, b: float, weight: float) -> float:
    """Interpolate between two angles (rad) on the shorter way."""
    difference = math.atan2(math.sin(b - a), math.cos(b - a))
    return a + weight * difference


class PoseBuffer:
    """Poses with their time in s, interpolated at any time inside the buffer."""

    def __init__(self, duration: float = 2.0):
        """Initialize the PoseBuffer.

        Args:
            duration: Poses older than this (s) relative to the newest are dropped.
        """
        self.duration = duration
        self._times: deque[float] = deque()
        self._poses: deque[Pose2D] = deque()

    def __len__(self) -> int:
        """Return the number of stored poses."""
        return len(self._times)

    def clear(self) -> None:
        """Delete all poses."""
        self._times.clear()
        self._poses.clear()

    def add(self, stamp: float, pose: Pose2D) -> None:
        """Store a pose. Poses older than the newest one are ignored.

        Args:
            stamp: Time of the pose in s.
            pose: The pose.
        """
        if self._times and stamp < self._times[-1]:
            return
        self._times.append(stamp)
        self._poses.append(pose)
        while self._times and self._times[0] < stamp - self.duration:
            self._times.popleft()
            self._poses.popleft()

    def latest(self) -> Pose2D | None:
        """Return the newest pose (None: empty)."""
        return self._poses[-1] if self._poses else None

    def at(self, stamp: float) -> Pose2D | None:
        """Return the pose at the given time.

        Interpolated linearly between the neighboring poses, clamped to the oldest
        or newest pose outside of the buffer.

        Args:
            stamp: Time in s.

        Returns:
            The pose, None if the buffer is empty.
        """
        if not self._times:
            return None
        index = bisect.bisect_left(self._times, stamp)
        if index == 0:
            return self._poses[0]
        if index >= len(self._times):
            return self._poses[-1]
        t0, t1 = self._times[index - 1], self._times[index]
        p0, p1 = self._poses[index - 1], self._poses[index]
        weight = 0.0 if t1 <= t0 else (stamp - t0) / (t1 - t0)
        return Pose2D(
            p0.x + weight * (p1.x - p0.x),
            p0.y + weight * (p1.y - p0.y),
            _interpolate_angle(p0.yaw, p1.yaw, weight),
        )

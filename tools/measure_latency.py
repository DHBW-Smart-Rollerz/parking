"""Measures the end-to-end latency of the parking perception on the running system.

The path of the parking_perception_node has the header of the camera image, the
parking bird's eye view of camera_preprocessing as well. The tool notes when it
receives the raw image with a time stamp and when the path with the same time stamp
arrives. The difference is the latency camera driver -> camera_preprocessing ->
parking_perception_node -> path (without the exposure and the driver), independent of
the clock of the camera. Every image that never leads to a path is counted as dropped.

With --view-topic the arrival of the bird's eye view splits the latency into
camera_preprocessing (raw -> view) and parking_perception_node (view -> path: image
conversion, detection, rectangle fit, tracking, planning, publishing).

Usage (system running, e.g. on the vehicle or with a rosbag):
    python3 src/parking/tools/measure_latency.py [--seconds 30] \
        [--view-topic /camera/image/bev_wide]
"""

from __future__ import annotations

import argparse
import time

import nav_msgs.msg
import numpy as np
import rclpy
import sensor_msgs.msg
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

MAX_STORED = 1000  # Time stamps of the last images


def summary(name: str, values: list[float]) -> str:
    """Median, p95 and maximum of latencies in ms."""
    if not values:
        return f"{name}: no values"
    data = np.array(values)
    return (
        f"{name}: median {np.median(data):.1f} ms, p95 "
        f"{np.percentile(data, 95):.1f} ms, max {data.max():.1f} ms (n={data.size})"
    )


def stamp_key(msg: sensor_msgs.msg.Image | nav_msgs.msg.Path) -> tuple[int, int]:
    """Return the time stamp of the header as key."""
    return (msg.header.stamp.sec, msg.header.stamp.nanosec)


class LatencyProbe(Node):
    """Matches raw images and paths by their time stamp."""

    def __init__(self, image_topic: str, path_topic: str, view_topic: str = ""):
        """Initialize the LatencyProbe.

        Args:
            image_topic: Raw camera image.
            path_topic: Path of the parking_perception_node.
            view_topic: Bird's eye view of camera_preprocessing ("": not measured).
        """
        super().__init__("parking_latency_probe")
        self.received: dict[tuple[int, int], float] = {}
        self.view_received: dict[tuple[int, int], float] = {}
        self.latencies: list[float] = []
        self.preprocessing: list[float] = []
        self.perception: list[float] = []
        self.images = 0
        self.views = 0
        self.targets = 0
        self.create_subscription(
            sensor_msgs.msg.Image, image_topic, self.on_image, qos_profile_sensor_data
        )
        if view_topic:
            self.create_subscription(
                sensor_msgs.msg.Image, view_topic, self.on_view, qos_profile_sensor_data
            )
        self.create_subscription(nav_msgs.msg.Path, path_topic, self.on_path, 10)

    def on_image(self, msg: sensor_msgs.msg.Image) -> None:
        """Note the receive time of a raw image."""
        self.images += 1
        self.received[stamp_key(msg)] = time.monotonic()
        if len(self.received) > MAX_STORED:
            self.received.pop(next(iter(self.received)))

    def on_view(self, msg: sensor_msgs.msg.Image) -> None:
        """Note the receive time of a bird's eye view."""
        now = time.monotonic()
        self.views += 1
        start = self.received.get(stamp_key(msg))
        if start is not None:
            self.preprocessing.append(1000 * (now - start))
        self.view_received[stamp_key(msg)] = now
        if len(self.view_received) > MAX_STORED:
            self.view_received.pop(next(iter(self.view_received)))

    def on_path(self, msg: nav_msgs.msg.Path) -> None:
        """Compute the latency of a path."""
        now = time.monotonic()
        self.targets += bool(msg.poses)  # Empty path: no target
        start = self.received.pop(stamp_key(msg), None)
        if start is not None:
            self.latencies.append(1000 * (now - start))
        view = self.view_received.pop(stamp_key(msg), None)
        if view is not None:
            self.perception.append(1000 * (now - view))


def main() -> None:
    """Measure and print the latency."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--image-topic", default="/camera/image/raw")
    parser.add_argument("--path-topic", default="/parking/path")
    parser.add_argument(
        "--view-topic", default="", help="e.g. /camera/image/bev_wide (split)"
    )
    args = parser.parse_args()

    rclpy.init()
    probe = LatencyProbe(args.image_topic, args.path_topic, args.view_topic)
    end = time.monotonic() + args.seconds
    while rclpy.ok() and time.monotonic() < end:
        rclpy.spin_once(probe, timeout_sec=0.1)
    paths = len(probe.latencies)
    print(
        f"{probe.images} raw images, {probe.views} views, {paths} paths "
        f"({paths / args.seconds:.1f} Hz), {probe.targets} paths with a target"
    )
    if args.view_topic:
        print(summary("raw -> view (camera_preprocessing)", probe.preprocessing))
        print(summary("view -> path (parking_perception_node)", probe.perception))
    print(summary("raw -> path (total)", probe.latencies))
    probe.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

"""Drives the parking maneuver planned by the parking_perception_node.

Simple sequence control for tests (e.g. in the simulation), there is no other
controller for the path yet:

1. search:    drive straight ahead (heading held with the pose) until the perception
              publishes a path into a target spot in several frames in a row.
2. stopping:  stop, then wait for a new path planned while standing still (the path
              starts at the current pose of the vehicle).
3. executing: drive the segments of the path open loop: steering angle from the
              curvature (single track model, delta = atan(wheelbase * kappa)),
              velocity sign from the direction. Straight segments end after their
              length (integral of the measured velocity), arcs after their heading
              change (integral of the yaw rate of the IMU). The vehicle stops at
              every change of the curvature or direction and steers standing still
              (the steering needs about 0.6 s for 35 deg, while driving the vehicle
              would turn by about 10 deg more than planned).
4. parked:    stand still (also if no spot is found within max_search_distance).

Topics: /parking/path_segments (in), /pose_estimation/pose (in, mm and yaw in rad),
/sensor/imu (in),
/sensor/velocity (in, m/s), /control/velocity/target (out, m/s) and
/control/steering_angle/target (out, deg, positive to the left) as in the simulation
and on the vehicle, /parking/maneuver_state (out, for debugging).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import geometry_msgs.msg
import rclpy
import rclpy.node
import sensor_msgs.msg
import std_msgs.msg
from rclpy.executors import ExternalShutdownException

SEARCH = "search"
STOPPING = "stopping"
EXECUTING = "executing"
PARKED = "parked"

SEGMENT_FIELDS = 3  # length (mm), curvature (1/mm), direction per segment


@dataclass
class Segment:
    """Segment of the path, see parking.planning.path.PathSegment."""

    length: float  # mm
    curvature: float  # 1/mm, positive to the left
    direction: int  # 1: forward, -1: backward


class ManeuverNode(rclpy.node.Node):
    """Searches a parking spot and drives the planned path into it."""

    def __init__(self):
        """Initialize the ManeuverNode."""
        super().__init__("parking_maneuver_node")
        parameters = {
            "segments_topic": "/parking/path_segments",
            "pose_topic": "/pose_estimation/pose",
            "measured_velocity_topic": "/sensor/velocity",
            "imu_topic": "/sensor/imu",
            "velocity_topic": "/control/velocity/target",
            "steering_topic": "/control/steering_angle/target",
            "state_topic": "/parking/maneuver_state",
            "search_velocity": 0.3,  # m/s
            "max_search_distance": 0.0,  # mm, stop searching after it (0: no limit)
            "maneuver_velocity": 0.2,  # m/s
            "wheelbase": 260.0,  # mm, as vehicle.wheelbase of planning.yaml
            "max_steering_angle": 35.0,  # deg
            "heading_gain": 2.0,  # deg steering per deg heading error (search)
            "stable_paths": 5,  # Paths in a row until the vehicle stops
            "standstill_velocity": 0.02,  # m/s
            # An arc ends after its heading change (yaw rate of the IMU), at the
            # latest after this factor times its length (the vehicle understeers)
            "max_arc_length_factor": 2.0,
            "min_curvature": 1e-5,  # 1/mm, below: straight segment (ends by length)
            "standstill_time": 0.5,  # s standing still before a path is taken
            "steering_time": 1.0,  # s standing still to steer between segments
            "path_timeout": 3.0,  # s without path while stopping: search again
            "start_delay": 3.0,  # s after the first pose before driving
            "rate": 50.0,  # Hz of the control loop
        }
        for name, default in parameters.items():
            self.declare_parameter(name, default)

        self.pose: geometry_msgs.msg.Pose | None = None
        self.velocity = 0.0  # Measured, m/s
        self.path: list[Segment] = []
        self.path_time = 0.0  # Receive time of the last non-empty path
        self.stable = 0  # Non-empty paths in a row
        self.state = SEARCH
        self.state_time = self._now()
        self.search_yaw: float | None = None
        self.search_start: tuple[float, float] | None = None
        self.standstill_since: float | None = None
        self.maneuver: list[Segment] = []
        self.segment = 0
        self.driven = 0.0  # mm in the current segment
        self.transition = False  # Stopping and steering between two segments
        self.velocity_time: float | None = None  # Receive time of the velocity
        self.yaw = 0.0  # rad, integral of the yaw rate of the IMU
        self.imu_time: float | None = None
        self.segment_yaw = 0.0  # self.yaw at the start of the segment
        self.first_pose_time: float | None = None

        self.create_subscription(
            std_msgs.msg.Float32MultiArray,
            self._param("segments_topic"),
            self._on_path,
            1,
        )
        self.create_subscription(
            geometry_msgs.msg.Pose, self._param("pose_topic"), self._on_pose, 10
        )
        self.create_subscription(
            std_msgs.msg.Float32,
            self._param("measured_velocity_topic"),
            self._on_velocity,
            10,
        )
        self.create_subscription(
            sensor_msgs.msg.Imu, self._param("imu_topic"), self._on_imu, 50
        )
        self.velocity_publisher = self.create_publisher(
            std_msgs.msg.Float32, self._param("velocity_topic"), 1
        )
        self.steering_publisher = self.create_publisher(
            std_msgs.msg.Int16, self._param("steering_topic"), 1
        )
        self.state_publisher = self.create_publisher(
            std_msgs.msg.String, self._param("state_topic"), 1
        )
        self.create_timer(1.0 / self._param("rate"), self._control)
        self.get_logger().info("ParkingManeuverNode initialized")

    def _param(self, name: str) -> float | str:
        return self.get_parameter(name).value

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_path(self, msg: std_msgs.msg.Float32MultiArray) -> None:
        data = list(msg.data)
        self.path = [
            Segment(data[i], data[i + 1], round(data[i + 2]))
            for i in range(0, len(data) - SEGMENT_FIELDS + 1, SEGMENT_FIELDS)
        ]
        if self.path:
            self.stable += 1
            self.path_time = self._now()
        else:
            self.stable = 0

    def _on_pose(self, msg: geometry_msgs.msg.Pose) -> None:
        values = (msg.position.x, msg.position.y, msg.orientation.z)
        if not all(math.isfinite(value) for value in values):
            return  # Diverged estimation, keep the last pose
        self.pose = msg
        if self.first_pose_time is None:
            self.first_pose_time = self._now()

    def _on_velocity(self, msg: std_msgs.msg.Float32) -> None:
        # Driven distance: integral of the measured speed (wheel speed sensor),
        # more robust than differences of the estimated pose, which jumps at times
        now = self._now()
        if self.state == EXECUTING and self.velocity_time is not None:
            self.driven += abs(self.velocity) * (now - self.velocity_time) * 1000.0
        self.velocity = msg.data
        self.velocity_time = now

    def _on_imu(self, msg: sensor_msgs.msg.Imu) -> None:
        # Time stamp of the measurement, the messages may arrive in bursts
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if not stamp:
            stamp = self._now()  # No time stamp
        if (
            self.imu_time is not None
            and stamp > self.imu_time
            and math.isfinite(msg.angular_velocity.z)
        ):
            self.yaw += msg.angular_velocity.z * (stamp - self.imu_time)
        self.imu_time = stamp

    def _set_state(self, state: str) -> None:
        self.get_logger().info(f"{self.state} -> {state}")
        self.state = state
        self.state_time = self._now()
        self.standstill_since = None

    def _standing_still(self, duration: float | None = None) -> bool:
        """Return whether the vehicle stands still for the duration.

        Args:
            duration: Time in s (default: standstill_time).
        """
        now = self._now()
        if abs(self.velocity) > self._param("standstill_velocity"):
            self.standstill_since = None
            return False
        if self.standstill_since is None:
            self.standstill_since = now
        if duration is None:
            duration = self._param("standstill_time")
        return now - self.standstill_since >= duration

    def _control(self) -> None:
        """Control loop: compute and publish velocity and steering angle."""
        velocity, steering = 0.0, 0.0
        if self.pose is None or (
            self._now() - self.first_pose_time < self._param("start_delay")
        ):
            pass  # Wait for the pose_estimation
        elif self.state == SEARCH:
            velocity, steering = self._search()
        elif self.state == STOPPING:
            self._stopping()
        elif self.state == EXECUTING:
            velocity, steering = self._execute()

        limit = self._param("max_steering_angle")
        self.velocity_publisher.publish(std_msgs.msg.Float32(data=float(velocity)))
        self.steering_publisher.publish(
            std_msgs.msg.Int16(data=round(max(-limit, min(limit, steering))))
        )
        segment = ""
        if self.state == EXECUTING:
            segment = f" {self.segment + 1}/{len(self.maneuver)}"
        self.state_publisher.publish(std_msgs.msg.String(data=self.state + segment))

    def _search(self) -> tuple[float, float]:
        """Drive straight ahead until a path is planned in several frames."""
        yaw = self.pose.orientation.z  # rad (pose_estimation)
        position = (self.pose.position.x, self.pose.position.y)
        if self.search_yaw is None:
            self.search_yaw = yaw
            self.search_start = position
        limit = self._param("max_search_distance")
        if limit and math.dist(position, self.search_start) > limit:
            self.get_logger().warn(f"No parking spot within {limit:.0f} mm")
            self._set_state(PARKED)
            return 0.0, 0.0
        if self.stable >= self._param("stable_paths"):
            self._set_state(STOPPING)
            return 0.0, 0.0
        error = math.degrees(
            math.atan2(math.sin(yaw - self.search_yaw), math.cos(yaw - self.search_yaw))
        )
        return self._param("search_velocity"), -self._param("heading_gain") * error

    def _stopping(self) -> None:
        """Wait for standstill and a path planned while standing still."""
        if not self._standing_still():
            return
        if self.path and self.path_time > self.standstill_since:
            self.maneuver = list(self.path)
            self.segment = 0
            self.driven = 0.0
            self.transition = True  # Steer to the first segment standing still
            self.segment_yaw = self.yaw
            total = sum(s.length for s in self.maneuver)
            self.get_logger().info(
                f"Parking: {len(self.maneuver)} segments, {total:.0f} mm: "
                + ", ".join(
                    f"{s.length:.0f} mm kappa={s.curvature * 1000:.2f}/m "
                    f"{'fw' if s.direction > 0 else 'bw'}"
                    for s in self.maneuver
                )
            )
            self._set_state(EXECUTING)
        elif self._now() - self.path_time > self._param("path_timeout"):
            self.get_logger().warn("No path while standing still, searching again")
            self.stable = 0
            self.search_yaw = None  # The search distance starts again
            self._set_state(SEARCH)

    def _execute(self) -> tuple[float, float]:
        """Drive the current segment, switch at its end, steer standing still."""
        segment = self.maneuver[self.segment]
        if not self.transition and self._segment_done(segment):
            self.segment += 1
            if self.segment == len(self.maneuver):
                self.get_logger().info("Parked")
                self._set_state(PARKED)
                return 0.0, 0.0
            previous, segment = segment, self.maneuver[self.segment]
            self.transition = (
                segment.direction != previous.direction
                or segment.curvature != previous.curvature
            )
            self.standstill_since = None
            self.driven = 0.0
            self.segment_yaw = self.yaw
        steering = math.degrees(math.atan(self._param("wheelbase") * segment.curvature))
        if self.transition:
            # Stop and steer standing still, the distance and the heading change
            # while braking and steering do not count for the segment
            if not self._standing_still(self._param("steering_time")):
                return 0.0, steering
            self.transition = False
            self.driven = 0.0
            self.segment_yaw = self.yaw
        return segment.direction * self._param("maneuver_velocity"), steering

    def _segment_done(self, segment: Segment) -> bool:
        """Return whether the segment is driven.

        Straight segments end after their length. Arcs end when the heading changed
        by the planned angle (curvature * signed length), measured with the IMU: the
        vehicle does not drive the planned curvature exactly (in the simulation it
        understeers by up to 40 %, backwards more), the heading in the spot matters
        most.
        """
        if abs(segment.curvature) < self._param("min_curvature"):
            return self.driven >= segment.length
        planned = segment.curvature * segment.direction * segment.length
        turned = self.yaw - self.segment_yaw
        return (
            turned * math.copysign(1.0, planned) >= abs(planned)
            or self.driven >= self._param("max_arc_length_factor") * segment.length
        )


def main(args: list[str] | None = None) -> None:
    """Start the ManeuverNode."""
    rclpy.init(args=args)
    node = ManeuverNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

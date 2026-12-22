import math
from pathlib import Path

import cv_bridge
import geometry_msgs.msg
import nav_msgs.msg
import rclpy
import sensor_msgs.msg
import std_msgs.msg
from camera_preprocessing.transformation.calibration import Calibration
from camera_preprocessing.transformation.coordinate_transform import (
    CoordinateTransform,
)
from rclpy.executors import ExternalShutdownException
from smarty_utils.enums import NodeState
from smarty_utils.smarty_node import SmartyNode
from timing import timer

from parking.config import load_config
from parking.perception import model, visualization
from parking.perception.geometry import Pose2D
from parking.perception.pose_buffer import PoseBuffer
from parking.perception.view import create_view
from parking.pipeline import ParkingPipeline, ParkingResult


class ParkingPerceptionNode(SmartyNode):
    """Detects parking spots in the camera image and plans the path into one."""

    def __init__(self):
        """Initialize the ParkingPerceptionNode."""
        super().__init__(
            "parking_perception_node",
            "parking",
            node_parameters={
                # Subscriber topics ("": topic of the view, e.g. the topic of the
                # parking_bev computed from its region in config/model.yaml)
                "image_subscriber": "",
                "pose_subscriber": "/pose_estimation/pose",
                # Publisher topics
                "debug_image_publisher": "/parking/debug_image",
                "path_publisher": "/parking/path",
                "target_publisher": "/parking/target_pose",
                "segments_publisher": "/parking/path_segments",
                # Parameters
                "model_config_path": "config/model.yaml",
                "planning_config_path": "config/planning.yaml",
                # Files with values replacing those of the configs (e.g. for the
                # simulation), "": none
                "model_config_overrides": "",
                "planning_config_overrides": "",
                # Calibration of camera_preprocessing, "": its default (real camera)
                "calibration_file": "",
                "camera_config_file": "",
                "view": "bev",
                "use_pose": True,
                # Time from the exposure of the image to its reception here (s):
                # camera, camera_preprocessing and transport. Used to look up the
                # pose at the time of the image if the time stamp of the image is
                # not in the clock of this node (camera clock of the rosbags).
                "image_latency": 0.03,
                "frame_id": "vehicle",
                # ACTIVE: the node is not in smarty_utils.enums.Nodes yet, the state
                # machine does not set its state. Inactive, it skips every image.
                "state": NodeState.ACTIVE.value,
                "debug": False,
            },
            # image_subscriber is created below, its topic depends on the view
            subscribed_topics={
                "pose_subscriber": (
                    geometry_msgs.msg.Pose,
                    self.pose_callback,
                    1,
                ),
            },
            published_topics={
                "debug_image_publisher": (sensor_msgs.msg.Image, 1),
                "path_publisher": (nav_msgs.msg.Path, 1),
                "target_publisher": (geometry_msgs.msg.PoseStamped, 1),
                "segments_publisher": (std_msgs.msg.Float32MultiArray, 1),
            },
        )

        # Get the parameters from the yaml file
        self.get_logger().info(f"Package Path: {self.package_path}")

        # Create required objects
        self.cv_bridge = cv_bridge.CvBridge()
        self.poses = PoseBuffer(duration=2.0)

        # Transformation between the image (px) and the vehicle frame (mm). Loads the
        # calibration (calib.bin) of the camera_preprocessing package, or the one
        # given by the parameters (e.g. of the simulated camera).
        self.transform = CoordinateTransform(
            calib=self._calibration(), debug=self._debug
        )

        # View of the detector (bev, undistorted or parking_bev), converts between
        # the image and the vehicle frame
        self.model_config = load_config(
            self._package_file(self.model_config_path),
            self._package_file(self.get_parameter("model_config_overrides").value),
        )
        self.view = create_view(self.view_name, self.transform, self.model_config)
        image_topic = self.get_parameter("image_subscriber").value or self.view.topic
        if image_topic != self.view.topic:
            self.get_logger().warning(
                f"image_subscriber {image_topic} is not the topic of the view "
                f"{self.view.name} ({self.view.topic})"
            )
        self.image_subscriber = self.create_subscription(
            sensor_msgs.msg.Image, image_topic, self.image_callback, 1
        )
        self.get_logger().info(f"View {self.view.name}, image topic {image_topic}")

        self.model = model.create_model(
            root=self.package_path,
            model_config_path=self.model_config_path,
            view=self.view,
            config=self.model_config,
        )
        self.pipeline = ParkingPipeline(
            load_config(
                self._package_file(self.planning_config_path),
                self._package_file(
                    self.get_parameter("planning_config_overrides").value
                ),
            )
        )

        self.get_logger().info("ParkingPerceptionNode initialized")

    def _package_file(self, path: str) -> str:
        """Return the path relative to the package share directory ("" stays "")."""
        if not path:
            return ""
        return str(Path(self.package_path) / path)  # Absolute paths stay

    def _calibration(self) -> Calibration | None:
        """Load the calibration given by the parameters (None: default)."""
        calibration_file = self.get_parameter("calibration_file").value
        if not calibration_file:
            return None
        camera_config_file = self.get_parameter("camera_config_file").value
        paths = {"calibration_path": self._package_file(calibration_file)}
        if camera_config_file:  # Otherwise the config of camera_preprocessing
            paths["config_path"] = self._package_file(camera_config_file)
        calibration = Calibration(**paths)
        calibration.setup()
        if not calibration.all_calibrated:
            raise RuntimeError(f"Calibration {calibration_file} could not be loaded")
        return calibration

    @property
    def model_config_path(self) -> str:
        """Return the model config path."""
        return self.get_parameter("model_config_path").value  # type: ignore

    @property
    def planning_config_path(self) -> str:
        """Return the planning config path."""
        return self.get_parameter("planning_config_path").value  # type: ignore

    @property
    def use_pose(self) -> bool:
        """Return whether the spots are tracked in the global frame of the pose."""
        return self.get_parameter("use_pose").value  # type: ignore

    @property
    def frame_id(self) -> str:
        """Return the frame id of the published path (vehicle frame)."""
        return self.get_parameter("frame_id").value  # type: ignore

    @property
    def view_name(self) -> str:
        """Return the view of the detector (bev, undistorted or parking_bev)."""
        return self.get_parameter("view").value  # type: ignore

    def _reset(self) -> None:
        """Reset the node to its initial state."""
        del self.model
        self.poses.clear()
        self.model = model.create_model(
            root=self.package_path,
            model_config_path=self.model_config_path,
            view=self.view,
            config=self.model_config,
        )
        self.pipeline.reset()

    def pose_callback(self, msg: geometry_msgs.msg.Pose) -> None:
        """Store the latest vehicle pose from the pose estimation.

        A diverged estimation (not finite) is ignored, the last valid pose is kept.
        """
        values = (msg.position.x, msg.position.y, msg.orientation.z)
        if not all(math.isfinite(value) for value in values):
            self.get_logger().warn(
                "Pose of the pose_estimation is not finite, ignored",
                throttle_duration_sec=5.0,
            )
            return
        self.poses.add(self._now(), Pose2D(*values))

    def _now(self) -> float:
        """Return the time of the node clock in s."""
        return self.get_clock().now().nanoseconds * 1e-9

    def image_time(self, msg: sensor_msgs.msg.Image, received: float) -> float:
        """Return the time of the image in the clock of the node (s).

        The time stamp of the image if it is in the clock of this node (e.g. driver
        with ROS time, simulation), otherwise the receive time minus image_latency
        (e.g. camera clock of the vimbax driver in the rosbags).
        """
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if 0.0 <= received - stamp < 1.0:
            return stamp
        return received - float(self.get_parameter("image_latency").value)

    def image_callback(self, msg: sensor_msgs.msg.Image) -> None:
        """Executed by the ROS2 system whenever a new image is received."""
        if not self.active:
            return  # Inactive or reset: nothing to do (NodeState of SmartyNode)
        self.execute_prediction(msg, self._now())

    @timer.Timer(name="total", filter_strength=40)
    def execute_prediction(self, msg: sensor_msgs.msg.Image, received: float) -> None:
        """Execute the prediction.

        Args:
            msg: The image message.
            received: Receive time of the image in the clock of the node (s).
        """
        with timer.Timer(name="msg_transport", filter_strength=40):
            # The image has to be retrieved from the message
            image = self.cv_bridge.imgmsg_to_cv2(msg, desired_encoding="8UC1")

        with timer.Timer(name="view", filter_strength=40):
            # Input image of the detector (parking_bev: only a check of the size)
            try:
                image = self.view.prepare(image)
            except ValueError as error:
                self.get_logger().error(str(error), throttle_duration_sec=5.0)
                return

        with timer.Timer(name="prediction", filter_strength=40):
            # Get the detected parking spots in the vehicle frame
            spots = self.model.predict(image)

        with timer.Timer(name="planning", filter_strength=40):
            # Rectangle fit, tracking, checks of the spots and path into the target
            # Pose at the time of the image (not after the detection), yaw in rad
            vehicle_pose = (
                self.poses.at(self.image_time(msg, received)) if self.use_pose else None
            )
            # Time stamp of the image (time step of the tracker), 0: not set
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            result = self.pipeline.update(
                spots,
                vehicle_pose,
                stamp=stamp if stamp > 0 else None,
                field_of_view=self.view.field_of_view(
                    image, int(self.model_config.get("visibility_border", 8))
                ),
            )

        with timer.Timer(name="publish", filter_strength=40):
            self.publish_result(result, msg.header)

        if self._debug:
            with timer.Timer(name="debug", filter_strength=40):
                debug_image = visualization.draw_parking(
                    image, result, self.view, self.pipeline.vehicle
                )

                self.debug_image_publisher.publish(  # type: ignore
                    self.cv_bridge.cv2_to_imgmsg(debug_image, encoding="bgr8")
                )

        timer.Timer(logger=self.get_logger().info).print()  # type: ignore

    def publish_result(
        self, result: ParkingResult, image_header: std_msgs.msg.Header
    ) -> None:
        """Publish the path into the target spot in the vehicle frame.

        Without a target, an empty path and no segments are published, so the
        controller knows that there is no target (anymore). All positions in mm (as
        the pose_estimation), the orientations are quaternions.

        Args:
            result: Result of the parking pipeline.
            image_header: Header of the image (time stamp of the detection).
        """
        header = std_msgs.msg.Header(stamp=image_header.stamp, frame_id=self.frame_id)
        path_msg = nav_msgs.msg.Path(header=header)
        segments_msg = std_msgs.msg.Float32MultiArray()

        target = result.target
        if target is not None and target.path is not None and target.goal is not None:
            step = self.pipeline.config["planner"]["sample_step"]
            path_msg.poses = [
                geometry_msgs.msg.PoseStamped(header=header, pose=to_pose(x, y, yaw))
                for x, y, yaw, _, _ in target.path.sample(step)
            ]
            self.target_publisher.publish(  # type: ignore
                geometry_msgs.msg.PoseStamped(
                    header=header,
                    pose=to_pose(target.goal.x, target.goal.y, target.goal.yaw),
                )
            )
            # kappa(s) for the controller: [length (mm), curvature (1/mm),
            # direction (1: forward, -1: backward)] per segment, starting at the
            # current rear axle position
            segments_msg.layout.dim = [
                std_msgs.msg.MultiArrayDimension(
                    label="segments", size=len(target.path.segments), stride=3
                ),
                std_msgs.msg.MultiArrayDimension(
                    label="length,curvature,direction", size=3, stride=1
                ),
            ]
            segments_msg.data = [
                float(value)
                for segment in target.path.segments
                for value in (segment.length, segment.curvature, segment.direction)
            ]
            self.get_logger().debug(
                f"Target spot #{target.track.id} ({target.track.kind}), "
                f"{target.path.name}, {target.path.length:.0f} mm"
            )

        self.path_publisher.publish(path_msg)  # type: ignore
        self.segments_publisher.publish(segments_msg)  # type: ignore


def to_pose(x: float, y: float, yaw: float) -> geometry_msgs.msg.Pose:
    """Create a pose message in the plane.

    Args:
        x: Position in mm.
        y: Position in mm.
        yaw: Orientation in rad.

    Returns:
        The pose with the orientation as quaternion.
    """
    pose = geometry_msgs.msg.Pose()
    pose.position.x = float(x)
    pose.position.y = float(y)
    pose.orientation.z = math.sin(yaw / 2)
    pose.orientation.w = math.cos(yaw / 2)
    return pose


def main(args: list[str] | None = None) -> None:
    """Main function to start the ParkingPerceptionNode.

    Args:
        args: Launch arguments (default: None)
    """
    rclpy.init(args=args)
    node = ParkingPerceptionNode()

    # We have 2 options on how to run the node:
    # 1. Let the node idle in the background with 'rclpy.spin(node)' if we want to let
    #   subscriber callback function handle the execution of our code.
    #   TODO: is it possible in this way, that our callback gets executed multiple times
    #       in parallel?
    # 2. Run the node in a while loop that waits for incoming messages and then executes
    #   our code. This makes sure that always the latest message is processed and never
    #   multiple messages in parallel. It should be used if the processing of the
    #   message/execution of our code takes longer than the time between incoming #
    #   messages.

    try:
        use_wait_for_message = True
        if use_wait_for_message:
            while rclpy.ok():
                rclpy.spin_once(node)
        else:
            rclpy.spin(node)

    except (KeyboardInterrupt, ExternalShutdownException):
        pass

    finally:
        node.destroy_node()

        # Shutdown if not already done by the ROS2 launch system
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

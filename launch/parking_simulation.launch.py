"""Parking in the Gazebo simulation.

Starts the simulation, the camera preprocessing and the pose estimation with the
simulated sensors, the parking perception and the maneuver node, which drives into
the first parking spot with a planned path:

    Gazebo ──/camera/image/raw──► camera_preprocessing (calibration of the sim camera)
       │                                 │ /camera/image/bev_wide
       │                                 ▼
       ├─/sensor/imu, /sensor/velocity─► pose_estimation ──/pose_estimation/pose─┐
       │                                                                         ▼
       │                             parking_perception_node ◄────────────────────┤
       │                                 │ /parking/path_segments                 │
       │                                 ▼                                        │
       └◄─/control/velocity/target, ── parking_maneuver_node ◄────────────────────┘
          /control/steering_angle/target

Usage:
    ros2 launch parking parking_simulation.launch.py [gui:=true] [rviz:=false]
        [road:=models/roads/parking_road] [maneuver:=true] [start_x:=0.0]
        [start_y:=-0.2]

The debug image is published on /parking/debug_image, the state of the maneuver on
/parking/maneuver_state.
"""

from pathlib import Path

import yaml
from ament_index_python import get_package_share_directory
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from launch import LaunchDescription


def generate_launch_description() -> LaunchDescription:
    """Generate the launch description.

    Returns:
        LaunchDescription -- The launch description.
    """
    parking_share = get_package_share_directory("parking")
    simulation_share = get_package_share_directory("simulation")
    pose_estimation_share = get_package_share_directory("pose_estimation")
    sim_config = str(Path(parking_share) / "config" / "sim")

    # Name and region of the parking bird's eye view (config/model.yaml),
    # camera_preprocessing publishes it as additional bird's eye view
    # /camera/image/bev_<name>, the perception subscribes to the same name
    with (Path(parking_share) / "config" / "model.yaml").open() as file:
        parking_bev = yaml.safe_load(file)["parking_bev"]
    view_name = parking_bev["bev_view"]

    start_pose = [
        "name: 'smarty', position: {x: ",
        LaunchConfiguration("start_x"),
        ", y: ",
        LaunchConfiguration("start_y"),
        "}",
    ]

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "gui", default_value="true", description="Gazebo GUI"
            ),
            DeclareLaunchArgument("rviz", default_value="false", description="RViz"),
            DeclareLaunchArgument(
                "road",
                default_value="models/roads/parking_road",
                description="Road of the simulation package (default_road: only one "
                "free spot)",
            ),
            DeclareLaunchArgument(
                "maneuver",
                default_value="true",
                description="Search a spot and park (false: only the perception)",
            ),
            DeclareLaunchArgument(
                "start_x", default_value="0.0", description="Start position (m)"
            ),
            DeclareLaunchArgument(
                "start_y",
                default_value="-0.2",
                description="Start position (m), -0.2: center of the right lane",
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    str(Path(simulation_share) / "launch" / "simulation.launch.py")
                ),
                launch_arguments={
                    "gui": LaunchConfiguration("gui"),
                    "rviz": LaunchConfiguration("rviz"),
                    "road": LaunchConfiguration("road"),
                }.items(),
            ),
            # The vehicle spawns on the center line
            TimerAction(
                period=3.0,
                actions=[
                    ExecuteProcess(
                        cmd=[
                            "gz",
                            "service",
                            "-s",
                            "/world/smartrollerz/set_pose",
                            "--reqtype",
                            "gz.msgs.Pose",
                            "--reptype",
                            "gz.msgs.Boolean",
                            "--timeout",
                            "5000",
                            "--req",
                            start_pose,
                        ],
                        output="log",
                    )
                ],
            ),
            Node(
                package="camera_preprocessing",
                executable="camera_preprocessing_node",
                name="camera_preprocessing_node",
                output="screen",
                parameters=[
                    {
                        # Calibration of the simulated camera
                        # (tools/calibrate_sim_camera.py), absolute paths
                        "calibration_file": str(Path(sim_config) / "calib_sim.bin"),
                        "config_file": str(Path(sim_config) / "camera_config_sim.yaml"),
                        "image_topic": "/camera/image/raw",
                        "undistorted_publisher_topic": "/camera/image/undistorted",
                        "birds_eye_publisher_topic": "/camera/image/bev",
                        "bev_views": [view_name],
                        **{
                            f"bev_view.{view_name}.{key}": parking_bev[key]
                            for key in ("x_range", "y_range", "resolution")
                        },
                    }
                ],
            ),
            Node(
                package="pose_estimation",
                executable="pose_estimation_node",
                name="pose_estimation_node",
                output="screen",
                parameters=[
                    str(Path(pose_estimation_share) / "config" / "ros_params.yaml"),
                    {
                        # The simulation has no measured steering angle, the
                        # simulated steering follows the target exactly
                        "sub_steering_angle_topic": "/control/steering_angle/target",
                        # Integrate in simulation time (slower than real time)
                        "use_sim_time": True,
                    },
                ],
            ),
            Node(
                package="parking",
                executable="parking_perception_node",
                name="parking_perception_node",
                output="screen",
                parameters=[
                    str(Path(parking_share) / "config" / "ros_params.yaml"),
                    {
                        "debug": True,
                        "calibration_file": "config/sim/calib_sim.bin",
                        "camera_config_file": "config/sim/camera_config_sim.yaml",
                        "model_config_overrides": "config/sim/model_overrides.yaml",
                        "planning_config_overrides": (
                            "config/sim/planning_overrides.yaml"
                        ),
                    },
                ],
                # Tiny matrices: no OpenBLAS threads (latency spikes on a busy CPU)
                additional_env={"OPENBLAS_NUM_THREADS": "1"},
            ),
            Node(
                package="parking",
                executable="parking_maneuver_node",
                name="parking_maneuver_node",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": True,
                        # The detection runs at about 0.5 Hz next to Gazebo on the CPU,
                        # slowly the vehicle moves about 5 cm per detection
                        "search_velocity": 0.15,
                        # End of the parking area of the default road
                        "max_search_distance": 5000.0,
                    }
                ],
                condition=IfCondition(LaunchConfiguration("maneuver")),
            ),
        ]
    )

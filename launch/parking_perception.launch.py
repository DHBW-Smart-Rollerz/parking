import os

from ament_index_python import get_package_share_directory
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from launch import LaunchDescription


def generate_launch_description():
    """Generate the launch description.

    Returns:
        LaunchDescription -- The launch description.
    """
    debug = LaunchConfiguration("debug")
    params_file = LaunchConfiguration("params_file")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "debug", default_value="False", description="Enable debug mode"
            ),
            DeclareLaunchArgument(
                "params_file",
                default_value=os.path.join(
                    get_package_share_directory("parking"),
                    "config",
                    "ros_params.yaml",
                ),
                description="Path to the ROS parameters file",
            ),
            Node(
                package="parking",
                namespace="",  # Is also the namespace for loading the params
                executable="parking_perception_node",
                name="parking_perception_node",
                parameters=[
                    {"debug": debug},
                    params_file,
                ],
                # NumPy without OpenBLAS threads: the matrices are tiny, waiting for
                # the threads caused latency spikes of up to 10 ms on a busy CPU
                additional_env={"OPENBLAS_NUM_THREADS": "1"},
            ),
        ]
    )

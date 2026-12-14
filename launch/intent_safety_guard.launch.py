import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("intent_safety_guard")
    default_config = os.path.join(pkg_share, "config", "d1m_safety_guard.yaml")

    config_arg = DeclareLaunchArgument(
        "config_file",
        default_value=default_config,
        description="Path to YAML parameter file for intent_safety_guard.",
    )

    guard_node = Node(
        package="intent_safety_guard",
        executable="safety_guard_node",
        name="intent_safety_guard",
        output="screen",
        parameters=[LaunchConfiguration("config_file")],
    )

    return LaunchDescription([config_arg, guard_node])

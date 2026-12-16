import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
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
    use_sim_time_arg = DeclareLaunchArgument(
        "use_sim_time",
        default_value="false",
        description="Use the ROS clock for the guard and RViz2.",
    )
    rviz_arg = DeclareLaunchArgument(
        "rviz",
        default_value="false",
        description="Launch RViz2 with the intent safety guard preset.",
    )

    use_sim_time = LaunchConfiguration("use_sim_time")
    guard_node = Node(
        package="intent_safety_guard",
        executable="safety_guard_node",
        name="intent_safety_guard",
        output="screen",
        parameters=[LaunchConfiguration("config_file"), {"use_sim_time": use_sim_time}],
    )
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        arguments=["-d", os.path.join(pkg_share, "rviz", "intent_safety_guard.rviz")],
        parameters=[{"use_sim_time": use_sim_time}],
        condition=IfCondition(LaunchConfiguration("rviz")),
    )

    return LaunchDescription([config_arg, use_sim_time_arg, rviz_arg, guard_node, rviz_node])

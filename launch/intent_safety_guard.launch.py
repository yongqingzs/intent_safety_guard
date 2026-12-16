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
    bag_tf_arg = DeclareLaunchArgument(
        "bag_tf",
        default_value="false",
        description="Publish fallback static TFs (body_imu->d1m_base, body_imu->horizon) for bag replay.",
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
    bag_tf_base_node = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="bag_tf_body_to_d1m_base",
        arguments=["--x", "0", "--y", "0", "--z", "0", "--roll", "0", "--pitch", "0", "--yaw", "0",
                   "--frame-id", "body_imu", "--child-frame-id", "d1m_base"],
        condition=IfCondition(LaunchConfiguration("bag_tf")),
    )
    bag_tf_horizon_node = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="bag_tf_body_to_horizon",
        arguments=["--x", "0", "--y", "0", "--z", "0", "--roll", "0", "--pitch", "0", "--yaw", "0",
                   "--frame-id", "body_imu", "--child-frame-id", "horizon"],
        condition=IfCondition(LaunchConfiguration("bag_tf")),
    )

    return LaunchDescription([
        config_arg,
        use_sim_time_arg,
        rviz_arg,
        bag_tf_arg,
        guard_node,
        rviz_node,
        bag_tf_base_node,
        bag_tf_horizon_node,
    ])

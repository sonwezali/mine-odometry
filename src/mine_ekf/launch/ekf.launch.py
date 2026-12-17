"""Launch mine_ekf_node (and optionally extended KISS-ICP) for the Husky mine sim."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    default_params = os.path.join(
        get_package_share_directory("mine_ekf"), "config", "ekf_params.yaml"
    )
    kiss_launch = os.path.join(
        get_package_share_directory("kiss_icp"), "launch", "husky_odometry.launch.py"
    )

    use_sim_time_arg = DeclareLaunchArgument(
        "use_sim_time",
        default_value="true",
        description="Use simulation clock if true.",
    )
    mode_arg = DeclareLaunchArgument(
        "mode",
        default_value="learned",
        description="EKF mode: fixed, calib, handcrafted, or learned.",
    )
    weights_arg = DeclareLaunchArgument(
        "weights_path",
        default_value="/workspace/ml/weights/minet.pt",
        description="Path to trained MiNet checkpoint.",
    )
    with_kiss_arg = DeclareLaunchArgument(
        "with_kiss",
        default_value="false",
        description="Also launch extended KISS-ICP node alongside mine_ekf.",
    )

    kiss_include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(kiss_launch),
        condition=IfCondition(LaunchConfiguration("with_kiss")),
        launch_arguments={"use_sim_time": LaunchConfiguration("use_sim_time")}.items(),
    )

    ekf_node = Node(
        package="mine_ekf",
        executable="ekf_node",
        name="mine_ekf_node",
        output="screen",
        parameters=[
            default_params,
            {
                "use_sim_time": ParameterValue(
                    LaunchConfiguration("use_sim_time"), value_type=bool
                ),
                "mode": LaunchConfiguration("mode"),
                "weights_path": LaunchConfiguration("weights_path"),
            },
        ],
    )

    return LaunchDescription(
        [use_sim_time_arg, mode_arg, weights_arg, with_kiss_arg, kiss_include, ekf_node]
    )

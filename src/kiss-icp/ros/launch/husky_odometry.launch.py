"""Launch extended KISS-ICP configured for the Clearpath Husky A200 mine simulation."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    default_config = os.path.join(
        get_package_share_directory("kiss_icp"), "config", "husky_mine.yaml"
    )

    use_sim_time_arg = DeclareLaunchArgument(
        "use_sim_time",
        default_value="true",
        description="Use simulation (Gazebo) clock if true.",
    )
    config_arg = DeclareLaunchArgument(
        "config_file",
        default_value=default_config,
        description="Path to the KISS-ICP ROS 2 parameter YAML file.",
    )
    topic_arg = DeclareLaunchArgument(
        "topic",
        default_value="/a200_0000/sensors/lidar3d_0/points",
        description="Input 3D LiDAR PointCloud2 topic.",
    )

    kiss_node = Node(
        package="kiss_icp",
        executable="kiss_icp_node",
        name="kiss_icp_node",
        output="screen",
        remappings=[
            ("pointcloud_topic", LaunchConfiguration("topic")),
            ("/tf", "/a200_0000/tf"),
            ("/tf_static", "/a200_0000/tf_static"),
        ],
        parameters=[
            LaunchConfiguration("config_file"),
            {
                "use_sim_time": ParameterValue(
                    LaunchConfiguration("use_sim_time"), value_type=bool
                )
            },
        ],
    )

    return LaunchDescription([use_sim_time_arg, config_arg, topic_arg, kiss_node])

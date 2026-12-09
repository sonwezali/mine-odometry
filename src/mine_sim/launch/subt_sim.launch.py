import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (ExecuteProcess, DeclareLaunchArgument, IncludeLaunchDescription,
                            SetEnvironmentVariable)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch.substitutions import EnvironmentVariable, LaunchConfiguration

WORLDS = os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', 'worlds'))
LAUNCH = os.path.join(get_package_share_directory('clearpath_gz'), 'launch')


def generate_launch_description():
    names = ['world', 'x', 'y', 'z', 'yaw', 'rviz', 'generate']
    args_extra = [DeclareLaunchArgument('headless', default_value='false')]
    defaults = ['subt_tunnel', '0.0', '0.0', '0.15', '0.0', 'false', 'true']
    args = [DeclareLaunchArgument(n, default_value=d) for n, d in zip(names, defaults)]
    cfg = {n: LaunchConfiguration(n) for n in names}

    def include(name, keys):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(LAUNCH, name)),
            launch_arguments={k: cfg[k] for k in keys}.items())

    return LaunchDescription([
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', [WORLDS, ':', EnvironmentVariable('GZ_SIM_RESOURCE_PATH', default_value='')]),
        *args, *args_extra,
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(LAUNCH, 'gz_sim.launch.py')), launch_arguments={'world': [WORLDS, '/', cfg['world']], 'headless': LaunchConfiguration('headless')}.items()),
        include('robot_spawn.launch.py', names),
        Node(package='ros_gz_bridge', executable='parameter_bridge', name='ground_truth_bridge',
             arguments=['/ground_truth/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry'],
             parameters=[{'use_sim_time': True}], output='screen'),
        ExecuteProcess(cmd=['python3', os.path.join(os.path.dirname(WORLDS), 'scripts', 'imu_corruptor.py'),
                            '--ros-args', '-p', 'use_sim_time:=true'], output='screen'),
    ])

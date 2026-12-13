"""Nav2 servers for the Husky in the a200_0000 namespace, odom frame only (no map, no AMCL).

Start the sim first (mine_sim/scripts/run_sim.sh), then:
  ros2 launch src/mine_nav/launch/nav.launch.py
and send a route with mine_nav/scripts/run_mission.py.
"""
import os

from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node
from nav2_common.launch import RewrittenYaml

HERE = os.path.dirname(os.path.realpath(__file__))
PARAMS = os.path.join(HERE, '..', 'config', 'nav2_params.yaml')
NS = 'a200_0000'
SERVERS = {
    'controller_server': 'nav2_controller',
    'planner_server': 'nav2_planner',
    'behavior_server': 'nav2_behaviors',
    'bt_navigator': 'nav2_bt_navigator',
    'waypoint_follower': 'nav2_waypoint_follower',
}


def generate_launch_description():
    # Put the parameters under the namespace so /a200_0000/<node> finds them
    params = RewrittenYaml(source_file=PARAMS, root_key=NS, param_rewrites={}, convert_types=True)
    # TF is namespaced in the Clearpath sim: /a200_0000/tf
    remap = [('/tf', 'tf'), ('/tf_static', 'tf_static')]
    nodes = [Node(package=pkg, executable=name, name=name, namespace=NS, output='screen',
                  parameters=[params], remappings=remap)
             for name, pkg in SERVERS.items()]
    # Levelled obstacle cloud for the costmaps (scripts are not installed, so run by path)
    nodes.append(ExecuteProcess(
        cmd=['python3', os.path.join(HERE, '..', 'scripts', 'level_cloud.py'),
             '--ros-args', '-p', 'use_sim_time:=true'],
        output='screen'))
    # Speed limit from the IMU tilt (slower on slopes)
    nodes.append(ExecuteProcess(
        cmd=['python3', os.path.join(HERE, '..', 'scripts', 'slope_speed.py'),
             '--ros-args', '-p', 'use_sim_time:=true'],
        output='screen'))
    nodes.append(Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
                      name='lifecycle_manager_navigation', namespace=NS, output='screen',
                      parameters=[{'use_sim_time': True, 'autostart': True,
                                   'node_names': list(SERVERS)}]))
    return LaunchDescription(nodes)

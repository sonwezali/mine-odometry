#!/usr/bin/env bash
# Generate Clearpath files, patch lidar rate to 10 Hz, then launch the sim.
# usage: run_sim.sh [launch args, e.g. headless:=true]
set -e
SETUP="$HOME/clearpath/"
PKG="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$SETUP"
if [ -f "$PKG/config/robot.yaml" ]; then
  cp "$PKG/config/robot.yaml" "$SETUP/robot.yaml"
else
  echo "WARN: $PKG/config/robot.yaml not found, using existing $SETUP/robot.yaml"
fi
ros2 run clearpath_generator_common generate_description -s "$SETUP"
ros2 run clearpath_generator_common generate_semantic_description -s "$SETUP"
ros2 run clearpath_generator_gz generate_launch -s "$SETUP"
ros2 run clearpath_generator_gz generate_param -s "$SETUP"
# Clearpath hardcodes 20 Hz for 3D lidars (no robot.yaml option yet); use 10 Hz like a real VLP-16
# Effective range in a dusty mine is short; 15 m makes long straight tunnels degenerate for scan matching
sed -i '/velodyne_lidar name=/ { s/update_rate="20"/update_rate="10"/; s/max_range="130.0"/max_range="15.0"/ }' "$SETUP/robot.urdf.xacro"
# Ground truth: exact pose/twist of the robot from Gazebo (evaluation and training only, never into the EKF)
GT='<gazebo><plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher"><odom_frame>world</odom_frame><robot_base_frame>base_link</robot_base_frame><odom_topic>/ground_truth/odom</odom_topic><odom_publish_frequency>50</odom_publish_frequency><dimensions>3</dimensions></plugin></gazebo>'
sed -i "s|</robot>|${GT}\n</robot>|" "$SETUP/robot.urdf.xacro"
grep -o 'velodyne_lidar name="[^"]*"\|update_rate="[0-9]*"\|max_range="[0-9.]*"' "$SETUP/robot.urdf.xacro"
exec ros2 launch "$PKG/launch/subt_sim.launch.py" generate:=false "$@"

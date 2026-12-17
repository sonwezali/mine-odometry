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
# CLEARPATH_EKF=0 turns off Clearpath's robot_localization EKF, so our own EKF (mine_ekf) can publish odom -> base_link
if [ "${CLEARPATH_EKF:-1}" = "0" ]; then
  sed -i 's/^platform:$/platform:\n  enable_ekf: false/' "$SETUP/robot.yaml"
  echo "Clearpath EKF disabled"
fi
ros2 run clearpath_generator_common generate_description -s "$SETUP"
ros2 run clearpath_generator_common generate_semantic_description -s "$SETUP"
ros2 run clearpath_generator_gz generate_launch -s "$SETUP"
ros2 run clearpath_generator_gz generate_param -s "$SETUP"
# Injected wheel scale error: controller assumes a 4% larger wheel radius, so wheel odometry overestimates distance by 4%
sed -i -E 's/^(\s*)(left|right)_wheel_radius_multiplier: 1.0/\1\2_wheel_radius_multiplier: 1.04/' "$SETUP/platform/config/control.yaml"
grep -n "radius_multiplier" "$SETUP/platform/config/control.yaml"
# Clearpath hardcodes 20 Hz for 3D lidars (no robot.yaml option yet); use 10 Hz like a real VLP-16
# Effective range in a dusty mine is short; 15 m makes long straight tunnels degenerate for scan matching
sed -i '/velodyne_lidar name=/ { s/update_rate="20"/update_rate="10"/; s/max_range="130.0"/max_range="15.0"/ }' "$SETUP/robot.urdf.xacro"
# Ground truth: exact pose/twist of the robot from Gazebo (evaluation and training only, never into the EKF)
GT='<gazebo><plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher"><odom_frame>world</odom_frame><robot_base_frame>base_link</robot_base_frame><odom_topic>/ground_truth/odom</odom_topic><odom_publish_frequency>50</odom_publish_frequency><dimensions>3</dimensions></plugin></gazebo>'
sed -i "s|</robot>|${GT}\n</robot>|" "$SETUP/robot.urdf.xacro"
grep -o 'velodyne_lidar name="[^"]*"\|update_rate="[0-9]*"\|max_range="[0-9.]*"' "$SETUP/robot.urdf.xacro"
# Prefetch Gazebo Fuel models for the selected world before launching so spawner does not time out
if [ "${SKIP_PREFETCH:-0}" != "1" ]; then
  WORLD="subt_tunnel"
  for arg in "$@"; do
    case "$arg" in world:=*) WORLD="${arg#world:=}" ;; esac
  done
  if [ -f "$PKG/worlds/${WORLD}.sdf" ]; then
    python3 "$PKG/scripts/prefetch_models.py" "$PKG/worlds/${WORLD}.sdf"
  fi
fi
exec ros2 launch "$PKG/launch/subt_sim.launch.py" generate:=false "$@"

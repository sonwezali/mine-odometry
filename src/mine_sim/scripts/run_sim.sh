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
sed -i '/velodyne_lidar name=/ s/update_rate="20"/update_rate="10"/' "$SETUP/robot.urdf.xacro"
grep -o 'velodyne_lidar name="[^"]*"\|update_rate="[0-9]*"' "$SETUP/robot.urdf.xacro"
exec ros2 launch "$PKG/launch/subt_sim.launch.py" generate:=false "$@"

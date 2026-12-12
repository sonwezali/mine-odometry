#!/usr/bin/env bash
# Record a run with the standard topic set, optionally with a scripted drive.
# usage: record_run.sh <bag_name> [none | calib | route:<file> [route_driver args]]
#   none          (default) record until Ctrl+C, drive by hand
#   calib         10 s still, spin left, spin right, 1 m-radius circle, ~8 m straight (use in the staging area)
#   route:<file>  follow a route with route_driver.py, e.g.
#                 record_run.sh tunnel_03 route:src/mine_sim/routes/test_square.txt --speed 0.3 --reverse
# Bags go to $BAG_DIR (default ~/bags). Start the sim first (run_sim.sh).
set -e
NAME=${1:?usage: record_run.sh <bag_name> [none | calib | route:<file> [args]]}
DRIVE=${2:-none}
shift $(( $# < 2 ? $# : 2 ))
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=${BAG_DIR:-$HOME/bags}
mkdir -p "$OUT"
if [ -e "$OUT/$NAME" ]; then echo "$OUT/$NAME already exists"; exit 1; fi

TOPICS=(
  /clock
  /ground_truth/odom
  /a200_0000/platform/odom
  /a200_0000/platform/joint_states
  /a200_0000/cmd_vel
  /a200_0000/sensors/imu_0/data
  /a200_0000/sensors/imu_0/data_corrupted
  /a200_0000/sensors/lidar3d_0/points
  /a200_0000/tf
  /a200_0000/tf_static
)

pub() { ros2 topic pub -r 10 --times "$1" /a200_0000/cmd_vel geometry_msgs/msg/TwistStamped "$2" > /dev/null; }
drive_calib() {
  echo "still 10 s"; sleep 10
  echo "spin left"; pub 126 "{twist: {angular: {z: 0.5}}}"; sleep 2
  echo "spin right"; pub 126 "{twist: {angular: {z: -0.5}}}"; sleep 2
  echo "circle"; pub 210 "{twist: {linear: {x: 0.3}, angular: {z: 0.3}}}"; sleep 2
  echo "straight ~8 m"; pub 160 "{twist: {linear: {x: 0.5}}}"
  echo "still 5 s"; sleep 5
}
drive_route() {
  echo "still 5 s"; sleep 5
  python3 "$HERE/route_driver.py" "$ROUTE" "$@"
  echo "still 5 s"; sleep 5
}

case "$DRIVE" in
  none)
    echo "Recording to $OUT/$NAME. Drive by hand, Ctrl+C to stop."
    trap true INT   # let Ctrl+C stop only the recorder, then show the summary
    ros2 bag record -o "$OUT/$NAME" "${TOPICS[@]}" || true
    trap - INT
    ros2 bag info "$OUT/$NAME"
    if ros2 bag info "$OUT/$NAME" | grep -q "Count: 0 "; then echo "WARNING: some topics have 0 messages"; fi
    exit 0 ;;
  calib) ;;
  route:*) ROUTE="${DRIVE#route:}"; [ -f "$ROUTE" ] || { echo "route file not found: $ROUTE"; exit 1; } ;;
  *) echo "unknown drive: $DRIVE"; exit 1 ;;
esac

# Wait until the sim is publishing, otherwise the recorder can subscribe too early and miss topics (seen with tf)
wait_for() { timeout 60 ros2 topic echo "$1" --once > /dev/null 2>&1 || { echo "no message on $1 after 60 s - is the sim running?"; exit 1; }; }
for t in /clock /ground_truth/odom /a200_0000/tf /a200_0000/sensors/lidar3d_0/points; do wait_for "$t"; done
sleep 2
ros2 bag record -o "$OUT/$NAME" "${TOPICS[@]}" < /dev/null > "/tmp/record_$NAME.log" 2>&1 &
REC=$!
trap 'kill -TERM $REC 2>/dev/null; wait $REC' EXIT
sleep 3
case "$DRIVE" in calib) drive_calib ;; route:*) drive_route "$@" ;; esac
kill -TERM $REC; wait $REC; trap - EXIT
ros2 bag info "$OUT/$NAME"
if ros2 bag info "$OUT/$NAME" | grep -q "Count: 0 "; then
  echo "WARNING: some topics have 0 messages:"; ros2 bag info "$OUT/$NAME" | grep "Count: 0 "
fi

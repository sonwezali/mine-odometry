#!/usr/bin/env bash
# Collect diverse World 1 (subt_tunnel) training & validation bags with extended KISS-ICP.
# NEVER run this on subt_test (World 2 must remain strictly unseen until final evaluation).
#
# usage: ml/data/collect_train_bags.sh [output_dir=~/bags/train]
set -euo pipefail

OUT_DIR="${1:-$HOME/bags/train}"
mkdir -p "$OUT_DIR"
WS="$(cd "$(dirname "$0")/../.." && pwd)"

SIM_PID=""
KISS_PID=""
REC_PID=""
ACTIVE_PARTIAL=""

cleanup_all() {
  local had_work=0
  if [[ -n "$REC_PID" || -n "$KISS_PID" || -n "$SIM_PID" ]]; then
    had_work=1
    kill ${REC_PID:+"$REC_PID"} ${KISS_PID:+"$KISS_PID"} ${SIM_PID:+"$SIM_PID"} 2>/dev/null || true
    REC_PID=""
    KISS_PID=""
    SIM_PID=""
  fi
  if [[ -n "$ACTIVE_PARTIAL" && -e "$ACTIVE_PARTIAL" ]]; then
    rm -rf "$ACTIVE_PARTIAL"
    ACTIVE_PARTIAL=""
  fi
  if [[ "$had_work" -eq 1 ]]; then
    pkill -f "gz sim" 2>/dev/null || true
    pkill -f kiss_icp_node 2>/dev/null || true
    sleep 2
  fi
}
trap cleanup_all EXIT INT TERM

record_one() {
  local name="$1"
  local route="$2"
  shift 2
  local bag="$OUT_DIR/$name"
  if [ -e "$bag" ]; then
    echo "[collect] Skipping $name (already exists at $bag)"
    return 0
  fi

  local partial="${bag}.partial"
  rm -rf "$partial"
  ACTIVE_PARTIAL="$partial"

  echo "============================================================"
  echo "[collect] Recording $name ($route $*)"
  echo "============================================================"
  "$WS/src/mine_sim/scripts/run_sim.sh" world:=subt_tunnel headless:=true >"/tmp/sim_${name}.log" 2>&1 &
  SIM_PID=$!
  ros2 launch kiss_icp husky_odometry.launch.py >"/tmp/kiss_${name}.log" 2>&1 &
  KISS_PID=$!

  timeout 60 ros2 topic echo /kiss/scan_match_info --once >/dev/null 2>&1
  timeout 30 ros2 topic echo /ground_truth/odom --once >/dev/null 2>&1
  sleep 1

  ros2 bag record -s mcap -o "$partial" \
    /clock \
    /ground_truth/odom \
    /kiss/scan_match_info \
    /a200_0000/platform/joint_states \
    /a200_0000/platform/odom \
    /a200_0000/sensors/imu_0/data_corrupted \
    >"/tmp/rec_${name}.log" 2>&1 &
  REC_PID=$!
  sleep 2

  python3 "$WS/src/mine_sim/scripts/route_driver.py" "$WS/$route" "$@"
  sleep 2

  kill -TERM "$REC_PID" && wait "$REC_PID" || true
  REC_PID=""
  mv "$partial" "$bag"
  ACTIVE_PARTIAL=""
  cleanup_all
  ros2 bag info "$bag" | grep -E "Duration:|Messages:|/kiss/scan_match_info|/ground_truth/odom"
}

# Diverse World 1 routes & speeds (bag-level split: hold out e.g. w1_side_fast for validation)
record_one w1_main_slow src/mine_sim/routes/main_tunnel.txt --speed 0.4
record_one w1_main_fast src/mine_sim/routes/main_tunnel.txt --speed 0.7
record_one w1_side_slow src/mine_sim/routes/side_tunnel.txt --speed 0.4
record_one w1_side_fast src/mine_sim/routes/side_tunnel.txt --speed 0.65
record_one w1_square    src/mine_sim/routes/test_square.txt --speed 0.5

echo "[collect] All World 1 bags ready in $OUT_DIR"

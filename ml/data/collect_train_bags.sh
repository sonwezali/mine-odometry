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
  if [[ -n "$REC_PID" ]]; then
    had_work=1
    kill -TERM "$REC_PID" 2>/dev/null || true
    wait "$REC_PID" 2>/dev/null || true
    REC_PID=""
  fi
  if [[ -n "$KISS_PID" ]]; then
    had_work=1
    kill -TERM -- -"$KISS_PID" 2>/dev/null || kill "$KISS_PID" 2>/dev/null || true
    KISS_PID=""
  fi
  if [[ -n "$SIM_PID" ]]; then
    had_work=1
    kill -TERM -- -"$SIM_PID" 2>/dev/null || kill "$SIM_PID" 2>/dev/null || true
    SIM_PID=""
  fi
  if [[ -n "$ACTIVE_PARTIAL" && -e "$ACTIVE_PARTIAL" ]]; then
    rm -rf "$ACTIVE_PARTIAL"
    ACTIVE_PARTIAL=""
  fi
  if [[ "$had_work" -eq 1 ]]; then
    pkill -f "[g]z sim" 2>/dev/null || true
    pkill -f "[p]arameter_bridge" 2>/dev/null || true
    pkill -f "[i]mu_corruptor.py" 2>/dev/null || true
    pkill -f "[k]iss_icp_node" 2>/dev/null || true
    sleep 3
  fi
}
trap cleanup_all EXIT INT TERM

wait_for_topic() {
  local topic="$1"
  local max_wait="${2:-60}"
  local deadline=$((SECONDS + max_wait))
  while [ "$SECONDS" -lt "$deadline" ]; do
    if timeout 5 ros2 topic echo "$topic" --once >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  echo "[collect] ERROR: timed out waiting for $topic after ${max_wait}s" >&2
  return 1
}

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
  setsid "$WS/src/mine_sim/scripts/run_sim.sh" world:=subt_tunnel headless:=true >"/tmp/sim_${name}.log" 2>&1 &
  SIM_PID=$!
  setsid ros2 launch kiss_icp husky_odometry.launch.py >"/tmp/kiss_${name}.log" 2>&1 &
  KISS_PID=$!

  wait_for_topic /kiss/scan_match_info 60 || { cleanup_all; return 1; }
  wait_for_topic /ground_truth/odom 30 || { cleanup_all; return 1; }
  # Wait up to 20s for ros2_control velocity controller activation (guards against Gazebo spawner flake)
  local ctrl_ok=0
  for _ in $(seq 1 20); do
    if grep -q "Configured and activated platform_velocity_controller" "/tmp/sim_${name}.log"; then
      ctrl_ok=1
      break
    fi
    sleep 1
  done
  if [ "$ctrl_ok" -ne 1 ]; then
    echo "[collect] WARN: platform_velocity_controller not activated for $name; retrying..." >&2
    cleanup_all
    return 1
  fi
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

  timeout 240 python3 "$WS/src/mine_sim/scripts/route_driver.py" "$WS/$route" "$@" || { cleanup_all; return 1; }
  sleep 2

  kill -TERM "$REC_PID" && wait "$REC_PID" || true
  REC_PID=""
  mv "$partial" "$bag"
  ACTIVE_PARTIAL=""
  cleanup_all
  ros2 bag info "$bag" | grep -E "Duration:|Messages:|/kiss/scan_match_info|/ground_truth/odom" || true
}

record_with_retry() {
  for attempt in 1 2; do
    if record_one "$@"; then
      return 0
    fi
    echo "[collect] Retrying $1 (attempt $((attempt + 1))/2)..." >&2
  done
  echo "[collect] ERROR: failed to record $1 after 2 attempts" >&2
  return 1
}

# Diverse World 1 routes & speeds (bag-level split: hold out e.g. w1_side_fast for validation)
record_with_retry w1_main_slow src/mine_sim/routes/main_tunnel.txt --speed 0.4
record_with_retry w1_main_fast src/mine_sim/routes/main_tunnel.txt --speed 0.7
record_with_retry w1_side_slow src/mine_sim/routes/side_tunnel.txt --speed 0.4
record_with_retry w1_side_fast src/mine_sim/routes/side_tunnel.txt --speed 0.65
record_with_retry w1_square    src/mine_sim/routes/test_square.txt --speed 0.5

echo "[collect] All World 1 bags ready in $OUT_DIR"

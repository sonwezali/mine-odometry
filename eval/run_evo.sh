#!/usr/bin/env bash
# Replay an MCAP rosbag2 through all 5 methods and benchmark APE with evo (--align_origin).
# usage: eval/run_evo.sh <bag_dir> [out_dir]
set -euo pipefail

BAG_DIR="${1:?usage: eval/run_evo.sh <bag_dir> [out_dir]}"
OUT_DIR="${2:-/tmp/ablation_out}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

python3 "$REPO_ROOT/eval/run_ablation.py" --bag "$BAG_DIR" --out-dir "$OUT_DIR"

echo ""
echo "=== Official evo_ape (--align_origin) Results ==="
for method in m1_raw_wheel m2_fixed_ekf m3_calib_ekf m4_handcrafted_ekf m5_learned_ekf; do
  echo ""
  echo "--- $method ---"
  evo_ape tum "$OUT_DIR/gt.tum" "$OUT_DIR/${method}.tum" --align_origin -v
done

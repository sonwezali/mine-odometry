#!/usr/bin/env python3
"""Extract (X, E, bag_ids) training dataset from World 1 MCAP rosbags.

Reads `/kiss/scan_match_info` (10 Hz) and `/ground_truth/odom` (50 Hz) via `rosbag2_py`,
interpolates ground-truth poses to exact LiDAR timestamps, computes body-frame scan-to-scan
errors [ex, ey, eyaw], extracts 18-dim features via `ml.features.extract_features`, and
writes a compressed `.npz` file with per-scan `bag_ids` for bag-level train/val splitting.

usage:
  python3 ml/data/extract_dataset.py \
    --bags-dir ~/bags/train \
    --out ml/data/world1_dataset.npz
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ml.features import extract_features


def quat_to_yaw(q: Any) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def compute_gt_body_delta(gt: np.ndarray, t_prev: float, t_cur: float) -> tuple[float, float, float]:
    """Interpolate GT (t, x, y, unwrapped_yaw) and return body-frame (dx, dy, dyaw)."""
    x0, y0, yaw0 = (float(np.interp(t_prev, gt[:, 0], gt[:, k])) for k in (1, 2, 3))
    x1, y1, yaw1 = (float(np.interp(t_cur, gt[:, 0], gt[:, k])) for k in (1, 2, 3))
    c0, s0 = math.cos(yaw0), math.sin(yaw0)
    dx = c0 * (x1 - x0) + s0 * (y1 - y0)
    dy = -s0 * (x1 - x0) + c0 * (y1 - y0)
    dyaw = wrap_angle(yaw1 - yaw0)
    return dx, dy, dyaw


def extract_bag(bag_dir: Path, max_dt: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (X, E, stamps) from a single MCAP rosbag2 directory."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from nav_msgs.msg import Odometry
    from mine_msgs.msg import ScanMatchInfo

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id="mcap"),
        rosbag2_py.ConverterOptions("", ""),
    )
    reader.set_filter(rosbag2_py.StorageFilter(topics=["/ground_truth/odom", "/kiss/scan_match_info"]))

    gt_rows: list[tuple[float, float, float, float]] = []
    infos: list[tuple[float, Any]] = []

    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == "/ground_truth/odom":
            m = deserialize_message(data, Odometry)
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            p = m.pose.pose.position
            gt_rows.append((t, p.x, p.y, quat_to_yaw(m.pose.pose.orientation)))
        elif topic == "/kiss/scan_match_info":
            m = deserialize_message(data, ScanMatchInfo)
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            infos.append((t, m))

    if len(gt_rows) < 2 or len(infos) < 2:
        raise RuntimeError(f"Bag {bag_dir} missing GT ({len(gt_rows)}) or ScanMatchInfo ({len(infos)})")

    gt = np.asarray(gt_rows, dtype=np.float64)
    _, unique_idx = np.unique(gt[:, 0], return_index=True)
    gt = gt[unique_idx]
    if len(gt) < 2:
        raise RuntimeError(f"Bag {bag_dir} has fewer than 2 unique GT timestamps ({len(gt)})")
    gt[:, 3] = np.unwrap(gt[:, 3])

    infos.sort(key=lambda item: item[0])
    dedup_infos: list[tuple[float, Any]] = []
    for t, m in infos:
        if not dedup_infos or t > dedup_infos[-1][0]:
            dedup_infos.append((t, m))
    infos = dedup_infos

    X_list: list[np.ndarray] = []
    E_list: list[list[float]] = []
    T_list: list[float] = []

    for idx in range(1, len(infos)):
        t_cur, m = infos[idx]
        t_prev, _ = infos[idx - 1]
        dt_stamp = t_cur - t_prev
        if (
            dt_stamp <= 0.01
            or dt_stamp > max_dt
            or abs(dt_stamp - float(m.dt)) >= 0.02
            or m.dt <= 0.01
            or m.dt > max_dt
            or m.num_correspondences == 0
        ):
            continue
        if t_prev < gt[0, 0] or t_cur > gt[-1, 0]:
            continue

        dx_gt, dy_gt, dyaw_gt = compute_gt_body_delta(gt, t_prev, t_cur)
        dx_k = float(m.delta_pose.position.x)
        dy_k = float(m.delta_pose.position.y)
        dyaw_k = quat_to_yaw(m.delta_pose.orientation)

        err = [dx_k - dx_gt, dy_k - dy_gt, wrap_angle(dyaw_k - dyaw_gt)]
        feats = extract_features(
            np.asarray(m.hessian, dtype=np.float64),
            int(m.num_correspondences),
            float(m.residual_rms),
            float(m.dt),
        )
        X_list.append(feats)
        E_list.append(err)
        T_list.append(t_cur)

    if not X_list:
        raise RuntimeError(f"Bag {bag_dir} produced 0 valid aligned scan pairs.")

    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(E_list, dtype=np.float32),
        np.asarray(T_list, dtype=np.float64),
    )


def find_bag_dirs(bags_dir: Path) -> list[Path]:
    return sorted(p.parent for p in bags_dir.rglob("metadata.yaml"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract World 1 degeneracy dataset from MCAP bags.")
    parser.add_argument("--bags-dir", type=Path, required=True, help="Directory containing rosbag2 folders")
    parser.add_argument("--out", type=Path, default=Path("ml/data/world1_dataset.npz"), help="Output .npz path")
    args = parser.parse_args()

    bags_dir = args.bags_dir.expanduser()
    if not bags_dir.is_dir():
        raise SystemExit(f"Bags directory does not exist: {bags_dir}")

    bag_dirs = find_bag_dirs(bags_dir)
    if not bag_dirs:
        raise SystemExit(f"No rosbag2 directories (metadata.yaml) found under {bags_dir}")

    all_X, all_E, all_T, all_ids = [], [], [], []
    bag_names = []
    for bag_id, bdir in enumerate(bag_dirs):
        X, E, T = extract_bag(bdir)
        bag_names.append(bdir.name)
        all_X.append(X)
        all_E.append(E)
        all_T.append(T)
        all_ids.append(np.full(len(X), bag_id, dtype=np.int32))
        print(
            f"  [{bag_id}] {bdir.name:28s}: {len(X):4d} scans | "
            f"mean|ex|={np.mean(np.abs(E[:, 0])):.4f}m, "
            f"mean|ey|={np.mean(np.abs(E[:, 1])):.4f}m, "
            f"mean|eyaw|={np.mean(np.abs(E[:, 2])):.4f}rad"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        X=np.vstack(all_X),
        E=np.vstack(all_E),
        stamps=np.concatenate(all_T),
        bag_ids=np.concatenate(all_ids),
        bag_names=np.asarray(bag_names),
    )
    print(f"Saved {sum(len(x) for x in all_X)} scans from {len(bag_names)} bags -> {args.out}")


if __name__ == "__main__":
    main()

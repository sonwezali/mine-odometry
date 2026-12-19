#!/usr/bin/env python3
"""Offline 5-method ablation replay on an MCAP rosbag2 directory.

Replays sensor streams chronologically through:
  1. m1_raw_wheel        (/a200_0000/platform/odom)
  2. m2_fixed_ekf        (fixed parameters, fixed R)
  3. m3_calib_ekf        (online calibration, fixed R)
  4. m4_handcrafted_ekf  (online calibration + HandcraftedDegeneracyModel)
  5. m5_learned_ekf      (online calibration + MiNet DegeneracyPredictor)

Exports TUM trajectories (`gt.tum` + 5 methods) and `calibration_m5.csv`,
and prints origin-aligned ATE / final drift / calibration summaries.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EKF_PKG_ROOT = _REPO_ROOT / "src" / "mine_ekf"
for p in (str(_REPO_ROOT), str(_EKF_PKG_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mine_ekf.ekf_core import (
    EkfConfig,
    MineEkf,
    build_degeneracy_model,
    quat_to_yaw,
    wrap_angle,
    yaw_to_quat,
)
from mine_ekf.ekf_node import extract_wheel_kinematics

TOPICS = [
    "/ground_truth/odom",
    "/a200_0000/platform/odom",
    "/a200_0000/platform/joint_states",
    "/a200_0000/sensors/imu_0/data_corrupted",
    "/kiss/scan_match_info",
]

METHOD_SPECS = [
    ("m2_fixed_ekf", "fixed"),
    ("m3_calib_ekf", "calib"),
    ("m4_handcrafted_ekf", "handcrafted"),
    ("m5_learned_ekf", "learned"),
]


def _stamp_sec(stamp: Any) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def _read_bag_events(bag_dir: Path) -> tuple[list[tuple[float, float, float, float, float]], list[tuple[float, float, float, float, float]], list[tuple[float, int, str, Any]]]:
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu, JointState
    from mine_msgs.msg import ScanMatchInfo

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id="mcap"),
        rosbag2_py.ConverterOptions("", ""),
    )
    reader.set_filter(rosbag2_py.StorageFilter(topics=TOPICS))

    gt_traj: list[tuple[float, float, float, float, float]] = []
    wheel_traj: list[tuple[float, float, float, float, float]] = []
    sensor_events: list[tuple[float, int, str, Any]] = []

    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == "/ground_truth/odom":
            m = deserialize_message(data, Odometry)
            t = _stamp_sec(m.header.stamp)
            p = m.pose.pose.position
            yaw = quat_to_yaw(
                m.pose.pose.orientation.x,
                m.pose.pose.orientation.y,
                m.pose.pose.orientation.z,
                m.pose.pose.orientation.w,
            )
            gt_traj.append((t, float(p.x), float(p.y), float(p.z), yaw))
        elif topic == "/a200_0000/platform/odom":
            m = deserialize_message(data, Odometry)
            t = _stamp_sec(m.header.stamp)
            p = m.pose.pose.position
            yaw = quat_to_yaw(
                m.pose.pose.orientation.x,
                m.pose.pose.orientation.y,
                m.pose.pose.orientation.z,
                m.pose.pose.orientation.w,
            )
            wheel_traj.append((t, float(p.x), float(p.y), 0.0, yaw))
        elif topic == "/a200_0000/platform/joint_states":
            m = deserialize_message(data, JointState)
            sensor_events.append((_stamp_sec(m.header.stamp), 0, "joint", m))
        elif topic == "/a200_0000/sensors/imu_0/data_corrupted":
            m = deserialize_message(data, Imu)
            sensor_events.append((_stamp_sec(m.header.stamp), 1, "imu", m))
        elif topic == "/kiss/scan_match_info":
            m = deserialize_message(data, ScanMatchInfo)
            sensor_events.append((_stamp_sec(m.header.stamp), 2, "scan", m))

    gt_traj.sort(key=lambda r: r[0])
    wheel_traj.sort(key=lambda r: r[0])
    sensor_events.sort(key=lambda e: (e[0], e[1]))
    return gt_traj, wheel_traj, sensor_events


def _write_tum(path: Path, rows: list[tuple[float, float, float, float, float]]) -> None:
    """Write TUM trajectory: timestamp tx ty tz qx qy qz qw."""
    with path.open("w", encoding="utf-8", newline="\n") as f:
        last_t = -1.0
        for t, x, y, z, yaw in rows:
            if t <= last_t:
                continue
            last_t = t
            qx, qy, qz, qw = yaw_to_quat(yaw)
            f.write(f"{t:.9f} {x:.6f} {y:.6f} {z:.6f} {qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n")


def _compute_origin_aligned_metrics(
    gt_rows: list[tuple[float, float, float, float, float]],
    est_rows: list[tuple[float, float, float, float, float]],
) -> dict[str, float]:
    if len(gt_rows) < 2 or len(est_rows) < 2:
        return {"rmse": float("nan"), "max_err": float("nan"), "final_xy": float("nan"), "final_yaw_deg": float("nan")}

    gt = np.asarray(gt_rows, dtype=np.float64)
    _, uniq_idx = np.unique(gt[:, 0], return_index=True)
    gt = gt[uniq_idx]
    gt[:, 4] = np.unwrap(gt[:, 4])

    est = np.asarray(est_rows, dtype=np.float64)
    est = est[(est[:, 0] >= gt[0, 0]) & (est[:, 0] <= gt[-1, 0])]
    if len(est) < 2:
        return {"rmse": float("nan"), "max_err": float("nan"), "final_xy": float("nan"), "final_yaw_deg": float("nan")}

    gt_x = np.interp(est[:, 0], gt[:, 0], gt[:, 1])
    gt_y = np.interp(est[:, 0], gt[:, 0], gt[:, 2])
    gt_yaw = np.interp(est[:, 0], gt[:, 0], gt[:, 4])

    # Align est origin pose to gt pose at the first overlapping timestamp
    dyaw0 = wrap_angle(float(gt_yaw[0] - est[0, 4]))
    c, s = math.cos(dyaw0), math.sin(dyaw0)
    dx_e = est[:, 1] - est[0, 1]
    dy_e = est[:, 2] - est[0, 2]
    aligned_x = gt_x[0] + c * dx_e - s * dy_e
    aligned_y = gt_y[0] + s * dx_e + c * dy_e
    aligned_yaw = est[:, 4] + dyaw0

    pos_err = np.hypot(aligned_x - gt_x, aligned_y - gt_y)
    yaw_err = np.array([wrap_angle(float(a - b)) for a, b in zip(aligned_yaw, gt_yaw)])
    return {
        "rmse": float(np.sqrt(np.mean(pos_err ** 2))),
        "max_err": float(np.max(pos_err)),
        "final_xy": float(pos_err[-1]),
        "final_yaw_deg": float(math.degrees(abs(yaw_err[-1]))),
    }


def run_ablation(bag_dir: Path, out_dir: Path, weights_path: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_traj, wheel_traj, events = _read_bag_events(bag_dir)
    if not gt_traj or not events:
        raise RuntimeError(f"Bag {bag_dir} missing ground truth or sensor events.")

    runners: dict[str, dict[str, Any]] = {}
    for name, mode in METHOD_SPECS:
        cfg = EkfConfig.from_mode(mode, weights_path=str(weights_path))
        runners[name] = {
            "cfg": cfg,
            "ekf": MineEkf(cfg),
            "deg_fn": build_degeneracy_model(cfg),
            "last_imu_t": None,
            "v_raw": 0.0,
            "dv_raw": 0.0,
            "wheel_speeds": None,
            "has_wheels": False,
            "traj": [],
            "calib_rows": [],
        }

    for t, _, kind, msg in events:
        if kind == "joint":
            for r in runners.values():
                parsed = extract_wheel_kinematics(msg, r["cfg"].wheel_radius_nom)
                if parsed is not None:
                    r["v_raw"], r["dv_raw"], r["wheel_speeds"] = parsed
                    r["has_wheels"] = True
        elif kind == "imu":
            wx = float(msg.angular_velocity.x)
            wy = float(msg.angular_velocity.y)
            wz = float(msg.angular_velocity.z)
            ax = float(msg.linear_acceleration.x)
            ay = float(msg.linear_acceleration.y)
            az = float(msg.linear_acceleration.z)
            if not math.isfinite(wz):
                continue
            for name, r in runners.items():
                if r["last_imu_t"] is None:
                    r["last_imu_t"] = t
                    continue
                dt = t - r["last_imu_t"]
                if dt <= 0.0:
                    continue
                if dt > 0.5:
                    r["last_imu_t"] = t
                    continue
                r["last_imu_t"] = t

                ekf: MineEkf = r["ekf"]
                v_raw = r["v_raw"] if r["has_wheels"] else 0.0
                dv_raw = r["dv_raw"] if r["has_wheels"] else 0.0
                wheels = r["wheel_speeds"] if r["has_wheels"] else None
                omega_eff, bg_scale, sin_tilt = ekf.update_attitude_and_project_yaw(
                    dt, wx, wy, wz, ax, ay, az, v_raw
                )
                info = ekf.predict(
                    dt,
                    v_raw,
                    dv_raw,
                    omega_eff,
                    wheels,
                    sin_tilt=sin_tilt,
                    bg_scale=bg_scale,
                )
                if info["stationary"]:
                    ekf.update_zupt(wz)
                elif r["has_wheels"]:
                    ekf.update_track_width(dv_raw, wz)

                x, y, psi = ekf.pose
                r["traj"].append((t, x, y, 0.0, psi))
        elif kind == "scan":
            dp = msg.delta_pose
            dx = float(dp.position.x)
            dy = float(dp.position.y)
            dyaw = quat_to_yaw(
                float(dp.orientation.x),
                float(dp.orientation.y),
                float(dp.orientation.z),
                float(dp.orientation.w),
            )
            hess = np.asarray(msg.hessian, dtype=np.float64)
            n_corr = int(msg.num_correspondences)
            rms = float(msg.residual_rms)
            scan_dt = float(msg.dt)
            for name, r in runners.items():
                ekf = r["ekf"]
                r_diag = r["deg_fn"](hess, n_corr, rms, scan_dt)
                res = ekf.update_lidar(dx, dy, dyaw, r_diag)
                x, y, psi = ekf.pose
                r["traj"].append((t, x, y, 0.0, psi))
                if name == "m5_learned_ekf":
                    s_w, b_eff, b_g = ekf.calib_params
                    r["calib_rows"].append(
                        (t, s_w, 1.0 / s_w, b_eff, b_g, float(r_diag[0]), float(r_diag[1]), float(r_diag[2]), int(bool(res["accepted"])), float(res["nis"]))
                    )

    _write_tum(out_dir / "gt.tum", gt_traj)
    _write_tum(out_dir / "m1_raw_wheel.tum", wheel_traj)
    for name, r in runners.items():
        _write_tum(out_dir / f"{name}.tum", r["traj"])

    calib_csv = out_dir / "calibration_m5.csv"
    with calib_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "s_w", "inv_s_w", "B_eff", "b_g", "var_x", "var_y", "var_yaw", "accepted", "nis"])
        w.writerows(runners["m5_learned_ekf"]["calib_rows"])

    print(f"Ablation outputs written to {out_dir}")
    print(f"{'Method':22s} | {'ATE RMSE':>9s} | {'Max Err':>8s} | {'Final XY':>8s} | {'Final Yaw':>9s} | {'s_w (1/s_w)':>16s} | {'B_eff':>6s} | {'b_g':>8s}")
    print("-" * 105)

    m1 = _compute_origin_aligned_metrics(gt_traj, wheel_traj)
    print(
        f"{'m1_raw_wheel':22s} | {m1['rmse']:8.3f}m | {m1['max_err']:7.3f}m | "
        f"{m1['final_xy']:7.3f}m | {m1['final_yaw_deg']:7.2f}deg | {'n/a':>16s} | {'n/a':>6s} | {'n/a':>8s}"
    )
    for name, r in runners.items():
        m = _compute_origin_aligned_metrics(gt_traj, r["traj"])
        s_w, b_eff, b_g = r["ekf"].calib_params
        sw_str = f"{s_w:.4f} ({1.0/s_w:.4f})"
        print(
            f"{name:22s} | {m['rmse']:8.3f}m | {m['max_err']:7.3f}m | "
            f"{m['final_xy']:7.3f}m | {m['final_yaw_deg']:7.2f}deg | {sw_str:>16s} | {b_eff:6.3f} | {b_g:+8.5f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay MCAP bag through 5 ablation methods and export TUM trajectories.")
    ap.add_argument("--bag", required=True, help="Path to MCAP rosbag2 directory.")
    ap.add_argument("--out-dir", default="/tmp/ablation_out", help="Directory for TUM and CSV outputs.")
    ap.add_argument("--weights", default=str(_REPO_ROOT / "ml" / "weights" / "minet.pt"), help="Path to MiNet .pt checkpoint.")
    args = ap.parse_args()
    run_ablation(Path(args.bag), Path(args.out_dir), Path(args.weights))


if __name__ == "__main__":
    main()

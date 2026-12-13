#!/usr/bin/env python3
"""Verify /kiss/scan_match_info messages during live sim or rosbag2 replay.

Checks frame_id, dt, symmetry/PSD of the 6x6 body-frame Hessian, finite values,
correspondence counts, and logs summary statistics over N scans.

usage: python3 eval/verify_kiss_hessian.py [num_scans=50]
"""

import argparse
import sys

import numpy as np

import rclpy
from rclpy.node import Node
from mine_msgs.msg import ScanMatchInfo


class VerifyKissHessian(Node):
    def __init__(self, target_scans: int) -> None:
        super().__init__("verify_kiss_hessian")
        self.target_scans = target_scans
        self.count = 0
        self.done = False
        self.dts: list[float] = []
        self.corrs: list[int] = []
        self.rmss: list[float] = []
        self.min_eigs: list[float] = []
        self.create_subscription(ScanMatchInfo, "/kiss/scan_match_info", self.cb, 20)
        self.get_logger().info("Waiting for /kiss/scan_match_info...")

    def cb(self, msg: ScanMatchInfo) -> None:
        if self.done:
            return
        self.count += 1

        if not msg.header.frame_id:
            raise RuntimeError(f"Empty frame_id on scan {self.count}")

        H = np.array(msg.hessian, dtype=np.float64).reshape(6, 6)
        if not np.all(np.isfinite(H)):
            raise RuntimeError(f"Non-finite Hessian on scan {self.count}")
        sym_err = float(np.max(np.abs(H - H.T)))
        if sym_err >= 1e-6:
            raise RuntimeError(f"Non-symmetric Hessian (max diff {sym_err}) on scan {self.count}")
        eigs = np.linalg.eigvalsh(H)
        if eigs[0] < -1e-6:
            raise RuntimeError(f"Negative eigenvalue {eigs[0]} on scan {self.count}")

        if not np.isfinite(msg.dt):
            raise RuntimeError(f"Non-finite dt ({msg.dt}) on scan {self.count}")
        if not np.isfinite(msg.residual_rms) or msg.residual_rms < 0.0:
            raise RuntimeError(f"Invalid residual_rms ({msg.residual_rms}) on scan {self.count}")

        if self.count > 1:
            if msg.dt <= 0.0:
                raise RuntimeError(f"Non-positive dt ({msg.dt}) on scan {self.count}")
            if msg.num_correspondences <= 0:
                raise RuntimeError(
                    f"Non-positive num_correspondences ({msg.num_correspondences}) on scan {self.count}"
                )
            self.dts.append(float(msg.dt))
            self.corrs.append(int(msg.num_correspondences))
            self.rmss.append(float(msg.residual_rms))
            self.min_eigs.append(float(eigs[0]))

        if self.count % 10 == 0 or self.count == self.target_scans:
            self.get_logger().info(
                f"scan {self.count}/{self.target_scans} | frame={msg.header.frame_id} "
                f"dt={msg.dt:.3f}s corr={msg.num_correspondences} rms={msg.residual_rms:.4f}m "
                f"H_eigs=[{eigs[0]:.1f}, {eigs[5]:.1f}] "
                f"dx=({msg.delta_pose.position.x:+.3f}, {msg.delta_pose.position.y:+.3f})"
            )

        if self.count >= self.target_scans:
            self.get_logger().info(
                f"PASS: {self.count} scans verified | "
                f"mean dt={np.mean(self.dts):.3f}s, mean corr={np.mean(self.corrs):.1f}, "
                f"mean rms={np.mean(self.rmss):.4f}m, "
                f"min_eig range=[{np.min(self.min_eigs):.1f}, {np.max(self.min_eigs):.1f}]"
            )
            self.done = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify /kiss/scan_match_info messages.")
    parser.add_argument("num_scans", type=int, nargs="?", default=50, help="Number of scans to verify")
    args, ros_args = parser.parse_known_args()
    if args.num_scans < 2:
        parser.error("num_scans must be >= 2")

    rclpy.init(args=ros_args)
    node = VerifyKissHessian(args.num_scans)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    sys.exit(0 if node.done else 1)


if __name__ == "__main__":
    main()

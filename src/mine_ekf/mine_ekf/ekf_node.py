"""ROS 2 node for the 6-state stochastic-cloning EKF with online calibration and learned degeneracy."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray
from tf2_msgs.msg import TFMessage

from mine_msgs.msg import ScanMatchInfo

from mine_ekf.ekf_core import (
    DEFAULT_TRACK_WIDTH_NOM,
    DEFAULT_WHEEL_RADIUS_NOM,
    EkfConfig,
    EkfSnapshot,
    MineEkf,
    build_degeneracy_model,
    quat_to_yaw,
    yaw_to_quat,
)

LEFT_JOINTS = ("front_left_wheel_joint", "rear_left_wheel_joint")
RIGHT_JOINTS = ("front_right_wheel_joint", "rear_right_wheel_joint")


def _stamp_to_sec(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def extract_wheel_kinematics(
    msg: JointState, wheel_radius_nom: float
) -> tuple[float, float, np.ndarray] | None:
    """Compute (v_raw, dv_raw, wheel_speeds) from JointState message."""
    if not msg.name or not msg.velocity:
        return None
    vel_map = dict(zip(msg.name, msg.velocity))
    left_vels = [vel_map[j] for j in LEFT_JOINTS if j in vel_map]
    right_vels = [vel_map[j] for j in RIGHT_JOINTS if j in vel_map]
    if not left_vels or not right_vels:
        return None

    omega_l = float(np.mean(left_vels))
    omega_r = float(np.mean(right_vels))
    v_l = wheel_radius_nom * omega_l
    v_r = wheel_radius_nom * omega_r
    v_raw = 0.5 * (v_l + v_r)
    dv_raw = v_r - v_l
    wheel_speeds = np.asarray(left_vels + right_vels, dtype=np.float64)
    return (v_raw, dv_raw, wheel_speeds)


@dataclass
class _ImuStep:
    t: float
    pre_snap: EkfSnapshot
    dt: float
    v_raw: float
    dv_raw: float
    wx: float
    wy: float
    wz: float
    ax: float
    ay: float
    az: float
    wheel_speeds: np.ndarray | None
    has_wheels: bool


class MineEkfNode(Node):
    """Fuses wheel joint states, corrupted IMU gyro, and KISS-ICP ScanMatchInfo."""

    def __init__(self) -> None:
        super().__init__("mine_ekf_node")

        mode = str(self.declare_parameter("mode", "learned").value)
        weights_path = str(
            self.declare_parameter("weights_path", "/workspace/ml/weights/minet.pt").value
        )
        wheel_radius_nom = float(
            self.declare_parameter("wheel_radius_nom", DEFAULT_WHEEL_RADIUS_NOM).value
        )
        track_width_nom = float(
            self.declare_parameter("track_width_nom", DEFAULT_TRACK_WIDTH_NOM).value
        )
        joint_states_topic = str(
            self.declare_parameter(
                "joint_states_topic", "/a200_0000/platform/joint_states"
            ).value
        )
        imu_topic = str(
            self.declare_parameter(
                "imu_topic", "/a200_0000/sensors/imu_0/data_corrupted"
            ).value
        )
        scan_match_topic = str(
            self.declare_parameter("scan_match_topic", "/kiss/scan_match_info").value
        )
        odom_out_topic = str(
            self.declare_parameter(
                "odom_out_topic", "/a200_0000/platform/odom/filtered"
            ).value
        )
        tf_topic = str(self.declare_parameter("tf_topic", "/a200_0000/tf").value)
        calib_topic = str(
            self.declare_parameter("calib_topic", "/mine_ekf/calibration").value
        )
        self.odom_frame = str(self.declare_parameter("odom_frame", "odom").value)
        self.base_frame = str(self.declare_parameter("base_frame", "base_link").value)
        self.publish_tf = bool(self.declare_parameter("publish_tf", True).value)

        # Enforce data hygiene contract: never consume GT or uncorrupted IMU
        if imu_topic.rstrip("/").endswith("imu_0/data") or "/ground_truth" in (
            joint_states_topic + imu_topic + scan_match_topic
        ):
            raise ValueError(
                f"Forbidden input topic configured (must use data_corrupted and never GT): "
                f"imu={imu_topic}, joint_states={joint_states_topic}, scan={scan_match_topic}"
            )

        self.cfg = EkfConfig.from_mode(
            mode,
            weights_path=weights_path,
            wheel_radius_nom=wheel_radius_nom,
            track_width_nom=track_width_nom,
        )
        self.ekf = MineEkf(self.cfg)
        self.degeneracy_fn = build_degeneracy_model(self.cfg)

        self.last_imu_t: float | None = None
        self.last_imu_stamp = None
        self.last_tf_t: float = -1.0
        self.imu_history: deque[_ImuStep] = deque(maxlen=250)

        self.v_raw = 0.0
        self.dv_raw = 0.0
        self.wheel_speeds: np.ndarray | None = None
        self.has_wheels = False
        self.scan_count = 0

        self.odom_pub = self.create_publisher(Odometry, odom_out_topic, 50)
        self.tf_pub = self.create_publisher(TFMessage, tf_topic, 50) if self.publish_tf else None
        self.calib_pub = self.create_publisher(Float64MultiArray, calib_topic, 10)

        self.create_subscription(JointState, joint_states_topic, self._joint_cb, 50)
        self.create_subscription(Imu, imu_topic, self._imu_cb, 50)
        self.create_subscription(ScanMatchInfo, scan_match_topic, self._scan_cb, 10)

        self.get_logger().info(
            f"mine_ekf_node started (mode={mode}, online_calib={self.cfg.online_calibration}, "
            f"degeneracy={self.cfg.degeneracy_mode}, imu={imu_topic}, odom_out={odom_out_topic})"
        )

    def _joint_cb(self, msg: JointState) -> None:
        parsed = extract_wheel_kinematics(msg, self.cfg.wheel_radius_nom)
        if parsed is None:
            return
        self.v_raw, self.dv_raw, self.wheel_speeds = parsed
        self.has_wheels = True

    def _step_imu(
        self,
        dt: float,
        v_raw: float,
        dv_raw: float,
        wx: float,
        wy: float,
        wz: float,
        ax: float,
        ay: float,
        az: float,
        wheel_speeds: np.ndarray | None,
        has_wheels: bool,
    ) -> None:
        omega_eff, bg_scale, sin_tilt = self.ekf.update_attitude_and_project_yaw(
            dt, wx, wy, wz, ax, ay, az, v_raw
        )
        info = self.ekf.predict(
            dt,
            v_raw,
            dv_raw,
            omega_eff,
            wheel_speeds,
            sin_tilt=sin_tilt,
            bg_scale=bg_scale,
        )
        if info["stationary"]:
            self.ekf.update_zupt(wz)
        elif has_wheels:
            self.ekf.update_track_width(dv_raw, wz)

    def _imu_cb(self, msg: Imu) -> None:
        t = _stamp_to_sec(msg.header.stamp)
        if self.last_imu_t is None:
            self.last_imu_t = t
            self.last_imu_stamp = msg.header.stamp
            return

        dt = t - self.last_imu_t
        if dt <= 0.0:
            return
        if dt > 0.5:
            # Guard against sim reset or large message gap
            self.last_imu_t = t
            self.last_imu_stamp = msg.header.stamp
            self.imu_history.clear()
            return

        wx = float(msg.angular_velocity.x)
        wy = float(msg.angular_velocity.y)
        wz = float(msg.angular_velocity.z)
        ax = float(msg.linear_acceleration.x)
        ay = float(msg.linear_acceleration.y)
        az = float(msg.linear_acceleration.z)
        if not math.isfinite(wz):
            return

        v_raw = self.v_raw if self.has_wheels else 0.0
        dv_raw = self.dv_raw if self.has_wheels else 0.0
        wheels = self.wheel_speeds.copy() if (self.has_wheels and self.wheel_speeds is not None) else None

        pre_snap = self.ekf.snapshot()
        self._step_imu(dt, v_raw, dv_raw, wx, wy, wz, ax, ay, az, wheels, self.has_wheels)
        self.imu_history.append(
            _ImuStep(
                t=t,
                pre_snap=pre_snap,
                dt=dt,
                v_raw=v_raw,
                dv_raw=dv_raw,
                wx=wx,
                wy=wy,
                wz=wz,
                ax=ax,
                ay=ay,
                az=az,
                wheel_speeds=wheels,
                has_wheels=self.has_wheels,
            )
        )
        self.last_imu_t = t
        self.last_imu_stamp = msg.header.stamp
        self._publish_state(msg.header.stamp)

    def _scan_cb(self, msg: ScanMatchInfo) -> None:
        t_scan = _stamp_to_sec(msg.header.stamp)
        dp = msg.delta_pose
        dx = float(dp.position.x)
        dy = float(dp.position.y)
        dyaw = quat_to_yaw(
            float(dp.orientation.x),
            float(dp.orientation.y),
            float(dp.orientation.z),
            float(dp.orientation.w),
        )
        r_diag = self.degeneracy_fn(
            np.asarray(msg.hessian, dtype=np.float64),
            int(msg.num_correspondences),
            float(msg.residual_rms),
            float(msg.dt),
        )

        pub_stamp = msg.header.stamp
        if self.last_imu_t is not None and t_scan < self.last_imu_t and self.imu_history:
            split_idx = None
            for idx, step in enumerate(self.imu_history):
                if step.t > t_scan:
                    split_idx = idx
                    break
            if split_idx is not None:
                if split_idx == 0 and (self.imu_history[0].t - t_scan) > 0.5:
                    self.get_logger().warn(
                        f"Dropping stale ScanMatchInfo delayed by {self.last_imu_t - t_scan:.2f}s"
                    )
                    return
                self.ekf.restore(self.imu_history[split_idx].pre_snap)
                res = self.ekf.update_lidar(dx, dy, dyaw, r_diag)
                for idx in range(split_idx, len(self.imu_history)):
                    step = self.imu_history[idx]
                    step.pre_snap = self.ekf.snapshot()
                    self._step_imu(
                        step.dt,
                        step.v_raw,
                        step.dv_raw,
                        step.wx,
                        step.wy,
                        step.wz,
                        step.ax,
                        step.ay,
                        step.az,
                        step.wheel_speeds,
                        step.has_wheels,
                    )
                pub_stamp = self.last_imu_stamp
            else:
                res = self.ekf.update_lidar(dx, dy, dyaw, r_diag)
        else:
            res = self.ekf.update_lidar(dx, dy, dyaw, r_diag)

        self.scan_count += 1
        if self.scan_count % 50 == 0:
            s_w, b_eff, b_g = self.ekf.calib_params
            self.get_logger().info(
                f"scan={self.scan_count} accepted={res['accepted']} nis={res['nis']:.2f} "
                f"var_x={r_diag[0]:.2e} s_w={s_w:.4f} (1/s_w={1.0/s_w:.4f}) "
                f"B_eff={b_eff:.3f} b_g={b_g:+.5f}"
            )
        self._publish_state(pub_stamp)

    def _publish_state(self, stamp) -> None:
        if stamp is None:
            return
        x, y, psi = self.ekf.pose
        qx, qy, qz, qw = yaw_to_quat(psi)
        P = self.ekf.P

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.odom_frame
        odom.child_frame_id = self.base_frame
        odom.pose.pose.position.x = x
        odom.pose.pose.position.y = y
        odom.pose.pose.position.z = 0.0
        odom.pose.pose.orientation.x = qx
        odom.pose.pose.orientation.y = qy
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw

        pose_cov = np.zeros((6, 6), dtype=np.float64)
        pose_cov[0, 0] = P[0, 0]
        pose_cov[0, 1] = P[0, 1]
        pose_cov[0, 5] = P[0, 2]
        pose_cov[1, 0] = P[1, 0]
        pose_cov[1, 1] = P[1, 1]
        pose_cov[1, 5] = P[1, 2]
        pose_cov[5, 0] = P[2, 0]
        pose_cov[5, 1] = P[2, 1]
        pose_cov[5, 5] = P[2, 2]
        pose_cov[2, 2] = 1e-3
        pose_cov[3, 3] = 1e-3
        pose_cov[4, 4] = 1e-3
        odom.pose.covariance = pose_cov.reshape(-1).tolist()

        odom.twist.twist.linear.x = float(self.ekf.last_v)
        odom.twist.twist.angular.z = float(self.ekf.last_omega)
        self.odom_pub.publish(odom)

        t_pub = _stamp_to_sec(stamp)
        if self.tf_pub is not None and t_pub >= self.last_tf_t:
            self.last_tf_t = t_pub
            tf_msg = TransformStamped()
            tf_msg.header.stamp = stamp
            tf_msg.header.frame_id = self.odom_frame
            tf_msg.child_frame_id = self.base_frame
            tf_msg.transform.translation.x = x
            tf_msg.transform.translation.y = y
            tf_msg.transform.translation.z = 0.0
            tf_msg.transform.rotation.x = qx
            tf_msg.transform.rotation.y = qy
            tf_msg.transform.rotation.z = qz
            tf_msg.transform.rotation.w = qw
            self.tf_pub.publish(TFMessage(transforms=[tf_msg]))

        s_w, b_eff, b_g = self.ekf.calib_params
        calib = Float64MultiArray()
        calib.data = [
            s_w,
            b_eff,
            b_g,
            float(P[3, 3]),
            float(P[4, 4]),
            float(P[5, 5]),
            1.0 if self.ekf.last_slip else 0.0,
        ]
        self.calib_pub.publish(calib)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MineEkfNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

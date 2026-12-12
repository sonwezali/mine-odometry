#!/usr/bin/env python3
"""Level the lidar cloud with the IMU roll/pitch and keep only obstacle-height points.

The odometry (Clearpath EKF, mine_ekf, gt_tf) is planar: odom -> base_link has no roll or
pitch. When the robot tilts, the costmap would see the floor as obstacles. This node rotates
the points into a gravity-aligned frame that follows the robot (base_link without roll/pitch,
which is what the planar odometry assumes base_link is), keeps the points between
min_height and max_height above the ground under the robot, and publishes them in base_link.
The costmap then takes every point it gets (its height window is wide open).

Roll/pitch come from the IMU orientation (a real Microstrain IMU estimates them on board);
if the message has no orientation, from the low-passed accelerometer.
Assumes the lidar sits 0.562 m above base_link with no rotation and the IMU axes match
base_link (both checked/assumed in the sim).
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, PointCloud2
from sensor_msgs_py import point_cloud2 as pc2


class LevelCloud(Node):
    def __init__(self):
        super().__init__('level_cloud', namespace='a200_0000')
        p = self.declare_parameter
        self.lidar_z = p('lidar_z', 0.562).value        # lidar above base_link
        self.base_h = p('base_height', 0.13).value      # base_link above the ground
        self.h_min = p('min_height', 0.15).value        # above the ground; 0.10 struggled in the test tunnel, 0.20+ missed low rubble
        self.h_max = p('max_height', 1.6).value
        self.alpha = p('accel_alpha', 0.05).value
        self.min_range = p('min_range', 0.3).value     # from the lidar
        self.self_x = p('self_box_x', 0.6).value        # half-size of the robot box in base_link
        self.self_y = p('self_box_y', 0.45).value
        self.rp = None
        self.g = None
        self.create_subscription(Imu, p('imu_topic', 'sensors/imu_0/data_corrupted').value,
                                 self.on_imu, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, p('input', 'sensors/lidar3d_0/points').value,
                                 self.on_cloud, qos_profile_sensor_data)
        self.pub = self.create_publisher(
            PointCloud2, p('output', 'sensors/lidar3d_0/points_obstacles').value, 10)
        self.n = 0

    def on_imu(self, m):
        q = m.orientation
        if q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w > 0.5:
            roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
            pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        else:  # no orientation in the message: use gravity from the accelerometer
            a = np.array([m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z])
            self.g = a if self.g is None else (1 - self.alpha) * self.g + self.alpha * a
            roll = math.atan2(self.g[1], self.g[2])
            pitch = math.atan2(-self.g[0], math.hypot(self.g[1], self.g[2]))
        self.rp = (roll, pitch)

    def on_cloud(self, m):
        if self.rp is None:
            return
        # live-tunable: ros2 param set /a200_0000/level_cloud min_height 0.25
        self.h_min = self.get_parameter('min_height').value
        self.h_max = self.get_parameter('max_height').value
        pts = pc2.read_points_numpy(m, field_names=('x', 'y', 'z'), skip_nans=True)
        pts = pts[np.isfinite(pts).all(axis=1)].astype(np.float64)
        # drop zero-range/very close returns: at the lidar origin the costmap ignored them,
        # moved to base_link they became an obstacle on top of the robot
        pts = pts[np.einsum('ij,ij->i', pts, pts) > self.min_range ** 2]
        pts[:, 2] += self.lidar_z  # lidar frame -> base_link (translation only)
        # drop anything inside the robot's own box (footprint plus a margin)
        pts = pts[(np.abs(pts[:, 0]) > self.self_x) | (np.abs(pts[:, 1]) > self.self_y)]
        r, p = self.rp
        cr, sr, cp, sp = math.cos(r), math.sin(r), math.cos(p), math.sin(p)
        rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        lev = pts @ (ry @ rx).T  # base_link -> gravity-aligned, yaw kept
        h = lev[:, 2] + self.base_h
        keep = lev[(h > self.h_min) & (h < self.h_max)]
        m.header.frame_id = 'base_link'
        self.pub.publish(pc2.create_cloud_xyz32(m.header, keep.astype(np.float32)))
        self.n += 1
        if self.n == 1:
            self.get_logger().info(
                f'publishing levelled obstacle points (roll {math.degrees(r):.1f}, '
                f'pitch {math.degrees(p):.1f} deg, {len(keep)}/{len(pts)} points kept)')


def main():
    rclpy.init()
    try:
        rclpy.spin(LevelCloud())
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()

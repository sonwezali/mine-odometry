#!/usr/bin/env python3
"""Adds a known constant gyro bias and white noise to the simulated IMU.

Sub: /a200_0000/sensors/imu_0/data   Pub: /a200_0000/sensors/imu_0/data_corrupted
The EKF must use the corrupted topic; the bias values here are the ground truth for calibration.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu


class ImuCorruptor(Node):
    def __init__(self):
        super().__init__('imu_corruptor')
        self.bias = np.array(self.declare_parameter('gyro_bias', [0.0, 0.0, 0.005]).value)
        self.gyro_std = self.declare_parameter('gyro_noise', 0.002).value
        self.acc_std = self.declare_parameter('accel_noise', 0.02).value
        self.rng = np.random.default_rng(self.declare_parameter('seed', 0).value)
        self.pub = self.create_publisher(Imu, '/a200_0000/sensors/imu_0/data_corrupted', 50)
        self.create_subscription(Imu, '/a200_0000/sensors/imu_0/data', self.cb, 50)
        self.get_logger().info(f'gyro bias {self.bias.tolist()} rad/s, gyro noise {self.gyro_std}, accel noise {self.acc_std}')

    def cb(self, m):
        g = self.bias + self.rng.normal(0.0, self.gyro_std, 3)
        a = self.rng.normal(0.0, self.acc_std, 3)
        m.angular_velocity.x += g[0]; m.angular_velocity.y += g[1]; m.angular_velocity.z += g[2]
        m.linear_acceleration.x += a[0]; m.linear_acceleration.y += a[1]; m.linear_acceleration.z += a[2]
        m.angular_velocity_covariance = [self.gyro_std**2, 0.0, 0.0, 0.0, self.gyro_std**2, 0.0, 0.0, 0.0, self.gyro_std**2]
        m.linear_acceleration_covariance = [self.acc_std**2, 0.0, 0.0, 0.0, self.acc_std**2, 0.0, 0.0, 0.0, self.acc_std**2]
        self.pub.publish(m)


def main():
    rclpy.init()
    rclpy.spin(ImuCorruptor())


if __name__ == '__main__':
    main()

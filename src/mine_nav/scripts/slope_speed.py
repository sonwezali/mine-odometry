#!/usr/bin/env python3
"""Slow Nav2 down on slopes: publish a speed limit from the IMU tilt.

The controller_server listens on speed_limit (nav2_msgs/SpeedLimit) and RPP lowers its
speed to it. Tilt = angle between the robot's up axis and gravity (roll and pitch together;
on a cross slope the skid-steer slides sideways, so roll matters most).
  tilt <= full_speed_tilt        -> no limit (100 %)
  tilt >= min_speed_tilt         -> min_percent
  in between                     -> linear
The limit drops at once and comes back slowly (release_s), so it does not flicker on bumps.
All parameters can be changed live, e.g.
  ros2 param set /a200_0000/slope_speed min_percent 30.0
Roll/pitch come from the IMU orientation (a real Microstrain IMU estimates them on board).
"""
import math

import rclpy
from nav2_msgs.msg import SpeedLimit
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu


class SlopeSpeed(Node):
    def __init__(self):
        super().__init__('slope_speed', namespace='a200_0000')
        for name, default in [('full_speed_tilt', 4.0), ('min_speed_tilt', 12.0),
                              ('min_percent', 40.0), ('release_s', 2.0), ('tilt_alpha', 0.1)]:
            self.declare_parameter(name, default)
        self.declare_parameter('imu_topic', 'sensors/imu_0/data_corrupted')
        self.tilt = None
        self.limit = 100.0
        self.sent = None
        self.create_subscription(Imu, self.get_parameter('imu_topic').value, self.on_imu,
                                 qos_profile_sensor_data)
        self.pub = self.create_publisher(SpeedLimit, 'speed_limit', 10)
        self.dt = 0.2
        self.create_timer(self.dt, self.tick)

    def on_imu(self, m):
        q = m.orientation
        # cos(tilt) = z component of the body up axis in the world frame
        c = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, c))))
        a = self.get_parameter('tilt_alpha').value
        self.tilt = tilt if self.tilt is None else (1 - a) * self.tilt + a * tilt

    def tick(self):
        if self.tilt is None:
            return
        g = lambda n: self.get_parameter(n).value
        t0, t1, pmin = g('full_speed_tilt'), g('min_speed_tilt'), g('min_percent')
        f = min(max((self.tilt - t0) / max(t1 - t0, 1e-6), 0.0), 1.0)
        target = 100.0 - f * (100.0 - pmin)
        if target < self.limit:
            self.limit = target  # slow down at once
        else:  # speed up gradually
            self.limit = min(target, self.limit + (100.0 - pmin) * self.dt / max(g('release_s'), 1e-3))
        msg = SpeedLimit()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.percentage = True
        msg.speed_limit = 0.0 if self.limit >= 99.9 else self.limit  # 0 = no limit
        self.pub.publish(msg)
        step = round(self.limit / 10)  # log only when the limit changes by ~10 %
        if step != self.sent:
            self.sent = step
            self.get_logger().info(f'tilt {self.tilt:4.1f} deg -> speed limit {self.limit:3.0f} %')


def main():
    rclpy.init()
    try:
        rclpy.spin(SlopeSpeed())
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Print the odometry error against ground truth every 2 s (sim time) while the robot drives.

usage: odom_vs_gt.py [odom_topic]   (default /a200_0000/platform/odom/filtered, Clearpath's EKF)
The odom frame equals the world frame only if the robot was spawned at (0, 0, yaw 0).
For monitoring only: Nav2 never sees ground truth.
"""
import math
import sys

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node


def yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class OdomVsGt(Node):
    def __init__(self, topic):
        super().__init__('odom_vs_gt', parameter_overrides=[
            rclpy.parameter.Parameter('use_sim_time', value=True)])
        self.gt = self.od = None
        self.create_subscription(Odometry, '/ground_truth/odom', lambda m: setattr(self, 'gt', m), 10)
        self.create_subscription(Odometry, topic, lambda m: setattr(self, 'od', m), 10)
        self.create_timer(2.0, self.report)
        print(f'odom: {topic}')
        print('   t |   gt x     y |  odom x     y |  err xy   yaw(deg)')

    def report(self):
        if self.gt is None or self.od is None:
            print('waiting for ground truth and odom...')
            return
        g, o = self.gt.pose.pose, self.od.pose.pose
        exy = math.hypot(o.position.x - g.position.x, o.position.y - g.position.y)
        eyaw = math.degrees(math.atan2(math.sin(yaw(o.orientation) - yaw(g.orientation)),
                                       math.cos(yaw(o.orientation) - yaw(g.orientation))))
        t = self.get_clock().now().nanoseconds / 1e9
        print(f'{t:5.0f} | {g.position.x:6.1f} {g.position.y:5.1f} | '
              f'{o.position.x:6.1f} {o.position.y:5.1f} | {exy:6.2f} m {eyaw:+7.1f}')


def main():
    rclpy.init()
    node = OdomVsGt(sys.argv[1] if len(sys.argv) > 1 else '/a200_0000/platform/odom/filtered')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()

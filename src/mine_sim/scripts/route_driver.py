#!/usr/bin/env python3
"""Drive the Husky along a route using ground truth pose (for data collection only).

Ground truth is used to steer the robot, never as an input to the estimator.
usage: route_driver.py <route.txt> [--speed 0.5] [--lookahead 1.0] [--reverse]
route.txt: one "x y" per line (world frame, metres); lines starting with # are ignored.
"""
import argparse
import math
import sys
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry


def resample(route, ds=0.1):
    """Insert points every ds metres so the lookahead target stays on the path, not at the next corner."""
    out = [route[0]]
    for a, b in zip(route[:-1], route[1:]):
        n = max(int(np.ceil(np.linalg.norm(b - a) / ds)), 1)
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.array(out)


class RouteDriver(Node):
    def __init__(self, route, speed, lookahead):
        super().__init__('route_driver')
        self.route, self.speed, self.look = route, speed, lookahead
        self.i = 0          # index of the route segment we are on
        self.pose = None
        self.done = False
        self.errs = []  # distance from the route (cross-track error)
        self.pub = self.create_publisher(TwistStamped, '/a200_0000/cmd_vel', 10)
        self.create_subscription(Odometry, '/ground_truth/odom', self.on_odom, 10)
        self.create_timer(0.05, self.step)

    def on_odom(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y, yaw)

    def target(self, p):
        # advance along the route while the next point is within the lookahead
        while self.i < len(self.route) - 1 and np.linalg.norm(self.route[self.i + 1] - p) < self.look:
            self.i += 1
        return self.route[min(self.i + 1, len(self.route) - 1)]

    def step(self):
        if self.pose is None or self.done:
            return
        x, y, yaw = self.pose
        p = np.array([x, y])
        self.errs.append(float(np.min(np.linalg.norm(self.route - p, axis=1))))
        goal = self.route[-1]
        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        if np.linalg.norm(goal - p) < 0.3 and self.i >= len(self.route) - 2:
            self.pub.publish(cmd)
            self.get_logger().info(f'route finished, cross-track error mean {np.mean(self.errs):.2f} m, max {np.max(self.errs):.2f} m')
            self.done = True
            return
        t = self.target(p)
        err = math.atan2(t[1] - y, t[0] - x) - yaw
        err = math.atan2(math.sin(err), math.cos(err))
        if abs(err) > math.radians(45):           # turn in place first
            cmd.twist.angular.z = math.copysign(0.5, err)
        else:                                      # pure pursuit
            d = max(np.linalg.norm(t - p), 0.1)
            cmd.twist.linear.x = self.speed
            cmd.twist.angular.z = float(np.clip(2 * self.speed * math.sin(err) / d, -0.8, 0.8))
        self.pub.publish(cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('route')
    ap.add_argument('--speed', type=float, default=0.5)
    ap.add_argument('--lookahead', type=float, default=1.0)
    ap.add_argument('--reverse', action='store_true', help='drive the route from the end to the start')
    a, ros_args = ap.parse_known_args()
    route = np.array([[float(v) for v in l.split()[:2]] for l in open(a.route) if l.strip() and not l.startswith('#')])
    if a.reverse:
        route = route[::-1]
    route = resample(route)
    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'])
    node = RouteDriver(route, a.speed, a.lookahead)
    while rclpy.ok() and not node.done:
        rclpy.spin_once(node, timeout_sec=0.1)
    rclpy.shutdown()


if __name__ == '__main__':
    main()

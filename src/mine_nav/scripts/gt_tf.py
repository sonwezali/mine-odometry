#!/usr/bin/env python3
"""Oracle odometry: publish odom -> base_link from ground truth (TESTING ONLY).

Start the sim with Clearpath's EKF off so nothing else publishes odom -> base_link:
  CLEARPATH_EKF=0 src/mine_sim/scripts/run_sim.sh [world:=subt_test]
  python3 src/mine_nav/scripts/gt_tf.py
Use it to check Nav2 with perfect odometry (upper bound), separate from odometry errors.
Planar like the EKFs (x, y, yaw; z = 0, no roll/pitch), so costmap heights stay comparable.
The odom frame equals the world frame only if the robot was spawned at (0, 0, yaw 0).
"""
import math

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_msgs.msg import TFMessage


class GtTf(Node):
    def __init__(self):
        super().__init__('gt_tf', namespace='a200_0000', parameter_overrides=[
            rclpy.parameter.Parameter('use_sim_time', value=True)])
        # tf2_ros.TransformBroadcaster always writes to the absolute /tf, so publish directly
        self.pub = self.create_publisher(TFMessage, '/a200_0000/tf', 100)
        self.create_subscription(Odometry, '/ground_truth/odom', self.cb, 10)
        self.n = 0

    def cb(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        t = TransformStamped()
        t.header.stamp = m.header.stamp
        t.header.frame_id = 'odom'
        t.child_frame_id = 'base_link'
        t.transform.translation.x = m.pose.pose.position.x
        t.transform.translation.y = m.pose.pose.position.y
        t.transform.rotation.z, t.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.pub.publish(TFMessage(transforms=[t]))
        self.n += 1
        if self.n == 1:
            print('publishing odom -> base_link from ground truth on /a200_0000/tf')


def main():
    rclpy.init()
    try:
        rclpy.spin(GtTf())
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()

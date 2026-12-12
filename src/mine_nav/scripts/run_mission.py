#!/usr/bin/env python3
"""Send a route file to Nav2 (NavigateThroughPoses) in the odom frame.

usage: run_mission.py <route.txt> [--spacing 5.0] [--reverse]
The route is in the world frame. It equals the odom frame only if the robot was spawned
at the default pose (0, 0, yaw 0) and the odometry has not drifted yet.
Nav2 uses only odom -> base_link; ground truth is not used here.

NavigateThroughPoses does not stop at the intermediate poses, but it checks only the last
pose of the path: a leg that ends where it starts counts as reached at once. So the route
is split into legs, and a leg that would end near its start is cut at its farthest point
(a closed loop becomes two legs). Waypoint-by-waypoint goals (FollowWaypoints) were tried
first; the robot braked at every waypoint and got stuck at the mud exit.
"""
import argparse
import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult

START_TOL = 1.5  # m, a leg must end at least this far from where it starts


def split(route, spacing):
    """Keep the corners and add points so no two are more than `spacing` apart."""
    out = [route[0]]
    for a, b in zip(route[:-1], route[1:]):
        n = max(int(math.ceil(np.linalg.norm(b - a) / spacing)), 1)
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.array(out)


def legs(pts):
    """Index ranges into pts (pts[0] is the start); no leg ends near where it starts."""
    out, cur = [], 0
    while cur < len(pts) - 1:
        rest = pts[cur + 1:]
        if np.linalg.norm(rest[-1] - pts[cur]) > START_TOL:
            out.append((cur + 1, len(pts)))
            break
        k = cur + 1 + int(np.argmax(np.linalg.norm(rest - pts[cur], axis=1)))
        out.append((cur + 1, k + 1))
        cur = k
    return out


def make_pose(nav, p, prev):
    d = p - prev
    yaw = math.atan2(d[1], d[0])  # heading of the segment that arrives here
    ps = PoseStamped()
    ps.header.frame_id = 'odom'
    ps.header.stamp = nav.get_clock().now().to_msg()
    ps.pose.position.x, ps.pose.position.y = float(p[0]), float(p[1])
    ps.pose.orientation.z, ps.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('route')
    ap.add_argument('--spacing', type=float, default=5.0)
    ap.add_argument('--reverse', action='store_true')
    a = ap.parse_args()
    route = np.array([[float(v) for v in l.split()[:2]] for l in open(a.route)
                      if l.strip() and not l.startswith('#')])
    if a.reverse:
        route = route[::-1]
    pts = split(route, a.spacing)

    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'])
    nav = BasicNavigator(namespace='a200_0000')
    nav.waitUntilNav2Active(localizer='robot_localization')  # no AMCL to wait for

    plan = legs(pts)
    print(f'{len(pts) - 1} poses in {len(plan)} leg(s)')
    t0 = nav.get_clock().now()
    result = TaskResult.SUCCEEDED
    for n, (i, j) in enumerate(plan, 1):
        poses = [make_pose(nav, pts[k], pts[k - 1]) for k in range(i, j)]
        e = pts[j - 1]
        print(f'leg {n}/{len(plan)}: {len(poses)} poses -> ({e[0]:.1f}, {e[1]:.1f})')
        nav.goThroughPoses(poses)
        last = None
        while not nav.isTaskComplete():
            fb = nav.getFeedback()
            now = nav.get_clock().now()
            if fb and (last is None or (now - last).nanoseconds > 10e9):
                print(f'  poses left {fb.number_of_poses_remaining}, '
                      f'distance left {fb.distance_remaining:.1f} m')
                last = now
            rclpy.spin_once(nav, timeout_sec=0.1)
        result = nav.getResult()
        if result != TaskResult.SUCCEEDED:
            break
    print('result:', {TaskResult.SUCCEEDED: 'SUCCEEDED', TaskResult.CANCELED: 'CANCELED',
                      TaskResult.FAILED: 'FAILED'}.get(result, result))
    print(f'time {(nav.get_clock().now() - t0).nanoseconds / 1e9:.0f} s (sim)')
    rclpy.shutdown()


if __name__ == '__main__':
    main()

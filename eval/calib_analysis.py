import sys
from pathlib import Path
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

bag = sys.argv[1] if len(sys.argv) > 1 else 'calib_01'
RADIUS_MULT = 1.04  # injected in run_sim.sh
T = {'/a200_0000/platform/odom': 'odom', '/ground_truth/odom': 'gt',
     '/a200_0000/sensors/imu_0/data': 'imu', '/a200_0000/sensors/imu_0/data_corrupted': 'imuc'}
D = {k: [] for k in T.values()}

def yaw(q):
    return np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

with AnyReader([Path(bag)], default_typestore=get_typestore(Stores.ROS2_JAZZY)) as r:
    for c, t, raw in r.messages(connections=[c for c in r.connections if c.topic in T]):
        m = r.deserialize(raw, c.msgtype)
        s = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        k = T[c.topic]
        if k in ('odom', 'gt'):
            p = m.pose.pose.position
            D[k].append((s, p.x, p.y, yaw(m.pose.pose.orientation), m.twist.twist.linear.x, m.twist.twist.angular.z))
        else:
            D[k].append((s, m.angular_velocity.z))
D = {k: np.array(v) for k, v in D.items()}
for k in ('odom', 'gt'):
    D[k][:, 3] = np.unwrap(D[k][:, 3])
o, g = D['odom'], D['gt']
at = lambda a, t, col: np.interp(t, a[:, 0], a[:, col])

print('== Gyro z (robot still, first 8 s) ==')
t0 = o[0, 0]
for k, name in (('imu', 'raw IMU'), ('imuc', 'corrupted IMU')):
    w = D[k][D[k][:, 0] < t0 + 8, 1]
    print(f'  {name:14s} mean {w.mean():+.5f} rad/s   std {w.std():.5f}')
err = D['imuc'][:, 1] - at(g, D['imuc'][:, 0], 5)
print(f'  corrupted - ground truth, whole run: mean {err.mean():+.5f} rad/s')

def segments(mask, min_len=10):
    idx = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return [(a, b - 1) for a, b in zip(idx[::2], idx[1::2]) if b - a > min_len]

lin, ang = o[:, 4], o[:, 5]
cases = {'spin': (np.abs(lin) < 0.05) & (np.abs(ang) > 0.3),
         'circle': (lin > 0.2) & (ang > 0.2),
         'straight': (lin > 0.4) & (np.abs(ang) < 0.05)}
print('== Wheel odometry vs ground truth ==')
for name, mask in cases.items():
    for a, b in segments(mask):
        ta, tb = o[a, 0], o[b, 0]
        if name == 'straight':
            do = np.hypot(o[b, 1] - o[a, 1], o[b, 2] - o[a, 2])
            dg = np.hypot(at(g, tb, 1) - at(g, ta, 1), at(g, tb, 2) - at(g, ta, 2))
            print(f'  straight {tb - ta:4.1f} s: odom {do:.3f} m, gt {dg:.3f} m -> scale {do / dg:.4f}')
        else:
            yo, yg = o[b, 3] - o[a, 3], at(g, tb, 3) - at(g, ta, 3)
            print(f'  {name:8s} {tb - ta:4.1f} s: odom yaw {np.degrees(yo):+7.1f} deg, gt yaw {np.degrees(yg):+7.1f} deg'
                  f' -> ratio {yo / yg:.3f}, track B_eff/B_ctrl {yo / yg / RADIUS_MULT:.3f}')

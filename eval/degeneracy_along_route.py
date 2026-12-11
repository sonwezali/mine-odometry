#!/usr/bin/env python3
"""Where does KISS-ICP lose forward motion along a route?

Runs KISS-ICP on a bag (max_range given), then compares each scan-to-scan motion with ground truth
in the robot's own frame: forward error (degeneracy shows up here) and lateral error.
Steps while turning faster than 0.15 rad/s are skipped (lidar lever arm, not degeneracy).
usage: degeneracy_along_route.py <bag> <out.png> [max_range=15]
"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

bag, out = Path(sys.argv[1]).resolve(), sys.argv[2]
R = float(sys.argv[3]) if len(sys.argv) > 3 else 15.0
env = dict(os.environ, kiss_icp_data=json.dumps({'max_range': R}))
subprocess.run(['kiss_icp_pipeline', bag.name], cwd=bag.parent, env=env, check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
k = np.loadtxt(bag.parent / 'results' / 'latest' / f'{bag.name}_poses_tum.txt')

LIDAR = '/a200_0000/sensors/lidar3d_0/points'
stamps, gt = [], []
with AnyReader([bag], default_typestore=get_typestore(Stores.ROS2_JAZZY)) as r:
    for c, t, raw in r.messages(connections=[c for c in r.connections if c.topic in (LIDAR, '/ground_truth/odom')]):
        m = r.deserialize(raw, c.msgtype)
        s = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if c.topic == LIDAR:
            stamps.append(s)
        else:
            p, q = m.pose.pose.position, m.pose.pose.orientation
            gt.append((s, p.x, p.y, np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))))
assert len(stamps) == len(k), (len(stamps), len(k))
t = np.array(stamps)
gt = np.array(gt); gt[:, 3] = np.unwrap(gt[:, 3])
g = np.c_[[np.interp(t, gt[:, 0], gt[:, i]) for i in (1, 2, 3)]].T
qx, qy, qz, qw = k[:, 4], k[:, 5], k[:, 6], k[:, 7]
kyaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))

def body(xy, yaw):
    d = np.diff(xy, axis=0); c, s = np.cos(yaw[:-1]), np.sin(yaw[:-1])
    return np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]

dk, dg = body(k[:, 1:3], kyaw), body(g[:, :2], g[:, 2])
turning = np.abs(np.diff(g[:, 2]) / np.diff(t)) > 0.15
ef = np.where(turning, 0.0, dk[:, 0] - dg[:, 0])
el = np.where(turning, 0.0, dk[:, 1] - dg[:, 1])
dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g[:, :2], axis=0), axis=1))]
moved = np.where(turning, np.nan, np.abs(dg[:, 0]))
win = 20  # 2 s
rate = np.convolve(ef, np.ones(win), 'same') / np.maximum(np.convolve(np.nan_to_num(moved), np.ones(win), 'same'), 0.05)

fig, ax = plt.subplots(1, 2, figsize=(16, 8))
ax[0].plot(dist[1:], np.cumsum(ef), label='forward (along heading)')
ax[0].plot(dist[1:], np.cumsum(el), label='lateral')
ax[0].set_xlabel('distance driven (m)'); ax[0].set_ylabel('accumulated error (m)')
ax[0].set_title(f'{bag.name}: KISS-ICP vs ground truth, max_range {R:g} m'); ax[0].grid(); ax[0].legend()
sc = ax[1].scatter(g[1:, 0], g[1:, 1], c=np.clip(rate, -1, 0.3), cmap='RdYlGn', vmin=-1, vmax=0.3, s=4)
ax[1].plot(0, 0, 'k*', ms=12)
ax[1].set_aspect('equal'); ax[1].grid(lw=0.3); ax[1].set_xlabel('x (m)'); ax[1].set_ylabel('y (m)')
ax[1].xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(10)); ax[1].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(10))
fig.colorbar(sc, ax=ax[1], shrink=0.7, label='forward error / distance (red: motion missed)')
plt.tight_layout(); plt.savefig(out, dpi=130)
print(f'distance {dist[-1]:.1f} m, forward error {ef.sum():+.2f} m, lateral error {el.sum():+.2f} m, '
      f'turning steps skipped {turning.sum()} of {len(turning)} -> {out}')

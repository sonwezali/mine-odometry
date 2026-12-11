#!/usr/bin/env python3
"""Top-down map of a recorded run: lidar points placed with the ground truth pose, plus the driven path.

usage: map_from_bag.py <bag> <out.png> [every_nth_scan=5]
Only for looking at the world layout (ground truth pose, planar, lidar mount offset ignored).
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

bag, out = sys.argv[1], sys.argv[2]
step = int(sys.argv[3]) if len(sys.argv) > 3 else 5
LIDAR = '/a200_0000/sensors/lidar3d_0/points'
gt, scans = [], []
with AnyReader([Path(bag)], default_typestore=get_typestore(Stores.ROS2_JAZZY)) as r:
    conns = [c for c in r.connections if c.topic in (LIDAR, '/ground_truth/odom')]
    n = 0
    for c, t, raw in r.messages(connections=conns):
        m = r.deserialize(raw, c.msgtype)
        s = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if c.topic == '/ground_truth/odom':
            p, q = m.pose.pose.position, m.pose.pose.orientation
            gt.append((s, p.x, p.y, np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))))
            continue
        n += 1
        if n % step:
            continue
        off = {f.name: f.offset for f in m.fields}
        buf = np.frombuffer(m.data, dtype=np.uint8).reshape(-1, m.point_step)
        xyz = np.stack([np.ascontiguousarray(buf[:, off[a]:off[a] + 4]).view(np.float32).ravel() for a in 'xyz'], 1)
        xyz = xyz[np.isfinite(xyz).all(1)]
        xyz = xyz[(xyz[:, 2] > -0.3) & (xyz[:, 2] < 1.0)]   # walls, not floor or ceiling
        scans.append((s, xyz))
gt = np.array(gt)
gt[:, 3] = np.unwrap(gt[:, 3])
pts = []
for s, xyz in scans:
    x, y, yaw = (np.interp(s, gt[:, 0], gt[:, k]) for k in (1, 2, 3))
    c, sn = np.cos(yaw), np.sin(yaw)
    pts.append(np.c_[x + c * xyz[:, 0] - sn * xyz[:, 1], y + sn * xyz[:, 0] + c * xyz[:, 1]])
pts = np.unique(np.round(np.vstack(pts) / 0.1).astype(int), axis=0) * 0.1   # 10 cm grid
fig, ax = plt.subplots(figsize=(12, 12))
ax.scatter(pts[:, 0], pts[:, 1], s=0.3, c='0.4', linewidths=0)
sc = ax.scatter(gt[:, 1], gt[:, 2], s=1, c=gt[:, 0] - gt[0, 0], cmap='viridis')
ax.plot(gt[0, 1], gt[0, 2], 'r*', ms=15, label='start')
fig.colorbar(sc, ax=ax, shrink=0.6, label='time (s)')
ax.set_aspect('equal'); ax.grid(True, lw=0.3)
ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(10))
ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(10))
ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.legend(); ax.set_title(Path(bag).name)
plt.tight_layout(); plt.savefig(out, dpi=150)
print(f'{len(scans)} scans, {len(pts)} map points -> {out}')

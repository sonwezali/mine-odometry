#!/usr/bin/env python3
"""Make a route file from the ground truth path of a recorded (hand-driven) bag.

usage: route_from_bag.py <bag> <route.txt> [spacing_m=1.0]
Keeps one point every spacing_m metres along the driven path, plus the final point.
"""
import sys
from pathlib import Path
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

bag, out = sys.argv[1], sys.argv[2]
spacing = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
xy = []
with AnyReader([Path(bag)], default_typestore=get_typestore(Stores.ROS2_JAZZY)) as r:
    for c, t, raw in r.messages(connections=[c for c in r.connections if c.topic == '/ground_truth/odom']):
        p = r.deserialize(raw, c.msgtype).pose.pose.position
        xy.append((p.x, p.y))
xy = np.array(xy)
pts = [xy[0]]
for q in xy[1:]:
    if np.linalg.norm(q - pts[-1]) >= spacing:
        pts.append(q)
if np.linalg.norm(xy[-1] - pts[-1]) > 0.2:
    pts.append(xy[-1])
pts = np.array(pts)
length = np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))
with open(out, 'w') as f:
    f.write(f'# from bag {Path(bag).name}, one point every {spacing} m, length {length:.1f} m\n')
    for x, y in pts:
        f.write(f'{x:.2f} {y:.2f}\n')
print(f'{len(pts)} points, {length:.1f} m -> {out}')

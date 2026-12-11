#!/usr/bin/env python3
"""Add (or replace) a low-friction 'mud' patch in a world file.

usage: add_mud.py <world.sdf> [x_center y_center length width mu [top_z]]
top_z is the height of the patch surface (default 0.005: 5 mm above the floor at z=0).
A higher top makes a step that the robot cannot climb on low friction at low speed.
"""
import sys
import xml.etree.ElementTree as ET

path = sys.argv[1]
x, y, length, width, mu = (float(v) for v in (sys.argv[2:7] if len(sys.argv) >= 7 else [19.5, 0, 7, 6, 0.1]))
top = float(sys.argv[7]) if len(sys.argv) >= 8 else 0.005
t = 0.02
tree = ET.parse(path)
world = tree.getroot().find('world')
for m in world.findall('model'):
    if m.get('name') == 'mud':
        world.remove(m)
geom = f'<geometry><box><size>{length} {width} {t}</size></box></geometry>'
mud = ET.fromstring(f"""<model name="mud">
  <static>true</static>
  <pose>{x} {y} {top - t / 2} 0 0 0</pose>
  <link name="link">
    <collision name="collision">{geom}
      <surface><friction><ode><mu>{mu}</mu><mu2>{mu}</mu2></ode></friction></surface>
    </collision>
    <visual name="visual">{geom}
      <material><ambient>0.35 0.22 0.1 1</ambient><diffuse>0.35 0.22 0.1 1</diffuse></material>
    </visual>
  </link>
</model>""")
world.append(mud)
ET.indent(tree)
tree.write(path, encoding='utf-8', xml_declaration=True)
print(f'mud: center ({x}, {y}), {length} x {width} m, mu {mu}, top z {top} -> {path}')

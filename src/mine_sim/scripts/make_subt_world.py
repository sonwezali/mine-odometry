#!/usr/bin/env python3
"""Build a Harmonic-compatible world from a SubT tunnel world.

Keeps only the tunnel tile <include> blocks of the SubT world and puts them
under the system plugins used by clearpath_gz's warehouse world.
usage: make_subt_world.py <subt_world.sdf> <out.sdf> <world_name> [radius_m]
radius_m keeps only includes within this distance of the origin (the staging area).
"""
import sys
import xml.etree.ElementTree as ET

import math
src, dst, name = sys.argv[1], sys.argv[2], sys.argv[3]
radius = float(sys.argv[4]) if len(sys.argv) > 4 else float('inf')
subt_world = ET.parse(src).getroot().find('world')

HEADER = """<sdf version="1.7">
  <world name="WORLD_NAME">
    <physics type="ode">
      <max_step_size>0.003</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>1000</real_time_update_rate>
    </physics>
    <gravity>0 0 -9.8</gravity>
    <plugin name="gz::sim::systems::Physics" filename="libgz-sim-physics-system.so"/>
    <plugin name="gz::sim::systems::UserCommands" filename="libgz-sim-user-commands-system.so"/>
    <plugin name="gz::sim::systems::SceneBroadcaster" filename="libgz-sim-scene-broadcaster-system.so"/>
    <plugin name="gz::sim::systems::Sensors" filename="libgz-sim-sensors-system.so">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin name="gz::sim::systems::Imu" filename="libgz-sim-imu-system.so"/>
    <plugin name="gz::sim::systems::NavSat" filename="libgz-sim-navsat-system.so"/>
    <scene>
      <ambient>0.5 0.5 0.5 1</ambient>
      <background>0 0 0 1</background>
      <shadows>0</shadows>
      <grid>false</grid>
    </scene>
    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>-22.986687</latitude_deg>
      <longitude_deg>-43.202501</longitude_deg>
      <elevation>0</elevation>
      <heading_deg>0</heading_deg>
    </spherical_coordinates>
  </world>
</sdf>"""

out = ET.fromstring(HEADER.replace('WORLD_NAME', name))
world = out.find('world')
count = 0
for inc in subt_world.findall('include'):
    x, y = [float(v) for v in inc.find('pose').text.split()[:2]]
    if math.hypot(x, y) > radius:
        continue
    uri = inc.find('uri')
    uri.text = (uri.text.strip()
                .replace('fuel.ignitionrobotics.org', 'fuel.gazebosim.org')
                .replace(' ', '%20'))
    world.append(inc)
    count += 1
ET.indent(out)
ET.ElementTree(out).write(dst, encoding='utf-8', xml_declaration=True)
print(count, 'includes written to', dst)

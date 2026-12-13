# mine_sim

Simulation of a Clearpath Husky A200 in DARPA SubT tunnel worlds (Gazebo Harmonic, ROS 2 Jazzy), with known sensor errors, a mud patch, ground truth, and tools to record repeatable runs.

## Quick start
```
src/mine_sim/scripts/run_sim.sh headless:=true                 # training world, no GUI
src/mine_sim/scripts/run_sim.sh world:=subt_test               # test world, with GUI
python3 src/mine_sim/scripts/teleop_key.py                     # drive by hand (W/A/S/D)
src/mine_sim/scripts/record_run.sh main_01 route:src/mine_sim/routes/main_tunnel.txt
```

## Rules for the other tracks
- **`/ground_truth/odom` is only for evaluation, labels and steering the robot during data collection. Never an input to the EKF.**
- The EKF must use **`/a200_0000/sensors/imu_0/data_corrupted`** (known bias and noise), not `imu_0/data`.
- KISS-ICP must use **`max_range: 15`** (or an explicit `voxel_size`, e.g. 0.15). With the default (100) it uses 1 m voxels and almost fails.
- TF is namespaced: **`/a200_0000/tf`**, not `/tf`.

## Launching
`scripts/run_sim.sh [launch args]` copies `config/robot.yaml` to `~/clearpath/`, runs Clearpath's generators, patches the generated files (lidar 10 Hz / 15 m, wheel scale error, ground truth plugin) and starts `launch/subt_sim.launch.py`.

| Launch arg | Default | |
|---|---|---|
| `world` | `subt_tunnel` | `subt_tunnel` (training) or `subt_test` (test) |
| `x`, `y`, `z`, `yaw` | 0, 0, 0.15, 0 | spawn pose |
| `headless` | false | no Gazebo GUI (real time factor ~1.0; with GUI ~0.86) |
| `rviz` | false | |

| Env var | |
|---|---|
| `CLEARPATH_EKF=0` | turn off Clearpath's robot_localization EKF. Then nothing publishes `odom -> base_link`; mine_ekf must. Default: on (Clearpath fuses `platform/odom` and the clean `imu_0/data`). |

## Topics
| Topic | Rate | |
|---|---|---|
| `/a200_0000/sensors/lidar3d_0/points` | 10 Hz | VLP-16, 15 m range, out-of-range rays are non-finite |
| `/a200_0000/sensors/imu_0/data` | 100 Hz | perfect IMU (no noise, no bias) |
| `/a200_0000/sensors/imu_0/data_corrupted` | 100 Hz | gyro bias [0, 0, 0.005] rad/s, gyro noise 0.002 rad/s, accel noise 0.02 m/s² |
| `/a200_0000/platform/odom` | 20 Hz | wheel odometry with the injected scale error |
| `/a200_0000/platform/joint_states` | 20 Hz | wheel velocities |
| `/ground_truth/odom` | 50 Hz | exact pose and twist, `world` frame |
| `/a200_0000/cmd_vel` | | `geometry_msgs/TwistStamped`; the controller stops after 0.5 s without commands |
| `/a200_0000/tf`, `/a200_0000/tf_static` | | |

`imu_0/data_raw` is not published in simulation.

## Injected errors and measured values
| | Injected | Measured (`eval/calib_analysis.py`) |
|---|---|---|
| Wheel scale (controller wheel radius x1.04) | odometry +4% | 1.039 on floor, 1.037 on mud |
| Gyro z bias | +0.005 rad/s | +0.00501 rad/s |
| Effective track width, spin in place | not injected | B_eff/B_ctrl 0.996 on floor, ~1.21 on mud |
| Effective track width, 1 m-radius circle | not injected | B_eff/B_ctrl ~1.20 on floor |

Skid-steer slip depends on the manoeuvre and on the surface, so the "true" track width is not one number. Check calibration per manoeuvre type.

## Worlds
Made from SubT practice worlds with `scripts/make_subt_world.py <subt_world.sdf> <out.sdf> <name> 100` (tiles within 100 m of the start; needs a clone of `osrf/subt` only to regenerate) and `scripts/add_mud.py <world.sdf> x y length width mu [top_z]`.

| | `subt_tunnel` (training) | `subt_test` (test) |
|---|---|---|
| Source | `tunnel_circuit_practice_01` | `tunnel_circuit_practice_03` |
| Mud (mu 0.1, top 5 mm) | junction (20, 0), 7 x 6 m | junction (20, 60), 7 x 7 m |
| Floor along our routes | flat | uneven (up to ~20 cm, pitch ±3°), see #12 |

Both worlds share the staging area and the first 4-way junction at (20, 0).

With a 15 m lidar, KISS-ICP loses forward motion on straight tunnels and holds at junctions: 14-16% forward error, <0.2 m lateral error in both worlds (`eval/degeneracy_along_route.py`).

## Recording
`scripts/record_run.sh <bag_name> [none | calib | route:<file> [driver args]]` records the standard topics to `$BAG_DIR` (default `~/bags`):
- `none`: drive by hand until Ctrl+C.
- `calib`: still, spins, circle, straight. Use in the staging area.
- `route:<file>`: `scripts/route_driver.py` follows the route using ground truth (`--speed`, `--reverse`, `--lookahead`). Cross-track error is ~3-8 cm mean.

It waits until the sim is publishing and warns about empty topics. **Press Ctrl+C only once**, then wait for the summary.

Routes (`routes/`, "x y" per line in the world frame):

| Route | World | |
|---|---|---|
| `main_tunnel.txt` | training | staging area -> east tunnel -> mud junction -> before the obstacle |
| `side_tunnel.txt` | training | ... -> right at the mud junction -> side tunnel -> 2-3 m before the dead end |
| `test_loop.txt` | test | ~200 m loop through the long narrow tunnel and the mud junction, back to the start |
| `test_square.txt` | training | 3 m square in the staging area |

New route: record a hand-driven run, then `scripts/route_from_bag.py <bag> routes/<name>.txt`. A reversed route must start where the robot is, so drive it forward first.

The routes and bags we recorded so far are examples for testing the tools. The training and test datasets are collected by the learned degeneracy track, with more variety (routes, directions, speeds, floor types).

## Analysis (`eval/`)
| Script | |
|---|---|
| `calib_analysis.py <bag>` | gyro bias, wheel scale (straight), effective track width (spins, circles) vs ground truth |
| `map_from_bag.py <bag> <png>` | top-down map from lidar + ground truth |
| `degeneracy_along_route.py <bag> <png> [max_range]` | KISS-ICP forward/lateral error along a route |

`rosbags`, `kiss-icp` (`kiss_icp_pipeline`), and `python3-tk` (for `teleop_key.py`) are pre-installed in the Dev Container (run **Dev Containers: Rebuild and Reopen in Container** if your container was built before this update).

## Known quirks
- WSL2: the Gazebo GUI lowers the real time factor; record with `headless:=true` when you do not need to watch.
- `ros2 node list` warns about duplicate ros2_control node names while the sim runs. Harmless as far as we have seen.
- `RTPS_TRANSPORT_SHM Error` after killed processes: harmless; clean `/dev/shm/fastrtps_*` with nothing running.

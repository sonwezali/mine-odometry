# mine_nav

Nav2 for the Husky in the odom frame: no map, no AMCL. The robot pose comes only from
`odom -> base_link`, so a run shows how good the odometry is: Clearpath's EKF now,
our EKF (`mine_ekf`) later, ground truth as an upper bound.

## Quick start

```bash
# 1. sim (wait for "Configured and activated platform_velocity_controller")
src/mine_sim/scripts/run_sim.sh world:=subt_test                     # Clearpath EKF
CLEARPATH_EKF=0 src/mine_sim/scripts/run_sim.sh world:=subt_test     # no EKF (use 2b or mine_ekf)

# 2b. only with CLEARPATH_EKF=0: ground-truth odometry (testing / upper bound)
python3 src/mine_nav/scripts/gt_tf.py

# 3. Nav2 (also starts level_cloud.py and slope_speed.py)
ros2 launch src/mine_nav/launch/nav.launch.py

# 4. mission, and optionally the odometry error against ground truth
python3 src/mine_nav/scripts/run_mission.py src/mine_sim/routes/test_loop.txt
python3 src/mine_nav/scripts/odom_vs_gt.py | tee ~/run.txt           # Clearpath EKF only

# RViz (costmaps, plan, obstacle points, footprint)
rviz2 -d src/mine_nav/rviz/nav.rviz --ros-args -p use_sim_time:=true \
  -r /tf:=/a200_0000/tf -r /tf_static:=/a200_0000/tf_static
```

The robot must start at the spawn pose (0, 0, yaw 0): routes are in the world frame and
equal the odom frame only there. Restart the sim before every run.

## Files

| File | What it does |
|---|---|
| `config/nav2_params.yaml` | Controller (Regulated Pure Pursuit), NavFn planner, costmaps, behaviours |
| `launch/nav.launch.py` | Nav2 servers in `a200_0000`, TF remapped to `/a200_0000/tf`, plus the two helper nodes |
| `scripts/run_mission.py` | Sends a route file with NavigateThroughPoses; splits closed loops into legs |
| `scripts/level_cloud.py` | Levels the lidar cloud with the IMU roll/pitch and keeps points 0.15–1.6 m above the ground; the costmaps use only these |
| `scripts/slope_speed.py` | Speed limit from the IMU tilt: 100 % up to 4°, 40 % from 12° |
| `scripts/gt_tf.py` | `odom -> base_link` from ground truth, for testing only (needs `CLEARPATH_EKF=0`) |
| `scripts/odom_vs_gt.py` | Prints the odometry position/yaw error against ground truth every 2 s |
| `rviz/nav.rviz` | RViz layout |

## Design choices (and why)

- **Odom frame only.** Global costmap is a fixed 65 × 135 m window (x −15..50, y −45..90)
  that covers both worlds, because NavigateThroughPoses plans the whole route at once.
- **Legs instead of waypoints.** FollowWaypoints braked at every waypoint (robot got stuck at the
  mud exit). NavigateThroughPoses checks only the last pose, so a loop counted as reached at once;
  `run_mission.py` cuts such a leg at its farthest point.
- **Levelled obstacle cloud.** The odometry is planar, so a tilted robot saw the floor as obstacles.
  Obstacle threshold 0.15 m: 0.10 struggled in the arched test tunnel, 0.20+ missed low rubble.
- **Narrow, sloped test tunnel (x ≈ 20, y 12–37).** Inflation radius 1.0 m keeps the path centred,
  lookahead 0.6 m and the slope speed limit stop the robot sliding down the side.

## Results so far (test world, `test_loop.txt`, ~200 m)

| Odometry | Result | Time (sim) | Final error |
|---|---|---|---|
| Ground truth | succeeded | 607 s | 0 |
| Clearpath EKF | failed, robot lost and stuck in the east branch | – | 25.8 m, +80° yaw |

With Clearpath's EKF the yaw error jumps by ~34° within 2 s at x ≈ 15, y ≈ 0: the robot drives
over a small dirt mound before the first junction that is below the 0.15 m obstacle threshold, so
Nav2 does not avoid it. Wheels on one side slip and the EKF takes the wheel speed difference as a
turn. It happened at the same place in two runs; with ground-truth odometry the robot drives over
it without trouble. This is a repeatable test case for `mine_ekf` (gyro vs wheel yaw-rate gating).

## Known quirks

- `Switch controller timed out` in the sim log means the wheel controller never started: the robot
  will not move. Restart the sim (kill leftover processes first).
- RViz prints a GLSL error under WSL; harmless.

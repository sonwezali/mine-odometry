# System Architecture Specification

**Project:** Learning Where LiDAR Is Blind: Robust Odometry for Skid-Steer Robots in Mine Tunnels  
**Platform:** Clearpath Husky A200 (Gazebo Harmonic, ROS 2 Jazzy)  
**References:** [project_description_form.pdf](../../project_description_form.pdf), [src/mine_sim/README.md](../../src/mine_sim/README.md), [src/mine_nav/README.md](../../src/mine_nav/README.md)

---

## 1. Online Closed-Loop System Architecture

```mermaid
flowchart LR
    subgraph SIM["Gazebo Harmonic + Clearpath Husky A200 (mine_sim)"]
        GZ["`Gazebo World
        subt_tunnel / subt_test + mud`"]
        LIDAR["`3D VLP-16 LiDAR
        10 Hz, 15 m range`"]
        IMU_RAW["`Gazebo IMU
        100 Hz (ideal)`"]
        IMU_CORR["`imu_corruptor.py
        bias + white noise`"]
        WHEELS["`Wheel Encoders
        20 Hz (+4% scale error)`"]
        CTRL["`ros2_control
        platform_velocity_controller`"]
        GT["`Ground Truth Plugin
        50 Hz (world frame)`"]

        GZ --> LIDAR
        GZ --> IMU_RAW
        IMU_RAW --> IMU_CORR
        GZ --> WHEELS
        GZ --> GT
        CTRL --> GZ
    end

    subgraph LIDAR_ODOM["Extended KISS-ICP (src/kiss-icp, planned)"]
        KISS["`OdometryServer
        max_range=15 m, base_frame=base_link
        publish_odom_tf=false`"]
    end

    subgraph EST["Custom Estimator (mine_ekf)"]
        DEGEN["`Degeneracy Weighting
        Small PyTorch NN
        (or Handcrafted H Threshold)`"]
        EKF["`Extended Kalman Filter (6-state planar)
        x, y, yaw, wheel scale, B_eff, gyro bias`"]
        DEGEN -->|"R_lidar (body-frame covariance)"| EKF
    end

    subgraph NAV["Autonomous Navigation (mine_nav)"]
        LEVEL["`level_cloud.py
        IMU-levelled obstacles (0.15 - 1.6 m)`"]
        SLOPE["`slope_speed.py
        tilt-based speed limit`"]
        NAV2["`Nav2 Servers (odom frame)
        NavFn + Regulated Pure Pursuit
        8x8 m rolling local + 65x135 m fixed global costmap`"]
        MISSION["`run_mission.py
        Waypoint / Loop Legs`"]

        MISSION -->|"/a200_0000/navigate_through_poses"| NAV2
        LEVEL -->|"/a200_0000/sensors/lidar3d_0/points_obstacles"| NAV2
        SLOPE -->|"/a200_0000/speed_limit"| NAV2
    end

    LIDAR -->|"/a200_0000/sensors/lidar3d_0/points"| KISS
    LIDAR -->|"/a200_0000/sensors/lidar3d_0/points"| LEVEL
    IMU_CORR -->|"/a200_0000/sensors/imu_0/data_corrupted"| EKF
    IMU_CORR -->|"/a200_0000/sensors/imu_0/data_corrupted"| LEVEL
    IMU_CORR -->|"/a200_0000/sensors/imu_0/data_corrupted"| SLOPE
    WHEELS -->|"/a200_0000/platform/joint_states"| EKF

    KISS -->|"mine_msgs/ScanMatchInfo (body-frame H, #corr, RMS)"| DEGEN
    KISS -->|"mine_msgs/ScanMatchInfo (delta_pose, dt)"| EKF

    EKF -->|"/a200_0000/tf (planar odom -> base_link)"| NAV2
    NAV2 -->|"/a200_0000/cmd_vel (TwistStamped)"| CTRL

    EKF -.->|"/a200_0000/platform/odom/filtered"| EVAL_SINK["rosbag2 / evo / odom_vs_gt.py"]
    GT -.->|"EVAL & TRAINING ONLY (never fed to EKF)"| EVAL_SINK
```

---

## 2. Offline Training & Ablation Evaluation Pipeline

Two strictly separate worlds are used: **World 1 (`subt_tunnel`, `practice_01`)** for training and validation (split by **bag/route**, never by random frame), and **World 2 (`subt_test`, `practice_03`)**—unseen during training—for all reported results.

```mermaid
flowchart TD
    subgraph TRAIN["Offline Training (World 1: subt_tunnel ONLY)"]
        W1_SIM["`record_run.sh + route_driver.py
        varied routes, speeds, turns, mud, straight tunnels`"]
        W1_BAG["`World 1 MCAP rosbags
        split by bag/route into train & val`"]
        W1_KISS["`Extended KISS-ICP
        exports ScanMatchInfo (delta_pose + body-frame H)`"]
        W1_EXT["`ml/data/ Extractor
        Features(H, #corr, RMS) +
        50 Hz GT interpolated to 10 Hz body-frame error`"]
        W1_TRAIN["`ml/train.py (PyTorch)
        Gaussian NLL loss -> calibrated per-direction variance`"]
        WEIGHTS["`Frozen Model Weights
        ml/weights/*.pt`"]

        W1_SIM --> W1_BAG
        W1_BAG --> W1_KISS
        W1_BAG --> W1_EXT
        W1_KISS --> W1_EXT
        W1_EXT --> W1_TRAIN
        W1_TRAIN --> WEIGHTS
    end

    subgraph TEST["Evaluation (Unseen World 2: subt_test ONLY)"]
        W2_CL["`Closed-Loop Nav2 Runs on test_loop.txt (~200 m)
        CLEARPATH_EKF=0: Fixed-Param EKF vs. Learned-NN EKF
        (record sensors + /kiss/scan_match_info + filtered odom)`"]
        W2_BAG["`Recorded World 2 MCAP rosbags`"]
        REPLAY["`Offline Bag Replay (5 Methods)
        1. Raw wheel odometry (platform/odom)
        2. Fixed-parameter EKF
        3. EKF + online calibration
        4. EKF + online calibration + handcrafted H threshold
        5. EKF + online calibration + learned NN (ours)`"]
        METRICS["`Metrics (eval/ + evo --align_origin)
        - Closed-loop return-to-start error & waypoint accuracy
        - Offline ATE vs. /ground_truth/odom
        - Section drift: degenerate tunnel & post-mud`"]

        WEIGHTS -->|"frozen weights"| W2_CL
        WEIGHTS -->|"frozen weights"| REPLAY
        W2_CL --> W2_BAG
        W2_CL --> METRICS
        W2_BAG --> REPLAY
        REPLAY --> METRICS
    end
```

---

## 3. ROS 2 Interface Contract

### Topics, Actions & TF
| Signal | Topic / Action / Frame | Type | Rate / QoS | Producer → Consumer(s) |
| :--- | :--- | :--- | :---: | :--- |
| Simulation clock | `/clock` | `rosgraph_msgs/msg/Clock` | sim rate | `mine_sim` → all nodes (`use_sim_time:=true`) |
| 3D LiDAR cloud | `/a200_0000/sensors/lidar3d_0/points` | `sensor_msgs/msg/PointCloud2` | 10 Hz | `mine_sim` → `kiss-icp`, `mine_nav/level_cloud.py` |
| Levelled obstacles | `/a200_0000/sensors/lidar3d_0/points_obstacles` | `sensor_msgs/msg/PointCloud2` | 10 Hz | `mine_nav/level_cloud.py` → Nav2 local & global costmaps |
| Corrupted IMU (**required**) | `/a200_0000/sensors/imu_0/data_corrupted` | `sensor_msgs/msg/Imu` | 100 Hz | `mine_sim/imu_corruptor.py` → `mine_ekf`, `mine_nav/level_cloud.py`, `mine_nav/slope_speed.py` |
| Raw IMU (sim only) | `/a200_0000/sensors/imu_0/data` | `sensor_msgs/msg/Imu` | 100 Hz | `mine_sim` → `imu_corruptor.py` (**never `mine_ekf`**) |
| Wheel joint states | `/a200_0000/platform/joint_states` | `sensor_msgs/msg/JointState` | 20 Hz | `mine_sim` → `mine_ekf` (prediction input) |
| Wheel odometry | `/a200_0000/platform/odom` | `nav_msgs/msg/Odometry` | 20 Hz | `mine_sim` → Baseline 1 (raw wheel odom); `bt_navigator` default |
| LiDAR scan-match info | `/kiss/scan_match_info` | `mine_msgs/msg/ScanMatchInfo` | 10 Hz | `kiss-icp` → `mine_ekf` (degeneracy predictor + update) |
| Filtered odometry | `/a200_0000/platform/odom/filtered` | `nav_msgs/msg/Odometry` | 20–100 Hz | `mine_ekf` → `eval/`, `odom_vs_gt.py` (drop-in for Clearpath EKF) |
| Odometry TF | `/a200_0000/tf` (`odom -> base_link`) | `tf2_msgs/msg/TFMessage` | 20–100 Hz | `mine_ekf` (`CLEARPATH_EKF=0`) → `mine_nav` |
| Static robot TF | `/a200_0000/tf_static` | `tf2_msgs/msg/TFMessage` | `transient_local` | `robot_state_publisher` → `kiss-icp`, `mine_nav`, `mine_ekf` |
| Slope speed limit | `/a200_0000/speed_limit` | `nav2_msgs/msg/SpeedLimit` | 5 Hz | `mine_nav/slope_speed.py` → Nav2 `controller_server` |
| Mission action | `/a200_0000/navigate_through_poses` | `nav2_msgs/action/NavigateThroughPoses` | action | `mine_nav/run_mission.py` → Nav2 `bt_navigator` |
| Velocity command | `/a200_0000/cmd_vel` | `geometry_msgs/msg/TwistStamped` | ~20 Hz | Nav2 `controller_server` → `clearpath` `ros2_control` |
| Ground truth | `/ground_truth/odom` (`world` frame) | `nav_msgs/msg/Odometry` | 50 Hz | `mine_sim` → `ml/data/`, `eval/` (**never `mine_ekf`**) |

### Key TF Frames
- `world`: Gazebo ground-truth frame (matches `odom` only at spawn `(0, 0, yaw 0)`).
- `odom -> base_link`: Planar 2D odometry (`z = 0`, roll = pitch = 0), published exclusively by `mine_ekf` on `/a200_0000/tf`.
- `lidar3d_0_laser`: VLP-16 frame mounted on `sensor_arch_mount` (non-zero lever arm from `base_link`).
- `imu_0_link`: IMU frame colocated with `base_link` (`[0, 0, 0]`).

---

## 4. Detailed Component Contracts & Invariants

### 4.1 Extended KISS-ICP (`src/kiss-icp` & `mine_msgs/msg/ScanMatchInfo`)
- **Incremental `delta_pose` for EKF fusion**: `ScanMatchInfo.msg` must be extended to carry both incremental scan-to-scan **`delta_pose`** ($\Delta T_k = T_{k-1}^{-1} T_k$) + `dt` (for EKF updates, avoiding correlated cumulative drift after straight tunnels) and cumulative `pose` (for logging/visualization).
- **Body-frame Hessian `H`**: Standard KISS-ICP builds $H = J^T W J$ in the odom/world frame, which depends on world heading. Before publishing `float64[36] hessian` (row-major, `[tx, ty, tz, rx, ry, rz]` order, robustly weighted from the final Gauss-Newton iteration), `OdometryServer` **must rotate $H$ into `base_link`**.
- **Extrinsics ownership**: Configure KISS-ICP with `base_frame: base_link` (using `/a200_0000/tf_static`) and `max_range: 15.0`, `publish_odom_tf: false`, so both `delta_pose` and `H` are already expressed in `base_link` with the LiDAR lever arm accounted for.

### 4.2 Learned Degeneracy Predictor (`ml/` → `mine_ekf`)
- **Inputs**: Features extracted from body-frame $H$ (e.g., $H$ entries/eigenvalues, condition ratio), `num_correspondences`, and `residual_rms`.
- **Outputs**: Calibrated body-frame per-direction variance for the 2D LiDAR measurement $[\Delta x, \Delta y, \Delta\psi]$ (either diagonal in the eigenbasis of $H_{\text{trans}}$ reconstructed as $R_{\text{trans}} = V \Lambda V^T$ to handle oblique corridor angles, or body-aligned diagonal), parameterized via $\log \sigma^2$ with $[\sigma_{\min}^2, \sigma_{\max}^2]$ clamping and an NIS outlier gate.
- **Training objective**: **Gaussian Negative Log-Likelihood (NLL)** $\frac{1}{2} \sum_i (\log \sigma_i^2 + e_i^2 / \sigma_i^2)$ against 50 Hz `/ground_truth/odom` interpolated to exact 10 Hz LiDAR timestamps and projected into `base_link`.

### 4.3 Custom EKF with Online Calibration (`src/mine_ekf`)
- **State vector (6-state planar)**: $\mathbf{x} = [x, y, \psi, s_w, B_{\text{eff}}, b_g]^T$
  - $(x, y, \psi)$: planar robot pose in `odom`
  - $s_w$: wheel speed scale factor (observable on straight non-degenerate motion; injected true scale is 1.04)
  - $B_{\text{eff}}$: effective skid-steer track width (modeled with non-zero random-walk process noise $Q_B > 0$ and turn-rate gating, since $B_{\text{eff}}/B_{\text{ctrl}}$ varies across floor/mud and spin/circle manoeuvres)
  - $b_g$: gyro $z$-bias (observable via stationary ZUPT and LiDAR yaw updates, breaking $b_g$–$B_{\text{eff}}$ ambiguity during turns; injected true bias is $+0.005$ rad/s)
- **Sensor inputs (no double-counting)**: Predict from `/a200_0000/platform/joint_states` (left/right wheel velocities) + `/a200_0000/sensors/imu_0/data_corrupted` (gyro $z$, with wheel-vs-gyro yaw-rate gating to survive one-sided wheel slip over the dirt mound at `(15, 0)` — Issue `#17`); update from KISS-ICP `delta_pose` weighted by $R_{\text{lidar}}$.
- **TF publishing gotcha**: `tf2_ros.TransformBroadcaster` publishes to absolute `/tf` by default (`gt_tf.py` L24). `mine_ekf` must either remap `/tf -> /a200_0000/tf` at launch or publish `TFMessage` directly to `/a200_0000/tf`, and always run with `use_sim_time:=true`.

### 4.4 Data Hygiene & Evaluation Rules
- **Single TF owner**: Run `CLEARPATH_EKF=0` whenever `mine_ekf` is active; keep KISS-ICP `publish_odom_tf: false`.
- **No ground-truth leakage**: `mine_ekf` must never subscribe to `/ground_truth/odom` or uncorrupted `/a200_0000/sensors/imu_0/data`.
- **Uneven terrain (Issue `#12`)**: `subt_test` has up to ~20 cm elevation variation and $\pm 3^\circ$ pitch; ensure planar projection of 3D LiDAR `delta_pose` and IMU gyro remains robust to small roll/pitch.
- **Train/test overlap note**: `subt_tunnel` and `subt_test` share the staging area and first 4-way junction at `(20, 0)`; report both full-loop metrics and unseen-segment drift (straight tunnel + mud junction).
- **`evo` alignment**: Always use **`--align_origin`** (never full Umeyama `--align -s`, which absorbs heading and scale drift).
- **Bag recording for World 2**: When recording closed-loop World 2 runs with `record_run.sh`, include `/kiss/scan_match_info` and `/a200_0000/platform/odom/filtered` if offline inspection of live estimator outputs is needed.

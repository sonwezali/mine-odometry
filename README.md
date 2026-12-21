# Mining Tunnel Odometry

Autonomous GPS-denied state estimation and navigation for a **Clearpath Husky A200** skid-steer robot in simulated DARPA SubT underground mine tunnels (**ROS 2 Jazzy + Gazebo Harmonic**).

Our estimator combines an **extended KISS-ICP** front-end (exporting the $6\times 6$ body-frame scan-matching Hessian), a lightweight PyTorch neural network (**`MiNet`**, trained strictly on World 1) that predicts per-axis LiDAR error variance $R_{\text{lidar}} = \mathrm{diag}(\sigma_x^2, \sigma_y^2, \sigma_\psi^2)$, and a **9-state stochastic-cloning EKF** (`mine_ekf`) that calibrates wheel scale ($s_w$), effective skid-steer track width ($B_{\text{eff}}$), and gyro bias ($b_g$) online.

> **New here?** Follow [SETUP.md](SETUP.md) first to open this repository in the shared VS Code Dev Container.  
> **Important:** Do **not** modify `.devcontainer/` without checking with the team first (see [SETUP.md](SETUP.md#important-container-change-policy)).  
> **Report & Architecture:** [docs/report.pdf](docs/report.pdf) · [docs/specs/architecture.md](docs/specs/architecture.md)

---

## Repository Structure

```text
mine-odometry/
├── .devcontainer/              # Shared Docker image + Linux/WSL2 VS Code Dev Container configs
├── SETUP.md                    # Step-by-step environment setup for Windows (WSL2) & Linux
├── docs/                       # Final report (report.pdf) & technical specs
│
├── src/                        # ROS 2 Jazzy colcon workspace
│   ├── mine_msgs/              # Custom ROS 2 message: ScanMatchInfo (Hessian, delta_pose, stats)
│   ├── kiss-icp/               # Vendored PRBonn/kiss-icp v1.3.0 extended to export body-frame H
│   ├── mine_sim/               # Husky A200 config, SubT World 1 & World 2, mud patch, error injection
│   ├── mine_ekf/               # 9-state stochastic-cloning EKF (online calib + MiNet/handcrafted R)
│   └── mine_nav/               # Nav2 odom-frame config, level_cloud, slope_speed, mission runner, RViz
│
├── ml/                         # Offline PyTorch pipeline (World 1 train -> frozen weights)
│   ├── features.py             # Shared 18-dim ScanMatchInfo feature extractor + FeatureScaler
│   ├── models/minet.py         # MiNet MLP, Gaussian NLL loss, DegeneracyPredictor, Handcrafted-R
│   ├── data/                   # World 1 bag collector (collect_train_bags.sh) & dataset extractor
│   ├── weights/minet.pt        # Frozen MiNet (ReLU) checkpoint + FeatureScaler
│   └── train.py                # Bag-level training & calibration diagnostics
│
├── eval/                       # Offline 5-method replay (run_ablation.py) & evo benchmarking (run_evo.sh)
└── results/plots/              # World 2 offline ablation, calibration, and closed-loop Nav2 plots
```

---

## 1. Build & Run Unit Tests (Inside the Dev Container)

```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --cmake-args -DBUILD_TESTING=ON
source install/setup.bash

# C++ extended KISS-ICP GTests (3/3)
./build/kiss_icp/kiss_icp/tests/test_registration_hessian

# Python ML + EKF unit tests (36/36)
pytest ml/tests/test_ml_pipeline.py src/mine_ekf/test/test_ekf_core.py
```

---

## 2. Running Closed-Loop Autonomous Navigation

Run each block in a separate terminal inside the Dev Container (source ROS 2 and `install/setup.bash` in every terminal):

**Terminal 1 — Gazebo Harmonic Simulation (`CLEARPATH_EKF=0` hands `odom -> base_link` to `mine_ekf`):**
```bash
CLEARPATH_EKF=0 src/mine_sim/scripts/run_sim.sh world:=subt_test
# Add headless:=true to run without the Gazebo GUI
```

**Terminal 2 — Extended KISS-ICP + `mine_ekf`:**
```bash
# Supported modes: fixed | calib | handcrafted | learned (MiNet, default)
ros2 launch mine_ekf ekf.launch.py with_kiss:=true mode:=learned
```

**Terminal 3 — Nav2 Stack (`odom` frame):**
```bash
ros2 launch src/mine_nav/launch/nav.launch.py
```

**Terminal 4 — Run the 200 m Closed-Loop Waypoint Mission:**
```bash
python3 src/mine_nav/scripts/run_mission.py src/mine_sim/routes/test_loop.txt
```

**Optional — Live RViz2 Visualization & Ground-Truth Error Monitor:**
```bash
# RViz2 (on hybrid NVIDIA laptops, prepend __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia)
rviz2 -d src/mine_nav/rviz/nav.rviz --ros-args \
  -p use_sim_time:=true -r /tf:=/a200_0000/tf -r /tf_static:=/a200_0000/tf_static

# Live odom vs. ground-truth error printout
python3 src/mine_nav/scripts/odom_vs_gt.py
```

---

## 3. Running the Offline 5-Method Ablation (`evo`)

Record a full 200 m ground-truth-steered bag on unseen World 2 (`subt_test`) with extended KISS-ICP running, then replay all 5 methods (`M1`–`M5`) on the exact same bag:

```bash
# Replay all 5 methods (M1 Raw Wheel, M2 Fixed-R, M3 Online Calib, M4 Handcrafted-R, M5 MiNet)
# and run evo_ape tum against ground truth:
eval/run_evo.sh ~/bags/w2_test_loop /tmp/w2_ablation
```

---

## 4. Retraining `MiNet` (World 1 Only)

```bash
# 1. Collect World 1 (subt_tunnel) training rosbags
bash ml/data/collect_train_bags.sh ~/bags/train

# 2. Extract 18-dim features & ground-truth incremental errors
python3 ml/data/extract_dataset.py --bags-dir ~/bags/train --out ml/data/world1_dataset.npz

# 3. Train MiNet with bag-level split and export checkpoint + FeatureScaler
python3 ml/train.py --dataset ml/data/world1_dataset.npz --activation relu --out ml/weights/minet.pt
```

---

## ROS 2 Interface Summary

- **Frames:** `odom` → `base_link` (published on `/a200_0000/tf` by `mine_ekf`)
- **Inputs to `mine_ekf`:**
  - `/a200_0000/platform/joint_states` (20 Hz wheel encoders, `+4%` injected radius error)
  - `/a200_0000/sensors/imu_0/data_corrupted` (100 Hz IMU, `+5 mrad/s` injected gyro bias)
  - `/kiss/scan_match_info` (`mine_msgs/msg/ScanMatchInfo`, 10 Hz body-frame `delta_pose`, `dt`, `hessian[36]`, `num_correspondences`, `residual_rms`)
- **Outputs from `mine_ekf`:**
  - `/a200_0000/tf` (`odom -> base_link`), `/a200_0000/platform/odom/filtered`, `/mine_ekf/calibration` (`[1/s_w, B_eff, b_g]`)
- **Evaluation / Training Only (never fed to EKF or Nav2):** `/ground_truth/odom` (50 Hz)

---

## Results Summary (Unseen World 2: `subt_test`, 200 m Loop)

### Offline 5-Method Ablation (`~/bags/w2_test_loop`, 442 s, 4,411 scans)

| Method | 2D ATE RMSE | Max XY Err | Final XY Err | Final Yaw Err |
| :--- | :---: | :---: | :---: | :---: |
| M1: Raw Wheel Odometry | 46.74 m | 86.37 m | 44.01 m | 117.16° |
| M2: Fixed-R EKF (No Calib) | 30.25 m | 69.30 m | 69.30 m | 119.93° |
| M3: Online Calib EKF (Fixed R) | 4.33 m | 7.28 m | 1.71 m | 0.85° |
| M4: Handcrafted-R EKF (Tuned) | 3.56 m | 5.92 m | 1.68 m | 0.42° |
| **M5: MiNet EKF (Ours)** | **0.65 m** | **1.14 m** | **0.91 m** | **0.61°** |

![Offline 5-Method Trajectories](results/plots/01_offline_ablation_trajectories.png)
![Offline Error vs Distance](results/plots/02_offline_error_vs_distance.png)
![Online Calibration & Adaptive Forward Uncertainty](results/plots/03_offline_calibration_minet.png)

### Closed-Loop Autonomous Nav2 (`CLEARPATH_EKF=0`, identical Nav2 config)

| Method | Poses Reached | Distance Driven | 2D ATE RMSE | Max XY Err | Final GT Position |
| :--- | :---: | :---: | :---: | :---: | :--- |
| M2: Fixed-R EKF (Baseline) | 2 / 40 (5%) | 45.3 m | 4.50 m | 9.32 m | `(15.7, -0.3) m` *(stuck outside)* |
| M4: Handcrafted-R EKF (Tuned) | 4 / 40 (10%) | 26.9 m | 1.71 m | 2.13 m | `(19.6, 3.8) m` *(stopped at entry)* |
| **M5: MiNet EKF (Ours)** | **34 / 40 (85%)** | **216.1 m** | **1.33 m** | **2.64 m** | **`(19.4, 7.4) m`** *(return leg)* |

![Closed-Loop Nav2 3-Method Comparison](results/plots/04_closed_loop_comparison.png)

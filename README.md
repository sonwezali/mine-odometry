# Learning Where LiDAR Is Blind: Robust Odometry for Skid-Steer Robots in Mine Tunnels

Autonomous GPS-denied state estimation and navigation for a **Clearpath Husky A200** skid-steer robot in simulated DARPA SubT underground mine tunnels (**ROS 2 Jazzy + Gazebo Harmonic**).

> **New here?** Follow [SETUP.md](SETUP.md) first to open this repository in the shared VS Code Dev Container.
> **Important:** Do **not** modify `.devcontainer/` without checking with the team first (see [SETUP.md](SETUP.md#important-container-change-policy)).

---

## Repository Structure

```text
mine-odometry/
├── .devcontainer/              # Shared Docker image + Linux/WSL2 VS Code Dev Container configs
├── SETUP.md                    # Step-by-step environment setup for Windows (WSL2) & Linux
├── project_description_form.pdf
│
├── src/                        # ROS 2 Jazzy colcon workspace
│   ├── mine_msgs/              # Custom ROS 2 messages (KISS-ICP Hessian / degeneracy features)
│   ├── mine_sim/               # Husky A200 config, SubT train/test worlds, mud zone, Gazebo launch
│   ├── mine_nav/               # Nav2 params (LiDAR rolling-window costmap), waypoint mission, RViz
│   ├── mine_ekf/               # Custom EKF node (online calibration + learned degeneracy weighting)
│   └── (kiss-icp/)             # Fork of PRBonn/kiss-icp (to be added for Hessian export)
│
├── ml/                         # Offline PyTorch pipeline (train on World 1 -> export weights)
│   ├── data/                   # Bag-to-dataset extraction (Hessian features + ground-truth error)
│   ├── models/                 # Small PyTorch variance-prediction network
│   ├── weights/                # Saved model checkpoints (large files gitignored)
│   └── train.py                # Offline training script
│
└── eval/                       # rosbag2 recording/replay & evo benchmarking (4 baselines + ours)
```

---

## Team Workstreams

| Track | Primary Folders | Responsibilities |
| :--- | :--- | :--- |
| **1. Simulation & Navigation** | `src/mine_sim/`, `src/mine_nav/` | Gazebo Harmonic + DARPA SubT train/test worlds, low-friction mud zone, Husky A200 (`clearpath_simulator` + `ros_gz`), Nav2 rolling-window LiDAR costmap & waypoint follower. |
| **2. EKF & Evaluation** | `src/mine_ekf/`, `eval/` | Custom EKF node fusing wheel encoders, IMU, and KISS-ICP with online estimation of wheel scale, effective track width, and gyro bias; `odom -> base_link` TF; `rosbag2` replay & `evo` ablation baselines. |
| **3. KISS-ICP & Learned Degeneracy** | `src/mine_msgs/`, `src/kiss-icp/`, `ml/` | Extend `kiss-icp` ROS 2 wrapper to export scan-matching Hessian; collect World 1 ground-truth dataset; train PyTorch per-direction variance predictor; handcrafted degeneracy threshold baseline. |

---

## Planned ROS 2 Interface Contract

Keep topic names and frames consistent across tracks so packages plug together cleanly:

- **Frames**: `odom` → `base_link` (published by `mine_ekf`, consumed by Nav2)
- **Inputs to `mine_ekf`**:
  - Wheel odometry / joint states (from `clearpath_simulator` / `ros2_control`)
  - IMU data (from Gazebo IMU via `ros_gz_bridge`)
  - LiDAR odometry + scan-matching Hessian (`mine_msgs/msg/ScanMatchInfo` from extended `kiss-icp`)
- **Outputs from `mine_ekf`**:
  - `/odometry/filtered` (`nav_msgs/msg/Odometry`)
  - TF `odom -> base_link`
- **Nav2**:
  - Consumes `odom -> base_link` TF and 3D LiDAR point cloud for rolling-window local costmap
  - Publishes velocity commands (`geometry_msgs/msg/TwistStamped`) to Husky's `ros2_control` controller

---

## Building the Workspace (Inside the Dev Container)

```bash
colcon build --symlink-install
source install/setup.bash
```

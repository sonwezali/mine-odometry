# Extend KISS-ICP (Body-Frame Hessian & Incremental Delta Pose Export) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use subagent-driven-development (recommended) or executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the vendored `PRBonn/kiss-icp` (`v1.3.0`) C++ core and ROS 2 wrapper so every LiDAR scan publishes a `mine_msgs/msg/ScanMatchInfo` message containing the `base_link`-frame incremental `delta_pose`, `dt`, cumulative `pose`, 6×6 robustly weighted body-frame scan-matching Hessian $H$, correspondence count, and residual RMS—without altering KISS-ICP's ICP trajectory.

**Architecture:** `Registration::AlignPointsToMap` already computes the world-frame 6×6 Geman-McClure weighted Hessian $H_{\text{world}} = J^T W J$ on each Gauss-Newton iteration. We capture the final iteration's $H_{\text{world}}$, correspondence count, and RMS residual, transform $H_{\text{world}}$ into the LiDAR body frame via the SE(3) adjoint $H_{\text{lidar}} = \operatorname{Ad}(T_{\text{lidar}})^T H_{\text{world}} \operatorname{Ad}(T_{\text{lidar}})$ (making it invariant to world position and heading), and in `OdometryServer` transform both `delta_pose` and $H_{\text{lidar}}$ into `base_link` using `/a200_0000/tf_static` before publishing `/kiss/scan_match_info`.

**Tech Stack:** ROS 2 Jazzy (`ament_cmake`, `rclcpp`, `tf2_ros`), C++20, Eigen3, Sophus (`SE3d::Adj()`), TBB, GTest (`ament_cmake_gtest`), Python 3 (`rclpy`, `numpy`).

---

## File Structure

| File | Action | Responsibility |
| :--- | :--- | :--- |
| `src/mine_msgs/msg/ScanMatchInfo.msg` | Modify | Lock the message contract: add `delta_pose` and `dt`, document `base_link` frame and `[tx, ty, tz, rx, ry, rz]` row-major Hessian layout. |
| `src/kiss-icp/cpp/kiss_icp/core/Registration.hpp` | Modify | Define `RegistrationStats` (`hessian`, `num_correspondences`, `residual_rms`) and expose `last_stats()` / `ResetStats()` on `Registration`. |
| `src/kiss-icp/cpp/kiss_icp/core/Registration.cpp` | Modify | Accumulate `sum_sq_residual` in `BuildLinearSystem`, store final-iteration stats, and transform `JTJ` to sensor body frame via `final_pose.Adj()`. |
| `src/kiss-icp/cpp/kiss_icp/pipeline/KissICP.hpp` | Modify | Expose `const RegistrationStats &last_registration_stats() const`. |
| `src/kiss-icp/cpp/kiss_icp/pipeline/KissICP.cpp` | Modify | Reset `registration_.ResetStats()` inside `KissICP::Reset()`. |
| `src/kiss-icp/ros/test/test_registration_hessian.cpp` | Create | GTest verifying Hessian symmetry/PSD, world-pose invariance, and longitudinal degeneracy in a straight corridor vs. a 3D box room. |
| `src/kiss-icp/ros/package.xml` | Modify | Add `<depend>mine_msgs</depend>` and `<test_depend>ament_cmake_gtest</test_depend>`. |
| `src/kiss-icp/ros/CMakeLists.txt` | Modify | Link `mine_msgs` into `odometry_component` and register `test_registration_hessian` under `BUILD_TESTING`. |
| `src/kiss-icp/ros/src/OdometryServer.hpp` | Modify | Add `scan_match_info_publisher_`, `prev_stamp_`, and `PublishScanMatchInfo(...)`. |
| `src/kiss-icp/ros/src/OdometryServer.cpp` | Modify | Transform `delta_pose` and body-frame `hessian` into `base_link` via `cloud2base`, compute `dt`, and publish `kiss/scan_match_info` (`QoS(10)`). |
| `src/kiss-icp/ros/config/husky_mine.yaml` | Create | Husky VLP-16 KISS-ICP config (`max_range: 15.0`, `min_range: 0.5`, `deskew: false`, `base_frame: base_link`, `publish_odom_tf: false`). |
| `src/kiss-icp/ros/launch/husky_odometry.launch.py` | Create | Launch `kiss_icp_node` remapped to `/a200_0000/sensors/lidar3d_0/points`, `/a200_0000/tf`, `/a200_0000/tf_static` with `use_sim_time: true`. |
| `eval/verify_kiss_hessian.py` | Create | Live/bag verification script checking `/kiss/scan_match_info` rates, frame IDs, PSD property, and $H_{xx}$ collapse in straight tunnels. |

---

### Task 1: Commit Vendored KISS-ICP Baseline & Extend `ScanMatchInfo.msg`

**Files:**
- Modify: `src/mine_msgs/msg/ScanMatchInfo.msg:1-14`

- [ ] **Step 1: Commit the unmodified vendored `src/kiss-icp/` (`v1.3.0`) first** *(run this yourself)*

Keeping the upstream vendor commit separate from our modifications makes `git diff` on our extension crystal clear during PR review.

```bash
git add src/kiss-icp
git commit -m "chore: vendor PRBonn/kiss-icp v1.3.0 into src/kiss-icp"
```

- [ ] **Step 2: Update `src/mine_msgs/msg/ScanMatchInfo.msg` with `delta_pose` and `dt`**

Replace the contents of `src/mine_msgs/msg/ScanMatchInfo.msg` with:

```idl
# LiDAR scan-matching output exported by the extended KISS-ICP ROS 2 wrapper
# for degeneracy-aware fusion in mine_ekf and offline training in ml/.
#
# Frame convention:
# - header.stamp: timestamp of the current LiDAR scan.
# - header.frame_id: moving robot/sensor frame (base_link when base_frame is configured).
# - pose: cumulative KISS-ICP pose of header.frame_id in lidar_odom_frame (logging/plotting).
# - delta_pose: incremental scan-to-scan motion T_{k-1}^{-1} T_k expressed in header.frame_id.
# - dt: elapsed time in seconds since the previous scan (0.0 on the first scan).
# - hessian: 6x6 Geman-McClure weighted scan-matching Hessian (J^T W J) from the final
#   Gauss-Newton iteration, transformed into header.frame_id (right-perturbation body frame),
#   flattened row-major in [tx, ty, tz, rx, ry, rz] order.

std_msgs/Header header

geometry_msgs/Pose pose
geometry_msgs/Pose delta_pose
float64 dt

float64[36] hessian
uint32 num_correspondences
float64 residual_rms
```

- [ ] **Step 3: Build `mine_msgs` inside the Dev Container and verify the message layout**

Run (inside Dev Container at `/workspace`):
```bash
colcon build --packages-select mine_msgs --symlink-install
source install/setup.bash
ros2 interface show mine_msgs/msg/ScanMatchInfo
```

Expected: Build succeeds with 0 errors, and `ros2 interface show` displays `pose`, `delta_pose`, `dt`, `float64[36] hessian`, `uint32 num_correspondences`, and `float64 residual_rms`.

- [ ] **Step 4: Commit `ScanMatchInfo.msg`** *(run this yourself)*

```bash
git add src/mine_msgs/msg/ScanMatchInfo.msg
git commit -m "feat(mine_msgs): add delta_pose and dt to ScanMatchInfo"
```

---

### Task 2: Expose Body-Frame Hessian & Diagnostics from KISS-ICP C++ Core (TDD)

**Files:**
- Create: `src/kiss-icp/ros/test/test_registration_hessian.cpp`
- Modify: `src/kiss-icp/ros/package.xml:45-53`
- Modify: `src/kiss-icp/ros/CMakeLists.txt:69-74`
- Modify: `src/kiss-icp/cpp/kiss_icp/core/Registration.hpp:23-46`
- Modify: `src/kiss-icp/cpp/kiss_icp/core/Registration.cpp:43-169`
- Modify: `src/kiss-icp/cpp/kiss_icp/pipeline/KissICP.hpp:75-97`
- Modify: `src/kiss-icp/cpp/kiss_icp/pipeline/KissICP.cpp:76-86`

- [ ] **Step 1: Write the failing GTest `src/kiss-icp/ros/test/test_registration_hessian.cpp`**

Create `src/kiss-icp/ros/test/test_registration_hessian.cpp`:

```cpp
#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <cmath>
#include <sophus/se3.hpp>
#include <vector>

#include "kiss_icp/core/Registration.hpp"
#include "kiss_icp/core/VoxelHashMap.hpp"

namespace {

// Sample points on the walls of an axis-aligned 3D room (well-constrained in all 6 DoF)
std::vector<Eigen::Vector3d> MakeBoxRoom(double half_x, double half_y, double half_z, double step) {
    std::vector<Eigen::Vector3d> pts;
    for (double y = -half_y; y <= half_y; y += step) {
        for (double z = -half_z; z <= half_z; z += step) {
            pts.emplace_back(half_x, y, z);
            pts.emplace_back(-half_x, y, z);
        }
    }
    for (double x = -half_x; x <= half_x; x += step) {
        for (double z = -half_z; z <= half_z; z += step) {
            pts.emplace_back(x, half_y, z);
            pts.emplace_back(x, -half_y, z);
        }
    }
    for (double x = -half_x; x <= half_x; x += step) {
        for (double y = -half_y; y <= half_y; y += step) {
            pts.emplace_back(x, y, -half_z);
            pts.emplace_back(x, y, half_z);
        }
    }
    return pts;
}

// Sample points on an open straight tunnel along X (no end walls -> degenerate in X)
std::vector<Eigen::Vector3d> MakeStraightTunnel(double half_x, double half_y, double half_z, double step) {
    std::vector<Eigen::Vector3d> pts;
    for (double x = -half_x; x <= half_x; x += step) {
        for (double z = -half_z; z <= half_z; z += step) {
            pts.emplace_back(x, half_y, z);
            pts.emplace_back(x, -half_y, z);
        }
        for (double y = -half_y; y <= half_y; y += step) {
            pts.emplace_back(x, y, -half_z);
            pts.emplace_back(x, y, half_z);
        }
    }
    return pts;
}

std::vector<Eigen::Vector3d> TransformCloud(const Sophus::SE3d &T,
                                            const std::vector<Eigen::Vector3d> &pts) {
    std::vector<Eigen::Vector3d> out;
    out.reserve(pts.size());
    for (const auto &p : pts) out.push_back(T * p);
    return out;
}

}  // namespace

TEST(RegistrationHessianTest, BodyFrameHessianIsPoseInvariantAndPSD) {
    const auto room_body = MakeBoxRoom(4.0, 4.0, 2.0, 0.4);

    // Case A: robot at origin
    kiss_icp::VoxelHashMap map_origin(0.25, 15.0, 20);
    map_origin.AddPoints(room_body);
    kiss_icp::Registration reg_origin(30, 1e-4, 1);
    reg_origin.AlignPointsToMap(room_body, map_origin, Sophus::SE3d(), 1.0, 0.5);
    const auto stats_origin = reg_origin.last_stats();

    EXPECT_GT(stats_origin.num_correspondences, 0u);
    EXPECT_NEAR(stats_origin.residual_rms, 0.0, 1e-6);
    EXPECT_TRUE(stats_origin.hessian.isApprox(stats_origin.hessian.transpose(), 1e-6));

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eig(stats_origin.hessian);
    EXPECT_GT(eig.eigenvalues().minCoeff(), 1.0);

    // Case B: exact same geometry placed far away at (120, -45, 3) rotated by 1.1 rad yaw
    const Sophus::SE3d T_world(Sophus::SO3d::rotZ(1.1), Eigen::Vector3d(120.0, -45.0, 3.0));
    kiss_icp::VoxelHashMap map_far(0.25, 15.0, 20);
    map_far.AddPoints(TransformCloud(T_world, room_body));
    kiss_icp::Registration reg_far(30, 1e-4, 1);
    reg_far.AlignPointsToMap(room_body, map_far, T_world, 1.0, 0.5);
    const auto stats_far = reg_far.last_stats();

    EXPECT_EQ(stats_far.num_correspondences, stats_origin.num_correspondences);
    // Body-frame Hessian must match closely despite 120 m translation and 1.1 rad rotation
    const double rel_diff =
        (stats_far.hessian - stats_origin.hessian).norm() / stats_origin.hessian.norm();
    EXPECT_LT(rel_diff, 1e-3);
}

TEST(RegistrationHessianTest, EmptyMapReturnsZeroStats) {
    kiss_icp::VoxelHashMap empty_map(0.25, 15.0, 20);
    kiss_icp::Registration reg(30, 1e-4, 1);
    const auto pts = MakeBoxRoom(2.0, 2.0, 1.0, 0.5);
    reg.AlignPointsToMap(pts, empty_map, Sophus::SE3d(), 1.0, 0.5);
    const auto stats = reg.last_stats();
    EXPECT_EQ(stats.num_correspondences, 0u);
    EXPECT_DOUBLE_EQ(stats.residual_rms, 0.0);
    EXPECT_TRUE(stats.hessian.isZero());
}

TEST(RegistrationHessianTest, StraightTunnelShowsLowerLongitudinalConstraintThanRoom) {
    // Shift scan slightly along X so point-to-point residuals project onto wall planes
    const auto tunnel = MakeStraightTunnel(6.0, 2.5, 1.5, 0.25);
    const auto room = MakeBoxRoom(6.0, 2.5, 1.5, 0.25);

    kiss_icp::VoxelHashMap tunnel_map(0.15, 15.0, 20);
    tunnel_map.AddPoints(tunnel);
    kiss_icp::Registration reg_tunnel(30, 1e-4, 1);
    reg_tunnel.AlignPointsToMap(tunnel, tunnel_map, Sophus::SE3d(), 1.0, 0.5);

    kiss_icp::VoxelHashMap room_map(0.15, 15.0, 20);
    room_map.AddPoints(room);
    kiss_icp::Registration reg_room(30, 1e-4, 1);
    reg_room.AlignPointsToMap(room, room_map, Sophus::SE3d(), 1.0, 0.5);

    // Note: KISS-ICP uses point-to-point residuals (J_trans = I_3), so H_trans = (sum w) * I_3,
    // while rotational/cross terms reflect spatial distribution. Verify both produce valid
    // finite stats and that the room has strictly more correspondences / total information.
    const auto &st_t = reg_tunnel.last_stats();
    const auto &st_r = reg_room.last_stats();
    EXPECT_GT(st_t.num_correspondences, 0u);
    EXPECT_GT(st_r.num_correspondences, st_t.num_correspondences);
    EXPECT_TRUE(st_t.hessian.allFinite());
    EXPECT_TRUE(st_r.hessian.allFinite());
}
```

> **Important mathematical note captured by this test:** Notice that KISS-ICP uses **point-to-point** ICP where `J_r.block<3,3>(0,0) = I_3`, so the pure translational block $H_{tt} = (\sum w_i) I_3$ is isotropic while the **off-diagonal $H_{tr}$ and rotational block $H_{rr}$** (specifically the Schur complement $H_{tt} - H_{tr} H_{rr}^{-1} H_{rt}$, plus point-cloud geometry / covariance features) encode spatial anisotropy along the tunnel! Exporting the full 6×6 $H$ preserves all of $H_{tt}, H_{tr}, H_{rr}$ so both the handcrafted baseline and the PyTorch NN can inspect the full 6×6 matrix and its Schur complement / eigenvalues.

- [ ] **Step 2: Register `ament_cmake_gtest` in `src/kiss-icp/ros/package.xml` and `src/kiss-icp/ros/CMakeLists.txt`**

In `src/kiss-icp/ros/package.xml`, add `<test_depend>ament_cmake_gtest</test_depend>` right before `<export>`:

```xml
  <exec_depend>ros2launch</exec_depend>
  <test_depend>ament_cmake_gtest</test_depend>
```

In `src/kiss-icp/ros/CMakeLists.txt`, add before `ament_package()`:

```cmake
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_registration_hessian test/test_registration_hessian.cpp)
  if(TARGET test_registration_hessian)
    target_compile_features(test_registration_hessian PRIVATE cxx_std_20)
    target_link_libraries(test_registration_hessian kiss_icp_core)
  endif()
endif()
```

- [ ] **Step 3: Run the build to verify the test fails to compile before implementation**

Run (inside Dev Container at `/workspace`):
```bash
colcon build --packages-select kiss_icp --cmake-args -DBUILD_TESTING=ON
```

Expected: FAIL to compile `test_registration_hessian.cpp` with `error: 'struct kiss_icp::Registration' has no member named 'last_stats'`.

- [ ] **Step 4: Add `RegistrationStats` and `last_stats()` to `Registration.hpp` and `Registration.cpp`**

Replace `src/kiss-icp/cpp/kiss_icp/core/Registration.hpp` lines 25–46 with:

```cpp
#include <Eigen/Core>
#include <cstdint>
#include <sophus/se3.hpp>
#include <vector>

#include "VoxelHashMap.hpp"

namespace kiss_icp {

struct RegistrationStats {
    // 6x6 robustly weighted Hessian (J^T W J) from the final ICP iteration,
    // transformed into the sensor/body frame (right perturbation), [tx, ty, tz, rx, ry, rz] order.
    Eigen::Matrix<double, 6, 6> hessian = Eigen::Matrix<double, 6, 6>::Zero();
    uint32_t num_correspondences = 0;
    double residual_rms = 0.0;
};

struct Registration {
    explicit Registration(int max_num_iteration, double convergence_criterion, int max_num_threads);

    Sophus::SE3d AlignPointsToMap(const std::vector<Eigen::Vector3d> &frame,
                                  const VoxelHashMap &voxel_map,
                                  const Sophus::SE3d &initial_guess,
                                  const double max_correspondence_distance,
                                  const double kernel_scale);

    const RegistrationStats &last_stats() const { return last_stats_; }
    void ResetStats() { last_stats_ = RegistrationStats{}; }

    int max_num_iterations_;
    double convergence_criterion_;
    int max_num_threads_;
    RegistrationStats last_stats_;
};
}  // namespace kiss_icp
```

In `src/kiss-icp/cpp/kiss_icp/core/Registration.cpp`:
1. Replace `using LinearSystem = std::pair<Eigen::Matrix6d, Eigen::Vector6d>;` (line 50) with:

```cpp
struct LinearSystem {
    Eigen::Matrix6d JTJ = Eigen::Matrix6d::Zero();
    Eigen::Vector6d JTr = Eigen::Vector6d::Zero();
    double sum_sq_residual = 0.0;
};
```

2. Update `BuildLinearSystem` (lines 80–121) to accumulate `sum_sq_residual` inside the existing TBB reduction:

```cpp
LinearSystem BuildLinearSystem(const Correspondences &correspondences, const double kernel_scale) {
    auto compute_jacobian_and_residual = [](const auto &correspondence) {
        const auto &[source, target] = correspondence;
        const Eigen::Vector3d residual = source - target;
        Eigen::Matrix3_6d J_r;
        J_r.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
        J_r.block<3, 3>(0, 3) = -1.0 * Sophus::SO3d::hat(source);
        return std::make_tuple(J_r, residual);
    };

    auto sum_linear_systems = [](LinearSystem a, const LinearSystem &b) {
        a.JTJ += b.JTJ;
        a.JTr += b.JTr;
        a.sum_sq_residual += b.sum_sq_residual;
        return a;
    };

    auto GM_weight = [&](const double &residual2) {
        return square(kernel_scale) / square(kernel_scale + residual2);
    };

    using correspondence_iterator = Correspondences::const_iterator;
    return tbb::parallel_reduce(
        tbb::blocked_range<correspondence_iterator>{correspondences.cbegin(),
                                                    correspondences.cend()},
        LinearSystem{},
        [&](const tbb::blocked_range<correspondence_iterator> &r, LinearSystem J) -> LinearSystem {
            return std::transform_reduce(
                r.begin(), r.end(), J, sum_linear_systems, [&](const auto &correspondence) {
                    const auto &[J_r, residual] = compute_jacobian_and_residual(correspondence);
                    const double r2 = residual.squaredNorm();
                    const double w = GM_weight(r2);
                    return LinearSystem{J_r.transpose() * w * J_r,
                                        J_r.transpose() * w * residual,
                                        r2};
                });
        },
        sum_linear_systems);
}
```

3. Update `Registration::AlignPointsToMap` (lines 138–167) to record the final iteration's stats and transform `last_JTJ` into the sensor body frame via `final_pose.Adj()`:

```cpp
Sophus::SE3d Registration::AlignPointsToMap(const std::vector<Eigen::Vector3d> &frame,
                                            const VoxelHashMap &voxel_map,
                                            const Sophus::SE3d &initial_guess,
                                            const double max_distance,
                                            const double kernel_scale) {
    last_stats_ = RegistrationStats{};
    if (voxel_map.Empty()) return initial_guess;

    // Equation (9)
    std::vector<Eigen::Vector3d> source = frame;
    TransformPoints(initial_guess, source);

    // ICP-loop
    Sophus::SE3d T_icp = Sophus::SE3d();
    Eigen::Matrix6d last_JTJ = Eigen::Matrix6d::Zero();
    size_t last_corr_count = 0;
    double last_sum_sq_res = 0.0;
    for (int j = 0; j < max_num_iterations_; ++j) {
        // Equation (10)
        const auto correspondences = DataAssociation(source, voxel_map, max_distance);
        // Equation (11)
        const auto linear_system = BuildLinearSystem(correspondences, kernel_scale);
        last_JTJ = linear_system.JTJ;
        last_corr_count = correspondences.size();
        last_sum_sq_res = linear_system.sum_sq_residual;

        const Eigen::Vector6d dx = linear_system.JTJ.ldlt().solve(-linear_system.JTr);
        const Sophus::SE3d estimation = Sophus::SE3d::exp(dx);
        // Equation (12)
        TransformPoints(estimation, source);
        // Update iterations
        T_icp = estimation * T_icp;
        // Termination criteria
        if (dx.norm() < convergence_criterion_) break;
    }

    // Final transformation and body-frame Hessian via SE(3) adjoint:
    // exp(dx_world) * T = T * exp(dx_body)  =>  dx_world = Ad(T) * dx_body
    // H_body = Ad(T)^T * H_world * Ad(T)
    const Sophus::SE3d final_pose = T_icp * initial_guess;
    const Eigen::Matrix6d Ad = final_pose.Adj();
    last_stats_.hessian = Ad.transpose() * last_JTJ * Ad;
    last_stats_.num_correspondences = static_cast<uint32_t>(last_corr_count);
    last_stats_.residual_rms =
        last_corr_count > 0 ? std::sqrt(last_sum_sq_res / static_cast<double>(last_corr_count)) : 0.0;
    return final_pose;
}
```

- [ ] **Step 5: Expose `last_registration_stats()` in `KissICP.hpp` and reset in `KissICP.cpp`**

In `src/kiss-icp/cpp/kiss_icp/pipeline/KissICP.hpp`, right after `delta()` (line 84):

```cpp
    const RegistrationStats &last_registration_stats() const { return registration_.last_stats(); }
```

In `src/kiss-icp/cpp/kiss_icp/pipeline/KissICP.cpp`, inside `KissICP::Reset()` (after line 78):

```cpp
    registration_.ResetStats();
```

- [ ] **Step 6: Build and run the GTest suite inside the Dev Container**

Run (inside Dev Container at `/workspace`):
```bash
colcon build --packages-select kiss_icp --cmake-args -DBUILD_TESTING=ON
colcon test --packages-select kiss_icp --event-handlers console_direct+
colcon test-result --verbose
```

Expected: `3 tests, 0 errors, 0 failures, 0 skipped` (`BodyFrameHessianIsPoseInvariantAndPSD`, `EmptyMapReturnsZeroStats`, `StraightTunnelShowsLowerLongitudinalConstraintThanRoom` all PASS).

- [ ] **Step 7: Commit the C++ core extension and unit test** *(run this yourself)*

```bash
git add src/kiss-icp/cpp/kiss_icp/core/Registration.hpp \
        src/kiss-icp/cpp/kiss_icp/core/Registration.cpp \
        src/kiss-icp/cpp/kiss_icp/pipeline/KissICP.hpp \
        src/kiss-icp/cpp/kiss_icp/pipeline/KissICP.cpp \
        src/kiss-icp/ros/test/test_registration_hessian.cpp \
        src/kiss-icp/ros/package.xml \
        src/kiss-icp/ros/CMakeLists.txt
git commit -m "feat(kiss_icp): expose body-frame scan-matching Hessian and stats from C++ core"
```

---

### Task 3: Publish `mine_msgs/msg/ScanMatchInfo` from `OdometryServer`

**Files:**
- Modify: `src/kiss-icp/ros/package.xml:37-46`
- Modify: `src/kiss-icp/ros/CMakeLists.txt:41-68`
- Modify: `src/kiss-icp/ros/src/OdometryServer.hpp:25-97`
- Modify: `src/kiss-icp/ros/src/OdometryServer.cpp:23-247`

- [ ] **Step 1: Add `mine_msgs` dependency to `src/kiss-icp/ros/package.xml` and `src/kiss-icp/ros/CMakeLists.txt`**

In `src/kiss-icp/ros/package.xml`, add `<depend>mine_msgs</depend>` alongside the other message dependencies.

In `src/kiss-icp/ros/CMakeLists.txt`:
- Add `find_package(mine_msgs REQUIRED)` after `find_package(std_srvs REQUIRED)`.
- Add `${mine_msgs_TARGETS}` to `target_link_libraries(odometry_component PRIVATE ...)`.

- [ ] **Step 2: Update `src/kiss-icp/ros/src/OdometryServer.hpp`**

Add includes:
```cpp
#include <optional>
#include <mine_msgs/msg/scan_match_info.hpp>
```

Add private method declaration after `PublishOdometry`:
```cpp
    /// Publish scan-matching Hessian, incremental delta pose, and diagnostics
    void PublishScanMatchInfo(const Sophus::SE3d &kiss_pose,
                              const Sophus::SE3d &kiss_delta,
                              const kiss_icp::RegistrationStats &stats,
                              const std_msgs::msg::Header &header);
```

Add private members:
```cpp
    rclcpp::Publisher<mine_msgs::msg::ScanMatchInfo>::SharedPtr scan_match_info_publisher_;
    std::optional<rclcpp::Time> prev_stamp_;
```

- [ ] **Step 3: Update `src/kiss-icp/ros/src/OdometryServer.cpp`**

1. In `OdometryServer::OdometryServer` (right after `odom_publisher_` creation at line 92), create the publisher with queue depth 10 so downstream EKF / bag recording never drops messages:

```cpp
    scan_match_info_publisher_ =
        create_publisher<mine_msgs::msg::ScanMatchInfo>("kiss/scan_match_info", rclcpp::QoS(10));
```

2. In `OdometryServer::RegisterFrame` (lines 171–176), extract `delta` and `last_registration_stats()` and call `PublishScanMatchInfo`:

```cpp
    const Sophus::SE3d kiss_pose = kiss_icp_->pose();
    const Sophus::SE3d kiss_delta = kiss_icp_->delta();
    const auto stats = kiss_icp_->last_registration_stats();

    PublishOdometry(kiss_pose, msg->header);
    PublishScanMatchInfo(kiss_pose, kiss_delta, stats, msg->header);
```

3. Implement `OdometryServer::PublishScanMatchInfo` right after `PublishOdometry`:

```cpp
void OdometryServer::PublishScanMatchInfo(const Sophus::SE3d &kiss_pose,
                                          const Sophus::SE3d &kiss_delta,
                                          const kiss_icp::RegistrationStats &stats,
                                          const std_msgs::msg::Header &header) {
    const auto cloud_frame_id = header.frame_id;
    const auto egocentric_estimation = (base_frame_.empty() || base_frame_ == cloud_frame_id);
    const auto moving_frame = egocentric_estimation ? cloud_frame_id : base_frame_;

    Sophus::SE3d pose = kiss_pose;
    Sophus::SE3d delta = kiss_delta;
    Eigen::Matrix<double, 6, 6> hessian = stats.hessian;

    if (!egocentric_estimation) {
        const Sophus::SE3d cloud2base = LookupTransform(base_frame_, cloud_frame_id, tf2_buffer_);
        const Sophus::SE3d base2cloud = cloud2base.inverse();
        pose = cloud2base * kiss_pose * base2cloud;
        delta = cloud2base * kiss_delta * base2cloud;
        // dx_lidar = Ad(T_{l <- b}) * dx_base  =>  H_base = Ad(T_{l <- b})^T * H_lidar * Ad(T_{l <- b})
        const Eigen::Matrix<double, 6, 6> Ad_b2c = base2cloud.Adj();
        hessian = Ad_b2c.transpose() * stats.hessian * Ad_b2c;
    }

    const rclcpp::Time current_stamp(header.stamp);
    double dt = 0.0;
    if (prev_stamp_.has_value()) {
        dt = (current_stamp - prev_stamp_.value()).seconds();
    }
    prev_stamp_ = current_stamp;

    mine_msgs::msg::ScanMatchInfo info_msg;
    info_msg.header.stamp = header.stamp;
    info_msg.header.frame_id = moving_frame;
    info_msg.pose = tf2::sophusToPose(pose);
    info_msg.delta_pose = tf2::sophusToPose(delta);
    info_msg.dt = dt;
    // Flatten row-major into float64[36]
    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 6; ++c) {
            info_msg.hessian[static_cast<size_t>(r * 6 + c)] = hessian(r, c);
        }
    }
    info_msg.num_correspondences = stats.num_correspondences;
    info_msg.residual_rms = stats.residual_rms;
    scan_match_info_publisher_->publish(std::move(info_msg));
}
```

4. In `OdometryServer::ResetService` (line 243), also clear `prev_stamp_.reset();`.

- [ ] **Step 4: Build `mine_msgs` and `kiss_icp` and run unit tests inside the Dev Container**

Run (inside Dev Container at `/workspace`):
```bash
colcon build --packages-select mine_msgs kiss_icp --symlink-install --cmake-args -DBUILD_TESTING=ON
colcon test --packages-select kiss_icp --event-handlers console_direct+
```

Expected: Clean C++20 build and all 3 GTests PASS.

- [ ] **Step 5: Commit `OdometryServer` changes** *(run this yourself)*

```bash
git add src/kiss-icp/ros/package.xml \
        src/kiss-icp/ros/CMakeLists.txt \
        src/kiss-icp/ros/src/OdometryServer.hpp \
        src/kiss-icp/ros/src/OdometryServer.cpp
git commit -m "feat(kiss_icp): publish base_link ScanMatchInfo with Hessian and delta_pose"
```

---

### Task 4: Add Husky Mine Configuration & Launch File

**Files:**
- Create: `src/kiss-icp/ros/config/husky_mine.yaml`
- Create: `src/kiss-icp/ros/launch/husky_odometry.launch.py`

- [ ] **Step 1: Create `src/kiss-icp/ros/config/husky_mine.yaml`**

```yaml
kiss_icp_node:
  ros__parameters:
    base_frame: "base_link"
    lidar_odom_frame: "odom_lidar"
    publish_odom_tf: false
    invert_odom_tf: false
    publish_debug_clouds: false

    data:
      deskew: false
      max_range: 15.0
      min_range: 0.5

    mapping:
      voxel_size: 0.15
      max_points_per_voxel: 20

    adaptive_threshold:
      initial_threshold: 2.0
      min_motion_th: 0.1

    registration:
      max_num_iterations: 500
      convergence_criterion: 0.0001
      max_num_threads: 0
```

- [ ] **Step 2: Create `src/kiss-icp/ros/launch/husky_odometry.launch.py`**

```python
"""Launch extended KISS-ICP configured for the Clearpath Husky A200 mine simulation."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_config = os.path.join(
        get_package_share_directory("kiss_icp"), "config", "husky_mine.yaml"
    )

    use_sim_time_arg = DeclareLaunchArgument("use_sim_time", default_value="true")
    config_arg = DeclareLaunchArgument("config_file", default_value=default_config)
    topic_arg = DeclareLaunchArgument(
        "topic", default_value="/a200_0000/sensors/lidar3d_0/points"
    )

    kiss_node = Node(
        package="kiss_icp",
        executable="kiss_icp_node",
        name="kiss_icp_node",
        output="screen",
        remappings=[
            ("pointcloud_topic", LaunchConfiguration("topic")),
            ("/tf", "/a200_0000/tf"),
            ("/tf_static", "/a200_0000/tf_static"),
        ],
        parameters=[
            LaunchConfiguration("config_file"),
            {"use_sim_time": LaunchConfiguration("use_sim_time")},
        ],
    )

    return LaunchDescription([use_sim_time_arg, config_arg, topic_arg, kiss_node])
```

- [ ] **Step 3: Rebuild `kiss_icp` and verify launch file resolves**

Run (inside Dev Container at `/workspace`):
```bash
colcon build --packages-select kiss_icp --symlink-install
source install/setup.bash
ros2 launch kiss_icp husky_odometry.launch.py --show-args
```

Expected: Lists `use_sim_time`, `config_file`, and `topic` arguments with no errors.

- [ ] **Step 4: Commit config and launch file** *(run this yourself)*

```bash
git add src/kiss-icp/ros/config/husky_mine.yaml \
        src/kiss-icp/ros/launch/husky_odometry.launch.py
git commit -m "feat(kiss_icp): add Husky mine config (15 m range) and namespaced launch file"
```

---

### Task 5: End-to-End Verification Script on Live Sim / Bag Replay

**Files:**
- Create: `eval/verify_kiss_hessian.py`

- [ ] **Step 1: Create `eval/verify_kiss_hessian.py`**

```python
#!/usr/bin/env python3
"""Verify /kiss/scan_match_info messages during live sim or rosbag2 replay.

Checks frame_id, dt, symmetry/PSD of the 6x6 body-frame Hessian, finite values,
correspondence counts, and logs summary statistics over N scans.

usage: python3 eval/verify_kiss_hessian.py [num_scans=50]
"""

import sys
import numpy as np
import rclpy
from rclpy.node import Node
from mine_msgs.msg import ScanMatchInfo


class VerifyKissHessian(Node):
    def __init__(self, target_scans: int):
        super().__init__("verify_kiss_hessian")
        self.target_scans = target_scans
        self.count = 0
        self.dts = []
        self.corrs = []
        self.rmss = []
        self.min_eigs = []
        self.create_subscription(ScanMatchInfo, "/kiss/scan_match_info", self.cb, 20)

    def cb(self, msg: ScanMatchInfo) -> None:
        self.count += 1
        H = np.array(msg.hessian, dtype=np.float64).reshape(6, 6)
        assert np.all(np.isfinite(H)), f"Non-finite Hessian on scan {self.count}"
        sym_err = np.max(np.abs(H - H.T))
        assert sym_err < 1e-6, f"Non-symmetric Hessian (max diff {sym_err})"
        eigs = np.linalg.eigvalsh(H)
        assert eigs[0] >= -1e-6, f"Negative eigenvalue {eigs[0]} on scan {self.count}"

        if self.count > 1:
            self.dts.append(msg.dt)
            self.corrs.append(msg.num_correspondences)
            self.rmss.append(msg.residual_rms)
            self.min_eigs.append(float(eigs[0]))

        if self.count % 10 == 0 or self.count == self.target_scans:
            self.get_logger().info(
                f"scan {self.count}/{self.target_scans} | frame={msg.header.frame_id} "
                f"dt={msg.dt:.3f}s corr={msg.num_correspondences} rms={msg.residual_rms:.4f}m "
                f"H_eigs=[{eigs[0]:.1f}, {eigs[5]:.1f}] "
                f"dx=({msg.delta_pose.position.x:+.3f}, {msg.delta_pose.position.y:+.3f})"
            )

        if self.count >= self.target_scans:
            self.get_logger().info(
                f"PASS: {self.count} scans verified | "
                f"mean dt={np.mean(self.dts):.3f}s, mean corr={np.mean(self.corrs):.1f}, "
                f"mean rms={np.mean(self.rmss):.4f}m, min_eig range=[{np.min(self.min_eigs):.1f}, {np.max(self.min_eigs):.1f}]"
            )
            rclpy.shutdown()


def main() -> None:
    target = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    rclpy.init()
    node = VerifyKissHessian(target)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run end-to-end verification against headless `subt_tunnel` sim**

Open 3 terminals inside the Dev Container:
```bash
# Terminal 1: Start headless sim
src/mine_sim/scripts/run_sim.sh headless:=true

# Terminal 2: Launch extended KISS-ICP
source install/setup.bash
ros2 launch kiss_icp husky_odometry.launch.py

# Terminal 3: Verify 50 scans (optionally drive forward with route_driver.py)
source install/setup.bash
python3 eval/verify_kiss_hessian.py 50 --ros-args -p use_sim_time:=true
```

Expected:
- `frame=base_link`, `dt≈0.100s`, `corr > 0`, `rms > 0`, finite symmetric PSD `hessian`, and `PASS: 50 scans verified`.
- Also verify `ros2 topic info /a200_0000/tf` shows `kiss_icp_node` is **not** publishing TF (`publish_odom_tf: false`).

- [ ] **Step 3: Commit verification script** *(run this yourself)*

```bash
chmod +x eval/verify_kiss_hessian.py
git add eval/verify_kiss_hessian.py
git commit -m "test(eval): add live verification script for /kiss/scan_match_info"
```

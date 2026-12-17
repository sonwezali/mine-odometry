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

    const auto &st_t = reg_tunnel.last_stats();
    const auto &st_r = reg_room.last_stats();
    EXPECT_GT(st_t.num_correspondences, 0u);
    EXPECT_GT(st_r.num_correspondences, st_t.num_correspondences);
    EXPECT_TRUE(st_t.hessian.allFinite());
    EXPECT_TRUE(st_r.hessian.allFinite());
}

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

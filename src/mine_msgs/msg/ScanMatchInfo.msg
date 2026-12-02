# LiDAR scan-matching output exported by the extended KISS-ICP ROS 2 wrapper
# for degeneracy-aware fusion in mine_ekf.

std_msgs/Header header

# Incremental or odometry pose estimate from KISS-ICP
geometry_msgs/Pose pose

# 6x6 scan-matching Hessian (J^T J) flattened in row-major order
float64[36] hessian

# Additional scan-geometry diagnostics
uint32 num_correspondences
float64 residual_rms

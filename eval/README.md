# Evaluation & Benchmarking (`eval/`)

Scripts for recording simulation runs (`rosbag2`), replaying them offline through the 4 comparison baselines + our full estimator, and computing trajectory metrics with `evo`:

1. Raw wheel odometry
2. Fixed-parameter EKF
3. EKF with online calibration
4. EKF with handcrafted degeneracy threshold
5. **Ours**: EKF with online calibration + learned directional degeneracy weighting

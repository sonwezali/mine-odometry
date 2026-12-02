# Offline PyTorch Degeneracy-Variance Training (`ml/`)

This directory holds the offline machine learning pipeline (trained on **World 1**, evaluated on the unseen **World 2**):

- `data/` — Scripts to extract `(scan-geometry Hessian features, ground-truth LiDAR odometry error)` pairs from recorded `rosbag2` runs.
- `models/` — PyTorch neural network architecture predicting per-direction LiDAR error variance.
- `train.py` — Training entrypoint.
- `weights/` — Saved checkpoints (ignored by `.gitignore` to keep the repo lightweight).

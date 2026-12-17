# Offline Learned Degeneracy Pipeline (`ml/`)

Trains **`MiNet`**—a small 2-hidden-layer PyTorch MLP (~5,500 parameters, `<0.1 ms` CPU inference)—on **World 1 (`subt_tunnel`) ONLY** to predict calibrated per-direction LiDAR scan-matching variances $[\sigma_x^2, \sigma_y^2, \sigma_\psi^2]$ in `base_link` from `mine_msgs/msg/ScanMatchInfo`.

> **Strict Train/Test Rule:** Never collect bags from `subt_test` (World 2) with these scripts. World 2 remains completely unseen until final evaluation.

---

## Files

| File | Responsibility |
| :--- | :--- |
| `ml/features.py` | Shared 18-dim pure-NumPy feature extractor (`extract_features`) and `FeatureScaler` (used identically in training and live `mine_ekf` inference). |
| `ml/models/minet.py` | `MiNet` (`silu`/`relu`), `gaussian_nll_loss`, `DegeneracyPredictor` (CPU checkpoint loader), and `HandcraftedDegeneracyModel` (Method 4 eigenvalue-threshold baseline). |
| `ml/data/collect_train_bags.sh` | Automated headless World 1 (`subt_tunnel`) bag recorder (`setsid` cleanup + controller-activation check + atomic `.partial` bags). |
| `ml/data/extract_dataset.py` | Reads MCAP bags via `rosbag2_py` (`StorageFilter`), aligns 50 Hz `/ground_truth/odom` to 10 Hz `/kiss/scan_match_info`, and writes `ml/data/world1_dataset.npz`. |
| `ml/train.py` | Bag-level train/val split, fits `FeatureScaler` on train only, trains `MiNet` with AdamW + Gaussian NLL + early stopping, saves `.pt` checkpoint, and reports calibration metrics. |
| `ml/tests/test_ml_pipeline.py` | Unit tests (`20` tests covering features, scaler, `MiNet`, NLL, predictor, handcrafted baseline, alignment, and synthetic training). |

---

## Quick Start (Inside Dev Container)

```bash
source /opt/ros/jazzy/setup.bash
source /workspace/install/setup.bash

# 1. Collect 5 World 1 (subt_tunnel) bags (~8-10 min headless, skips existing bags)
ml/data/collect_train_bags.sh ~/bags/train

# 2. Extract 18-dim features + body-frame ground-truth scan-to-scan errors
python3 ml/data/extract_dataset.py --bags-dir ~/bags/train --out ml/data/world1_dataset.npz

# 3. Train & compare MiNet (silu vs relu) on held-out World 1 bag w1_side_fast
python3 ml/train.py --dataset ml/data/world1_dataset.npz --val-bags w1_side_fast --activation silu --out ml/weights/minet_silu.pt
python3 ml/train.py --dataset ml/data/world1_dataset.npz --val-bags w1_side_fast --activation relu --out ml/weights/minet_relu.pt

# 4. Run unit tests
PYTHONPATH="/workspace:${PYTHONPATH:-}" python3 -m pytest ml/tests/test_ml_pipeline.py -v
```

---

## World 1 Validation Results (`w1_side_fast` held out: 3,220 train / 949 val scans)

Collected across 5 World 1 bags (`4,169` scans total: `w1_main_slow`, `w1_main_fast`, `w1_side_slow`, `w1_side_fast`, `w1_square`):

| Model | Val NLL (lower is better) | Spearman($\sigma_x, |e_x|$) | 1$\sigma$ Coverage (ideal ~68%) | 2$\sigma$ Coverage (ideal ~95%) |
| :--- | :---: | :---: | :---: | :---: |
| Constant-variance baseline | `-5.7951` | `0.0000` | — | — |
| `MiNet` (`silu`) | `-6.0874` | `+0.8273` | `72.0%` | `96.4%` |
| **`MiNet` (`relu`)** | **`-6.0986`** | **`+0.8368`** | `73.6%` | `97.2%` |

---

## Using `MiNet` Inside `mine_ekf`

Both the learned model and the handcrafted baseline share the exact same interface:

```python
from ml.models import DegeneracyPredictor, HandcraftedDegeneracyModel

# Learned MiNet (Method 5)
predictor = DegeneracyPredictor.from_checkpoint("ml/weights/minet.pt")
var_x, var_y, var_yaw = predictor.predict_variance(
    msg.hessian, msg.num_correspondences, msg.residual_rms, msg.dt
)

# Handcrafted eigenvalue threshold (Method 4)
baseline = HandcraftedDegeneracyModel(min_eig_threshold=2200.0)
var_x, var_y, var_yaw = baseline.predict_variance(
    msg.hessian, msg.num_correspondences, msg.residual_rms, msg.dt
)
```

# Offline Learned Degeneracy Pipeline (`ml/`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use subagent-driven-development (recommended) or executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the World 1 (`subt_tunnel`) offline data collection, feature extraction, PyTorch `VarianceNet` training (with `silu` vs. `relu` comparison), and calibration evaluation pipeline under `ml/`, producing frozen model weights and a clean inference interface (`DegeneracyPredictor` + `HandcraftedDegeneracyModel`) ready for `mine_ekf`.

**Architecture:** Every 10 Hz `mine_msgs/msg/ScanMatchInfo` message exported by our extended `kiss_icp` node is mapped by a shared pure-NumPy extractor (`ml/features.py`) into an 18-dimensional, pose-invariant geometric feature vector (log-eigenvalues of $H$ and its Schur complement, $H_{rr}$ diagonal & anisotropy ratios, condition ratio, correspondence count, RMS, and `dt`). A small 2-hidden-layer MLP (`VarianceNet`, ~5.5k parameters) trained on World 1 bags using **Gaussian Negative Log-Likelihood (NLL)** loss predicts calibrated, clamped log-variances $[\log \sigma_x^2, \log \sigma_y^2, \log \sigma_\psi^2]$ for the body-frame scan-to-scan motion $[\Delta x, \Delta y, \Delta \psi]$. Train/validation splitting is strictly **bag-level** (never random frames) to prevent temporal leakage, and World 2 (`subt_test`) is never touched during training or tuning.

**Tech Stack:** Python 3.12, PyTorch, NumPy, SciPy, ROS 2 Jazzy (`rosbag2_py`, `rclpy.serialization`, `mine_msgs`), `pytest`.

---

## File Structure

| File | Action | Responsibility |
| :--- | :--- | :--- |
| `ml/features.py` | Create | Pure-NumPy 18-dim feature extractor `extract_features(hessian, num_corr, rms, dt)` and `FeatureScaler` (shared identically by training and live `mine_ekf` inference). |
| `ml/models/variance_net.py` | Create | `VarianceNet` MLP (`activation="silu"` or `"relu"`), `gaussian_nll_loss`, `DegeneracyPredictor` (checkpoint load + `<0.1 ms` CPU inference), and `HandcraftedDegeneracyModel` (eigenvalue threshold baseline with identical API). |
| `ml/models/__init__.py` | Modify | Re-export `VarianceNet`, `gaussian_nll_loss`, `DegeneracyPredictor`, `HandcraftedDegeneracyModel`. |
| `ml/data/collect_train_bags.sh` | Create | Automated headless World 1 (`subt_tunnel`) bag recorder running `run_sim.sh`, `husky_odometry.launch.py`, and `route_driver.py` across varied routes, directions, and speeds. |
| `ml/data/extract_dataset.py` | Create | Reads MCAP bags via `rosbag2_py`, interpolates 50 Hz `/ground_truth/odom` to 10 Hz `/kiss/scan_match_info` stamps, computes body-frame errors $(e_x, e_y, e_\psi)$ and 18-dim features, saves `world1_dataset.npz` with `bag_names`/`bag_ids`. |
| `ml/train.py` | Create | Bag-level train/val split, fits `FeatureScaler` on train only, trains `VarianceNet` with AdamW + Gaussian NLL + early stopping, supports `--activation silu|relu`, saves checkpoint to `ml/weights/`, and prints calibration diagnostics. |
| `ml/tests/test_ml_pipeline.py` | Create | `pytest` unit tests covering `extract_features`, `FeatureScaler`, `VarianceNet`, `gaussian_nll_loss`, `DegeneracyPredictor`, `HandcraftedDegeneracyModel`, error-alignment math, and a synthetic training smoke test. |
| `ml/README.md` | Modify | Document exact commands for collecting World 1 bags, extracting `world1_dataset.npz`, training/comparing `silu` vs. `relu`, and running `pytest`. |

---

### Task 1: Shared Feature Extractor & Scaler (`ml/features.py`)

**Files:**
- Create: `ml/features.py`
- Create: `ml/tests/test_ml_pipeline.py`

- [ ] **Step 1: Write failing unit tests for `extract_features` and `FeatureScaler`**

Create `ml/tests/test_ml_pipeline.py`:

```python
"""Unit tests for the ml/ learned degeneracy pipeline."""

import numpy as np
import pytest

from ml.features import FEATURE_DIM, FeatureScaler, extract_features


def _make_sample_hessian(scale_x: float = 100.0, scale_y: float = 1000.0) -> np.ndarray:
    """Create a symmetric positive-definite 6x6 Hessian with controllable rotational anisotropy."""
    H = np.zeros((6, 6), dtype=np.float64)
    H[:3, :3] = np.eye(3) * 2000.0
    H[3:, 3:] = np.diag([scale_x, scale_y, scale_y * 1.2])
    return H


def test_extract_features_shape_and_finiteness():
    H = _make_sample_hessian()
    f = extract_features(H, num_correspondences=3500, residual_rms=0.012, dt=0.1)
    assert f.shape == (FEATURE_DIM,)
    assert f.dtype == np.float32
    assert np.all(np.isfinite(f))


def test_extract_features_handles_zero_hessian_safely():
    H_zero = np.zeros((6, 6), dtype=np.float64)
    f = extract_features(H_zero, num_correspondences=0, residual_rms=0.0, dt=0.0)
    assert f.shape == (FEATURE_DIM,)
    assert np.all(np.isfinite(f))


def test_extract_features_distinguishes_tunnel_anisotropy():
    f_narrow = extract_features(_make_sample_hessian(scale_x=200.0, scale_y=5000.0), 2000, 0.01, 0.1)
    f_wide = extract_features(_make_sample_hessian(scale_x=4000.0, scale_y=5000.0), 2000, 0.01, 0.1)
    # Index 12 is log((H_rr_xx + eps) / (H_rr_yy + eps)) -> higher for wider junction
    assert f_wide[12] > f_narrow[12]


def test_feature_scaler_roundtrip_and_zero_std_guard():
    X = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]], dtype=np.float32)
    scaler = FeatureScaler.fit(X)
    Z = scaler.transform(X)
    assert np.allclose(Z[:, 0].mean(), 0.0, atol=1e-6)
    assert np.allclose(Z[:, 0].std(), 1.0, atol=1e-6)
    # Constant column must not produce NaN/Inf
    assert np.all(np.isfinite(Z[:, 1]))
    assert np.allclose(Z[:, 1], 0.0)

    state = scaler.to_dict()
    restored = FeatureScaler.from_dict(state)
    assert np.allclose(restored.transform(X), Z)
```

- [ ] **Step 2: Run pytest inside the Dev Container to verify the tests fail**

Run (inside Dev Container at `/workspace`):
```bash
PYTHONPATH=/workspace python3 -m pytest ml/tests/test_ml_pipeline.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'ml.features'`.

- [ ] **Step 3: Implement `ml/features.py`**

Create `ml/features.py`:

```python
"""Shared scan-geometry feature extraction for offline training and live mine_ekf inference.

All 18 features are derived strictly from `mine_msgs/msg/ScanMatchInfo` in `base_link`
(6x6 body-frame Hessian H, num_correspondences, residual_rms, dt) so they are invariant
to robot world position and heading.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

FEATURE_DIM = 18
_EPS = 1e-6

FEATURE_NAMES = (
    "log_eig_H_0",
    "log_eig_H_1",
    "log_eig_H_2",
    "log_eig_H_3",
    "log_eig_H_4",
    "log_eig_H_5",
    "log_eig_schur_0",
    "log_eig_schur_1",
    "log_eig_schur_2",
    "log_H_rr_xx",
    "log_H_rr_yy",
    "log_H_rr_zz",
    "log_rr_ratio_xy",
    "log_rr_ratio_xz",
    "log_cond_H",
    "log1p_correspondences",
    "residual_rms",
    "dt",
)


def extract_features(
    hessian: np.ndarray,
    num_correspondences: int,
    residual_rms: float,
    dt: float,
) -> np.ndarray:
    """Extract an 18-dimensional float32 feature vector from ScanMatchInfo fields."""
    H = np.asarray(hessian, dtype=np.float64).reshape(6, 6)
    H = 0.5 * (H + H.T)

    # 1-6: Sorted log-eigenvalues of full 6x6 Hessian
    eig_H = np.linalg.eigvalsh(H)
    log_eig_H = np.log(np.maximum(eig_H, _EPS))

    # 7-9: Log-eigenvalues of translational Schur complement S = H_tt - H_tr H_rr^+ H_tr^T
    H_tt = H[:3, :3]
    H_tr = H[:3, 3:]
    H_rr = H[3:, 3:]
    H_rr_reg = H_rr + _EPS * np.eye(3)
    schur = H_tt - H_tr @ np.linalg.solve(H_rr_reg, H_tr.T)
    schur = 0.5 * (schur + schur.T)
    eig_schur = np.linalg.eigvalsh(schur)
    log_eig_schur = np.log(np.maximum(eig_schur, _EPS))

    # 10-12: Log diagonal of rotational inertia block H_rr
    rr_xx = max(float(H_rr[0, 0]), _EPS)
    rr_yy = max(float(H_rr[1, 1]), _EPS)
    rr_zz = max(float(H_rr[2, 2]), _EPS)
    log_rr_diag = np.array([math.log(rr_xx), math.log(rr_yy), math.log(rr_zz)], dtype=np.float64)

    # 13-14: Scale-free tunnel anisotropy ratios
    log_rr_xy = math.log((rr_xx + _EPS) / (rr_yy + _EPS))
    log_rr_xz = math.log((rr_xx + _EPS) / (rr_zz + _EPS))

    # 15: Log condition number of H
    log_cond_H = math.log((max(float(eig_H[-1]), _EPS) + _EPS) / (max(float(eig_H[0]), _EPS) + _EPS))

    # 16-18: Correspondence count, residual RMS, and scan interval
    log_corr = math.log1p(max(int(num_correspondences), 0))
    rms_val = max(float(residual_rms), 0.0) if math.isfinite(residual_rms) else 0.0
    dt_val = max(float(dt), 0.0) if math.isfinite(dt) else 0.0

    feats = np.concatenate(
        [
            log_eig_H,
            log_eig_schur,
            log_rr_diag,
            np.array([log_rr_xy, log_rr_xz, log_cond_H, log_corr, rms_val, dt_val], dtype=np.float64),
        ]
    )
    return feats.astype(np.float32)


@dataclass
class FeatureScaler:
    """Z-score standardizer stored inside PyTorch checkpoints for zero train/inference skew."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "FeatureScaler":
        X64 = np.asarray(X, dtype=np.float64)
        mean = X64.mean(axis=0)
        std = X64.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def transform(self, X: np.ndarray) -> np.ndarray:
        X32 = np.asarray(X, dtype=np.float32)
        return (X32 - self.mean) / self.std

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, data: dict[str, list[float]]) -> "FeatureScaler":
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float32),
            std=np.asarray(data["std"], dtype=np.float32),
        )
```

- [ ] **Step 4: Run pytest inside the Dev Container to verify Task 1 tests pass**

Run (inside Dev Container at `/workspace`):
```bash
PYTHONPATH=/workspace python3 -m pytest ml/tests/test_ml_pipeline.py -v
```

Expected: `4 passed`.

- [ ] **Step 5: Commit Task 1** *(run this yourself)*

```bash
git add ml/features.py ml/tests/test_ml_pipeline.py
git commit -m "feat(ml): add shared 18-dim ScanMatchInfo feature extractor and scaler"
```

---

### Task 2: `VarianceNet`, Gaussian NLL Loss, `DegeneracyPredictor`, and `HandcraftedDegeneracyModel`

**Files:**
- Create: `ml/models/variance_net.py`
- Modify: `ml/models/__init__.py`
- Modify: `ml/tests/test_ml_pipeline.py`

- [ ] **Step 1: Append failing unit tests for models and inference wrappers to `ml/tests/test_ml_pipeline.py`**

Append to `ml/tests/test_ml_pipeline.py`:

```python
import torch

from ml.models import (
    DegeneracyPredictor,
    HandcraftedDegeneracyModel,
    VarianceNet,
    gaussian_nll_loss,
)


@pytest.mark.parametrize("activation", ["silu", "relu"])
def test_variance_net_forward_clamps_and_nll_backprop(activation: str):
    model = VarianceNet(in_dim=FEATURE_DIM, hidden_dim=32, activation=activation)
    x = torch.randn(16, FEATURE_DIM)
    err = torch.randn(16, 3) * 0.02

    log_var = model(x)
    assert log_var.shape == (16, 3)
    assert torch.all(log_var >= model.log_var_min)
    assert torch.all(log_var <= model.log_var_max)

    loss = gaussian_nll_loss(log_var, err)
    assert torch.isfinite(loss)
    loss.backward()
    grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0


def test_variance_net_rejects_unknown_activation():
    with pytest.raises(ValueError, match="Unsupported activation"):
        VarianceNet(in_dim=FEATURE_DIM, activation="tanh")


def test_degeneracy_predictor_checkpoint_roundtrip(tmp_path):
    X = np.random.randn(32, FEATURE_DIM).astype(np.float32)
    scaler = FeatureScaler.fit(X)
    model = VarianceNet(in_dim=FEATURE_DIM, hidden_dim=32, activation="silu")
    ckpt_path = tmp_path / "variance_net.pt"
    DegeneracyPredictor.save_checkpoint(ckpt_path, model, scaler, metadata={"val_nll": -3.5})

    predictor = DegeneracyPredictor.from_checkpoint(ckpt_path)
    var = predictor.predict_variance(_make_sample_hessian(), 3000, 0.01, 0.1)
    assert var.shape == (3,)
    assert np.all(np.isfinite(var))
    assert np.all(var > 0.0)


def test_handcrafted_degeneracy_model_inflates_forward_var_below_threshold():
    hc = HandcraftedDegeneracyModel(min_eig_threshold=2000.0)
    H_good = _make_sample_hessian(scale_x=3000.0, scale_y=4000.0)
    H_bad = _make_sample_hessian(scale_x=500.0, scale_y=4000.0)

    var_good = hc.predict_variance(H_good, 3000, 0.01, 0.1)
    var_bad = hc.predict_variance(H_bad, 1500, 0.02, 0.1)
    assert var_bad[0] > var_good[0]
    assert np.isclose(var_bad[1], var_good[1])
    assert np.isclose(var_bad[2], var_good[2])
```

- [ ] **Step 2: Run pytest to verify the new tests fail**

Run (inside Dev Container at `/workspace`):
```bash
PYTHONPATH=/workspace python3 -m pytest ml/tests/test_ml_pipeline.py -v
```

Expected: FAIL with `ImportError: cannot import name 'DegeneracyPredictor' from 'ml.models'`.

- [ ] **Step 3: Implement `ml/models/variance_net.py` and update `ml/models/__init__.py`**

Create `ml/models/variance_net.py`:

```python
"""Small PyTorch heteroscedastic variance MLP and handcrafted degeneracy baseline.

Both `DegeneracyPredictor` and `HandcraftedDegeneracyModel` expose the same
`predict_variance(hessian, num_correspondences, residual_rms, dt) -> np.ndarray`
method returning `[var_x, var_y, var_yaw]` in `base_link` for direct use as
`R_lidar = diag(var_x, var_y, var_yaw)` inside `mine_ekf`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import math
import numpy as np
import torch
import torch.nn as nn

from ml.features import FEATURE_DIM, FeatureScaler, extract_features

# Default variance clamps for EKF numerical stability:
# sigma in [1e-4, 10.0] -> var in [1e-8, 100.0]
DEFAULT_LOG_VAR_MIN = math.log(1e-8)
DEFAULT_LOG_VAR_MAX = math.log(100.0)


def _make_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "silu":
        return nn.SiLU()
    if key == "relu":
        return nn.ReLU()
    raise ValueError(f"Unsupported activation '{name}'. Expected 'silu' or 'relu'.")


class VarianceNet(nn.Module):
    """2-hidden-layer MLP predicting clamped log-variances [log(s_x^2), log(s_y^2), log(s_yaw^2)]."""

    def __init__(
        self,
        in_dim: int = FEATURE_DIM,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        activation: str = "silu",
        log_var_min: float = DEFAULT_LOG_VAR_MIN,
        log_var_max: float = DEFAULT_LOG_VAR_MAX,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.activation = activation.lower()
        self.log_var_min = log_var_min
        self.log_var_max = log_var_max

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            _make_activation(self.activation),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            _make_activation(self.activation),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.net(x)
        return torch.clamp(raw, min=self.log_var_min, max=self.log_var_max)

    def config_dict(self) -> dict[str, Any]:
        return {
            "in_dim": self.in_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "activation": self.activation,
            "log_var_min": self.log_var_min,
            "log_var_max": self.log_var_max,
        }


def gaussian_nll_loss(log_var: torch.Tensor, error: torch.Tensor) -> torch.Tensor:
    """Mean heteroscedastic Gaussian NLL: 0.5 * mean(log(var) + err^2 / var)."""
    inv_var = torch.exp(-log_var)
    return 0.5 * torch.mean(log_var + (error ** 2) * inv_var)


class DegeneracyPredictor:
    """CPU inference wrapper loading VarianceNet + FeatureScaler from a single .pt checkpoint."""

    def __init__(self, model: VarianceNet, scaler: FeatureScaler) -> None:
        self.model = model.to("cpu").eval()
        self.scaler = scaler

    @staticmethod
    def save_checkpoint(
        path: str | Path,
        model: VarianceNet,
        scaler: FeatureScaler,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_config": model.config_dict(),
            "model_state_dict": model.cpu().state_dict(),
            "scaler": scaler.to_dict(),
            "metadata": metadata or {},
        }
        torch.save(payload, out_path)

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> "DegeneracyPredictor":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        model = VarianceNet(**payload["model_config"])
        model.load_state_dict(payload["model_state_dict"])
        scaler = FeatureScaler.from_dict(payload["scaler"])
        return cls(model=model, scaler=scaler)

    @torch.no_grad()
    def predict_variance(
        self,
        hessian: np.ndarray,
        num_correspondences: int,
        residual_rms: float,
        dt: float,
    ) -> np.ndarray:
        """Predict [var_x, var_y, var_yaw] in base_link for a single LiDAR scan."""
        feats = extract_features(hessian, num_correspondences, residual_rms, dt)
        z = self.scaler.transform(feats)
        x = torch.from_numpy(z).unsqueeze(0)
        log_var = self.model(x).squeeze(0).numpy()
        return np.exp(log_var).astype(np.float64)


class HandcraftedDegeneracyModel:
    """Method 4 baseline: inflates forward variance when min_eig(H) drops below a threshold."""

    def __init__(
        self,
        min_eig_threshold: float = 2200.0,
        nominal_var_xy_yaw: tuple[float, float, float] = (1e-4, 1e-4, 1e-4),
        degenerate_var_x: float = 1.0,
    ) -> None:
        self.min_eig_threshold = min_eig_threshold
        self.nominal_var = np.asarray(nominal_var_xy_yaw, dtype=np.float64)
        self.degenerate_var_x = float(degenerate_var_x)

    def predict_variance(
        self,
        hessian: np.ndarray,
        num_correspondences: int,
        residual_rms: float,
        dt: float,
    ) -> np.ndarray:
        H = np.asarray(hessian, dtype=np.float64).reshape(6, 6)
        H = 0.5 * (H + H.T)
        min_eig = float(np.linalg.eigvalsh(H)[0])
        var = self.nominal_var.copy()
        if num_correspondences == 0 or min_eig < self.min_eig_threshold:
            var[0] = self.degenerate_var_x
        return var
```

Update `ml/models/__init__.py`:

```python
"""PyTorch models and baselines for predicting per-direction LiDAR odometry error variance."""

from ml.models.variance_net import (
    DegeneracyPredictor,
    HandcraftedDegeneracyModel,
    VarianceNet,
    gaussian_nll_loss,
)

__all__ = [
    "DegeneracyPredictor",
    "HandcraftedDegeneracyModel",
    "VarianceNet",
    "gaussian_nll_loss",
]
```

- [ ] **Step 4: Run pytest to verify all Task 1 + Task 2 tests pass**

Run (inside Dev Container at `/workspace`):
```bash
PYTHONPATH=/workspace python3 -m pytest ml/tests/test_ml_pipeline.py -v
```

Expected: `9 passed`.

- [ ] **Step 5: Commit Task 2** *(run this yourself)*

```bash
git add ml/models/variance_net.py ml/models/__init__.py ml/tests/test_ml_pipeline.py
git commit -m "feat(ml): add VarianceNet (silu/relu), Gaussian NLL, predictor, and handcrafted baseline"
```

---

### Task 3: World 1 Bag Collection Script & Dataset Extractor

**Files:**
- Create: `ml/data/collect_train_bags.sh`
- Create: `ml/data/extract_dataset.py`
- Modify: `ml/tests/test_ml_pipeline.py`

- [ ] **Step 1: Add unit test for ground-truth body-frame scan-to-scan error computation**

Append to `ml/tests/test_ml_pipeline.py`:

```python
from ml.data.extract_dataset import compute_gt_body_delta


def test_compute_gt_body_delta_rotates_into_body_frame():
    # Robot facing +Y (yaw = pi/2) moves +1 m in world Y -> +1 m forward in body X
    gt = np.array(
        [
            [0.0, 0.0, 0.0, np.pi / 2.0],
            [1.0, 0.0, 1.0, np.pi / 2.0 + 0.1],
        ],
        dtype=np.float64,
    )
    dx, dy, dyaw = compute_gt_body_delta(gt, t_prev=0.0, t_cur=1.0)
    assert np.isclose(dx, 1.0, atol=1e-6)
    assert np.isclose(dy, 0.0, atol=1e-6)
    assert np.isclose(dyaw, 0.1, atol=1e-6)
```

- [ ] **Step 2: Run pytest to verify the new test fails**

Run (inside Dev Container at `/workspace`):
```bash
PYTHONPATH=/workspace python3 -m pytest ml/tests/test_ml_pipeline.py::test_compute_gt_body_delta_rotates_into_body_frame -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'ml.data.extract_dataset'`.

- [ ] **Step 3: Create `ml/data/extract_dataset.py`**

Create `ml/data/extract_dataset.py`:

```python
#!/usr/bin/env python3
"""Extract (X, E, bag_ids) training dataset from World 1 MCAP rosbags.

Reads `/kiss/scan_match_info` (10 Hz) and `/ground_truth/odom` (50 Hz) via `rosbag2_py`,
interpolates ground-truth poses to exact LiDAR timestamps, computes body-frame scan-to-scan
errors [ex, ey, eyaw], extracts 18-dim features via `ml.features.extract_features`, and
writes a compressed `.npz` file with per-scan `bag_ids` for bag-level train/val splitting.

usage:
  PYTHONPATH=/workspace python3 ml/data/extract_dataset.py \
    --bags-dir ~/bags/train \
    --out ml/data/world1_dataset.npz
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any
import numpy as np

from ml.features import extract_features


def quat_to_yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def compute_gt_body_delta(gt: np.ndarray, t_prev: float, t_cur: float) -> tuple[float, float, float]:
    """Interpolate GT (t, x, y, unwrapped_yaw) and return body-frame (dx, dy, dyaw)."""
    x0, y0, yaw0 = (float(np.interp(t_prev, gt[:, 0], gt[:, k])) for k in (1, 2, 3))
    x1, y1, yaw1 = (float(np.interp(t_cur, gt[:, 0], gt[:, k])) for k in (1, 2, 3))
    c0, s0 = math.cos(yaw0), math.sin(yaw0)
    dx = c0 * (x1 - x0) + s0 * (y1 - y0)
    dy = -s0 * (x1 - x0) + c0 * (y1 - y0)
    dyaw = wrap_angle(yaw1 - yaw0)
    return dx, dy, dyaw


def extract_bag(bag_dir: Path, max_dt: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (X, E, stamps) from a single MCAP rosbag2 directory."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from nav_msgs.msg import Odometry
    from mine_msgs.msg import ScanMatchInfo

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id="mcap"),
        rosbag2_py.ConverterOptions("", ""),
    )

    gt_rows: list[tuple[float, float, float, float]] = []
    infos: list[tuple[float, Any]] = []

    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == "/ground_truth/odom":
            m = deserialize_message(data, Odometry)
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            p = m.pose.pose.position
            gt_rows.append((t, p.x, p.y, quat_to_yaw(m.pose.pose.orientation)))
        elif topic == "/kiss/scan_match_info":
            m = deserialize_message(data, ScanMatchInfo)
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            infos.append((t, m))

    if len(gt_rows) < 2 or len(infos) < 2:
        raise RuntimeError(f"Bag {bag_dir} missing GT ({len(gt_rows)}) or ScanMatchInfo ({len(infos)})")

    gt = np.asarray(gt_rows, dtype=np.float64)
    gt = gt[np.argsort(gt[:, 0])]
    gt[:, 3] = np.unwrap(gt[:, 3])

    X_list: list[np.ndarray] = []
    E_list: list[list[float]] = []
    T_list: list[float] = []

    for idx in range(1, len(infos)):
        t_cur, m = infos[idx]
        t_prev, _ = infos[idx - 1]
        if m.dt <= 0.01 or m.dt > max_dt or m.num_correspondences == 0:
            continue
        if t_prev < gt[0, 0] or t_cur > gt[-1, 0]:
            continue

        dx_gt, dy_gt, dyaw_gt = compute_gt_body_delta(gt, t_prev, t_cur)
        dx_k = float(m.delta_pose.position.x)
        dy_k = float(m.delta_pose.position.y)
        dyaw_k = quat_to_yaw(m.delta_pose.orientation)

        err = [dx_k - dx_gt, dy_k - dy_gt, wrap_angle(dyaw_k - dyaw_gt)]
        feats = extract_features(
            np.asarray(m.hessian, dtype=np.float64),
            int(m.num_correspondences),
            float(m.residual_rms),
            float(m.dt),
        )
        X_list.append(feats)
        E_list.append(err)
        T_list.append(t_cur)

    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(E_list, dtype=np.float32),
        np.asarray(T_list, dtype=np.float64),
    )


def find_bag_dirs(bags_dir: Path) -> list[Path]:
    return sorted(p.parent for p in bags_dir.rglob("metadata.yaml"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract World 1 degeneracy dataset from MCAP bags.")
    parser.add_argument("--bags-dir", type=Path, required=True, help="Directory containing rosbag2 folders")
    parser.add_argument("--out", type=Path, default=Path("ml/data/world1_dataset.npz"), help="Output .npz path")
    args = parser.parse_args()

    bag_dirs = find_bag_dirs(args.bags_dir.expanduser())
    if not bag_dirs:
        raise SystemExit(f"No rosbag2 directories (metadata.yaml) found under {args.bags_dir}")

    all_X, all_E, all_T, all_ids = [], [], [], []
    bag_names = []
    for bag_id, bdir in enumerate(bag_dirs):
        X, E, T = extract_bag(bdir)
        bag_names.append(bdir.name)
        all_X.append(X)
        all_E.append(E)
        all_T.append(T)
        all_ids.append(np.full(len(X), bag_id, dtype=np.int32))
        print(
            f"  [{bag_id}] {bdir.name:28s}: {len(X):4d} scans | "
            f"mean|ex|={np.mean(np.abs(E[:, 0])):.4f}m, "
            f"mean|ey|={np.mean(np.abs(E[:, 1])):.4f}m, "
            f"mean|eyaw|={np.mean(np.abs(E[:, 2])):.4f}rad"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        X=np.vstack(all_X),
        E=np.vstack(all_E),
        stamps=np.concatenate(all_T),
        bag_ids=np.concatenate(all_ids),
        bag_names=np.asarray(bag_names),
    )
    print(f"Saved {sum(len(x) for x in all_X)} scans from {len(bag_names)} bags -> {args.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Create `ml/data/collect_train_bags.sh`**

Create `ml/data/collect_train_bags.sh` (and `chmod +x`):

```bash
#!/usr/bin/env bash
# Collect diverse World 1 (subt_tunnel) training & validation bags with extended KISS-ICP.
# NEVER run this on subt_test (World 2 must remain strictly unseen until final evaluation).
#
# usage: ml/data/collect_train_bags.sh [output_dir=~/bags/train]
set -euo pipefail

OUT_DIR="${1:-$HOME/bags/train}"
mkdir -p "$OUT_DIR"
WS="$(cd "$(dirname "$0")/../.." && pwd)"

record_one() {
  local name="$1"
  local route="$2"
  shift 2
  local bag="$OUT_DIR/$name"
  if [ -e "$bag" ]; then
    echo "[collect] Skipping $name (already exists at $bag)"
    return 0
  fi

  echo "============================================================"
  echo "[collect] Recording $name ($route $*)"
  echo "============================================================"
  "$WS/src/mine_sim/scripts/run_sim.sh" world:=subt_tunnel headless:=true >"/tmp/sim_${name}.log" 2>&1 &
  local sim_pid=$!
  ros2 launch kiss_icp husky_odometry.launch.py >"/tmp/kiss_${name}.log" 2>&1 &
  local kiss_pid=$!
  local rec_pid=""

  cleanup_run() {
    kill ${rec_pid:+"$rec_pid"} "$kiss_pid" "$sim_pid" 2>/dev/null || true
    pkill -f "gz sim" 2>/dev/null || true
    pkill -f kiss_icp_node 2>/dev/null || true
    sleep 2
  }
  trap cleanup_run RETURN

  timeout 60 ros2 topic echo /kiss/scan_match_info --once >/dev/null 2>&1
  timeout 30 ros2 topic echo /ground_truth/odom --once >/dev/null 2>&1
  sleep 1

  ros2 bag record -s mcap -o "$bag" \
    /clock \
    /ground_truth/odom \
    /kiss/scan_match_info \
    /a200_0000/platform/joint_states \
    /a200_0000/platform/odom \
    /a200_0000/sensors/imu_0/data_corrupted \
    >"/tmp/rec_${name}.log" 2>&1 &
  rec_pid=$!
  sleep 2

  python3 "$WS/src/mine_sim/scripts/route_driver.py" "$WS/$route" "$@"
  sleep 2

  kill -TERM "$rec_pid" && wait "$rec_pid" || true
  rec_pid=""
  ros2 bag info "$bag" | grep -E "Duration:|Messages:|/kiss/scan_match_info|/ground_truth/odom"
}

# Diverse World 1 routes & speeds (bag-level split: hold out e.g. side_fast for validation)
record_one w1_main_slow src/mine_sim/routes/main_tunnel.txt --speed 0.4
record_one w1_main_fast src/mine_sim/routes/main_tunnel.txt --speed 0.7
record_one w1_side_slow src/mine_sim/routes/side_tunnel.txt --speed 0.4
record_one w1_side_fast src/mine_sim/routes/side_tunnel.txt --speed 0.65
record_one w1_square    src/mine_sim/routes/test_square.txt --speed 0.5

echo "[collect] All World 1 bags ready in $OUT_DIR"
```

- [ ] **Step 5: Run pytest to verify Task 3 unit test passes**

Run (inside Dev Container at `/workspace`):
```bash
PYTHONPATH=/workspace python3 -m pytest ml/tests/test_ml_pipeline.py -v
```

Expected: `10 passed`.

- [ ] **Step 6: Commit Task 3** *(run this yourself)*

```bash
chmod +x ml/data/collect_train_bags.sh ml/data/extract_dataset.py
git add ml/data/collect_train_bags.sh ml/data/extract_dataset.py ml/tests/test_ml_pipeline.py
git commit -m "feat(ml): add World 1 bag collection script and dataset extractor"
```

---

### Task 4: Offline Training, `silu` vs. `relu` Comparison & Calibration Diagnostics (`ml/train.py`)

**Files:**
- Modify: `ml/train.py`
- Modify: `ml/tests/test_ml_pipeline.py`

- [ ] **Step 1: Add synthetic end-to-end training & bag-level split test to `ml/tests/test_ml_pipeline.py`**

Append to `ml/tests/test_ml_pipeline.py`:

```python
from ml.train import split_by_bag, train_model


def test_split_by_bag_has_no_overlap():
    bag_ids = np.array([0, 0, 0, 1, 1, 2, 2, 2], dtype=np.int32)
    bag_names = np.array(["b0", "b1", "b2"])
    train_mask, val_mask = split_by_bag(bag_ids, bag_names, val_bags=["b2"])
    assert np.all(train_mask == np.array([True, True, True, True, True, False, False, False]))
    assert np.all(val_mask == ~train_mask)


def test_train_model_improves_over_constant_baseline_on_synthetic_data(tmp_path):
    rng = np.random.default_rng(42)
    N = 400
    X = rng.normal(0.0, 1.0, size=(N, FEATURE_DIM)).astype(np.float32)
    # Construct heteroscedastic synthetic target: forward sigma depends strongly on feature 0
    sigma_x = np.where(X[:, 0] > 0.0, 0.05, 0.005)
    E = np.stack(
        [
            rng.normal(0.0, sigma_x),
            rng.normal(0.0, 0.005, size=N),
            rng.normal(0.0, 0.003, size=N),
        ],
        axis=1,
    ).astype(np.float32)
    bag_ids = np.repeat(np.arange(4, dtype=np.int32), N // 4)
    bag_names = np.array(["b0", "b1", "b2", "b3"])

    ckpt_path = tmp_path / "test_silu.pt"
    metrics = train_model(
        X=X,
        E=E,
        bag_ids=bag_ids,
        bag_names=bag_names,
        val_bags=["b3"],
        activation="silu",
        hidden_dim=32,
        epochs=60,
        batch_size=64,
        lr=3e-3,
        seed=0,
        out_path=ckpt_path,
    )
    assert ckpt_path.is_file()
    assert metrics["val_nll"] < metrics["const_baseline_nll"]
    assert metrics["spearman_sigma_x"] > 0.4
```

- [ ] **Step 2: Run pytest to verify the new tests fail**

Run (inside Dev Container at `/workspace`):
```bash
PYTHONPATH=/workspace python3 -m pytest ml/tests/test_ml_pipeline.py -k "split_by_bag or train_model" -v
```

Expected: FAIL with `ImportError: cannot import name 'split_by_bag' from 'ml.train'`.

- [ ] **Step 3: Implement `ml/train.py`**

Replace `ml/train.py` with:

```python
#!/usr/bin/env python3
"""Offline training and calibration evaluation for VarianceNet (World 1 ONLY).

Supports `--activation silu` or `--activation relu` so both can be compared on the
exact same bag-level World 1 train/validation split.

usage:
  PYTHONPATH=/workspace python3 ml/train.py \
    --dataset ml/data/world1_dataset.npz \
    --val-bags w1_side_fast \
    --activation silu \
    --out ml/weights/variance_net_silu.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import torch
from torch.utils.data import DataLoader, TensorDataset

from ml.features import FeatureScaler
from ml.models import DegeneracyPredictor, VarianceNet, gaussian_nll_loss


def split_by_bag(
    bag_ids: np.ndarray,
    bag_names: np.ndarray,
    val_bags: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Strict bag-level train/val split (defaults to holding out the last bag)."""
    name_to_id = {str(name): i for i, name in enumerate(bag_names)}
    if not val_bags:
        val_id_set = {len(bag_names) - 1}
    else:
        missing = [b for b in val_bags if b not in name_to_id]
        if missing:
            raise ValueError(f"Unknown val bag(s): {missing}. Available: {list(name_to_id)}")
        val_id_set = {name_to_id[b] for b in val_bags}

    val_mask = np.isin(bag_ids, list(val_id_set))
    train_mask = ~val_mask
    if not np.any(train_mask) or not np.any(val_mask):
        raise ValueError("Train and validation splits must both be non-empty.")
    return train_mask, val_mask


def constant_baseline_nll(E_train: np.ndarray, E_val: np.ndarray) -> float:
    """Gaussian NLL of a constant-variance predictor fit on E_train and evaluated on E_val."""
    var = np.maximum(np.mean(E_train ** 2, axis=0), 1e-8)
    log_var = np.log(var)
    return float(0.5 * np.mean(log_var + (E_val ** 2) / var))


def train_model(
    X: np.ndarray,
    E: np.ndarray,
    bag_ids: np.ndarray,
    bag_names: np.ndarray,
    val_bags: list[str] | None,
    activation: str,
    hidden_dim: int,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    out_path: Path,
    dropout: float = 0.1,
    weight_decay: float = 1e-4,
    patience: int = 25,
) -> dict[str, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_mask, val_mask = split_by_bag(bag_ids, bag_names, val_bags)
    X_tr, E_tr = X[train_mask], E[train_mask]
    X_va, E_va = X[val_mask], E[val_mask]

    scaler = FeatureScaler.fit(X_tr)
    Z_tr = torch.from_numpy(scaler.transform(X_tr))
    Z_va = torch.from_numpy(scaler.transform(X_va))
    Y_tr = torch.from_numpy(E_tr.astype(np.float32))
    Y_va = torch.from_numpy(E_va.astype(np.float32))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VarianceNet(
        in_dim=X.shape[1],
        hidden_dim=hidden_dim,
        dropout=dropout,
        activation=activation,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(TensorDataset(Z_tr, Y_tr), batch_size=batch_size, shuffle=True)

    best_val_nll = float("inf")
    best_state = None
    stale_epochs = 0

    Z_va_dev, Y_va_dev = Z_va.to(device), Y_va.to(device)
    for epoch in range(1, epochs + 1):
        model.train()
        for bx, be in loader:
            bx, be = bx.to(device), be.to(device)
            optimizer.zero_grad()
            loss = gaussian_nll_loss(model(bx), be)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_nll = float(gaussian_nll_loss(model(Z_va_dev), Y_va_dev).item())
        if val_nll < best_val_nll - 1e-5:
            best_val_nll = val_nll
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    assert best_state is not None
    model.cpu().load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_log_var = model(Z_va).numpy()
    val_sigma = np.exp(0.5 * val_log_var)
    z_scores = np.abs(E_va) / np.maximum(val_sigma, 1e-9)
    cov_1s = float(np.mean(z_scores <= 1.0))
    cov_2s = float(np.mean(z_scores <= 2.0))
    rho_x = float(spearmanr(val_sigma[:, 0], np.abs(E_va[:, 0])).statistic)
    const_nll = constant_baseline_nll(E_tr, E_va)

    metrics = {
        "val_nll": best_val_nll,
        "const_baseline_nll": const_nll,
        "spearman_sigma_x": rho_x,
        "coverage_1sigma": cov_1s,
        "coverage_2sigma": cov_2s,
        "train_scans": float(len(X_tr)),
        "val_scans": float(len(X_va)),
    }
    DegeneracyPredictor.save_checkpoint(
        out_path,
        model=model,
        scaler=scaler,
        metadata={"activation": activation, "val_bags": val_bags or [str(bag_names[-1])], **metrics},
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VarianceNet on World 1 dataset.")
    parser.add_argument("--dataset", type=Path, default=Path("ml/data/world1_dataset.npz"))
    parser.add_argument("--val-bags", nargs="*", default=None, help="Bag name(s) held out for validation")
    parser.add_argument("--activation", choices=["silu", "relu"], default="silu")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("ml/weights/variance_net.pt"))
    args = parser.parse_args()

    data = np.load(args.dataset, allow_pickle=False)
    metrics = train_model(
        X=data["X"],
        E=data["E"],
        bag_ids=data["bag_ids"],
        bag_names=data["bag_names"],
        val_bags=args.val_bags,
        activation=args.activation,
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        out_path=args.out,
    )
    print(f"=== VarianceNet ({args.activation}) saved -> {args.out} ===")
    print(f"  Train / Val scans    : {int(metrics['train_scans'])} / {int(metrics['val_scans'])}")
    print(f"  Val NLL              : {metrics['val_nll']:.4f}  (constant baseline: {metrics['const_baseline_nll']:.4f})")
    print(f"  Spearman(sigma_x,|ex|): {metrics['spearman_sigma_x']:+.3f}")
    print(f"  Calibration coverage : 1-sigma = {metrics['coverage_1sigma']*100:.1f}% (ideal ~68%), "
          f"2-sigma = {metrics['coverage_2sigma']*100:.1f}% (ideal ~95%)")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run full pytest suite inside the Dev Container**

Run (inside Dev Container at `/workspace`):
```bash
PYTHONPATH=/workspace python3 -m pytest ml/tests/test_ml_pipeline.py -v
```

Expected: `12 passed`.

- [ ] **Step 5: Commit Task 4** *(run this yourself)*

```bash
chmod +x ml/train.py
git add ml/train.py ml/tests/test_ml_pipeline.py
git commit -m "feat(ml): implement bag-level VarianceNet training with silu/relu and calibration metrics"
```

---

### Task 5: Collect World 1 Data, Compare `silu` vs. `relu`, and Document Workflow (`ml/README.md`)

**Files:**
- Modify: `ml/README.md`

- [ ] **Step 1: Collect World 1 bags and extract `ml/data/world1_dataset.npz`**

Run inside the Dev Container at `/workspace`:
```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ml/data/collect_train_bags.sh ~/bags/train
PYTHONPATH=/workspace python3 ml/data/extract_dataset.py \
  --bags-dir ~/bags/train \
  --out ml/data/world1_dataset.npz
```

Expected: 5 bags recorded in `~/bags/train` (`w1_main_slow`, `w1_main_fast`, `w1_side_slow`, `w1_side_fast`, `w1_square`) and `ml/data/world1_dataset.npz` created (~3,000–5,000 scans).

- [ ] **Step 2: Train and compare `silu` vs. `relu` on the exact same held-out World 1 bag**

Run inside the Dev Container at `/workspace`:
```bash
PYTHONPATH=/workspace python3 ml/train.py \
  --dataset ml/data/world1_dataset.npz \
  --val-bags w1_side_fast \
  --activation silu \
  --out ml/weights/variance_net_silu.pt

PYTHONPATH=/workspace python3 ml/train.py \
  --dataset ml/data/world1_dataset.npz \
  --val-bags w1_side_fast \
  --activation relu \
  --out ml/weights/variance_net_relu.pt
```

Expected: Both finish in <10 seconds, beat `const_baseline_nll`, show positive `Spearman(sigma_x, |ex|)`, and report `1-sigma` / `2-sigma` calibration coverage. Pick the better-calibrated checkpoint as `ml/weights/variance_net.pt`.

- [ ] **Step 3: Update `ml/README.md` with exact reproduction commands and the `silu` vs. `relu` results table**

Update `ml/README.md` with the quickstart commands (collect → extract → train → pytest) and the measured World 1 validation comparison table.

- [ ] **Step 4: Commit Task 5** *(run this yourself)*

```bash
git add ml/README.md
git commit -m "docs(ml): document World 1 training pipeline and silu vs relu validation results"
```

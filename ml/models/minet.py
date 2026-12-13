"""MiNet: small PyTorch heteroscedastic variance MLP and handcrafted degeneracy baseline.

Both `DegeneracyPredictor` and `HandcraftedDegeneracyModel` expose the same
`predict_variance(hessian, num_correspondences, residual_rms, dt) -> np.ndarray`
method returning `[var_x, var_y, var_yaw]` in `base_link` for direct use as
`R_lidar = diag(var_x, var_y, var_yaw)` inside `mine_ekf`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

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


class MiNet(nn.Module):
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
        if log_var_min > log_var_max:
            raise ValueError(
                f"log_var_min ({log_var_min}) must be <= log_var_max ({log_var_max})."
            )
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
    if log_var.shape != error.shape:
        raise ValueError(f"Shape mismatch: log_var {log_var.shape} vs error {error.shape}")
    inv_var = torch.exp(-log_var)
    return 0.5 * torch.mean(log_var + (error ** 2) * inv_var)


class DegeneracyPredictor:
    """CPU inference wrapper loading MiNet + FeatureScaler from a single .pt checkpoint."""

    def __init__(self, model: MiNet, scaler: FeatureScaler) -> None:
        self.model = model.to("cpu").eval()
        self.scaler = scaler

    @staticmethod
    def save_checkpoint(
        path: str | Path,
        model: MiNet,
        scaler: FeatureScaler,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_config": model.config_dict(),
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "scaler": scaler.to_dict(),
            "metadata": metadata or {},
        }
        torch.save(payload, out_path)

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> DegeneracyPredictor:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        model = MiNet(**payload["model_config"])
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
        log_var = self.model(x).squeeze(0).detach().cpu().numpy().astype(np.float64)
        return np.exp(log_var)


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
        H = np.nan_to_num(H, nan=0.0, posinf=0.0, neginf=0.0)
        H = 0.5 * (H + H.T)
        min_eig = float(np.linalg.eigvalsh(H)[0])
        var = self.nominal_var.copy()
        if num_correspondences == 0 or min_eig < self.min_eig_threshold:
            var[0] = self.degenerate_var_x
        return var

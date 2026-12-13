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
    H = np.nan_to_num(H, nan=0.0, posinf=0.0, neginf=0.0)
    H = 0.5 * (H + H.T)

    # 1-6: Sorted log-eigenvalues of full 6x6 Hessian
    eig_H = np.linalg.eigvalsh(H)
    log_eig_H = np.log(np.maximum(eig_H, _EPS))

    # 7-9: Log-eigenvalues of translational Schur complement S = H_tt - H_tr H_rr^+ H_tr^T
    H_tt = H[:3, :3]
    H_tr = H[:3, 3:]
    H_rr = H[3:, 3:]
    w_rr, v_rr = np.linalg.eigh(H_rr)
    H_rr_pinv = (v_rr * (1.0 / np.maximum(w_rr, _EPS))) @ v_rr.T
    schur = H_tt - H_tr @ H_rr_pinv @ H_tr.T
    schur = 0.5 * (schur + schur.T)
    eig_schur = np.linalg.eigvalsh(schur)
    log_eig_schur = np.log(np.maximum(eig_schur, _EPS))

    # 10-12: Log diagonal of rotational inertia block H_rr
    rr_xx = max(float(H_rr[0, 0]), _EPS)
    rr_yy = max(float(H_rr[1, 1]), _EPS)
    rr_zz = max(float(H_rr[2, 2]), _EPS)
    log_rr_diag = np.array([math.log(rr_xx), math.log(rr_yy), math.log(rr_zz)], dtype=np.float64)

    # 13-14: Scale-free tunnel anisotropy ratios
    log_rr_xy = float(log_rr_diag[0] - log_rr_diag[1])
    log_rr_xz = float(log_rr_diag[0] - log_rr_diag[2])

    # 15: Log condition number of H
    log_cond_H = float(log_eig_H[-1] - log_eig_H[0])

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
    def fit(cls, X: np.ndarray) -> FeatureScaler:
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
    def from_dict(cls, data: dict[str, list[float]]) -> FeatureScaler:
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float32),
            std=np.asarray(data["std"], dtype=np.float32),
        )

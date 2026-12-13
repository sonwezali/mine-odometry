"""Unit tests for the ml/ learned degeneracy pipeline."""

import numpy as np

from ml.features import FEATURE_DIM, FEATURE_NAMES, FeatureScaler, extract_features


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

    # 1D single-sample transform
    z_single = restored.transform(X[0])
    assert z_single.shape == (2,)
    assert np.allclose(z_single, Z[0])


def test_feature_names_match_dim():
    assert len(FEATURE_NAMES) == FEATURE_DIM


def test_extract_features_coupled_hessian_schur_complement():
    # Construct H = J^T J with non-zero translation-rotation coupling H_tr
    J = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    H = J.T @ J
    assert np.any(H[:3, 3:] != 0.0)

    f = extract_features(H, num_correspondences=500, residual_rms=0.02, dt=0.1)
    assert np.all(np.isfinite(f))
    eig_schur = np.exp(f[6:9])
    eig_H_tt = np.linalg.eigvalsh(H[:3, :3])
    assert np.all(eig_schur < eig_H_tt)


def test_extract_features_handles_nan_inf_negative_and_indefinite_inputs():
    H_bad = _make_sample_hessian()
    H_bad[0, 1] = np.nan
    H_bad[2, 2] = np.inf
    H_bad[3, 4] = -np.inf
    f_bad = extract_features(
        H_bad,
        num_correspondences=-10,
        residual_rms=float("nan"),
        dt=float("-inf"),
    )
    assert f_bad.shape == (FEATURE_DIM,)
    assert np.all(np.isfinite(f_bad))
    assert f_bad[15] == 0.0
    assert f_bad[16] == 0.0
    assert f_bad[17] == 0.0

    # Slightly indefinite H_rr (negative eigenvalue near -_EPS) must not blow up
    H_indef = np.zeros((6, 6), dtype=np.float64)
    H_indef[:3, :3] = np.eye(3) * 100.0
    H_indef[:3, 3:] = np.eye(3) * 0.5
    H_indef[3:, :3] = np.eye(3) * 0.5
    H_indef[3:, 3:] = np.diag([-1e-6, 10.0, 10.0])
    f_indef = extract_features(H_indef, num_correspondences=100, residual_rms=-0.5, dt=-0.1)
    assert f_indef.shape == (FEATURE_DIM,)
    assert np.all(np.isfinite(f_indef))
    assert f_indef[16] == 0.0
    assert f_indef[17] == 0.0


def test_extract_features_flat_36_element_hessian():
    H = _make_sample_hessian(scale_x=250.0, scale_y=1500.0)
    f_2d = extract_features(H, num_correspondences=1200, residual_rms=0.015, dt=0.1)
    f_flat = extract_features(H.ravel(), num_correspondences=1200, residual_rms=0.015, dt=0.1)
    assert f_flat.shape == (FEATURE_DIM,)
    assert np.allclose(f_flat, f_2d)

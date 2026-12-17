"""Unit tests for the ml/ learned degeneracy pipeline."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ml.data.extract_dataset import compute_gt_body_delta, find_bag_dirs, quat_to_yaw, wrap_angle
from ml.features import FEATURE_DIM, FEATURE_NAMES, FeatureScaler, extract_features
from ml.models import (
    DegeneracyPredictor,
    HandcraftedDegeneracyModel,
    MiNet,
    gaussian_nll_loss,
)
from ml.train import constant_baseline_nll, split_by_bag, train_model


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


@pytest.mark.parametrize("activation", ["silu", "relu"])
def test_minet_forward_clamping_and_gaussian_nll_gradient(activation: str):
    torch.manual_seed(0)
    model = MiNet(in_dim=FEATURE_DIM, hidden_dim=32, dropout=0.1, activation=activation)
    x = torch.randn(16, FEATURE_DIM)
    log_var = model(x)
    assert log_var.shape == (16, 3)
    assert torch.all(torch.isfinite(log_var))
    assert log_var.min().detach().item() >= model.log_var_min - 1e-6
    assert log_var.max().detach().item() <= model.log_var_max + 1e-6

    # Explicitly check clamping with extreme bias
    with torch.no_grad():
        model.net[-1].bias.fill_(1e6)
    clamped_hi = model(x)
    assert torch.allclose(clamped_hi, torch.full_like(clamped_hi, model.log_var_max))
    with torch.no_grad():
        model.net[-1].bias.fill_(-1e6)
    clamped_lo = model(x)
    assert torch.allclose(clamped_lo, torch.full_like(clamped_lo, model.log_var_min))

    # Reset and verify gaussian_nll_loss finiteness and non-zero gradients
    model_grad = MiNet(in_dim=FEATURE_DIM, hidden_dim=32, dropout=0.0, activation=activation)
    out = model_grad(x)
    err = torch.randn(16, 3) * 0.1
    loss = gaussian_nll_loss(out, err)
    assert torch.isfinite(loss)
    loss.backward()
    grad_norm = sum(
        float(p.grad.abs().sum()) for p in model_grad.parameters() if p.grad is not None
    )
    assert grad_norm > 0.0


def test_minet_rejects_unsupported_activation():
    with pytest.raises(ValueError, match="Unsupported activation"):
        MiNet(activation="tanh")
    with pytest.raises(ValueError, match="log_var_min"):
        MiNet(log_var_min=2.0, log_var_max=1.0)
    with pytest.raises(ValueError, match="Shape mismatch"):
        gaussian_nll_loss(torch.zeros(4, 3), torch.zeros(4, 2))


def test_degeneracy_predictor_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    X = rng.normal(size=(32, FEATURE_DIM)).astype(np.float32)
    scaler = FeatureScaler.fit(X)
    model = MiNet(in_dim=FEATURE_DIM, hidden_dim=32, dropout=0.1, activation="silu")
    predictor = DegeneracyPredictor(model=model, scaler=scaler)

    H = _make_sample_hessian(scale_x=300.0, scale_y=2000.0)
    var_before = predictor.predict_variance(H, num_correspondences=2500, residual_rms=0.015, dt=0.1)
    assert var_before.shape == (3,)
    assert var_before.dtype == np.float64
    assert np.all(np.isfinite(var_before))
    assert np.all(var_before > 0.0)

    ckpt_path = tmp_path / "checkpoints" / "minet_test.pt"
    DegeneracyPredictor.save_checkpoint(
        ckpt_path,
        model=model,
        scaler=scaler,
        metadata={"epoch": 5, "val_nll": -2.5},
    )
    restored = DegeneracyPredictor.from_checkpoint(ckpt_path)
    var_after = restored.predict_variance(H, num_correspondences=2500, residual_rms=0.015, dt=0.1)
    assert np.array_equal(var_before, var_after)


def test_handcrafted_degeneracy_model_behavior():
    nominal = (1e-4, 2e-4, 3e-4)
    model = HandcraftedDegeneracyModel(
        min_eig_threshold=1000.0,
        nominal_var_xy_yaw=nominal,
        degenerate_var_x=2.5,
    )

    # Well-conditioned Hessian (min_eig == 1500 >= 1000) -> nominal variances
    H_good = np.diag([2000.0, 2000.0, 2000.0, 1500.0, 1800.0, 2100.0])
    var_good = model.predict_variance(H_good, num_correspondences=1500, residual_rms=0.01, dt=0.1)
    assert np.allclose(var_good, nominal)

    # Degenerate Hessian (min_eig == 200 < 1000) -> only var[0] inflated
    H_deg = np.diag([2000.0, 2000.0, 2000.0, 200.0, 1800.0, 2100.0])
    var_deg = model.predict_variance(H_deg, num_correspondences=1500, residual_rms=0.01, dt=0.1)
    assert var_deg[0] == 2.5
    assert var_deg[1] == nominal[1]
    assert var_deg[2] == nominal[2]

    # Zero correspondences -> only var[0] inflated even if H is well-conditioned
    var_zero = model.predict_variance(H_good, num_correspondences=0, residual_rms=0.01, dt=0.1)
    assert var_zero[0] == 2.5
    assert var_zero[1] == nominal[1]
    assert var_zero[2] == nominal[2]

    # NaN in Hessian -> sanitized to 0, min_eig drops below threshold -> var[0] inflated
    H_nan = H_good.copy()
    H_nan[3, 3] = np.nan
    var_nan = model.predict_variance(H_nan, num_correspondences=1500, residual_rms=0.01, dt=0.1)
    assert np.all(np.isfinite(var_nan))
    assert var_nan[0] == 2.5
    assert var_nan[1] == nominal[1]
    assert var_nan[2] == nominal[2]


def test_wrap_angle_normalizes_to_minus_pi_pi():
    assert math.isclose(wrap_angle(0.0), 0.0, abs_tol=1e-12)
    assert math.isclose(wrap_angle(2.0 * math.pi), 0.0, abs_tol=1e-12)
    assert math.isclose(wrap_angle(-2.0 * math.pi), 0.0, abs_tol=1e-12)
    assert math.isclose(wrap_angle(3.0 * math.pi / 2.0), -math.pi / 2.0, abs_tol=1e-12)
    assert math.isclose(wrap_angle(-3.0 * math.pi / 2.0), math.pi / 2.0, abs_tol=1e-12)
    assert math.isclose(wrap_angle(5.0 * math.pi / 4.0), -3.0 * math.pi / 4.0, abs_tol=1e-12)


def test_compute_gt_body_delta_rotated_frame_interpolation_and_wrap():
    # Robot starts at (1, 2) facing +90 deg (yaw = pi/2), moves +2 m along world +y
    # (which is +2 m along body +x) and -1 m along world +x (which is +1 m along body +y),
    # while rotating +0.2 rad.
    gt = np.array(
        [
            [0.0, 1.0, 2.0, math.pi / 2.0],
            [1.0, 0.0, 4.0, math.pi / 2.0 + 0.2],
        ],
        dtype=np.float64,
    )
    dx, dy, dyaw = compute_gt_body_delta(gt, 0.0, 1.0)
    assert math.isclose(dx, 2.0, abs_tol=1e-9)
    assert math.isclose(dy, 1.0, abs_tol=1e-9)
    assert math.isclose(dyaw, 0.2, abs_tol=1e-9)

    # Midpoint interpolation [0.25, 0.75] should yield half the world displacement
    # rotated into the interpolated yaw at t=0.25 (pi/2 + 0.05).
    dx_m, dy_m, dyaw_m = compute_gt_body_delta(gt, 0.25, 0.75)
    yaw_mid0 = math.pi / 2.0 + 0.05
    wx, wy = -0.5, 1.0
    expected_dx = math.cos(yaw_mid0) * wx + math.sin(yaw_mid0) * wy
    expected_dy = -math.sin(yaw_mid0) * wx + math.cos(yaw_mid0) * wy
    assert math.isclose(dx_m, expected_dx, abs_tol=1e-9)
    assert math.isclose(dy_m, expected_dy, abs_tol=1e-9)
    assert math.isclose(dyaw_m, 0.1, abs_tol=1e-9)

    # Angle wrap across the +/-pi boundary using unwrapped yaw in gt[:, 3]
    gt_wrap = np.array(
        [
            [0.0, 0.0, 0.0, math.pi - 0.1],
            [1.0, 0.0, 0.0, math.pi + 0.1],
        ],
        dtype=np.float64,
    )
    dx_w, dy_w, dyaw_w = compute_gt_body_delta(gt_wrap, 0.0, 1.0)
    assert math.isclose(dx_w, 0.0, abs_tol=1e-9)
    assert math.isclose(dy_w, 0.0, abs_tol=1e-9)
    assert math.isclose(dyaw_w, 0.2, abs_tol=1e-9)


def test_quat_to_yaw_and_find_bag_dirs(tmp_path):
    for yaw in (0.0, math.pi / 4.0, math.pi / 2.0, -math.pi / 2.0, -3.0 * math.pi / 4.0):
        q = SimpleNamespace(x=0.0, y=0.0, z=math.sin(yaw / 2.0), w=math.cos(yaw / 2.0))
        assert math.isclose(quat_to_yaw(q), yaw, abs_tol=1e-12)

    bag_b = tmp_path / "b_bag"
    bag_a = tmp_path / "nested" / "a_bag"
    empty_dir = tmp_path / "not_a_bag"
    bag_b.mkdir(parents=True)
    bag_a.mkdir(parents=True)
    empty_dir.mkdir(parents=True)
    (bag_b / "metadata.yaml").write_text("rosbag2_bagfile_information:\n")
    (bag_a / "metadata.yaml").write_text("rosbag2_bagfile_information:\n")

    found = find_bag_dirs(tmp_path)
    assert found == sorted([bag_a, bag_b])


def test_split_by_bag_has_no_overlap():
    bag_names = ["bag_a", "bag_b", "bag_c"]
    bag_ids = np.array([0, 0, 1, 1, 1, 2, 2], dtype=np.int32)

    # Default holds out the last bag ("bag_c", id 2)
    train_idx, val_idx = split_by_bag(bag_ids, bag_names)
    assert len(train_idx) == 5
    assert len(val_idx) == 2
    assert set(train_idx.tolist()).isdisjoint(set(val_idx.tolist()))
    assert sorted(train_idx.tolist() + val_idx.tolist()) == list(range(len(bag_ids)))
    assert np.all(bag_ids[val_idx] == 2)
    assert np.all(bag_ids[train_idx] != 2)

    # Explicit validation bag selection
    train_idx_b, val_idx_b = split_by_bag(bag_ids, bag_names, val_bags=["bag_b"])
    assert set(train_idx_b.tolist()).isdisjoint(set(val_idx_b.tolist()))
    assert np.all(bag_ids[val_idx_b] == 1)
    assert np.all(bag_ids[train_idx_b] != 1)

    # Unknown bag name raises ValueError
    with pytest.raises(ValueError, match="Unknown validation bag"):
        split_by_bag(bag_ids, bag_names, val_bags=["bag_missing"])

    # Holding out all bags leaves train split empty -> ValueError
    with pytest.raises(ValueError, match="empty partition"):
        split_by_bag(bag_ids, bag_names, val_bags=bag_names)


@pytest.mark.parametrize("activation", ["silu", "relu"])
def test_train_model_improves_over_constant_baseline_on_synthetic_data(
    tmp_path, activation: str
):
    rng = np.random.default_rng(123)
    scans_per_bag = 400
    bag_names = ["train_bag_0", "train_bag_1", "val_bag_2"]
    n_total = scans_per_bag * len(bag_names)

    X = rng.normal(0.0, 1.0, size=(n_total, FEATURE_DIM)).astype(np.float32)
    # Forward error variance strongly depends on X[:, 0] (heteroscedastic signal)
    sigma_x = (0.005 + 0.5 / (1.0 + np.exp(-2.5 * X[:, 0]))).astype(np.float32)
    sigma_y = np.full(n_total, 0.02, dtype=np.float32)
    sigma_yaw = np.full(n_total, 0.01, dtype=np.float32)

    E = np.stack(
        [
            rng.normal(0.0, sigma_x),
            rng.normal(0.0, sigma_y),
            rng.normal(0.0, sigma_yaw),
        ],
        axis=1,
    ).astype(np.float32)
    bag_ids = np.repeat(np.arange(len(bag_names), dtype=np.int32), scans_per_bag)

    ckpt_path = tmp_path / f"minet_{activation}.pt"
    metrics = train_model(
        X=X,
        E=E,
        bag_ids=bag_ids,
        bag_names=bag_names,
        out_path=ckpt_path,
        activation=activation,
        hidden_dim=32,
        dropout=0.05,
        epochs=60,
        batch_size=64,
        lr=3e-3,
        seed=42,
    )

    assert ckpt_path.is_file()
    predictor = DegeneracyPredictor.from_checkpoint(ckpt_path)
    pred_var = predictor.predict_variance(
        _make_sample_hessian(scale_x=250.0, scale_y=1500.0),
        num_correspondences=2000,
        residual_rms=0.015,
        dt=0.1,
    )
    assert pred_var.shape == (3,)
    assert np.all(np.isfinite(pred_var))
    assert np.all(pred_var > 0.0)

    assert metrics["train_scans"] == 2 * scans_per_bag
    assert metrics["val_scans"] == scans_per_bag
    assert metrics["val_nll"] < metrics["const_baseline_nll"]
    assert metrics["spearman_sigma_x"] > 0.4
    assert 0.0 < metrics["coverage_1sigma"] <= 1.0
    assert metrics["coverage_2sigma"] >= metrics["coverage_1sigma"]
    train_mask = bag_ids != 2
    val_mask = bag_ids == 2
    assert math.isclose(
        metrics["const_baseline_nll"],
        constant_baseline_nll(E[train_mask], E[val_mask]),
    )


def test_train_model_constant_error_returns_zero_spearman_without_warnings(tmp_path):
    import warnings

    rng = np.random.default_rng(7)
    bag_names = ["bag_0", "bag_1"]
    n_per_bag = 32
    X = rng.normal(size=(n_per_bag * 2, FEATURE_DIM)).astype(np.float32)
    E = np.zeros((n_per_bag * 2, 3), dtype=np.float32)
    bag_ids = np.repeat(np.array([0, 1], dtype=np.int32), n_per_bag)

    ckpt_path = tmp_path / "minet_const_err.pt"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        metrics = train_model(
            X=X,
            E=E,
            bag_ids=bag_ids,
            bag_names=bag_names,
            out_path=ckpt_path,
            hidden_dim=16,
            epochs=5,
            batch_size=16,
            seed=0,
        )

    assert len(caught) == 0
    assert math.isfinite(metrics["spearman_sigma_x"])
    assert metrics["spearman_sigma_x"] == 0.0

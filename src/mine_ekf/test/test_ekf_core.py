"""Unit tests for the 6-state stochastic-cloning EKF (ekf_core.py)."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

_PKG_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (str(_PKG_ROOT), str(_REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mine_ekf.ekf_core import (
    IDX_X,
    EkfConfig,
    MineEkf,
    build_degeneracy_model,
    compute_F,
    compute_H_rel,
    compute_H_yaw,
    compute_H_zupt,
    predict_rel_measurement,
    predict_state,
    wrap_angle,
)


def _numerical_jacobian(fn, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    y0 = np.atleast_1d(np.asarray(fn(x), dtype=np.float64))
    J = np.zeros((y0.shape[0], x.shape[0]), dtype=np.float64)
    for j in range(x.shape[0]):
        xp = x.copy()
        xm = x.copy()
        xp[j] += eps
        xm[j] -= eps
        yp = np.atleast_1d(np.asarray(fn(xp), dtype=np.float64))
        ym = np.atleast_1d(np.asarray(fn(xm), dtype=np.float64))
        J[:, j] = (yp - ym) / (2.0 * eps)
    return J


def test_analytical_jacobians_match_finite_differences():
    x = np.array([2.5, -1.3, 0.42, 0.96, 1.18, 0.005, 1.8, -1.1, 0.35], dtype=np.float64)
    dt = 0.05
    v_raw = 0.65
    dv_raw = 0.28
    omega_meas = 0.25

    F_ana = compute_F(x, dt, v_raw, omega_meas)
    F_num = _numerical_jacobian(lambda z: predict_state(z, dt, v_raw, omega_meas), x)
    np.testing.assert_allclose(F_ana, F_num, atol=1e-5, rtol=1e-5)

    H_rel_ana = compute_H_rel(x)
    H_rel_num = _numerical_jacobian(predict_rel_measurement, x)
    np.testing.assert_allclose(H_rel_ana, H_rel_num, atol=1e-5, rtol=1e-5)

    H_yaw_ana = compute_H_yaw(x, dv_raw)
    H_yaw_num = _numerical_jacobian(
        lambda z: np.array([z[3] * dv_raw / z[4] + z[5]], dtype=np.float64), x
    )
    np.testing.assert_allclose(H_yaw_ana, H_yaw_num, atol=1e-5, rtol=1e-5)

    H_zupt_ana = compute_H_zupt()
    H_zupt_num = _numerical_jacobian(lambda z: np.array([z[5]], dtype=np.float64), x)
    np.testing.assert_allclose(H_zupt_ana, H_zupt_num, atol=1e-6)


def test_stationary_zupt_converges_gyro_bias():
    rng = np.random.default_rng(42)
    ekf = MineEkf(EkfConfig.from_mode("calib"))
    true_bg = 0.005

    for _ in range(500):  # 5 s at 100 Hz
        omega_meas = true_bg + rng.normal(0.0, 0.002)
        ekf.predict(0.01, 0.0, 0.0, omega_meas, wheel_speeds=[0.0, 0.0, 0.0, 0.0])
        ekf.update_zupt(omega_meas)

    _, _, b_g = ekf.calib_params
    assert abs(b_g - true_bg) < 5e-4
    assert abs(ekf.pose[2]) < math.radians(0.5)


def test_straight_nondegenerate_converges_wheel_scale():
    rng = np.random.default_rng(7)
    true_sw = 1.0 / 1.04  # +4% wheel radius overestimate -> s_w = 0.96154
    true_bg = 0.005
    true_v = 0.6

    ekf_calib = MineEkf(EkfConfig.from_mode("calib"))
    ekf_fixed = MineEkf(EkfConfig.from_mode("fixed"))

    # Start with 2 s stationary so gyro bias initializes cleanly, then 20 s straight
    for step in range(2200):
        dt = 0.01
        moving = step >= 200
        v_true = true_v if moving else 0.0
        v_raw = v_true / true_sw
        omega_meas = true_bg + rng.normal(0.0, 0.002)

        for ekf in (ekf_calib, ekf_fixed):
            wheels = [v_raw / 0.17] * 4 if moving else [0.0, 0.0, 0.0, 0.0]
            info = ekf.predict(dt, v_raw, 0.0, omega_meas, wheel_speeds=wheels)
            if info["stationary"]:
                ekf.update_zupt(omega_meas)

        if step % 10 == 0:  # 10 Hz non-degenerate LiDAR
            dx_lidar = v_true * 0.1 + (rng.normal(0.0, 0.005) if moving else 0.0)
            dy_lidar = rng.normal(0.0, 0.003) if moving else 0.0
            dyaw_lidar = rng.normal(0.0, 0.002) if moving else 0.0
            r_nom = np.asarray(ekf_calib.cfg.fixed_lidar_var)
            ekf_calib.update_lidar(dx_lidar, dy_lidar, dyaw_lidar, r_nom)
            ekf_fixed.update_lidar(dx_lidar, dy_lidar, dyaw_lidar, r_nom)

    sw_calib, _, _ = ekf_calib.calib_params
    sw_fixed, _, _ = ekf_fixed.calib_params
    assert abs(sw_calib - true_sw) < 0.005
    assert sw_fixed == pytest.approx(1.0)


def test_turning_adapts_effective_track_width():
    rng = np.random.default_rng(11)
    true_beff = 1.25
    true_sw = 1.0 / 1.04
    true_bg = 0.005
    true_omega = 0.5  # rad/s spin/turn
    dv_raw = true_omega * true_beff / true_sw

    ekf = MineEkf(EkfConfig.from_mode("calib"))
    ekf.x[3] = true_sw
    ekf.x[5] = true_bg
    ekf.P[3, 3] = 0.005 ** 2
    ekf.P[5, 5] = 0.001 ** 2

    for _ in range(800):  # 8 s turning at 100 Hz
        omega_meas = true_omega + true_bg + rng.normal(0.0, 0.002)
        ekf.predict(0.01, 0.2, dv_raw, omega_meas, wheel_speeds=[1.0, 1.0, 2.5, 2.5])
        ekf.update_track_width(dv_raw, omega_meas)

    s_w, b_eff, _ = ekf.calib_params
    assert s_w == pytest.approx(true_sw)
    assert abs(b_eff - true_beff) < 0.05


def test_dirt_mound_one_sided_slip_does_not_jump_yaw():
    """Issue #17: 2 s of one-sided wheel slip (dv_raw = 0.8 m/s) while driving straight."""
    rng = np.random.default_rng(19)
    ekf = MineEkf(EkfConfig.from_mode("calib"))
    true_bg = 0.005
    ekf.x[5] = true_bg

    slip_flags = []
    for _ in range(200):  # 2 s at 100 Hz
        omega_meas = true_bg + rng.normal(0.0, 0.002)
        info = ekf.predict(0.01, 0.4, 0.8, omega_meas, wheel_speeds=[0.5, 0.5, 5.0, 5.0])
        slip_flags.append(bool(info["slip"]))
        ekf.update_track_width(0.8, omega_meas)

    assert all(slip_flags)
    _, _, yaw = ekf.pose
    assert abs(math.degrees(yaw)) < 1.0


def test_degenerate_straight_tunnel_adaptive_beats_fixed_r():
    """Over 20 m straight blind tunnel with -15% LiDAR forward error, high var_x preserves pose & s_w."""
    rng = np.random.default_rng(23)
    true_sw = 1.0 / 1.04
    true_v = 0.5  # 40 s -> 20 m

    cfg_adapt = EkfConfig.from_mode("calib")
    cfg_fixed = EkfConfig.from_mode("calib")

    ekf_adapt = MineEkf(cfg_adapt)
    ekf_fixed = MineEkf(cfg_fixed)
    for ekf in (ekf_adapt, ekf_fixed):
        ekf.x[3] = true_sw
        ekf.P[3, 3] = 0.02 ** 2

    true_x = 0.0
    for step in range(4000):  # 40 s at 100 Hz
        dt = 0.01
        true_x += true_v * dt
        v_raw = true_v / true_sw
        omega_meas = rng.normal(0.0, 0.001)
        for ekf in (ekf_adapt, ekf_fixed):
            ekf.predict(dt, v_raw, 0.0, omega_meas, wheel_speeds=[3.0, 3.0, 3.0, 3.0])

        if step % 10 == 0:  # 10 Hz biased LiDAR (-15% forward)
            dx_bad = 0.85 * (true_v * 0.1)
            ekf_adapt.update_lidar(dx_bad, 0.0, 0.0, np.array([1.0, 1e-4, 1e-4]))
            ekf_fixed.update_lidar(dx_bad, 0.0, 0.0, np.array([1e-4, 1e-4, 1e-4]))

    err_adapt = abs(ekf_adapt.pose[0] - true_x)
    err_fixed = abs(ekf_fixed.pose[0] - true_x)
    assert err_adapt < 0.3
    assert err_adapt < err_fixed * 0.25
    assert abs(ekf_adapt.calib_params[0] - true_sw) < 0.01


def test_real_minet_and_handcrafted_integration_all_modes():
    H_good = np.diag([6000.0, 6000.0, 6000.0, 4000.0, 4000.0, 4000.0]).reshape(-1)
    H_degen = np.diag([300.0, 6000.0, 6000.0, 4000.0, 4000.0, 4000.0]).reshape(-1)

    for mode in ("fixed", "calib", "handcrafted", "learned"):
        cfg = EkfConfig.from_mode(mode, weights_path=str(_REPO_ROOT / "ml" / "weights" / "minet.pt"))
        deg_fn = build_degeneracy_model(cfg)
        ekf = MineEkf(cfg)

        r_good = deg_fn(H_good, 800, 0.05, 0.1)
        r_degen = deg_fn(H_degen, 450, 0.06, 0.1)
        assert r_good.shape == (3,)
        assert np.all(np.isfinite(r_good)) and np.all(r_good > 0)
        assert r_degen.shape == (3,) and np.all(np.isfinite(r_degen))

        if mode in ("handcrafted", "learned"):
            assert r_degen[0] > r_good[0]

        for step in range(30):
            for _ in range(10):
                ekf.predict(0.01, 0.5, 0.0, 0.005, wheel_speeds=[3.0, 3.0, 3.0, 3.0])
            r_use = r_good if step < 15 else r_degen
            ekf.update_lidar(0.05, 0.0, 0.0, r_use)

        assert np.all(np.isfinite(ekf.x))
        assert np.all(np.isfinite(ekf.P))
        np.testing.assert_allclose(ekf.P, ekf.P.T, atol=1e-12)
        eigs = np.linalg.eigvalsh(ekf.P[:3, :3])
        assert np.all(eigs >= 0.0)


def test_snapshot_restore_roundtrip():
    ekf = MineEkf(EkfConfig.from_mode("calib"))
    ekf.predict(0.05, 0.5, 0.1, 0.12, wheel_speeds=[2.0, 2.0, 3.0, 3.0])
    ekf.update_lidar(0.025, 0.0, 0.005, np.array([1e-4, 1e-4, 1e-4]))
    snap = ekf.snapshot()

    for _ in range(10):
        ekf.predict(0.01, 0.6, -0.1, -0.05, wheel_speeds=[3.5, 3.5, 2.5, 2.5])
    assert not np.allclose(ekf.x, snap.x)

    ekf.restore(snap)
    np.testing.assert_array_equal(ekf.x, snap.x)
    np.testing.assert_array_equal(ekf.P, snap.P)
    assert ekf.has_clone == snap.has_clone


def test_learned_correlation_scaling_inflates_degenerate_var_x():
    cfg = EkfConfig.from_mode("learned", weights_path=str(_REPO_ROOT / "ml" / "weights" / "minet.pt"))
    deg_fn = build_degeneracy_model(cfg)
    H_good = np.diag([6000.0, 6000.0, 6000.0, 4000.0, 4000.0, 4000.0]).reshape(-1)
    H_degen = np.diag([400.0, 6000.0, 6000.0, 4000.0, 4000.0, 4000.0]).reshape(-1)

    v_good = deg_fn(H_good, 800, 0.05, 0.1)
    v_degen = deg_fn(H_degen, 450, 0.06, 0.1)
    assert v_degen[0] > 5.0 * v_good[0]
    assert v_degen[0] > cfg.calib_sw_max_var_x
    assert v_good[2] >= cfg.min_lidar_var[2]


def test_zupt_ignores_locked_wheel_sliding_on_slope():
    rng = np.random.default_rng(101)
    ekf = MineEkf(EkfConfig.from_mode("calib"))
    true_bg = 0.005
    for _ in range(300):
        w = true_bg + rng.normal(0.0, 0.002)
        ekf.predict(0.01, 0.0, 0.0, w, wheel_speeds=[0.0, 0.0, 0.0, 0.0])
        ekf.update_zupt(w)
    assert abs(ekf.calib_params[2] - true_bg) < 5e-4

    # Simulate slope driving then braking with locked wheels while sliding/pitching
    for _ in range(100):
        ekf.predict(0.01, 0.5, 0.0, true_bg, wheel_speeds=[3.0, 3.0, 3.0, 3.0])
    yaw_before = ekf.pose[2]
    for _ in range(20):
        ekf.predict(0.01, 0.0, 0.0, -0.054, wheel_speeds=[0.0, 0.0, 0.0, 0.0])
        res = ekf.update_zupt(-0.054)
        assert res is None
    assert abs(ekf.calib_params[2] - true_bg) < 5e-4
    # Yaw only reflects real gyro integration (~20 * 0.01 * -0.059 = -0.68 deg), no ZUPT jump
    assert abs(math.degrees(wrap_angle(ekf.pose[2] - yaw_before))) < 1.0
def test_blind_tunnel_exit_no_retroactive_pose_jump():
    ekf = MineEkf(EkfConfig(online_calibration=True, degeneracy_mode="fixed"))
    ekf.update_lidar(0.0, 0.0, 0.0, (1e-5, 1e-5, 1e-5))  # initialize clone

    # Drive 15 m straight in a blind tunnel (var_x=0.5 freezes s_w)
    for _ in range(300):
        ekf.predict(0.1, 0.5, 0.0, 0.0)
        ekf.update_lidar(0.05, 0.0, 0.0, (0.5, 1e-4, 1e-4))

    # Next 0.1 s interval + non-degenerate scan with -5 mm residual must not jump x retroactively
    ekf.predict(0.1, 0.5, 0.0, 0.0)
    x_before = float(ekf.x[IDX_X])
    ekf.update_lidar(0.045, 0.0, 0.0, (1e-5, 1e-5, 1e-5))
    assert abs(float(ekf.x[IDX_X]) - x_before) <= 0.005 + 1e-6
    assert float(np.min(np.linalg.eigvalsh(ekf.P))) >= -1e-12
def test_banked_slope_lateral_slide_accepted_by_nis_and_tracked():
    ekf = MineEkf(EkfConfig(online_calibration=True, degeneracy_mode="fixed"))
    ekf.update_lidar(0.0, 0.0, 0.0, (1e-5, 1e-5, 1e-5))  # initialize clone

    # Simulate climbing a banked slope with 10 mm per 0.1 s lateral slide
    # while forward direction is tunnel-degenerate (var_x=0.2) and walls constrain y (var_y=4e-6)
    y_true = 0.0
    for _ in range(30):
        for _ in range(10):
            ekf.predict(0.01, 0.4, 0.0, 0.0)
        y_true -= 0.010
        res = ekf.update_lidar(0.04, -0.010, 0.0, (0.2, 4.0e-6, 1e-5))
        assert res["accepted"] is True

    assert abs(ekf.pose[1] - y_true) < 0.04


def test_turning_freezes_wheel_scale_calibration():
    ekf = MineEkf(EkfConfig(online_calibration=True, degeneracy_mode="fixed"))
    ekf.update_lidar(0.0, 0.0, 0.0, (1e-5, 1e-5, 1e-5))
    sw_init = ekf.calib_params[0]

    # Sharp skid-steer turn with scrub loss (10% lower forward travel than v_raw) and tight var_x
    for _ in range(25):
        for _ in range(10):
            ekf.predict(0.01, 0.4, 0.4 * 1.04, 0.40)
        ekf.update_lidar(0.036, 0.0, 0.04, (1e-5, 1e-5, 1e-5))

    assert ekf.calib_params[0] == pytest.approx(sw_init, abs=1e-9)
def test_uphill_symmetric_wheelspin_bounded_by_tilt_model():
    ekf = MineEkf(EkfConfig(online_calibration=True, degeneracy_mode="fixed"))
    ekf.update_lidar(0.0, 0.0, 0.0, (1e-5, 1e-5, 1e-5))
    sw_init = ekf.calib_params[0]

    sin_9deg = math.sin(math.radians(9.0))
    x_true = 0.0
    for _ in range(30):
        for _ in range(10):
            ekf.predict(0.01, 0.5, 0.0, 0.0, sin_tilt=sin_9deg)
        x_true += 0.005  # symmetric 4-wheel wheelspin: wheels say 5 cm, chassis climbs 5 mm
        res = ekf.update_lidar(0.005, 0.0, 0.0, (1.0, 1e-5, 1e-5))
        assert res["accepted"] is True

    assert abs(ekf.pose[0] - x_true) < 0.35
    assert ekf.calib_params[0] == pytest.approx(sw_init, abs=1e-9)
def test_bg_scale_jacobian_matches_finite_differences():
    x = np.array([2.5, -1.3, 0.42, 0.96, 1.18, 0.005, 1.8, -1.1, 0.35], dtype=np.float64)
    dt = 0.05
    v_raw = 0.65
    omega_meas = 0.25
    bg_scale = 1.08

    F_ana = compute_F(x, dt, v_raw, omega_meas, bg_scale=bg_scale)
    F_num = _numerical_jacobian(
        lambda z: predict_state(z, dt, v_raw, omega_meas, bg_scale=bg_scale), x
    )
    np.testing.assert_allclose(F_ana, F_num, atol=1e-5, rtol=1e-5)


def test_3d_attitude_projection_eliminates_banked_pitch_yaw_drift():
    ekf = MineEkf(EkfConfig.from_mode("calib"))
    true_bg = 0.005
    ekf.x[5] = true_bg

    theta = math.radians(10.0)
    phi = math.radians(8.0)
    psi_dot_true = 0.30
    g = 9.81

    wx = -psi_dot_true * math.sin(theta)
    wy = psi_dot_true * math.sin(phi) * math.cos(theta)
    wz = psi_dot_true * math.cos(phi) * math.cos(theta) + true_bg
    ax = -g * math.sin(theta)
    ay = g * math.sin(phi) * math.cos(theta)
    az = g * math.cos(phi) * math.cos(theta)

    last_sin_tilt = 0.0
    for step in range(200):
        omega_eff, bg_scale, sin_tilt = ekf.update_attitude_and_project_yaw(
            0.01, wx, wy, wz, ax, ay, az, v_raw=0.0
        )
        ekf.predict(0.01, 0.0, 0.0, omega_eff, sin_tilt=sin_tilt, bg_scale=bg_scale)
        last_sin_tilt = sin_tilt
        if step == 100:
            snap = ekf.snapshot()
            ekf.update_attitude_and_project_yaw(0.01, 0.5, -0.5, wz, 0.0, 0.0, g, v_raw=0.0)
            ekf.restore(snap)
            assert ekf.roll == pytest.approx(snap.roll)
            assert ekf.pitch == pytest.approx(snap.pitch)

    yaw_err_deg = abs(math.degrees(wrap_angle(ekf.pose[2] - psi_dot_true * 2.0)))
    assert yaw_err_deg < 0.5
    expected_sin_tilt = math.sin(math.acos(math.cos(theta) * math.cos(phi)))
    assert abs(last_sin_tilt - expected_sin_tilt) < 0.02

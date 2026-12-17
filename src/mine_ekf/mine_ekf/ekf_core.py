"""Six-state stochastic-cloning EKF with online calibration and degeneracy weighting.

Core state:
    x6 = [x, y, psi, s_w, B_eff, b_g]^T
Augmented stochastic-cloning state (for incremental LiDAR delta_pose updates):
    x9 = [x, y, psi, s_w, B_eff, b_g, x_c, y_c, psi_c]^T

where:
    x, y, psi : planar robot pose in odom (m, m, rad)
    s_w       : wheel speed scale factor (dimensionless; true ~ 1/1.04 = 0.96154)
    B_eff     : effective skid-steer track width (m; nominal = 0.555 * 1.875 = 1.040625)
    b_g       : IMU z-axis gyroscope bias (rad/s; injected = +0.005)
    x_c, y_c, psi_c : cloned pose from the previous LiDAR scan timestamp
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Callable

import numpy as np

# Husky A200 defaults from clearpath control.yaml + mine_sim/scripts/run_sim.sh
DEFAULT_WHEEL_RADIUS_NOM = 0.1651 * 1.04  # 0.171704 m
DEFAULT_TRACK_WIDTH_NOM = 0.555 * 1.875   # 1.040625 m

IDX_X = 0
IDX_Y = 1
IDX_PSI = 2
IDX_SW = 3
IDX_BEFF = 4
IDX_BG = 5
IDX_XC = 6
IDX_YC = 7
IDX_PSIC = 8

DegeneracyFn = Callable[[np.ndarray, int, float, float], np.ndarray]


def wrap_angle(angle: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def accel_to_sin_tilt(ax: float, ay: float, az: float) -> float:
    """Return sin(tilt) in [0, 1] from body-frame specific force vector."""
    if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az)):
        return 0.0
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    if norm <= 1.0:
        return 0.0
    cos_t = max(-1.0, min(1.0, az / norm))
    return math.sqrt(max(0.0, 1.0 - cos_t * cos_t))


def quat_to_yaw(x: float, y: float, z: float, w: float) -> float:
    """Extract planar yaw from quaternion (x, y, z, w)."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def yaw_to_quat(yaw: float) -> tuple[float, float, float, float]:
    """Convert planar yaw to quaternion (x, y, z, w)."""
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


@dataclass
class EkfSnapshot:
    """Immutable state snapshot for timestamp-aligned IMU rollback/replay."""

    x: np.ndarray
    P: np.ndarray
    has_clone: bool
    last_v: float
    last_omega: float
    last_slip: bool
    last_sin_tilt: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0


@dataclass
class EkfConfig:
    """Configuration for MineEkf and ablation modes."""

    online_calibration: bool = True
    degeneracy_mode: str = "learned"  # "fixed", "handcrafted", "learned"
    weights_path: str = "/workspace/ml/weights/minet.pt"

    wheel_radius_nom: float = DEFAULT_WHEEL_RADIUS_NOM
    track_width_nom: float = DEFAULT_TRACK_WIDTH_NOM

    # Fixed LiDAR variance [var_x, var_y, var_yaw] for modes "fixed" and "calib"
    fixed_lidar_var: tuple[float, float, float] = (2.5e-5, 2.5e-5, 2.5e-5)

    # Handcrafted baseline (Method 4) parameters
    handcrafted_min_eig_threshold: float = 2200.0
    handcrafted_nominal_var: tuple[float, float, float] = (2.5e-5, 2.5e-5, 2.5e-5)
    handcrafted_degenerate_var_x: float = 1.0

    # Learned MiNet correlated-degeneracy variance scaling & s_w gate
    learned_nom_var_x: float = 1.0e-5
    learned_corr_alpha: float = 25.0
    calib_sw_max_var_x: float = 4.0e-5
    calib_sw_max_omega: float = 0.08  # rad/s max |yaw_rate| for straight-line s_w updates
    calib_sw_min_v: float = 0.15      # m/s min |speed| for reliable s_w observability

    # Process noise (continuous random-walk spectral stds)
    sigma_v_rw: float = 0.006      # m / sqrt(s) (clean wheel encoders)
    sigma_vy_rw: float = 0.04      # m / sqrt(s) (allows banked-slope lateral slide to track LiDAR)
    sigma_omega_rw: float = 0.004  # rad / sqrt(s) (matching 0.002 rad/s gyro)
    slip_noise_mult: float = 20.0  # inflates v std to ~0.12 m/sqrt(s) during slip
    slope_tilt_sin_thresh: float = 0.052  # ~3.0 deg; ignore small floor vibration
    sigma_v_tilt_gain: float = 4.0        # m/sqrt(s) per unit (sin_tilt - thresh) for 4-wheel wheelspin
    slope_lidar_var_x_cap: float = 0.005   # m^2 max forward LiDAR var on steep ramps

    # Online parameter random-walk spectral stds (when online_calibration=True)
    attitude_tau: float = 0.5      # s complementary filter time constant for 3D roll/pitch

    # Online parameter random-walk spectral stds (when online_calibration=True)
    sigma_sw_rw: float = 2e-4      # 1 / sqrt(s) while moving
    sigma_beff_rw: float = 0.03    # m / sqrt(s) while turning
    sigma_beff_idle_rw: float = 5e-4
    sigma_bg_rw: float = 2e-4      # rad/s / sqrt(s) while moving (refines ZUPT bias via LiDAR)
    sigma_bg_idle_rw: float = 2e-5 # rad/s / sqrt(s) while stationary (even ZUPT averaging)

    # Initial parameter uncertainties (1-sigma)
    init_std_sw: float = 0.06
    init_std_beff: float = 0.25
    init_std_bg: float = 0.05

    # Gating & calibration thresholds
    slip_yaw_rate_thresh: float = 0.15  # rad/s |omega_wheel - omega_gyro|
    nis_gate_lidar: float = 16.27       # chi2(df=3, p=0.999)
    zupt_wheel_thresh: float = 0.02     # rad/s max wheel angular speed
    zupt_max_omega: float = 0.025       # rad/s max |omega_meas| to treat as stationary
    zupt_std: float = 0.005             # rad/s stationary gyro std
    zupt_nis_gate: float = 9.0          # 1-DOF 3-sigma chi2 gate for ZUPT

    b_eff_min_omega: float = 0.15       # rad/s minimum turn rate to observe B_eff
    b_eff_min_dv: float = 0.08          # m/s minimum (v_R - v_L)
    b_eff_max_slip: float = 0.35        # rad/s reject slip from B_eff update
    b_eff_meas_std: float = 0.06        # rad/s yaw-rate residual std
    b_eff_nis_gate: float = 9.0         # 1-DOF chi2 gate

    # Parameter safety bounds
    sw_bounds: tuple[float, float] = (0.85, 1.15)
    beff_bounds: tuple[float, float] = (0.45, 2.50)
    bg_bounds: tuple[float, float] = (-0.10, 0.10)

    # Minimum LiDAR variance floor for numerical stability
    min_lidar_var: tuple[float, float, float] = (2e-6, 2e-6, 4e-6)

    @classmethod
    def from_mode(cls, mode: str, **overrides) -> EkfConfig:
        """Create config preset for one of the 4 EKF ablation modes."""
        key = mode.strip().lower()
        if key == "fixed":
            base = dict(online_calibration=False, degeneracy_mode="fixed")
        elif key == "calib":
            base = dict(online_calibration=True, degeneracy_mode="fixed")
        elif key == "handcrafted":
            base = dict(online_calibration=True, degeneracy_mode="handcrafted")
        elif key == "learned":
            base = dict(online_calibration=True, degeneracy_mode="learned")
        else:
            raise ValueError(
                f"Unknown EKF mode '{mode}'. Expected 'fixed', 'calib', 'handcrafted', or 'learned'."
            )
        base.update(overrides)
        return cls(**base)


def compute_F(
    x: np.ndarray,
    dt: float,
    v_raw: float,
    omega_meas: float,
    bg_scale: float = 1.0,
) -> np.ndarray:
    """Analytical 9x9 state-transition Jacobian df/dx for midpoint planar kinematics."""
    psi = float(x[IDX_PSI])
    s_w = float(x[IDX_SW])
    b_g = float(x[IDX_BG])

    v = s_w * v_raw
    omega_g = omega_meas - bg_scale * b_g
    psi_mid = psi + 0.5 * omega_g * dt
    c_m = math.cos(psi_mid)
    s_m = math.sin(psi_mid)

    F = np.eye(9, dtype=np.float64)
    F[IDX_X, IDX_PSI] = -v * dt * s_m
    F[IDX_X, IDX_SW] = v_raw * dt * c_m
    F[IDX_X, IDX_BG] = 0.5 * v * (dt ** 2) * s_m * bg_scale

    F[IDX_Y, IDX_PSI] = v * dt * c_m
    F[IDX_Y, IDX_SW] = v_raw * dt * s_m
    F[IDX_Y, IDX_BG] = -0.5 * v * (dt ** 2) * c_m * bg_scale

    F[IDX_PSI, IDX_BG] = -bg_scale * dt
    return F


def predict_state(
    x: np.ndarray,
    dt: float,
    v_raw: float,
    omega_meas: float,
    bg_scale: float = 1.0,
) -> np.ndarray:
    """Nonlinear 9-state midpoint propagation (cloned pose stays constant)."""
    x_next = x.copy()
    psi = float(x[IDX_PSI])
    s_w = float(x[IDX_SW])
    b_g = float(x[IDX_BG])

    v = s_w * v_raw
    omega_g = omega_meas - bg_scale * b_g
    psi_mid = psi + 0.5 * omega_g * dt

    x_next[IDX_X] = x[IDX_X] + v * dt * math.cos(psi_mid)
    x_next[IDX_Y] = x[IDX_Y] + v * dt * math.sin(psi_mid)
    x_next[IDX_PSI] = wrap_angle(psi + omega_g * dt)
    return x_next


def compute_H_rel(x: np.ndarray) -> np.ndarray:
    """Analytical 3x9 Jacobian of body-frame relative LiDAR delta_pose measurement."""
    dx_w = float(x[IDX_X] - x[IDX_XC])
    dy_w = float(x[IDX_Y] - x[IDX_YC])
    psi_c = float(x[IDX_PSIC])
    c = math.cos(psi_c)
    s = math.sin(psi_c)

    H = np.zeros((3, 9), dtype=np.float64)
    # h_x = c*dx_w + s*dy_w
    H[0, IDX_X] = c
    H[0, IDX_Y] = s
    H[0, IDX_XC] = -c
    H[0, IDX_YC] = -s
    H[0, IDX_PSIC] = -s * dx_w + c * dy_w

    # h_y = -s*dx_w + c*dy_w
    H[1, IDX_X] = -s
    H[1, IDX_Y] = c
    H[1, IDX_XC] = s
    H[1, IDX_YC] = -c
    H[1, IDX_PSIC] = -c * dx_w - s * dy_w

    # h_yaw = psi - psi_c
    H[2, IDX_PSI] = 1.0
    H[2, IDX_PSIC] = -1.0
    return H


def predict_rel_measurement(x: np.ndarray) -> np.ndarray:
    """Predicted body-frame scan-to-scan displacement [dx, dy, dyaw] from clone to current."""
    dx_w = float(x[IDX_X] - x[IDX_XC])
    dy_w = float(x[IDX_Y] - x[IDX_YC])
    psi_c = float(x[IDX_PSIC])
    c = math.cos(psi_c)
    s = math.sin(psi_c)
    return np.array(
        [
            c * dx_w + s * dy_w,
            -s * dx_w + c * dy_w,
            wrap_angle(float(x[IDX_PSI]) - psi_c),
        ],
        dtype=np.float64,
    )


def compute_H_yaw(x: np.ndarray, dv_raw: float) -> np.ndarray:
    """Analytical 1x9 Jacobian for wheel-vs-gyro track-width update h = s_w*dv_raw/B_eff + b_g."""
    s_w = float(x[IDX_SW])
    b_eff = float(x[IDX_BEFF])
    H = np.zeros((1, 9), dtype=np.float64)
    H[0, IDX_SW] = dv_raw / b_eff
    H[0, IDX_BEFF] = -s_w * dv_raw / (b_eff * b_eff)
    H[0, IDX_BG] = 1.0
    return H


def compute_H_zupt() -> np.ndarray:
    """Analytical 1x9 Jacobian for stationary gyro ZUPT h = b_g."""
    H = np.zeros((1, 9), dtype=np.float64)
    H[0, IDX_BG] = 1.0
    return H


def _ensure_repo_on_syspath() -> None:
    """Ensure the repository root (containing `ml/`) is importable."""
    candidates = [Path("/workspace"), Path(__file__).resolve().parents[3]]
    for root in candidates:
        if (root / "ml" / "models").is_dir():
            root_str = str(root)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            return


def build_degeneracy_model(config: EkfConfig) -> DegeneracyFn:
    """Construct the R_lidar(ScanMatchInfo) variance predictor for the selected mode."""
    mode = config.degeneracy_mode.strip().lower()
    if mode == "fixed":
        fixed = np.asarray(config.fixed_lidar_var, dtype=np.float64)

        def _fixed_fn(
            hessian: np.ndarray, num_correspondences: int, residual_rms: float, dt: float
        ) -> np.ndarray:
            return fixed.copy()

        return _fixed_fn

    _ensure_repo_on_syspath()
    from ml.models import DegeneracyPredictor, HandcraftedDegeneracyModel

    if mode == "handcrafted":
        model = HandcraftedDegeneracyModel(
            min_eig_threshold=config.handcrafted_min_eig_threshold,
            nominal_var_xy_yaw=config.handcrafted_nominal_var,
            degenerate_var_x=config.handcrafted_degenerate_var_x,
        )
        return model.predict_variance

    if mode == "learned":
        weights = Path(config.weights_path)
        if not weights.is_file():
            fallback = Path(__file__).resolve().parents[3] / "ml" / "weights" / "minet.pt"
            if fallback.is_file():
                weights = fallback
        predictor = DegeneracyPredictor.from_checkpoint(weights)
        min_var = np.asarray(config.min_lidar_var, dtype=np.float64)
        nom_var_x = float(config.learned_nom_var_x)
        corr_alpha = float(config.learned_corr_alpha)

        def _learned_scaled_fn(
            hessian: np.ndarray, num_correspondences: int, residual_rms: float, dt: float
        ) -> np.ndarray:
            var = np.asarray(
                predictor.predict_variance(hessian, num_correspondences, residual_rms, dt),
                dtype=np.float64,
            ).copy()
            # Inflate elevated forward variance to account for correlated multi-scan drift
            excess = max(0.0, float(var[0]) / nom_var_x - 1.0)
            var[0] = float(var[0]) * (1.0 + corr_alpha * excess)
            return np.clip(var, min_var, 100.0)

        return _learned_scaled_fn

    raise ValueError(
        f"Unsupported degeneracy_mode '{config.degeneracy_mode}'. "
        "Expected 'fixed', 'handcrafted', or 'learned'."
    )


class MineEkf:
    """Six-state stochastic-cloning EKF for skid-steer underground navigation."""

    def __init__(self, config: EkfConfig | None = None) -> None:
        self.cfg = config or EkfConfig()
        self.x = np.zeros(9, dtype=np.float64)
        self.x[IDX_SW] = 1.0
        self.x[IDX_BEFF] = self.cfg.track_width_nom
        self.x[IDX_BG] = 0.0

        self.P = np.zeros((9, 9), dtype=np.float64)
        self.P[IDX_X, IDX_X] = 1e-4
        self.P[IDX_Y, IDX_Y] = 1e-4
        self.P[IDX_PSI, IDX_PSI] = 1e-4
        if self.cfg.online_calibration:
            self.P[IDX_SW, IDX_SW] = self.cfg.init_std_sw ** 2
            self.P[IDX_BEFF, IDX_BEFF] = self.cfg.init_std_beff ** 2
            self.P[IDX_BG, IDX_BG] = self.cfg.init_std_bg ** 2
        self.P[6:, 6:] = self.P[:3, :3].copy()

        self.has_clone = False
        self.last_v = 0.0
        self.last_omega = 0.0
        self.last_slip = False
        self.last_sin_tilt = 0.0
        self.roll = 0.0
        self.pitch = 0.0

    def snapshot(self) -> EkfSnapshot:
        """Capture full EKF state for rollback/replay."""
        return EkfSnapshot(
            x=self.x.copy(),
            P=self.P.copy(),
            has_clone=self.has_clone,
            last_v=self.last_v,
            last_omega=self.last_omega,
            last_slip=self.last_slip,
            last_sin_tilt=self.last_sin_tilt,
            roll=self.roll,
            pitch=self.pitch,
        )

    def restore(self, snap: EkfSnapshot) -> None:
        """Restore EKF state from a previously captured snapshot."""
        self.x = snap.x.copy()
        self.P = snap.P.copy()
        self.has_clone = snap.has_clone
        self.last_v = snap.last_v
        self.last_omega = snap.last_omega
        self.last_slip = snap.last_slip
        self.last_sin_tilt = snap.last_sin_tilt
        self.roll = snap.roll
        self.pitch = snap.pitch

    def _clamp_params(self) -> None:
        if not self.cfg.online_calibration:
            self.x[IDX_SW] = 1.0
            self.x[IDX_BEFF] = self.cfg.track_width_nom
            self.x[IDX_BG] = 0.0
            return
        self.x[IDX_SW] = float(np.clip(self.x[IDX_SW], *self.cfg.sw_bounds))
        self.x[IDX_BEFF] = float(np.clip(self.x[IDX_BEFF], *self.cfg.beff_bounds))
        self.x[IDX_BG] = float(np.clip(self.x[IDX_BG], *self.cfg.bg_bounds))

    def clone_pose(self) -> None:
        """Clone current (x, y, psi) into state[6:9] with decoupled calibration cross-covariance."""
        P6 = self.P[:6, :6].copy()
        # Decouple accumulated global pose from calibration parameters at each re-clone
        # so a single 0.1 s relative scan innovation cannot retroactively rewrite tens of
        # meters of past pose history (K[0,0] > 1), while preserving exact 0.1 s
        # incremental sensitivity for s_w and b_g over the upcoming scan interval.
        P6[:3, 3:6] = 0.0
        P6[3:6, :3] = 0.0
        J = np.zeros((9, 6), dtype=np.float64)
        J[:6, :6] = np.eye(6, dtype=np.float64)
        J[6:9, :3] = np.eye(3, dtype=np.float64)
        self.P = J @ P6 @ J.T
        self.P = 0.5 * (self.P + self.P.T)
        self.x[6:9] = self.x[:3]
        self.has_clone = True

    def _joseph_update(
        self,
        z_err: np.ndarray,
        H: np.ndarray,
        R: np.ndarray,
        freeze_sw: bool = False,
        update_pose: bool = True,
        only_index: int | None = None,
    ) -> float:
        """Apply Joseph-form Kalman measurement update and return NIS."""
        S = H @ self.P @ H.T + R
        S = 0.5 * (S + S.T)
        S_inv_err = np.linalg.solve(S, z_err)
        nis = float(z_err.T @ S_inv_err)
        K = np.linalg.solve(S.T, (self.P @ H.T).T).T  # P H^T S^{-1}
        if only_index is not None:
            k_keep = K[only_index, :].copy()
            K[:, :] = 0.0
            K[only_index, :] = k_keep
        else:
            if freeze_sw:
                K[IDX_SW, :] = 0.0
            if not update_pose:
                K[:3, :] = 0.0
                K[6:9, :] = 0.0

        self.x = self.x + K @ z_err
        self.x[IDX_PSI] = wrap_angle(float(self.x[IDX_PSI]))
        self.x[IDX_PSIC] = wrap_angle(float(self.x[IDX_PSIC]))
        self._clamp_params()

        I_KH = np.eye(9, dtype=np.float64) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        if not self.cfg.online_calibration:
            self.P[3:6, :] = 0.0
            self.P[:, 3:6] = 0.0
        self.P = 0.5 * (self.P + self.P.T)
        return nis

    def is_stationary(
        self,
        v_raw: float,
        dv_raw: float,
        wheel_speeds: np.ndarray | list[float] | tuple[float, ...] | None = None,
    ) -> bool:
        """Check if robot wheels are stationary."""
        if wheel_speeds is not None and len(wheel_speeds) > 0:
            return float(np.max(np.abs(wheel_speeds))) < self.cfg.zupt_wheel_thresh
        return abs(v_raw) < 0.01 and abs(dv_raw) < 0.01

    def update_attitude_and_project_yaw(
        self,
        dt: float,
        wx: float,
        wy: float,
        wz: float,
        ax: float,
        ay: float,
        az: float,
        v_raw: float = 0.0,
    ) -> tuple[float, float, float]:
        """Track 3D roll/pitch via complementary filter and project body gyro onto world yaw."""
        vals = (dt, wx, wy, wz, ax, ay, az, v_raw)
        if dt <= 0.0 or not all(math.isfinite(v) for v in vals):
            return (wz if math.isfinite(wz) else 0.0, 1.0, self.last_sin_tilt)

        wz_c = wz - float(self.x[IDX_BG])
        v_est = float(self.x[IDX_SW]) * v_raw

        cp = max(0.5, math.cos(self.pitch))
        tp = math.sin(self.pitch) / cp
        s_r = math.sin(self.roll)
        c_r = math.cos(self.roll)
        phi_pred = self.roll + (wx + (wy * s_r + wz_c * c_r) * tp) * dt
        theta_pred = self.pitch + (wy * c_r - wz_c * s_r) * dt

        # Remove centripetal lateral acceleration before computing gravity direction
        ay_g = ay - v_est * wz_c
        norm_g = math.sqrt(ax * ax + ay_g * ay_g + az * az)
        if abs(norm_g - 9.81) < 1.5 and az > 1.0:
            roll_acc = math.atan2(ay_g, az)
            pitch_acc = math.atan2(-ax, math.sqrt(ay_g * ay_g + az * az))
            alpha = dt / (self.cfg.attitude_tau + dt)
            self.roll = phi_pred + alpha * (roll_acc - phi_pred)
            self.pitch = theta_pred + alpha * (pitch_acc - theta_pred)
        else:
            self.roll = phi_pred
            self.pitch = theta_pred

        self.roll = max(-0.6, min(0.6, self.roll))
        self.pitch = max(-0.6, min(0.6, self.pitch))

        cp_out = max(0.5, math.cos(self.pitch))
        omega_eff = (math.sin(self.roll) * wy + math.cos(self.roll) * wz) / cp_out
        bg_scale = math.cos(self.roll) / cp_out
        cos_tilt = math.cos(self.roll) * math.cos(self.pitch)
        sin_tilt = math.sqrt(max(0.0, 1.0 - cos_tilt * cos_tilt))
        return (omega_eff, bg_scale, sin_tilt)

    def predict(
        self,
        dt: float,
        v_raw: float,
        dv_raw: float,
        omega_meas: float,
        wheel_speeds: np.ndarray | list[float] | tuple[float, ...] | None = None,
        sin_tilt: float = 0.0,
        bg_scale: float = 1.0,
    ) -> dict[str, float | bool]:
        """Propagate state and covariance using wheel kinematics and projected gyro yaw rate."""
        if dt <= 0.0 or not math.isfinite(dt):
            return {"slip": False, "v": self.last_v, "omega_g": self.last_omega, "stationary": False}

        s_w = float(self.x[IDX_SW])
        b_eff = float(self.x[IDX_BEFF])
        b_g = float(self.x[IDX_BG])

        v = s_w * v_raw
        omega_g = omega_meas - bg_scale * b_g
        omega_w = s_w * dv_raw / b_eff
        slip_res = abs(omega_w - omega_g)
        slip = slip_res > self.cfg.slip_yaw_rate_thresh
        stationary = self.is_stationary(v_raw, dv_raw, wheel_speeds)

        psi_mid = float(self.x[IDX_PSI]) + 0.5 * omega_g * dt
        c_m = math.cos(psi_mid)
        s_m = math.sin(psi_mid)

        F = compute_F(self.x, dt, v_raw, omega_meas, bg_scale=bg_scale)
        self.x = predict_state(self.x, dt, v_raw, omega_meas, bg_scale=bg_scale)

        # Input noise Jacobian (body step perturbations [d_fwd, d_lat, d_yaw])
        G = np.zeros((9, 3), dtype=np.float64)
        G[IDX_X, 0] = c_m
        G[IDX_X, 1] = -s_m
        G[IDX_X, 2] = -0.5 * v * dt * s_m
        G[IDX_Y, 0] = s_m
        G[IDX_Y, 1] = c_m
        G[IDX_Y, 2] = 0.5 * v * dt * c_m
        G[IDX_PSI, 2] = 1.0

        tilt_s = float(max(0.0, min(1.0, sin_tilt))) if math.isfinite(sin_tilt) else 0.0
        mult = self.cfg.slip_noise_mult if slip else 1.0
        lat_mult = min(mult, 4.0)
        sigma_v_eff = self.cfg.sigma_v_rw * mult
        if not stationary and tilt_s > self.cfg.slope_tilt_sin_thresh:
            sigma_v_eff = math.hypot(
                sigma_v_eff,
                self.cfg.sigma_v_tilt_gain * (tilt_s - self.cfg.slope_tilt_sin_thresh),
            )
        var_fwd = (sigma_v_eff ** 2) * dt
        var_lat = ((self.cfg.sigma_vy_rw * lat_mult) ** 2) * dt
        var_yaw = (self.cfg.sigma_omega_rw ** 2) * dt
        if stationary:
            var_fwd *= 0.05
            var_lat *= 0.05
            var_yaw *= 0.25
        Q_u = np.diag([var_fwd, var_lat, var_yaw])

        Q = G @ Q_u @ G.T
        if self.cfg.online_calibration:
            moving = not stationary and abs(v_raw) > 0.05
            turning = not stationary and not slip and abs(omega_g) > self.cfg.b_eff_min_omega
            Q[IDX_SW, IDX_SW] = ((self.cfg.sigma_sw_rw ** 2) * dt) if moving else 0.0
            q_b_std = self.cfg.sigma_beff_rw if turning else (
                self.cfg.sigma_beff_idle_rw if not stationary else 0.0
            )
            Q[IDX_BEFF, IDX_BEFF] = (q_b_std ** 2) * dt
            q_bg_std = self.cfg.sigma_bg_idle_rw if stationary else self.cfg.sigma_bg_rw
            Q[IDX_BG, IDX_BG] = (q_bg_std ** 2) * dt

        self.P = F @ self.P @ F.T + Q
        if not self.cfg.online_calibration:
            self.P[3:6, :] = 0.0
            self.P[:, 3:6] = 0.0
        self.P = 0.5 * (self.P + self.P.T)

        self.last_v = v
        self.last_omega = omega_g
        self.last_slip = slip
        self.last_sin_tilt = tilt_s
        return {"slip": slip, "slip_res": slip_res, "v": v, "omega_g": omega_g, "stationary": stationary}

    def update_zupt(self, omega_meas: float) -> float | None:
        """Observe gyro bias directly while stationary (true omega = 0)."""
        if not self.cfg.online_calibration:
            return None
        if abs(omega_meas) > self.cfg.zupt_max_omega:
            return None
        H = compute_H_zupt()
        err = float(omega_meas - float(self.x[IDX_BG]))
        R_val = self.cfg.zupt_std ** 2
        S_val = float(self.P[IDX_BG, IDX_BG]) + R_val
        if (err * err) / S_val > self.cfg.zupt_nis_gate:
            return None
        z_err = np.array([err], dtype=np.float64)
        R = np.array([[R_val]], dtype=np.float64)
        return self._joseph_update(z_err, H, R, only_index=IDX_BG)

    def update_track_width(self, dv_raw: float, omega_meas: float) -> float | None:
        """Update effective track width B_eff during clean turns without slip."""
        if not self.cfg.online_calibration or self.last_slip:
            return None
        omega_g = omega_meas - float(self.x[IDX_BG])
        if abs(omega_g) < self.cfg.b_eff_min_omega or abs(dv_raw) < self.cfg.b_eff_min_dv:
            return None
        omega_w = float(self.x[IDX_SW]) * dv_raw / float(self.x[IDX_BEFF])
        if omega_w * omega_g <= 0.0:
            return None
        if abs(omega_w - omega_g) > self.cfg.b_eff_max_slip:
            return None

        H = compute_H_yaw(self.x, dv_raw)
        pred = omega_w + float(self.x[IDX_BG])
        z_err = np.array([omega_meas - pred], dtype=np.float64)
        R = np.array([[self.cfg.b_eff_meas_std ** 2]], dtype=np.float64)

        S = float((H @ self.P @ H.T + R)[0, 0])
        nis = float((z_err[0] ** 2) / S)
        if nis > self.cfg.b_eff_nis_gate:
            return None
        return self._joseph_update(z_err, H, R, only_index=IDX_BEFF)

    def update_lidar(
        self,
        dx: float,
        dy: float,
        dyaw: float,
        r_diag: np.ndarray | tuple[float, float, float],
    ) -> dict[str, float | bool]:
        """Fuse incremental body-frame LiDAR delta_pose with adaptive covariance and NIS gate."""
        if not self.has_clone:
            self.clone_pose()
            return {"accepted": False, "first_scan": True, "nis": 0.0}

        if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dyaw)):
            self.clone_pose()
            return {"accepted": False, "first_scan": False, "nis": float("inf")}

        r_arr = np.asarray(r_diag, dtype=np.float64).reshape(3)
        r_min = np.asarray(self.cfg.min_lidar_var, dtype=np.float64)
        r_arr = np.maximum(np.nan_to_num(r_arr, nan=100.0, posinf=100.0, neginf=100.0), r_min)
        on_steep_slope = self.last_sin_tilt > self.cfg.slope_tilt_sin_thresh
        if on_steep_slope:
            r_arr[0] = min(r_arr[0], self.cfg.slope_lidar_var_x_cap)
        R = np.diag(r_arr)

        H = compute_H_rel(self.x)
        h = predict_rel_measurement(self.x)
        z_err = np.array(
            [dx - h[0], dy - h[1], wrap_angle(dyaw - h[2])],
            dtype=np.float64,
        )

        S = H @ self.P @ H.T + R
        S = 0.5 * (S + S.T)
        nis = float(z_err.T @ np.linalg.solve(S, z_err))

        if self.cfg.nis_gate_lidar > 0.0 and nis > self.cfg.nis_gate_lidar:
            self.clone_pose()
            return {"accepted": False, "first_scan": False, "nis": nis}

        freeze_sw = bool(
            r_arr[0] > self.cfg.calib_sw_max_var_x
            or self.last_slip
            or on_steep_slope
            or abs(self.last_omega) > self.cfg.calib_sw_max_omega
            or abs(self.last_v) < self.cfg.calib_sw_min_v
        )
        self._joseph_update(z_err, H, R, freeze_sw=freeze_sw)
        self.clone_pose()
        return {"accepted": True, "first_scan": False, "nis": nis}

    @property
    def pose(self) -> tuple[float, float, float]:
        return (float(self.x[IDX_X]), float(self.x[IDX_Y]), float(self.x[IDX_PSI]))

    @property
    def calib_params(self) -> tuple[float, float, float]:
        """Return (s_w, B_eff, b_g)."""
        return (float(self.x[IDX_SW]), float(self.x[IDX_BEFF]), float(self.x[IDX_BG]))

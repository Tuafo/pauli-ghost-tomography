"""Breakthrough 1: Passive Unforced Ghost Discovery (Fluctuation-Dissipation Operator I).

Discovers hidden conservative/underdamped dark bodies behind a high-dimensional passive
viscoelastic thermal Debye bath (N_bath = 200+ modes) with ZERO known active forcing u(t)!

Mathematical foundation:
  Under unknown stationary thermal / ambient / colored noise forcing xi(t), the visible
  velocity autocorrelation C_vv(tau) = E[v(t + tau) v(t)^T] and cross-correlation
  C_qv(tau) = E[q(t + tau) v(t)^T] obey the exact causal Mori-Zwanzig Volterra-Renewal
  equation (by the 2nd Fluctuation-Dissipation Theorem, where equal-time bath & dark
  adiabatic displacements are orthogonal to visible state (q_v(t), v(t))):

      d/dtau C_vv(tau) = -K_eff C_qv(tau) - Gamma_v C_vv(tau) - int_0^tau M(s) C_vv(tau - s) ds

  Equivalently, for pose-only noisy observations q_obs(t) = q_v(t) + eps_q(t) (NO velocity
  sensor and ZERO finite-difference derivatives on noisy poses!), the position autocorrelation
  C_qq(tau) = E[q_obs(t + tau) q_obs(t)^T] has ZERO measurement-noise bias for all tau >= dt,
  its single lag-0 variance spike sigma_q^2 is removed via 6th-order even parabolic extrapolation
  (providing a zero-oracle estimate of sigma_q), and C_qq(tau) satisfies the exact C^1-padded
  weak-form Volterra-Renewal equation integrated by parts against Analytic-C^4 test windows.

  Moreover, unknown colored Ornstein-Uhlenbeck ambient noise (rate gamma_c > 0) adds a strictly
  positive completely monotone exponential term +c * exp(-gamma_c * tau) to M_app(tau) for any
  underdamped visible oscillator (gamma_c^2 - Gamma_v * gamma_c + K_v > 0), preserving
  Bernstein-Widder positivity K_HK >= 0 with ZERO false positives!

  The extracted causal memory kernel M_{1:2L} on two disjoint trajectory blocks feeds directly
  into Paper 1's EXACT Pauli-Krein Indefinite Hankel Theorem (Operator II: `pauli_krein_hankel`)
  and Kung-Pencil / Kung Symplectic RTS Observer (Operator III) with ZERO force u(t) anywhere!

Strict safety & integrity invariants:
  - ZERO force u(t) / xi(t) arguments anywhere in `PassiveFDTGhostTomography`.
  - ZERO `.clamp()` or `.clip()` calls anywhere in this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import signal
from scipy.linalg import expm

from .pauli_krein import (
    KungDecomposition,
    KungSymplecticObserver,
    PauliKreinResult,
    _rts_kalman_smoother,
    compute_bath_drag,
    kung_pencil_decompose,
    pauli_krein_hankel,
)
from .real_hardware import build_analytic_c4_window
from .volterra_resolvent import _solve_lower_bounded_qp


def _to_block_3d(arr: np.ndarray, min_blocks: int = 2) -> np.ndarray:
    """Normalize (T,), (E, T), or (E, T, d_v) into (E_blocks, T_block, d_v) with E_blocks >= min_blocks."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :, None]
    elif a.ndim == 2:
        a = a[:, :, None]
    elif a.ndim != 3:
        raise ValueError(f"Expected 1D, 2D, or 3D trajectory array, got shape {a.shape}")
    E, T, d_v = a.shape
    if E < min_blocks:
        # Partition a single long stationary trajectory into disjoint contiguous blocks
        n_seg = max(min_blocks, 2)
        seg_len = T // n_seg
        if seg_len < 16:
            raise ValueError(f"Trajectory length T={T} too short to split into {n_seg} disjoint blocks")
        a = a[:, : n_seg * seg_len, :].reshape(E * n_seg, seg_len, d_v)
    return a


def _xcorr_matrix_fft(A: np.ndarray, B: np.ndarray, max_lag: int) -> np.ndarray:
    """Unbiased FFT cross-correlation C[tau, i, j] = E[A(t + tau, i) B(t, j)] for tau = 0..max_lag.

    A, B have shape (E, T, d_v). Returns array of shape (max_lag + 1, d_v, d_v).
    """
    E, T, d_v = A.shape
    if max_lag >= T - 2:
        raise ValueError(f"max_lag={max_lag} must be strictly less than T-2={T - 2}")
    n_fft = 1 << (2 * T - 1).bit_length()
    Fa = np.fft.rfft(A, n=n_fft, axis=1)  # (E, F, d_v)
    Fb = np.fft.rfft(B, n=n_fft, axis=1)
    counts = np.arange(T, T - max_lag - 1, -1, dtype=np.float64)  # (max_lag + 1,)
    C = np.empty((max_lag + 1, d_v, d_v), dtype=np.float64)
    for ci in range(d_v):
        for cj in range(d_v):
            cc = np.fft.irfft(Fa[:, :, ci] * np.conj(Fb[:, :, cj]), n=n_fft, axis=1)[:, : max_lag + 1]
            C[:, ci, cj] = np.mean(cc, axis=0) / counts
    return C


def _solve_trapezoidal_volterra_1d(
    Cvv: np.ndarray,
    Cqv: np.ndarray,
    Cqq: np.ndarray,
    dt: float,
    L: int,
    pad: int = 20,
    reg_m1: float = 1e-6,
    reg_m0: float = 1e-4,
    reg_d2: float = 0.025,
) -> tuple[float, float, np.ndarray]:
    """Solve 1D exact 2nd-order trapezoidal causal Volterra-Renewal equation on over-padded horizon.

    Solves jointly for (K_eff, Gamma_v >= 0, M_{1 : 2L + pad}) using BOTH the velocity renewal channel
      d/dtau C_vv = -K_eff C_qv - Gamma_v C_vv - int_0^tau M(s) C_vv(tau - s) ds
    and the position-velocity renewal channel
      d/dtau C_vq = -K_eff C_qq - Gamma_v C_vq - int_0^tau M(s) C_vq(tau - s) ds
    (where C_vq = -C_qv by stationarity / time-reversal symmetry), then slices the well-conditioned
    interior prefix M_{1:2L} (zero tail truncation error!).
    """
    nM_keep = 2 * int(L)
    nM = nM_keep + int(pad)
    Cvq = -Cqv

    def _build_channel(C_lhs: np.ndarray, C_q: np.ndarray, C_v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.zeros((nM, 2 + nM), dtype=np.float64)
        y = np.zeros(nM, dtype=np.float64)
        for k in range(nM):
            y[k] = (C_lhs[k + 1] - C_lhs[k]) / dt
            X[k, 0] = -0.5 * (C_q[k] + C_q[k + 1])
            X[k, 1] = -0.5 * (C_v[k] + C_v[k + 1])
            # Average of endpoint causal trapezoidal integrals I_k and I_{k+1}
            for l in range(1, k + 1):
                w = 0.5 if l == k else 1.0
                X[k, 2 + (l - 1)] -= 0.5 * dt * w * C_v[k - l]
            for l in range(1, k + 2):
                w = 0.5 if l == k + 1 else 1.0
                X[k, 2 + (l - 1)] -= 0.5 * dt * w * C_v[k + 1 - l]
        return X, y

    X1, y1 = _build_channel(Cvv, Cqv, Cvv)
    X2, y2 = _build_channel(Cvq, Cqq, Cvq)
    s_v = max(abs(float(Cvv[0])), 1e-12)
    s_q = max(abs(float(Cqq[0])), 1e-12)
    X = np.vstack([X1 / s_v, X2 / s_q])
    y = np.concatenate([y1 / s_v, y2 / s_q])

    reg = np.empty(2 + nM, dtype=np.float64)
    reg[:2] = 1e-7
    reg[2] = float(reg_m1)
    reg[3:] = float(reg_m0)
    A = X.T @ X + np.diag(reg)
    if nM >= 4 and reg_d2 > 0.0:
        # Lag-1 decoupled Sobolev H^2 smoothness on M_{2:nM} (exact Paper-1 convention!)
        D2 = np.diff(np.eye(nM - 1, dtype=np.float64), n=2, axis=0)
        A[3:, 3:] += float(reg_d2) * (D2.T @ D2)

    theta = _solve_lower_bounded_qp(A, X.T @ y, {1: 0.0})
    return float(theta[0]), float(theta[1]), theta[2 : 2 + nM_keep]


def _solve_pose_weak_volterra_1d(
    Cqq_raw: np.ndarray,
    dt: float,
    L: int,
    pad: int = 20,
    window: int = 6,
    reg_m1: float = 1e-6,
    reg_m0: float = 1e-4,
    reg_d2: float = 0.025,
) -> tuple[float, float, np.ndarray, float]:
    """Solve 1D pose-only Even-Reflected Analytic-C^4 Weak-Form Volterra-Renewal (ZERO FD on Q!).

    1. Removes white sensor noise spike sigma_q^2 at lag 0 via 6th-order even parabolic extrapolation
       from lags 1, 2, 3: c0_clean = (15 C[1] - 6 C[2] + C[3]) / 10 (O(dt^6) accurate!).
    2. Exploits exact time-reversal even symmetry C_qq(-tau) = C_qq(tau) to build a C^inf-smooth
       even reflection across tau = 0 (ZERO second-derivative corner artifact at tau = 0!).
    3. Convolves against Analytic-C^4 test windows (psi, d1psi, d2psi) to obtain smooth weak-form
       (Cqq_w, Cqv_w, Cvv_w) with ZERO differentiation of noisy poses Q_obs, then feeds directly
       into `_solve_trapezoidal_volterra_1d`.
    """
    nM_keep = 2 * int(L)
    nM = nM_keep + int(pad)
    W = int(window)
    if W % 2 != 0:
        W += 1
    half_w = W // 2

    c0_clean = (15.0 * float(Cqq_raw[1]) - 6.0 * float(Cqq_raw[2]) + float(Cqq_raw[3])) / 10.0
    est_sigma_q = float(np.sqrt(max(float(Cqq_raw[0]) - c0_clean, 0.0)))
    Cqq = Cqq_raw.copy()
    Cqq[0] = c0_clean

    # Smooth even reflection across tau = 0: C_even[-k] = C_qq[k]
    C_even = np.concatenate([Cqq[half_w:0:-1], Cqq])
    psi, d1psi, d2psi = build_analytic_c4_window(W, dt)

    sw = np.lib.stride_tricks.sliding_window_view(C_even, W + 1)
    Cqq_w = sw[: nM + 2] @ psi
    Cqv_w = sw[: nM + 2] @ d1psi
    Cqv_w[0] = 0.0
    Cvv_w = -(sw[: nM + 2] @ d2psi)

    k_eff, g_eff, M_keep = _solve_trapezoidal_volterra_1d(
        Cvv_w,
        Cqv_w,
        Cqq_w,
        dt=dt,
        L=L,
        pad=pad,
        reg_m1=reg_m1,
        reg_m0=reg_m0,
        reg_d2=reg_d2,
    )
    return k_eff, g_eff, M_keep, est_sigma_q


@dataclass
class PassiveFDTFit:
    """Complete output of Passive Fluctuation-Dissipation Ghost Tomography (ZERO known u(t)!)."""

    mode: str                       # "velocity" or "pose_weak_form"
    K_eff: np.ndarray               # (d_v, d_v) renormalized visible stiffness
    Gamma_v: np.ndarray             # (d_v, d_v) passive visible Markov damping (>= 0)
    M: np.ndarray                   # (2L, d_v, d_v) split-averaged causal memory kernel
    M_split1: np.ndarray            # (2L, d_v, d_v) split-1 kernel
    M_split2: np.ndarray            # (2L, d_v, d_v) split-2 kernel
    pk: PauliKreinResult            # Operator II output (exact Paper-1 pauli_krein_hankel)
    kung: KungDecomposition         # Operator III output (exact Paper-1 kung_pencil_decompose)
    dt: float
    L: int
    d_v: int
    est_obs_noise_q: float          # Zero-oracle lag-0 parabolic observation noise std estimate
    C_vv: np.ndarray | None         # (n_lag, d_v, d_v) empirical velocity autocorrelation (if available)
    C_qq: np.ndarray                # (n_lag, d_v, d_v) empirical position autocorrelation


class PassiveFDTGhostTomography:
    """Breakthrough 1: Zero-Backprop Passive Fluctuation-Dissipation Pauli-Krein Operator.

    Discovers, counts, characterizes, and blindly reconstructs hidden conservative dark bodies
    behind a high-dimensional passive thermal Debye bath with ZERO known external force u(t)!

    Architectural guarantee: NO method in this class accepts any force `u(t)` or `xi(t)` input.
    """

    def __init__(
        self,
        L: int = 46,
        pad: int = 20,
        c_alpha: float = 2.0,
        lag_start: int = 2,
        weak_window: int = 6,
        reg_m1: float = 1e-6,
        reg_m0: float = 1e-4,
        reg_d2: float = 0.025,
    ):
        self.L = int(L)
        self.pad = int(pad)
        self.c_alpha = float(c_alpha)
        self.lag_start = int(lag_start)
        self.weak_window = int(weak_window)
        self.reg_m1 = float(reg_m1)
        self.reg_m0 = float(reg_m0)
        self.reg_d2 = float(reg_d2)

    def _fit_single_split_velocity(
        self, Q_blk: np.ndarray, V_blk: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Solve causal Volterra-Renewal on one stationary block split (Q_blk, V_blk)."""
        _, _, d_v = Q_blk.shape
        nM_keep = 2 * self.L
        max_lag = nM_keep + self.pad + 1

        Cvv = _xcorr_matrix_fft(V_blk, V_blk, max_lag)
        Cqq = _xcorr_matrix_fft(Q_blk, Q_blk, max_lag)
        Cqv_raw = _xcorr_matrix_fft(Q_blk, V_blk, max_lag)
        Cvq_raw = _xcorr_matrix_fft(V_blk, Q_blk, max_lag)
        # Time-reversal antisymmetrization cuts finite-sample variance of C_qv by 2x
        Cqv = 0.5 * (Cqv_raw - np.swapaxes(Cvq_raw, 1, 2))
        Cqv[0] = 0.0

        # Estimate observation noise floor on Q via lag-0 parabolic check
        est_sig_vals: list[float] = []
        K_eff = np.zeros((d_v, d_v), dtype=np.float64)
        Gamma_v = np.zeros((d_v, d_v), dtype=np.float64)
        M = np.zeros((nM_keep, d_v, d_v), dtype=np.float64)

        for ci in range(d_v):
            c0_clean = (15.0 * Cqq[1, ci, ci] - 6.0 * Cqq[2, ci, ci] + Cqq[3, ci, ci]) / 10.0
            est_sig_vals.append(float(np.sqrt(max(float(Cqq[0, ci, ci]) - float(c0_clean), 0.0))))
            k_i, g_i, m_i = _solve_trapezoidal_volterra_1d(
                Cvv[:, ci, ci],
                Cqv[:, ci, ci],
                Cqq[:, ci, ci],
                dt=dt,
                L=self.L,
                pad=self.pad,
                reg_m1=self.reg_m1,
                reg_m0=self.reg_m0,
                reg_d2=self.reg_d2,
            )
            K_eff[ci, ci] = k_i
            Gamma_v[ci, ci] = g_i
            M[:, ci, ci] = m_i

        return K_eff, Gamma_v, M, Cvv, Cqq, float(np.mean(est_sig_vals))

    def _fit_single_split_pose(
        self, Q_blk: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Solve pose-only Analytic-C^4 weak-form Volterra-Renewal on one stationary block split."""
        _, _, d_v = Q_blk.shape
        nM_keep = 2 * self.L
        max_lag = nM_keep + self.pad + self.weak_window + 2
        Cqq = _xcorr_matrix_fft(Q_blk, Q_blk, max_lag)

        K_eff = np.zeros((d_v, d_v), dtype=np.float64)
        Gamma_v = np.zeros((d_v, d_v), dtype=np.float64)
        M = np.zeros((nM_keep, d_v, d_v), dtype=np.float64)
        sig_list: list[float] = []

        for ci in range(d_v):
            k_i, g_i, m_i, sig_i = _solve_pose_weak_volterra_1d(
                Cqq[:, ci, ci],
                dt=dt,
                L=self.L,
                pad=self.pad,
                window=self.weak_window,
                reg_m1=self.reg_m1,
                reg_m0=self.reg_m0,
                reg_d2=self.reg_d2,
            )
            K_eff[ci, ci] = k_i
            Gamma_v[ci, ci] = g_i
            M[:, ci, ci] = m_i
            sig_list.append(sig_i)

        return K_eff, Gamma_v, M, Cqq, float(np.mean(sig_list))

    def fit(self, Q: np.ndarray, V: np.ndarray, dt: float) -> PassiveFDTFit:
        """Fit Passive FDT Operator I -> Operator II (Pauli-Krein) -> Operator III (Kung) from (Q, V).

        Uses 2-fold split cross-validation across disjoint stationary trajectory blocks for exact
        non-parametric split-calibrated null threshold tau_null. ZERO force u(t) input!
        """
        Q3 = _to_block_3d(Q, min_blocks=2)
        V3 = _to_block_3d(V, min_blocks=2)
        if Q3.shape != V3.shape:
            raise ValueError(f"Q shape {Q3.shape} != V shape {V3.shape}")

        # Remove per-series static mean cleanly
        Q3 = Q3 - np.mean(Q3, axis=(0, 1), keepdims=True)
        V3 = V3 - np.mean(V3, axis=(0, 1), keepdims=True)

        half = Q3.shape[0] // 2
        K1, G1, M1, Cvv1, Cqq1, s1 = self._fit_single_split_velocity(Q3[:half], V3[:half], float(dt))
        K2, G2, M2, Cvv2, Cqq2, s2 = self._fit_single_split_velocity(Q3[half:], V3[half:], float(dt))

        pk = pauli_krein_hankel(M1, M2, c_alpha=self.c_alpha, lag_start=self.lag_start)
        M_avg = 0.5 * (M1 + M2)
        max_rank = max(6, 2 * pk.n_dark_hat + 4)
        kung = kung_pencil_decompose(M_avg, dt=float(dt), n_dark=pk.n_dark_hat, max_rank=max_rank)

        return PassiveFDTFit(
            mode="velocity",
            K_eff=0.5 * (K1 + K2),
            Gamma_v=0.5 * (G1 + G2),
            M=M_avg,
            M_split1=M1,
            M_split2=M2,
            pk=pk,
            kung=kung,
            dt=float(dt),
            L=self.L,
            d_v=Q3.shape[2],
            est_obs_noise_q=0.5 * (s1 + s2),
            C_vv=0.5 * (Cvv1 + Cvv2),
            C_qq=0.5 * (Cqq1 + Cqq2),
        )

    def fit_from_positions(self, Q_obs: np.ndarray, dt: float) -> PassiveFDTFit:
        """Pose-only weak-form Passive FDT discovery from noisy positions Q_obs ONLY (ZERO u(t), ZERO FD!)."""
        Q3 = _to_block_3d(Q_obs, min_blocks=2)
        Q3 = Q3 - np.mean(Q3, axis=(0, 1), keepdims=True)
        half = Q3.shape[0] // 2

        K1, G1, M1, Cqq1, s1 = self._fit_single_split_pose(Q3[:half], float(dt))
        K2, G2, M2, Cqq2, s2 = self._fit_single_split_pose(Q3[half:], float(dt))

        pk = pauli_krein_hankel(M1, M2, c_alpha=self.c_alpha, lag_start=self.lag_start)
        M_avg = 0.5 * (M1 + M2)
        max_rank = max(6, 2 * pk.n_dark_hat + 4)
        kung = kung_pencil_decompose(M_avg, dt=float(dt), n_dark=pk.n_dark_hat, max_rank=max_rank)

        return PassiveFDTFit(
            mode="pose_weak_form",
            K_eff=0.5 * (K1 + K2),
            Gamma_v=0.5 * (G1 + G2),
            M=M_avg,
            M_split1=M1,
            M_split2=M2,
            pk=pk,
            kung=kung,
            dt=float(dt),
            L=self.L,
            d_v=Q3.shape[2],
            est_obs_noise_q=0.5 * (s1 + s2),
            C_vv=None,
            C_qq=0.5 * (Cqq1 + Cqq2),
        )

    def reconstruct_dark(
        self,
        Q: np.ndarray,
        fit: PassiveFDTFit,
        V: np.ndarray | None = None,
        q_proc_z: float = 0.005,
        r_meas_scale: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Blindly reconstruct hidden dark trajectories (Qz_hat, Pz_hat) with ZERO known force u(t)!

        - When `V` is provided: forms the unforced bath-purified defect y_def (treating unknown
          ambient/thermal noise xi(t) purely as observation covariance R_meas) while propagating
          the Kung Symplectic Observer driven by observed visible position q_v(t).
        - When `V is None` (noisy pose-only observations): runs an augmented Visible + Bath + Dark
          RTS smoother observing ONLY raw Q_obs with U = 0 and visible process noise capturing
          the unknown thermal/ambient forcing (ZERO finite-difference derivatives on Q_obs!).
        """
        Q3 = Q[:, :, None] if Q.ndim == 2 else np.asarray(Q, dtype=np.float64)
        if Q3.ndim == 1:
            Q3 = Q3[None, :, None]
        E, N, d_v = Q3.shape
        n_d = len(fit.kung.dark_modes)
        dt = fit.dt
        if n_d == 0:
            T_out = (N - 1) if V is not None else N
            return np.zeros((E, T_out, 0), dtype=np.float64), np.zeros((E, T_out, 0), dtype=np.float64)

        if V is not None:
            V3 = V[:, :, None] if V.ndim == 2 else np.asarray(V, dtype=np.float64)
            if V3.ndim == 1:
                V3 = V3[None, :, None]
            As = (V3[:, 1:, :] - V3[:, :-1, :]) / dt
            Qm = 0.5 * (Q3[:, :-1, :] + Q3[:, 1:, :])
            Vm = 0.5 * (V3[:, :-1, :] + V3[:, 1:, :])
            BD = compute_bath_drag(Vm, fit.kung.M_bath, dt)
            y_def = (
                As
                + np.einsum("ij,etj->eti", fit.K_eff, Qm)
                + np.einsum("ij,etj->eti", fit.Gamma_v, Vm)
                + BD
                + np.einsum("ij,etj->eti", fit.kung.M0_dark, Qm)
            )

            obs = KungSymplecticObserver(fit.kung)
            F, G_m, C = obs._build_dark_only_ssm()
            n_s = F.shape[0]
            Q_cov = np.zeros((n_s, n_s), dtype=np.float64)
            for m_i in range(n_d):
                Q_cov[2 * m_i, 2 * m_i] = ((0.5 * dt * dt) ** 2) * float(q_proc_z) + 1e-8
                Q_cov[2 * m_i + 1, 2 * m_i + 1] = (dt * dt) * float(q_proc_z) + 1e-6
                Q_cov[2 * m_i, 2 * m_i + 1] = 0.5 * (dt ** 3) * float(q_proc_z)
                Q_cov[2 * m_i + 1, 2 * m_i] = 0.5 * (dt ** 3) * float(q_proc_z)

            r_est = max(float(np.var(y_def)) * float(r_meas_scale), 0.5)
            R_cov = r_est * np.eye(d_v, dtype=np.float64)
            P0 = 0.5 * np.eye(n_s, dtype=np.float64)
            X_sm = _rts_kalman_smoother(F, G_m, C, Q_cov, R_cov, y_def, Qm, P0=P0)
            return X_sm[:, :, 0::2], X_sm[:, :, 1::2]

        # Pose-only unforced augmented Visible + Bath + Dark RTS smoother (ZERO derivatives, ZERO u(t)!)
        b_poles = fit.kung.bath_poles
        b_res = fit.kung.bath_residues
        if len(b_poles) > 4:
            order = np.argsort([float(np.trace(b_res[i])) for i in range(len(b_poles))])[::-1][:4]
            b_poles = b_poles[order]
            b_res = b_res[order]
        r_b = len(b_poles)

        n_s = 2 * d_v + 2 * n_d + r_b * d_v
        A_c = np.zeros((n_s, n_s), dtype=np.float64)
        A_c[:d_v, d_v : 2 * d_v] = np.eye(d_v)

        ev_k, V_k = np.linalg.eigh(0.5 * (fit.K_eff + fit.K_eff.T))
        K_pos = (V_k * np.maximum(ev_k, 0.05)) @ V_k.T
        ev_g, V_g = np.linalg.eigh(0.5 * (fit.Gamma_v + fit.Gamma_v.T))
        G_pos = (V_g * np.maximum(ev_g, 0.01)) @ V_g.T

        A_c[d_v : 2 * d_v, :d_v] = -(K_pos + fit.kung.M0_dark)
        A_c[d_v : 2 * d_v, d_v : 2 * d_v] = -G_pos

        off_z = 2 * d_v
        for m, dm in enumerate(fit.kung.dark_modes):
            iq, ip = off_z + 2 * m, off_z + 2 * m + 1
            A_c[d_v : 2 * d_v, iq] = dm.k_d
            A_c[iq, ip] = 1.0
            A_c[ip, iq] = -(dm.Omega ** 2)
            A_c[ip, ip] = -2.0 * dm.alpha
            A_c[ip, :d_v] = dm.k_d

        off_b = off_z + 2 * n_d
        for r_idx in range(r_b):
            bp = float(b_poles[r_idx])
            bp_safe = min(max(bp, 1e-4), 0.9999)
            lam_r = max(1e-3, -float(np.log(bp_safe)) / dt)
            sl = slice(off_b + r_idx * d_v, off_b + (r_idx + 1) * d_v)
            A_c[d_v : 2 * d_v, sl] = -np.eye(d_v)
            A_c[sl, sl] = -lam_r * np.eye(d_v)
            A_c[sl, d_v : 2 * d_v] = b_res[r_idx]

        F = expm(A_c * dt)
        G_zero = np.zeros((n_s, 1), dtype=np.float64)
        H_obs = np.zeros((d_v, n_s), dtype=np.float64)
        H_obs[:, :d_v] = np.eye(d_v)

        # Estimate thermal/ambient acceleration variance from C_qq curvature: Sigma_v ~ K_eff * Sigma_q
        q_var = max(float(np.var(Q3)), 1e-4)
        v_var_est = max(float(np.mean(np.diag(K_pos))) * q_var, 1e-3)
        q_proc_v = max(2.0 * float(np.mean(np.diag(G_pos))) * v_var_est / dt, 0.25)

        Q_cov = 1e-7 * np.eye(n_s, dtype=np.float64)
        for i in range(d_v):
            Q_cov[i, i] += ((0.5 * dt * dt) ** 2) * q_proc_v
            Q_cov[d_v + i, d_v + i] += (dt * dt) * q_proc_v
        for m in range(n_d):
            iq, ip = off_z + 2 * m, off_z + 2 * m + 1
            Q_cov[iq, iq] += ((0.5 * dt * dt) ** 2) * float(q_proc_z)
            Q_cov[ip, ip] += (dt * dt) * float(q_proc_z)

        sig_q = max(float(fit.est_obs_noise_q), 1e-3)
        R_cov = (sig_q * sig_q) * np.eye(d_v, dtype=np.float64)
        P0 = 0.5 * np.eye(n_s, dtype=np.float64)
        U_dummy = np.zeros((E, N, 1), dtype=np.float64)
        X_sm = _rts_kalman_smoother(F, G_zero, H_obs, Q_cov, R_cov, Q3, U_dummy, P0=P0)
        return X_sm[:, :, off_z : off_z + 2 * n_d : 2], X_sm[:, :, off_z + 1 : off_z + 2 * n_d : 2]


@dataclass
class PassiveThermalBathEnv:
    """Stationary 200-mode passive thermal Debye bath + n_dark hidden conservative dark bodies.

    Uses exact BAOAB Langevin-Verlet splitting to sample exact canonical Gibbs thermal equilibrium
    (2nd Fluctuation-Dissipation Theorem!) with ZERO measured active forcing u(t). Optionally
    injects unknown colored Ornstein-Uhlenbeck ambient noise (negative controls) and additive
    position observation noise sigma_q.
    """

    n_dark: int = 1
    n_bath: int = 200
    dt_sub: float = 0.02
    substeps: int = 4
    kT: float = 0.25
    k_v: float = 1.10
    beta_v: float = 0.10
    beta_z: float = 0.05
    gamma_v: float = 0.35
    bath_strength: float = 0.80
    alpha_z: float = 0.0
    custom_om0: tuple[float, ...] | None = None
    custom_kd: tuple[float, ...] | None = None
    colored_amp: float = 0.0
    colored_rate: float = 1.2
    obs_noise_q: float = 0.0

    @property
    def dt(self) -> float:
        return self.dt_sub * self.substeps

    def dark_params(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (omega0, k_d, true_coupled_Omega) for n_dark in {0, 1, 2, 3}."""
        nd = int(self.n_dark)
        if nd == 0:
            z = np.zeros(0, dtype=np.float64)
            return z, z, z
        if self.custom_om0 is not None and self.custom_kd is not None:
            om0 = np.asarray(self.custom_om0[:nd], dtype=np.float64)
            kd = np.asarray(self.custom_kd[:nd], dtype=np.float64)
        else:
            om0 = np.array([1.45, 2.55, 3.65, 4.80], dtype=np.float64)[:nd]
            kd = np.array([1.45, 2.25, 3.25, 3.80], dtype=np.float64)[:nd]
        true_om = np.sqrt(om0 ** 2 + kd)
        return om0, kd, true_om

    def simulate(
        self,
        n_blocks: int = 120,
        n_steps: int = 2600,
        burn_in: int = 500,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Simulate stationary passive fluctuations with ZERO active input u(t)."""
        rg = np.random.default_rng(seed)
        E, N = int(n_blocks), int(n_steps)
        nd = int(self.n_dark)
        nb = int(self.n_bath)
        dt_s = float(self.dt_sub)

        lam_b = np.geomspace(0.3, 8.5, nb)
        k_b = self.bath_strength * (lam_b ** 0.25) / float(nb)
        k_b_sum = float(np.sum(k_b))
        ez = np.exp(-lam_b * dt_s)
        bath_noise_std = np.sqrt((self.kT / k_b) * np.maximum(1.0 - np.exp(-2.0 * lam_b * dt_s), 0.0))

        om0, kd, true_om = self.dark_params()
        kd_sum = float(np.sum(kd)) if nd > 0 else 0.0
        om2_kd = (om0 ** 2 + kd) if nd > 0 else np.zeros(0, dtype=np.float64)

        qv = rg.normal(0.0, np.sqrt(self.kT / max(self.k_v, 0.1)), size=E)
        pv = rg.normal(0.0, np.sqrt(self.kT), size=E)
        w = qv[:, None] + rg.normal(0.0, np.sqrt(self.kT / k_b)[None, :], size=(E, nb))
        if nd > 0:
            qz = (kd[None, :] / (true_om[None, :] ** 2)) * qv[:, None] + rg.normal(
                0.0, np.sqrt(self.kT / (true_om ** 2))[None, :], size=(E, nd)
            )
            pz = rg.normal(0.0, np.sqrt(self.kT), size=(E, nd))
        else:
            qz = np.zeros((E, 0), dtype=np.float64)
            pz = np.zeros((E, 0), dtype=np.float64)

        has_col = self.colored_amp > 0.0
        xi_c = rg.normal(0.0, self.colored_amp, size=E) if has_col else np.zeros(E, dtype=np.float64)
        ec = float(np.exp(-self.colored_rate * dt_s))
        sc_step = float(self.colored_amp * np.sqrt(max(1.0 - ec * ec, 0.0)))

        ev = float(np.exp(-self.gamma_v * dt_s))
        sv = float(np.sqrt(self.kT * max(1.0 - ev * ev, 0.0)))
        has_dark_damp = (nd > 0) and (self.alpha_z > 0.0)
        ez_d = float(np.exp(-2.0 * self.alpha_z * dt_s)) if has_dark_damp else 1.0
        sz_d = float(np.sqrt(self.kT * max(1.0 - ez_d * ez_d, 0.0))) if has_dark_damp else 0.0

        Q = np.zeros((E, N), dtype=np.float64)
        V = np.zeros((E, N), dtype=np.float64)
        QZ = np.zeros((E, N, nd), dtype=np.float64)
        PZ = np.zeros((E, N, nd), dtype=np.float64)

        for step in range(int(burn_in) + N):
            if step >= burn_in:
                idx = step - burn_in
                Q[:, idx] = qv
                V[:, idx] = pv
                if nd > 0:
                    QZ[:, idx, :] = qz
                    PZ[:, idx, :] = pz
            for _ in range(int(self.substeps)):
                # B: half momentum kick
                fb = w @ k_b - k_b_sum * qv
                if nd > 0:
                    fd_v = qz @ kd - kd_sum * qv
                    fd_z = qv[:, None] * kd[None, :] - qz * om2_kd[None, :] - self.beta_z * (qz ** 3)
                else:
                    fd_v = 0.0
                fv = -(self.k_v * qv + self.beta_v * (qv ** 3)) + fb + fd_v + xi_c
                pv += 0.5 * dt_s * fv
                if nd > 0:
                    pz += 0.5 * dt_s * fd_z

                # A: half position drift
                qv += 0.5 * dt_s * pv
                if nd > 0:
                    qz += 0.5 * dt_s * pz

                # O: exact Ornstein-Uhlenbeck thermal bath + Markov thermostat
                pv = ev * pv + sv * rg.standard_normal(E)
                if has_dark_damp:
                    pz = ez_d * pz + sz_d * rg.standard_normal((E, nd))
                w = qv[:, None] + (w - qv[:, None]) * ez[None, :] + rg.standard_normal((E, nb)) * bath_noise_std[None, :]
                if has_col:
                    xi_c = ec * xi_c + sc_step * rg.standard_normal(E)

                # A: half position drift
                qv += 0.5 * dt_s * pv
                if nd > 0:
                    qz += 0.5 * dt_s * pz

                # B: half momentum kick
                fb = w @ k_b - k_b_sum * qv
                if nd > 0:
                    fd_v = qz @ kd - kd_sum * qv
                    fd_z = qv[:, None] * kd[None, :] - qz * om2_kd[None, :] - self.beta_z * (qz ** 3)
                else:
                    fd_v = 0.0
                fv = -(self.k_v * qv + self.beta_v * (qv ** 3)) + fb + fd_v + xi_c
                pv += 0.5 * dt_s * fv
                if nd > 0:
                    pz += 0.5 * dt_s * fd_z

        if self.obs_noise_q > 0.0:
            Q_obs = Q + rg.normal(0.0, self.obs_noise_q, size=Q.shape)
        else:
            Q_obs = Q.copy()

        return {
            "Q": Q_obs,
            "V": V,
            "Q_clean": Q,
            "Q_dark": QZ,
            "P_dark": PZ,
            "dt": self.dt,
            "true_Omega": true_om,
        }


# ======================================================================================
# Fair Baselines for Passive Detection AUROC (Unsigned Hankel-SVD & PSD-Peak Detector)
# ======================================================================================

def unsigned_hankel_svd_score(pk: PauliKreinResult) -> float:
    """Unsigned Hankel-SVD baseline dark score: top singular value normalized by tau_null.

    Because raw Hankel-SVD discards the Pauli-Krein sign, any passive viscoelastic bath
    (or colored noise) produces large positive singular values indistinguishable from dark modes!
    """
    if pk.singular_values.size == 0:
        return 0.0
    return float(pk.singular_values[0] / max(pk.tau_null, 1e-12))


def psd_peak_baseline_score(X: np.ndarray, dt: float) -> float:
    """Welch PSD secondary-peak prominence score (standard spectral peak-counting baseline).

    Computes average Welch PSD across stationary blocks and scores the prominence of the
    strongest secondary peak (relative to the primary visible-mode resonance peak).
    Can be fooled by colored ambient noise or miss strongly hybridized / bath-damped dark modes.
    """
    X3 = _to_block_3d(X, min_blocks=1)
    X2 = X3[:, :, 0]
    nperseg = min(256, X2.shape[1])
    _, Pxx = signal.welch(X2, fs=1.0 / float(dt), nperseg=nperseg, axis=1)
    psd = np.mean(Pxx, axis=0)
    log_psd = np.log10(np.maximum(psd, 1e-18))
    peaks, props = signal.find_peaks(log_psd, prominence=0.05)
    if len(peaks) < 2:
        return 0.0
    proms = np.sort(props["prominences"])[::-1]
    # Secondary peak prominence (in decades of PSD power)
    return float(proms[1])


def compute_auroc(labels: list[int] | np.ndarray, scores: list[float] | np.ndarray) -> float:
    """Exact rank-based AUROC (Mann-Whitney U statistic, handling ties via average ranks)."""
    y = np.asarray(labels, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    # Pairwise comparison matrix (exact, fast for typical benchmark sizes)
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0)) + 0.5 * float(np.sum(diff == 0.0))
    return wins / float(len(pos) * len(neg))

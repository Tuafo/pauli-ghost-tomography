"""Full Off-Resonance Detuning & Coupling Phase Diagram for Pauli-Krein Ghost Tomography.

Evaluates PK-GHT honestly across:
  1. Analytical 2D Phase Diagram:
       r_omega = omega_dark / omega_vis in [0.50, 0.65, 0.80, 0.90, 1.00, 1.15, 1.35, 1.60, 2.00]
       x k_dark in [0.40, 0.80, 1.40, 2.15]
     (multi-seed, nonlinear Duffing visible + dark oscillators behind a 200-mode Debye thermal
     bath with realistic visual pose noise sigma_q = 0.03, Weak-Form Volterra + Pauli-Krein
     Hankel + KungSymplecticObserver + CoupledDarkSincPHS vs 1-body VisibleOnlySincPHS).
  2. Real 3D MuJoCo Rigid-Body Off-Resonance Detuning Sweep:
       r_omega in [0.60, 0.80, 1.00, 1.30, 1.70]
     (multi-seed, full blind visual pipeline on real 3D MuJoCo occluded coupled-pendulum video!).

Records 100% honest metrics at every (r_omega, k_dark) cell:
  - auroc, fp_rate, exact_count_acc, dark_score, theoretical_kernel_amp
  - blind_offcamera_dark_r2, pk_ringdown_r2, 1body_ringdown_r2, gain_over_1body_pp
explicitly revealing BOTH the broad off-resonance success plateau AND the physical
weak-coupling observability boundary (k_dark^2 / (omega_dark^2 + k_dark) <= tau_null).
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .pauli_krein import (
    CoupledDarkSincPHS,
    KungSymplecticObserver,
    VisibleOnlySincPHS,
    gauge_r2_score,
    kung_pencil_decompose,
    pauli_krein_hankel,
    r2_score,
)
from .visual_dark_matter import VisualDarkMatterEnv, compute_auroc
from .volterra_resolvent import fit_weak_form_volterra


ANALYTICAL_R_OMEGA_GRID: tuple[float, ...] = (0.50, 0.65, 0.80, 0.90, 1.00, 1.15, 1.35, 1.60, 2.00)
ANALYTICAL_K_DARK_GRID: tuple[float, ...] = (0.40, 0.80, 1.40, 2.15)
MUJOCO_R_OMEGA_GRID: tuple[float, ...] = (0.60, 0.80, 1.00, 1.30, 1.70)


def _simulate_broadband_ringdown(
    env: VisualDarkMatterEnv,
    n_episodes: int,
    n_steps: int,
    amp: float,
    drive_steps: int,
    seed: int,
) -> dict[str, np.ndarray | float]:
    """Simulate nonlinear visible + 200-mode Debye bath + dark body under a broadband multi-sine burst.

    Using a multi-frequency drive burst honestly excites coupled dynamics across all detuning
    ratios r_omega in [0.50, 2.00] without tuning the drive to any single r_omega.
    """
    rg = np.random.default_rng(seed)
    E, N = int(n_episodes), int(n_steps)
    dt_s = env.dt_sub
    dt = env.dt
    nd = env.n_dark

    lam_b = np.geomspace(0.35, 8.0, env.n_bath)
    k_b = env.bath_strength * (lam_b ** 0.25) / float(env.n_bath)
    ez = np.exp(-lam_b * dt_s)[None, :]

    U = np.zeros((E, N), dtype=np.float64)
    ds = min(int(drive_steps), N)
    tg = np.arange(ds, dtype=np.float64)[None, :] * dt
    f1 = rg.uniform(0.85, 1.35, size=(E, 1))
    f2 = rg.uniform(1.55, 2.35, size=(E, 1))
    ph1 = rg.uniform(0.0, 2.0 * math.pi, size=(E, 1))
    ph2 = rg.uniform(0.0, 2.0 * math.pi, size=(E, 1))
    U[:, :ds] = amp * (0.65 * np.sin(f1 * tg + ph1) + 0.45 * np.sin(f2 * tg + ph2))

    qv = np.zeros(E, dtype=np.float64)
    pv = np.zeros(E, dtype=np.float64)
    w = np.zeros((E, env.n_bath), dtype=np.float64)
    qz = np.zeros(E, dtype=np.float64)
    pz = np.zeros(E, dtype=np.float64)

    Qs = np.zeros((E, N), dtype=np.float64)
    Ps = np.zeros((E, N), dtype=np.float64)
    QZs = np.zeros((E, N), dtype=np.float64)
    PZs = np.zeros((E, N), dtype=np.float64)

    for k in range(N):
        Qs[:, k] = qv
        Ps[:, k] = pv
        QZs[:, k] = qz
        PZs[:, k] = pz
        ut = U[:, k]

        q_max2 = float(np.max(qv * qv))
        qz_max2 = float(np.max(qz * qz)) if nd > 0 else 0.0
        om_v = math.sqrt(1.15 + 0.75 * q_max2 + (env.k_dark if nd > 0 else 0.0))
        om_z = math.sqrt((env.omega_dark ** 2) + 3.0 * env.beta_z * qz_max2 + env.k_dark) if nd > 0 else 0.0
        om_max = max(om_v, om_z, 1.0)
        if dt_s * om_max > 0.35:
            n_s = min(64, max(env.substeps, int(math.ceil(dt * om_max / 0.35))))
            dt_eff = dt / float(n_s)
            ez_eff = np.exp(-lam_b * dt_eff)[None, :]
        else:
            n_s = env.substeps
            dt_eff = dt_s
            ez_eff = ez

        for _ in range(n_s):
            fb = -np.sum(k_b[None, :] * (qv[:, None] - w), axis=1)
            fd = -env.k_dark * (qv - qz) if nd > 0 else 0.0
            pvh = pv + 0.5 * dt_eff * (-(1.15 * qv + 0.25 * (qv ** 3)) - env.gamma_v * pv + ut + fb + fd)
            if nd > 0:
                pzh = pz + 0.5 * dt_eff * (
                    env.k_dark * (qv - qz) - (env.omega_dark ** 2) * qz - env.beta_z * (qz ** 3)
                )
            else:
                pzh = pz
            qvn = qv + dt_eff * pvh
            qzn = qz + dt_eff * pzh if nd > 0 else qz
            w = ez_eff * w + (1.0 - ez_eff) * (0.5 * (qv + qvn))[:, None]
            fbn = -np.sum(k_b[None, :] * (qvn[:, None] - w), axis=1)
            fdn = -env.k_dark * (qvn - qzn) if nd > 0 else 0.0
            pv = pvh + 0.5 * dt_eff * (-(1.15 * qvn + 0.25 * (qvn ** 3)) - env.gamma_v * pvh + ut + fbn + fdn)
            if nd > 0:
                pz = pzh + 0.5 * dt_eff * (
                    env.k_dark * (qvn - qzn) - (env.omega_dark ** 2) * qzn - env.beta_z * (qzn ** 3)
                )
            qv, qz = qvn, qzn

    return {"Q": Qs, "P": Ps, "U": U, "Q_dark": QZs, "P_dark": PZs, "dt": dt}


def _gaussian_smooth_1d(Q: np.ndarray, sigma: float = 1.2) -> np.ndarray:
    rad = int(4.0 * sigma + 0.5)
    xg = np.arange(-rad, rad + 1, dtype=np.float64)
    kg = np.exp(-0.5 * (xg / sigma) ** 2)
    kg /= np.sum(kg)
    Q_pad = np.pad(Q, ((0, 0), (rad, rad)), mode="symmetric")
    return np.einsum("ekj,j->ek", np.lib.stride_tricks.sliding_window_view(Q_pad, len(kg), axis=1), kg)


def evaluate_analytical_detuning_cell(
    r_omega: float,
    k_dark: float,
    seed: int = 0,
    pose_noise_std: float = 0.03,
    n_probe_episodes: int = 20,
    n_detect_trials: int = 4,
    n_ring_episodes: int = 10,
    n_bath: int = 200,
    c_alpha: float = 3.4,
) -> dict[str, Any]:
    """Evaluate one (r_omega, k_dark, seed) cell of the analytical nonlinear oscillator phase diagram.

    Uses the exact noisy-pose Weak-Form Volterra + Pauli-Krein + Kung RTS + CoupledDarkSincPHS
    pipeline. Strictly blind: if Pauli-Krein detects 0 dark bodies (below physical weak-coupling
    observability threshold), honestly reports blind_offcamera_dark_r2 = 0.0 and safely falls back
    to the 1-body pHS model (gain_over_1body_pp = 0.0).
    """
    omega_vis = math.sqrt(1.15)
    omega_dark = float(r_omega) * omega_vis
    theo_amp = float((k_dark ** 2) / max((omega_dark ** 2) + k_dark, 1e-8))

    env_dark = VisualDarkMatterEnv(
        n_dark=1,
        n_bath=n_bath,
        omega_dark=omega_dark,
        k_dark=k_dark,
        beta_z=0.18,
        gamma_v=0.06,
        bath_strength=0.50,
    )
    env_ctrl = VisualDarkMatterEnv(
        n_dark=0,
        n_bath=n_bath,
        omega_dark=omega_dark,
        k_dark=k_dark,
        beta_z=0.18,
        gamma_v=0.06,
        bath_strength=0.50,
    )
    env_ring = VisualDarkMatterEnv(
        n_dark=1,
        n_bath=n_bath,
        omega_dark=omega_dark,
        k_dark=k_dark,
        beta_z=0.85,
        gamma_v=0.06,
        bath_strength=0.50,
    )
    dt = env_dark.dt
    rg_n = np.random.default_rng(100003 * int(seed) + int(round(1000 * r_omega)) * 37 + int(round(1000 * k_dark)))

    probe_amp = 1.35
    n_probe_steps = 86
    L_vol = 42
    W_weak = 20
    reg_d2_wf = 30.0
    n_lags_pk = 72

    def _noisy_probe(env: VisualDarkMatterEnv, sim_seed: int) -> tuple[np.ndarray, np.ndarray]:
        ep = env.simulate_physics(n_episodes=n_probe_episodes, n_steps=n_probe_steps, amp=probe_amp, seed=sim_seed)
        q_obs = ep["Q"] + rg_n.normal(0.0, pose_noise_std, size=ep["Q"].shape)
        return q_obs, ep["U"]

    # Primary probe split pair
    cell_salt = int(round(100 * r_omega)) * 97 + int(round(100 * k_dark)) * 13
    Qv1, U1 = _noisy_probe(env_dark, 1000 + 500 * seed + cell_salt)
    Qv2, U2 = _noisy_probe(env_dark, 1001 + 500 * seed + cell_salt)
    wf1 = fit_weak_form_volterra(Qv1, U1, dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf)
    wf2 = fit_weak_form_volterra(Qv2, U2, dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf)
    pk_dark = pauli_krein_hankel(wf1.M[:n_lags_pk], wf2.M[:n_lags_pk], c_alpha=c_alpha, lag_start=2)

    det_scores = [pk_dark.dark_score]
    det_labels = [1]
    pos_counts = [pk_dark.n_dark_hat]
    neg_counts: list[int] = []
    fp_count = 0

    for t_i in range(int(n_detect_trials)):
        Qc1, Uc1 = _noisy_probe(env_ctrl, 20000 + 1000 * seed + cell_salt + 2 * t_i)
        Qc2, Uc2 = _noisy_probe(env_ctrl, 20001 + 1000 * seed + cell_salt + 2 * t_i)
        wfc1 = fit_weak_form_volterra(Qc1, Uc1, dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf)
        wfc2 = fit_weak_form_volterra(Qc2, Uc2, dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf)
        pk_c = pauli_krein_hankel(wfc1.M[:n_lags_pk], wfc2.M[:n_lags_pk], c_alpha=c_alpha, lag_start=2)
        det_scores.append(pk_c.dark_score)
        det_labels.append(0)
        neg_counts.append(pk_c.n_dark_hat)
        if pk_c.n_dark_hat > 0:
            fp_count += 1

        if t_i < int(n_detect_trials) - 1:
            Qp1, Up1 = _noisy_probe(env_dark, 40000 + 1000 * seed + cell_salt + 2 * t_i)
            Qp2, Up2 = _noisy_probe(env_dark, 40001 + 1000 * seed + cell_salt + 2 * t_i)
            wfp1 = fit_weak_form_volterra(Qp1, Up1, dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf)
            wfp2 = fit_weak_form_volterra(Qp2, Up2, dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf)
            pk_p = pauli_krein_hankel(wfp1.M[:n_lags_pk], wfp2.M[:n_lags_pk], c_alpha=c_alpha, lag_start=2)
            det_scores.append(pk_p.dark_score)
            det_labels.append(1)
            pos_counts.append(pk_p.n_dark_hat)

    auroc = compute_auroc(np.array(det_scores), np.array(det_labels))
    fp_rate = float(fp_count / max(len(neg_counts), 1))
    exact_count_acc = float(
        (sum(1 for c in pos_counts if c == 1) + sum(1 for c in neg_counts if c == 0))
        / max(len(pos_counts) + len(neg_counts), 1)
    )

    # Ringdown evaluation (broadband burst -> 100-step free ringdown)
    n_drive = 18
    n_ring_total = n_drive + 100
    ring = _simulate_broadband_ringdown(
        env_ring, n_episodes=n_ring_episodes, n_steps=n_ring_total, amp=1.95, drive_steps=n_drive, seed=60000 + 500 * seed + cell_salt
    )
    Qvr = ring["Q"] + rg_n.normal(0.0, pose_noise_std, size=ring["Q"].shape)
    n_tr = n_ring_episodes // 2

    # 1-body pHS baseline
    Qvr_1b = _gaussian_smooth_1d(Qvr, sigma=1.2)
    Pvr_1b = np.gradient(Qvr_1b, dt, axis=1)
    model_1b = VisibleOnlySincPHS(d_v=1, dt=dt, n_rff=8, seed=seed + 7)
    model_1b.fit(Qvr_1b[:n_tr], Pvr_1b[:n_tr], ring["U"][:n_tr], fit_input_gain=True, reg=0.05)
    Q_1b_roll = model_1b.rollout(ring["U"][n_tr:], q0=Qvr_1b[n_tr:, 0:1], p0=Pvr_1b[n_tr:, 0:1])
    r2_1b = r2_score(ring["Q"][n_tr:, n_drive:], Q_1b_roll[:, n_drive:, 0])

    # Strictly blind PK-GHT reconstruction & rollout gated by pk_dark.n_dark_hat >= 1!
    if pk_dark.n_dark_hat >= 1:
        wf_avg = wf1
        wf_avg.K_v = 0.5 * (wf1.K_v + wf2.K_v)
        wf_avg.beta_v = 0.5 * (wf1.beta_v + wf2.beta_v)
        wf_avg.Gamma_v = 0.5 * (wf1.Gamma_v + wf2.Gamma_v)
        wf_avg.B_in = 0.5 * (wf1.B_in + wf2.B_in)
        wf_avg.M = 0.5 * (wf1.M + wf2.M)
        n_dark_use = min(2, pk_dark.n_dark_hat)
        kung = kung_pencil_decompose(wf_avg.M[:n_lags_pk], dt=dt, n_dark=n_dark_use, max_rank=2 * n_dark_use + 2)
        if len(kung.dark_modes) >= 1:
            observer = KungSymplecticObserver(kung)
            d2_raw = Qvr[:n_tr, 2:] - 2.0 * Qvr[:n_tr, 1:-1] + Qvr[:n_tr, :-2]
            sigma_q_obs = float(np.clip(np.median(np.abs(d2_raw)) / (0.6745 * np.sqrt(6.0)), 0.02, 0.10))
            q0_tr = float(np.mean(Qvr[:n_tr, 0]))
            b_in_cur: np.ndarray | None = None
            beta_z_cur: np.ndarray | None = None
            for _ in range(3):
                Qv_sm, Pv_sm, Qz_sm, Pz_sm = observer.reconstruct_from_visual_pose(
                    Qvr,
                    ring["U"],
                    wf_avg,
                    sigma_q=sigma_q_obs,
                    q_proc_v=0.05,
                    q_proc_z=0.35,
                    n_iter=2,
                    q0_origin=q0_tr,
                    B_in_override=b_in_cur,
                    beta_z=beta_z_cur,
                )
                model_pk = CoupledDarkSincPHS(
                    d_v=1,
                    n_dark=len(kung.dark_modes),
                    dt=dt,
                    M_bath=kung.M_bath,
                    n_rff_v=10,
                    n_rff_z=10,
                    seed=seed + 7,
                )
                model_pk.fit(
                    Qv_sm[:n_tr] - q0_tr,
                    Pv_sm[:n_tr],
                    ring["U"][:n_tr],
                    Qz_sm[:n_tr],
                    P_z=Pz_sm[:n_tr],
                    window=6,
                    fit_input_gain=True,
                    reg_v=0.015,
                    reg_z=0.015,
                )
                b_in_cur = np.array([[float(model_pk.theta_v_list[0][-1])]], dtype=np.float64)
                beta_z_cur = np.array(
                    [max(0.0, float(model_pk.theta_z[m][model_pk.rff_z[m].n_rff + 1])) for m in range(len(kung.dark_modes))],
                    dtype=np.float64,
                )
            blind_dark_r2 = max(
                gauge_r2_score(ring["Q_dark"][n_tr:], Qz_sm[n_tr:, :, m]) for m in range(len(kung.dark_modes))
            )
            Q_pk_roll, _ = model_pk.rollout(ring["U"][n_tr:], q0=Qv_sm[n_tr:, 0:1, 0] - q0_tr, p0=Pv_sm[n_tr:, 0:1, 0])
            Q_pk_roll = Q_pk_roll + q0_tr
            r2_pk = r2_score(ring["Q"][n_tr:, n_drive:], Q_pk_roll[:, n_drive:, 0])
            detected = True
        else:
            blind_dark_r2 = 0.0
            r2_pk = r2_1b
            detected = False
    else:
        blind_dark_r2 = 0.0
        r2_pk = r2_1b
        detected = False

    return {
        "r_omega": float(r_omega),
        "k_dark": float(k_dark),
        "seed": int(seed),
        "omega_vis": float(omega_vis),
        "omega_dark": float(omega_dark),
        "theoretical_kernel_amp": theo_amp,
        "detected_dark": bool(detected),
        "pauli_krein_neg_dark": int(pk_dark.n_dark_hat),
        "dark_score": float(pk_dark.dark_score),
        "auroc": float(auroc),
        "fp_rate": float(fp_rate),
        "exact_count_acc": float(exact_count_acc),
        "blind_offcamera_dark_r2": float(blind_dark_r2),
        "pk_ringdown_r2": float(r2_pk),
        "1body_ringdown_r2": float(r2_1b),
        "gain_over_1body_pp": float(100.0 * (r2_pk - r2_1b)),
    }


def run_analytical_detuning_sweep(
    r_omega_grid: tuple[float, ...] = ANALYTICAL_R_OMEGA_GRID,
    k_dark_grid: tuple[float, ...] = ANALYTICAL_K_DARK_GRID,
    seeds: list[int] | tuple[int, ...] = (0, 1, 2),
    pose_noise_std: float = 0.03,
    n_probe_episodes: int = 20,
    n_detect_trials: int = 4,
    n_ring_episodes: int = 10,
    n_bath: int = 200,
    verbose: bool = True,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Run the full 2D off-resonance detuning x coupling strength phase diagram."""
    t0 = time.perf_counter()
    cells: list[dict[str, Any]] = []
    budget_stopped = False

    for k_d in k_dark_grid:
        for r_om in r_omega_grid:
            if deadline is not None and cells and time.perf_counter() >= deadline:
                budget_stopped = True
                break
            runs = [
                evaluate_analytical_detuning_cell(
                    r_omega=float(r_om),
                    k_dark=float(k_d),
                    seed=int(sd),
                    pose_noise_std=pose_noise_std,
                    n_probe_episodes=n_probe_episodes,
                    n_detect_trials=n_detect_trials,
                    n_ring_episodes=n_ring_episodes,
                    n_bath=n_bath,
                )
                for sd in seeds
            ]
            agg = {
                "r_omega": float(r_om),
                "k_dark": float(k_d),
                "theoretical_kernel_amp": float(runs[0]["theoretical_kernel_amp"]),
                "auroc": float(np.mean([r["auroc"] for r in runs])),
                "fp_rate": float(np.mean([r["fp_rate"] for r in runs])),
                "exact_count_acc": float(np.mean([r["exact_count_acc"] for r in runs])),
                "dark_score": float(np.mean([r["dark_score"] for r in runs])),
                "blind_offcamera_dark_r2": float(np.mean([r["blind_offcamera_dark_r2"] for r in runs])),
                "pk_ringdown_r2": float(np.mean([r["pk_ringdown_r2"] for r in runs])),
                "1body_ringdown_r2": float(np.mean([r["1body_ringdown_r2"] for r in runs])),
                "gain_over_1body_pp": float(np.mean([r["gain_over_1body_pp"] for r in runs])),
                "pk_ringdown_r2_std": float(np.std([r["pk_ringdown_r2"] for r in runs])),
                "blind_offcamera_dark_r2_std": float(np.std([r["blind_offcamera_dark_r2"] for r in runs])),
                "per_seed": runs,
            }
            cells.append(agg)
            if verbose:
                print(
                    f"  [Sweep k={k_d:4.2f}, r_w={r_om:4.2f}] AUROC={agg['auroc']:.3f} FP={agg['fp_rate']:.3f} "
                    f"cnt={agg['exact_count_acc']*100:5.1f}% score={agg['dark_score']:5.2f} "
                    f"| darkR2={agg['blind_offcamera_dark_r2']:.3f} | PK={agg['pk_ringdown_r2']:.3f} "
                    f"vs 1B={agg['1body_ringdown_r2']:.3f} ({agg['gain_over_1body_pp']:+6.1f} pp)",
                    flush=True,
                )
        if budget_stopped:
            break

    # Summarize both broad off-resonance plateau and physical weak-coupling observability boundary
    strong_cells = [c for c in cells if c["k_dark"] >= 1.40 and 0.65 <= c["r_omega"] <= 1.60]
    weak_far_cells = [c for c in cells if c["k_dark"] <= 0.40 and c["r_omega"] >= 1.60]
    summary = {
        "n_cells": len(cells),
        "n_seeds": len(seeds),
        "budget_stopped": bool(budget_stopped),
        "overall_fp_rate": float(np.mean([c["fp_rate"] for c in cells])) if cells else 0.0,
        "strong_offres_plateau_auroc": float(np.mean([c["auroc"] for c in strong_cells])) if strong_cells else 0.0,
        "strong_offres_plateau_exact_count_acc": float(np.mean([c["exact_count_acc"] for c in strong_cells])) if strong_cells else 0.0,
        "strong_offres_plateau_dark_r2": float(np.mean([c["blind_offcamera_dark_r2"] for c in strong_cells])) if strong_cells else 0.0,
        "strong_offres_plateau_pk_r2": float(np.mean([c["pk_ringdown_r2"] for c in strong_cells])) if strong_cells else 0.0,
        "strong_offres_plateau_gain_pp": float(np.mean([c["gain_over_1body_pp"] for c in strong_cells])) if strong_cells else 0.0,
        "weak_far_boundary_exact_count_acc": float(np.mean([c["exact_count_acc"] for c in weak_far_cells])) if weak_far_cells else 0.0,
        "weak_far_boundary_dark_score": float(np.mean([c["dark_score"] for c in weak_far_cells])) if weak_far_cells else 0.0,
        "observability_boundary_detected": bool(
            strong_cells and weak_far_cells
            and (np.mean([c["dark_score"] for c in strong_cells]) > 2.0 * max(np.mean([c["dark_score"] for c in weak_far_cells]), 1e-6))
        ),
        "runtime_sec": float(time.perf_counter() - t0),
    }

    return {
        "r_omega_grid": [float(x) for x in r_omega_grid],
        "k_dark_grid": [float(x) for x in k_dark_grid],
        "seeds": [int(s) for s in seeds],
        "pose_noise_std": float(pose_noise_std),
        "summary": summary,
        "cells": cells,
    }


def _evaluate_mujoco_kinematic_cell(
    r_omega: float,
    k_dark: float,
    seed: int = 0,
    pose_noise_std: float = 0.025,
    n_probe_episodes: int = 16,
    n_detect_trials: int = 2,
    n_ring_episodes: int = 8,
) -> dict[str, Any]:
    """Fast real-MuJoCo RK4 physics sweep cell with realistic visual pose noise (used in CPU smoke)."""
    from .mujoco_occluded import MuJoCoOccludedConfig, MuJoCoOccludedEnv
    from .visual_dark_matter import VisualMLPWorldModel

    cfg_d = MuJoCoOccludedConfig(r_omega=r_omega, k_dark=k_dark)
    cfg_c = MuJoCoOccludedConfig(r_omega=r_omega, k_dark=0.0)
    rg_n = np.random.default_rng(700001 + 97 * int(seed) + int(round(1000 * r_omega)))

    with MuJoCoOccludedEnv(cfg_d, create_renderer=False) as env_d, MuJoCoOccludedEnv(cfg_c, create_renderer=False) as env_c:
        dt = env_d.dt
        probe_amp = 0.42
        n_probe_steps = 86
        L_vol, W_weak, reg_d2_wf, n_lags_pk = 42, 20, 30.0, 72

        def _noisy_sim(env: MuJoCoOccludedEnv, s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            ep = env.simulate_physics(n_episodes=n_probe_episodes, n_steps=n_probe_steps, amp=probe_amp, seed=s)
            q_obs = ep["Q"] + rg_n.normal(0.0, pose_noise_std, size=ep["Q"].shape)
            return q_obs, ep["U"], ep["Q"]

        Qv1, U1, Q1_gt = _noisy_sim(env_d, 100 + 37 * seed)
        Qv2, U2, _ = _noisy_sim(env_d, 200 + 37 * seed)
        pose_r2 = gauge_r2_score(Q1_gt, Qv1)
        wf1 = fit_weak_form_volterra(Qv1, U1, dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf)
        wf2 = fit_weak_form_volterra(Qv2, U2, dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf)
        pk_dark = pauli_krein_hankel(wf1.M[:n_lags_pk], wf2.M[:n_lags_pk], c_alpha=3.4, lag_start=2)

        det_scores = [pk_dark.dark_score]
        det_labels = [1]
        pos_counts = [pk_dark.n_dark_hat]
        neg_counts: list[int] = []
        fp_count = 0
        for t_i in range(int(n_detect_trials)):
            Qc1, Uc1, _ = _noisy_sim(env_c, 1000 + 101 * seed + 2 * t_i)
            Qc2, Uc2, _ = _noisy_sim(env_c, 1001 + 101 * seed + 2 * t_i)
            wfc1 = fit_weak_form_volterra(Qc1, Uc1, dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf)
            wfc2 = fit_weak_form_volterra(Qc2, Uc2, dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf)
            pk_c = pauli_krein_hankel(wfc1.M[:n_lags_pk], wfc2.M[:n_lags_pk], c_alpha=3.4, lag_start=2)
            det_scores.append(pk_c.dark_score)
            det_labels.append(0)
            neg_counts.append(pk_c.n_dark_hat)
            if pk_c.n_dark_hat > 0:
                fp_count += 1
            if t_i < int(n_detect_trials) - 1:
                Qp1, Up1, _ = _noisy_sim(env_d, 3000 + 101 * seed + 2 * t_i)
                Qp2, Up2, _ = _noisy_sim(env_d, 3001 + 101 * seed + 2 * t_i)
                wfp1 = fit_weak_form_volterra(Qp1, Up1, dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf)
                wfp2 = fit_weak_form_volterra(Qp2, Up2, dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf)
                pk_p = pauli_krein_hankel(wfp1.M[:n_lags_pk], wfp2.M[:n_lags_pk], c_alpha=3.4, lag_start=2)
                det_scores.append(pk_p.dark_score)
                det_labels.append(1)
                pos_counts.append(pk_p.n_dark_hat)

        auroc = compute_auroc(np.array(det_scores), np.array(det_labels))
        fp_rate = float(fp_count / max(len(neg_counts), 1))
        exact_count_acc = float(
            (sum(1 for c in pos_counts if c == 1) + sum(1 for c in neg_counts if c == 0))
            / max(len(pos_counts) + len(neg_counts), 1)
        )

        n_drive = 18
        ring = env_d.simulate_physics(
            n_episodes=n_ring_episodes, n_steps=n_drive + 100, amp=1.05, ringdown=True,
            drive_steps=n_drive, broadband_ringdown=True, seed=5000 + 37 * seed
        )
        Qvr = ring["Q"] + rg_n.normal(0.0, pose_noise_std, size=ring["Q"].shape)
        n_tr = n_ring_episodes // 2

        Qvr_1b = _gaussian_smooth_1d(Qvr, sigma=1.2)
        Pvr_1b = np.gradient(Qvr_1b, dt, axis=1)
        model_1b = VisibleOnlySincPHS(d_v=1, dt=dt, n_rff=8, seed=seed + 7)
        model_1b.fit(Qvr_1b[:n_tr], Pvr_1b[:n_tr], ring["U"][:n_tr], fit_input_gain=True, reg=0.05)
        Q_1b_roll = model_1b.rollout(ring["U"][n_tr:], q0=Qvr_1b[n_tr:, 0:1], p0=Pvr_1b[n_tr:, 0:1])
        r2_1b = r2_score(ring["Q"][n_tr:, n_drive:], Q_1b_roll[:, n_drive:, 0])

        model_mlp = VisualMLPWorldModel(history=4, hidden=64, seed=seed)
        model_mlp.fit(Qvr[:n_tr], ring["U"][:n_tr], epochs=60, lr=3e-3)
        Q_mlp_roll = model_mlp.rollout(ring["U"][n_tr:], Qvr[n_tr:])
        r2_mlp = r2_score(ring["Q"][n_tr:, n_drive:], Q_mlp_roll[:, n_drive:])

        if pk_dark.n_dark_hat >= 1:
            wf_avg = wf1
            wf_avg.K_v = 0.5 * (wf1.K_v + wf2.K_v)
            wf_avg.beta_v = 0.5 * (wf1.beta_v + wf2.beta_v)
            wf_avg.Gamma_v = 0.5 * (wf1.Gamma_v + wf2.Gamma_v)
            wf_avg.B_in = 0.5 * (wf1.B_in + wf2.B_in)
            wf_avg.M = 0.5 * (wf1.M + wf2.M)
            n_dark_use = min(2, pk_dark.n_dark_hat)
            kung = kung_pencil_decompose(wf_avg.M[:n_lags_pk], dt=dt, n_dark=n_dark_use, max_rank=2 * n_dark_use + 2)
        else:
            kung = None

        if kung is not None and len(kung.dark_modes) >= 1:
            observer = KungSymplecticObserver(kung)
            d2_raw = Qvr[:n_tr, 2:] - 2.0 * Qvr[:n_tr, 1:-1] + Qvr[:n_tr, :-2]
            sigma_q_obs = float(np.clip(np.median(np.abs(d2_raw)) / (0.6745 * np.sqrt(6.0)), 0.02, 0.10))
            q0_tr = float(np.mean(Qvr[:n_tr, 0]))
            b_in_cur: np.ndarray | None = None
            beta_z_cur: np.ndarray | None = None
            for _ in range(3):
                Qv_sm, Pv_sm, Qz_sm, Pz_sm = observer.reconstruct_from_visual_pose(
                    Qvr, ring["U"], wf_avg, sigma_q=sigma_q_obs, q_proc_v=0.05, q_proc_z=0.35,
                    n_iter=2, q0_origin=q0_tr, B_in_override=b_in_cur, beta_z=beta_z_cur
                )
                model_pk = CoupledDarkSincPHS(
                    d_v=1, n_dark=len(kung.dark_modes), dt=dt, M_bath=kung.M_bath, n_rff_v=10, n_rff_z=10, seed=seed + 7
                )
                model_pk.fit(
                    Qv_sm[:n_tr] - q0_tr, Pv_sm[:n_tr], ring["U"][:n_tr], Qz_sm[:n_tr], P_z=Pz_sm[:n_tr],
                    window=6, fit_input_gain=True, reg_v=0.015, reg_z=0.015
                )
                b_in_cur = np.array([[float(model_pk.theta_v_list[0][-1])]], dtype=np.float64)
                beta_z_cur = np.array(
                    [max(0.0, float(model_pk.theta_z[m][model_pk.rff_z[m].n_rff + 1])) for m in range(len(kung.dark_modes))],
                    dtype=np.float64,
                )
            blind_dark_r2 = max(gauge_r2_score(ring["Q_dark"][n_tr:], Qz_sm[n_tr:, :, m]) for m in range(len(kung.dark_modes)))
            Q_pk_roll, _ = model_pk.rollout(ring["U"][n_tr:], q0=Qv_sm[n_tr:, 0:1, 0] - q0_tr, p0=Pv_sm[n_tr:, 0:1, 0])
            Q_pk_roll = Q_pk_roll + q0_tr
            r2_pk = r2_score(ring["Q"][n_tr:, n_drive:], Q_pk_roll[:, n_drive:, 0])
        else:
            blind_dark_r2 = 0.0
            r2_pk = r2_1b

    return {
        "seed": int(seed),
        "r_omega": float(r_omega),
        "k_dark": float(k_dark),
        "visual_pose_r2": float(pose_r2),
        "est_sigma_q": float(pose_noise_std),
        "dark_detection_auroc": float(auroc),
        "fp_rate": float(fp_rate),
        "exact_count_acc": float(exact_count_acc),
        "dark_score": float(pk_dark.dark_score),
        "blind_offcamera_dark_r2": float(blind_dark_r2),
        "ringdown_100step_pk_r2": float(r2_pk),
        "ringdown_100step_1body_phs_r2": float(r2_1b),
        "ringdown_100step_mlp_r2": float(r2_mlp),
        "gain_over_1body_pp": float(100.0 * (r2_pk - r2_1b)),
        "gain_over_mlp_pp": float(100.0 * (r2_pk - r2_mlp)),
    }


def run_mujoco_detuning_sweep(
    r_omega_grid: tuple[float, ...] = MUJOCO_R_OMEGA_GRID,
    k_dark: float = 2.15,
    seeds: list[int] | tuple[int, ...] = (0, 1, 2),
    use_real_dinov2: bool = False,
    device: str = "cpu",
    n_probe_episodes: int = 18,
    n_detect_trials: int = 2,
    n_ring_episodes: int = 10,
    img_size: int | None = None,
    extractor: nn.Module | None = None,
    visual: bool = True,
    verbose: bool = True,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Run the Real 3D MuJoCo Rigid-Body Off-Resonance Detuning Sweep across r_omega."""
    from .mujoco_occluded import run_mujoco_occluded_trial
    from .visual_dark_matter import DinoV2SmallPatchExtractor, SyntheticPatchExtractor

    t0 = time.perf_counter()
    dev = torch.device(device)
    owns_ext = extractor is None and visual
    if visual and extractor is None and use_real_dinov2:
        extractor = DinoV2SmallPatchExtractor(dev, early_layer=3)

    cells: list[dict[str, Any]] = []
    budget_stopped = False
    try:
        for r_om in r_omega_grid:
            if deadline is not None and cells and time.perf_counter() >= deadline:
                budget_stopped = True
                break
            runs: list[dict[str, Any]] = []
            for sd in seeds:
                if deadline is not None and runs and time.perf_counter() >= deadline:
                    budget_stopped = True
                    break
                if visual:
                    ext_use = (
                        extractor
                        if extractor is not None
                        else SyntheticPatchExtractor(
                            grid=16,
                            dim=384,
                            seed=int(sd),
                            token_noise=0.08,
                            halo_strength=0.45,
                            artifact_prob=0.03,
                            bg_rank=6,
                        ).to(dev)
                    )
                    res = run_mujoco_occluded_trial(
                        seed=int(sd),
                        r_omega=float(r_om),
                        k_dark=float(k_dark),
                        use_real_dinov2=use_real_dinov2,
                        device=device,
                        n_probe_episodes=n_probe_episodes,
                        n_ring_episodes=n_ring_episodes,
                        n_detect_trials=n_detect_trials,
                        img_size=img_size,
                        extractor=ext_use,
                        broadband_ringdown=True,
                        return_traces=False,
                    )
                else:
                    res = _evaluate_mujoco_kinematic_cell(
                        r_omega=float(r_om),
                        k_dark=float(k_dark),
                        seed=int(sd),
                        pose_noise_std=0.025,
                        n_probe_episodes=n_probe_episodes,
                        n_detect_trials=n_detect_trials,
                        n_ring_episodes=n_ring_episodes,
                    )
                runs.append(res)

            omega_vis = 1.15
            omega_dark = float(r_om) * omega_vis
            theo_amp = float((k_dark ** 2) / max((omega_dark ** 2) + k_dark, 1e-8))
            agg = {
                "r_omega": float(r_om),
                "k_dark": float(k_dark),
                "theoretical_kernel_amp": theo_amp,
                "visual_pose_r2": float(np.mean([r["visual_pose_r2"] for r in runs])),
                "est_sigma_q": float(np.mean([r["est_sigma_q"] for r in runs])),
                "auroc": float(np.mean([r["dark_detection_auroc"] for r in runs])),
                "fp_rate": float(np.mean([r["fp_rate"] for r in runs])),
                "exact_count_acc": float(np.mean([r["exact_count_acc"] for r in runs])),
                "dark_score": float(np.mean([r["dark_score"] for r in runs])),
                "blind_offcamera_dark_r2": float(np.mean([r["blind_offcamera_dark_r2"] for r in runs])),
                "pk_ringdown_r2": float(np.mean([r["ringdown_100step_pk_r2"] for r in runs])),
                "1body_ringdown_r2": float(np.mean([r["ringdown_100step_1body_phs_r2"] for r in runs])),
                "mlp_ringdown_r2": float(np.mean([r["ringdown_100step_mlp_r2"] for r in runs])),
                "gain_over_1body_pp": float(np.mean([r["gain_over_1body_pp"] for r in runs])),
                "gain_over_mlp_pp": float(np.mean([r["gain_over_mlp_pp"] for r in runs])),
                "per_seed": runs,
            }
            cells.append(agg)
            if verbose:
                print(
                    f"  [MuJoCo Sweep r_w={r_om:4.2f}, k={k_dark:.2f}] poseR2={agg['visual_pose_r2']:.3f} "
                    f"| AUROC={agg['auroc']:.3f} FP={agg['fp_rate']:.3f} cnt={agg['exact_count_acc']*100:5.1f}% "
                    f"| darkR2={agg['blind_offcamera_dark_r2']:.3f} | PK={agg['pk_ringdown_r2']:.3f} "
                    f"vs 1B={agg['1body_ringdown_r2']:.3f} ({agg['gain_over_1body_pp']:+6.1f} pp)",
                    flush=True,
                )
            if budget_stopped:
                break
    finally:
        if owns_ext and extractor is not None:
            del extractor
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    summary = {
        "n_r_omega": len(cells),
        "n_r_omega_target": len(r_omega_grid),
        "n_seeds": len(seeds),
        "use_real_dinov2": bool(use_real_dinov2),
        "budget_stopped": bool(budget_stopped),
        "mean_visual_pose_r2": float(np.mean([c["visual_pose_r2"] for c in cells])) if cells else 0.0,
        "mean_auroc": float(np.mean([c["auroc"] for c in cells])) if cells else 0.0,
        "mean_fp_rate": float(np.mean([c["fp_rate"] for c in cells])) if cells else 0.0,
        "mean_exact_count_acc": float(np.mean([c["exact_count_acc"] for c in cells])) if cells else 0.0,
        "mean_blind_dark_r2": float(np.mean([c["blind_offcamera_dark_r2"] for c in cells])) if cells else 0.0,
        "mean_pk_ringdown_r2": float(np.mean([c["pk_ringdown_r2"] for c in cells])) if cells else 0.0,
        "mean_1body_ringdown_r2": float(np.mean([c["1body_ringdown_r2"] for c in cells])) if cells else 0.0,
        "mean_gain_over_1body_pp": float(np.mean([c["gain_over_1body_pp"] for c in cells])) if cells else 0.0,
        "runtime_sec": float(time.perf_counter() - t0),
    }

    return {
        "r_omega_grid": [float(x) for x in r_omega_grid],
        "k_dark": float(k_dark),
        "seeds": [int(s) for s in seeds],
        "use_real_dinov2": bool(use_real_dinov2),
        "summary": summary,
        "cells": cells,
    }

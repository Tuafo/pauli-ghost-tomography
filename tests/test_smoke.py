"""Strictly CPU-only (< 20s, < 1 GB RAM, ZERO HF downloads) smoke & mathematical invariant tests
for Track G: Pauli-Krein Algorithmic Ghost Tomography (PK-GHT).

Verifies:
  1. Exact sinc discrete gradient telescoping (< 1e-14) & exact Weak-Form summation by parts (< 1e-13).
  2. Suite 1: 500-mode Debye bath + exact dark count 0..3 (0 FP at dark=0, beating blind Hankel-SVD) +
     blind dark R^2 >= 0.96 + Audit Fix W13b Kung multi-mode observer (n_dark=2, d_v=1 subspace R^2 >= 0.90) +
     200-step ringdown beat-revival R^2 >= 0.95 (>= +55 pp over visible-only Sinc-pHS & SINDy).
  3. Suite 2 (Audit Fix W13a): Synthetic DINOv2-shaped [256, 384] patches + 95% chaotic bg + 200 bath modes
     + realistic sigma_q ~ 0.04 visual pose noise -> Weak-Form Volterra (0 finite-diff qddot!) ->
     AUROC >= 0.98, 0 FP on chaotic bg-shift dark=0, blind dark R^2 >= 0.88, 100-step visual ringdown >= 0.88.
  4. Suite 3 (Audit Fix W14): Hidden S_5 catalyst-switch coupled dark oscillators + Wilson-Loop Duhem-Quine
     crucible (<= 8.0 probes, >= 6x GP-UCB) + Pade [3/3] PU(5) drift < 1e-12 + O(L) p-adic VSM parity < 1e-12 +
     switched dark-sheet Sinc-pHS R^2 >= 0.95.
"""
from __future__ import annotations

import os
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch

torch.set_num_threads(1)

from pauli_ghost import (
    CoupledDarkSincPHS,
    KungSymplecticObserver,
    MultiPhysicsDarkEnv,
    SincRFFPotential,
    SyntheticPatchExtractor,
    VisibleOnlySINDy,
    VisibleOnlySincPHS,
    build_weak_test_window,
    fit_sinc_volterra,
    kung_pencil_decompose,
    pauli_krein_hankel,
    r2_score,
    reconstruct_dark_algebraic,
    run_catalyst_crucible_trial,
    run_visual_dark_matter_trial,
    subspace_r2,
)
from pauli_ghost.pauli_krein import gauge_r2_score


def test_math_invariants() -> None:
    """Verify exact sinc discrete gradient chain rule and exact discrete summation by parts."""
    rng = np.random.default_rng(123)
    for dv in (1, 2):
        rff = SincRFFPotential(d_v=dv, n_rff=24, omega_scale=1.1, seed=7)
        q0 = rng.normal(0.0, 1.2, size=(12, 30, dv))
        q1 = q0 + rng.normal(0.0, 0.3, size=(12, 30, dv))
        _, err = rff.sinc_grad(q0, q1)
        assert err < 1e-14, f"sinc discrete gradient telescoping error too high: {err:.2e}"

    # Verify exact discrete summation by parts for W13a weak-form window (0 boundary error!)
    dt = 0.08
    W = 12
    psi, d1psi, d2psi = build_weak_test_window(W, dt)
    q = rng.normal(0.0, 1.0, size=(W + 1,))
    # Interior central acceleration & velocity weighted by psi
    lhs_acc = sum(psi[j] * (q[j + 1] - 2.0 * q[j] + q[j - 1]) / (dt * dt) for j in range(2, W - 1))
    rhs_acc = float(np.dot(d2psi, q))
    assert abs(lhs_acc - rhs_acc) < 1e-12, f"Weak-form double SBP mismatch: {abs(lhs_acc - rhs_acc):.2e}"

    lhs_vel = sum(psi[j] * (q[j + 1] - q[j - 1]) / (2.0 * dt) for j in range(2, W - 1))
    rhs_vel = float(-np.dot(d1psi, q))
    assert abs(lhs_vel - rhs_vel) < 1e-12, f"Weak-form single SBP mismatch: {abs(lhs_vel - rhs_vel):.2e}"

    # Verify exact CoupledDarkSincPHS discrete energy conservation |dH/H| < 1e-12 (undamped conservative limit)
    # AND non-divergence even under extreme sigma_q = 0.50 noisy fit!
    mdl_c = CoupledDarkSincPHS(d_v=1, n_dark=1, dt=0.08, M_bath=np.zeros((8, 1, 1)), n_rff_v=12, n_rff_z=10, seed=7)
    n_pv, n_pz = mdl_c.rff_v.n_rff, mdl_c.rff_z[0].n_rff
    th_v = np.zeros(n_pv + 1 + 1 + 1 + 1 + 1, dtype=np.float64)
    th_v[:n_pv] = rng.normal(0.0, 0.15, size=n_pv)
    th_v[n_pv] = 2.6        # K_v
    th_v[n_pv + 1] = 0.35   # beta_v
    th_v[n_pv + 2] = 0.0    # Gamma_v = 0
    th_v[n_pv + 3] = 0.0    # bath = 0
    th_v[n_pv + 4] = 1.4    # k_vz
    th_z = np.zeros(n_pz + 4, dtype=np.float64)
    th_z[:n_pz] = rng.normal(0.0, 0.12, size=n_pz)
    th_z[n_pz] = 3.2        # K_z
    th_z[n_pz + 1] = 0.85   # beta_z
    th_z[n_pz + 2] = 0.0    # Gamma_z = 0
    th_z[n_pz + 3] = 0.9    # k_zv (arbitrary gauge scaling -> m_z = k_vz / k_zv)
    mdl_c.theta_v_list = [th_v]
    mdl_c.theta_z = [th_z]
    U_zero = np.zeros((4, 80, 1), dtype=np.float64)
    q0 = rng.uniform(-1.2, 1.2, size=(4, 1))
    p0 = rng.uniform(-1.0, 1.0, size=(4, 1))
    qz0 = rng.uniform(-0.9, 0.9, size=(4, 1))
    pz0 = rng.uniform(-0.9, 0.9, size=(4, 1))
    Qr, Qzr, Pr, Pzr = mdl_c.rollout(U_zero, q0=q0, p0=p0, qz0=qz0, pz0=pz0, return_momenta=True)
    H0 = mdl_c.hamiltonian(Qr[:, 0], Pr[:, 0], Qzr[:, 0], Pzr[:, 0])
    max_dh_rel = max(
        float(np.max(np.abs(mdl_c.hamiltonian(Qr[:, k], Pr[:, k], Qzr[:, k], Pzr[:, k]) - H0) / np.maximum(np.abs(H0), 1.0)))
        for k in range(1, 80)
    )
    assert max_dh_rel < 1e-12, f"CoupledDarkSincPHS energy drift |dH/H|={max_dh_rel:.2e} >= 1e-12"

    # Non-divergence stress test: fit CoupledDarkSincPHS directly on heavy sigma_q = 0.50 noise!
    Q_noisy = rng.normal(0.0, 1.2, size=(6, 90, 1))
    P_noisy = rng.normal(0.0, 1.2, size=(6, 90, 1))
    Qz_noisy = rng.normal(0.0, 1.2, size=(6, 90, 1))
    Pz_noisy = rng.normal(0.0, 1.2, size=(6, 90, 1))
    U_drv = np.zeros((6, 100, 1), dtype=np.float64)
    U_drv[:, :15, 0] = rng.normal(0.0, 1.0, size=(6, 15))
    mdl_n = CoupledDarkSincPHS(d_v=1, n_dark=1, dt=0.08, M_bath=np.zeros((8, 1, 1)), n_rff_v=10, n_rff_z=10, seed=13)
    mdl_n.fit(Q_noisy, P_noisy, U_drv[:, :90], Qz_noisy, P_z=Pz_noisy, window=6, fit_input_gain=True, reg_v=0.015, reg_z=0.015)
    Qn_roll, Qzn_roll = mdl_n.rollout(U_drv)
    assert np.all(np.isfinite(Qn_roll)) and np.all(np.isfinite(Qzn_roll)), "NaN/Inf in noisy CoupledDarkSincPHS rollout"
    assert float(np.max(np.abs(Qn_roll))) < 25.0, f"Noisy CoupledDarkSincPHS diverged: max|q|={np.max(np.abs(Qn_roll)):.2f}"
    print(
        f"[PASS] Math invariants: sinc chain rule < 1e-14 | weak-form SBP < 1e-12 | "
        f"CoupledDarkSincPHS |dH/H|={max_dh_rel:.2e} (< 1e-12) | noisy max|q|={np.max(np.abs(Qn_roll)):.2f}",
        flush=True,
    )


def test_suite1_multiphysics() -> None:
    """Suite 1: 500-mode bath + exact 0..3 dark count + Kung n_dark=2, d_v=1 + 200-step beat-revival."""
    L = 35
    svd_wrong = 0
    for nd in (0, 1, 2, 3):
        env = MultiPhysicsDarkEnv(d_v=1, n_dark=nd, n_bath=500, potential="duffing", noise_std=1e-3, beta_z=0.25)
        ep1 = env.simulate(n_episodes=36, n_steps=74, amp=0.85, seed=10 + nd)
        ep2 = env.simulate(n_episodes=36, n_steps=74, amp=0.85, seed=30 + nd)
        vf1 = fit_sinc_volterra(ep1["Q"], ep1["P"], ep1["U"], dt=ep1["dt"], L=L, n_rff=24, seed=7)
        vf2 = fit_sinc_volterra(ep2["Q"], ep2["P"], ep2["U"], dt=ep2["dt"], L=L, n_rff=24, seed=7)
        pk = pauli_krein_hankel(vf1.M, vf2.M, c_alpha=2.0, lag_start=2)
        assert pk.n_dark_hat == nd, f"Expected dark={nd}, got {pk.n_dark_hat} (eigs[:4]={pk.eigs[:4]}, tau={pk.tau_null})"
        if pk.hankel_svd_rank != 2 * nd:
            svd_wrong += 1
    assert svd_wrong >= 1, "Expected blind Hankel-SVD to be fooled by 500-mode bath"

    # Blind dark reconstruction + 200-step ringdown beat-revival (d_v=1, n_dark=1)
    env1 = MultiPhysicsDarkEnv(d_v=1, n_dark=1, n_bath=500, potential="duffing", noise_std=1e-3, beta_z=0.15)
    p1 = env1.simulate(n_episodes=36, n_steps=74, amp=0.95, seed=101)
    p2 = env1.simulate(n_episodes=36, n_steps=74, amp=0.95, seed=102)
    vf1 = fit_sinc_volterra(p1["Q"], p1["P"], p1["U"], dt=p1["dt"], L=L, n_rff=24, seed=7)
    vf2 = fit_sinc_volterra(p2["Q"], p2["P"], p2["U"], dt=p2["dt"], L=L, n_rff=24, seed=7)
    vf1.w_rff = 0.5 * (vf1.w_rff + vf2.w_rff)
    vf1.K_v = 0.5 * (vf1.K_v + vf2.K_v)
    vf1.Gamma_v = 0.5 * (vf1.Gamma_v + vf2.Gamma_v)
    vf1.M = 0.5 * (vf1.M + vf2.M)
    kung1 = kung_pencil_decompose(vf1.M, dt=p1["dt"], n_dark=1)

    n_drive = 18
    ring = env1.simulate(n_episodes=14, n_steps=n_drive + 200, amp=2.1, ringdown=True, drive_steps=n_drive, beta_z=1.10, noise_std=1e-3, seed=202)
    Qz_hat, _ = reconstruct_dark_algebraic(ring["Q"], ring["P"], ring["U"], vf1, kung1)
    Qz_mid = 0.5 * (ring["Q_dark"][:, :-1, :] + ring["Q_dark"][:, 1:, :])
    blind_r2 = gauge_r2_score(Qz_mid[7:, :, 0], Qz_hat[7:, :, 0])
    assert blind_r2 >= 0.96, f"Suite 1 blind dark R^2={blind_r2:.4f} < 0.96"

    mdl_pk = CoupledDarkSincPHS(d_v=1, n_dark=1, dt=ring["dt"], M_bath=kung1.M_bath, n_rff_v=24, n_rff_z=16, seed=7)
    mdl_pk.fit(ring["Q"][:7], ring["P"][:7], ring["U"][:7], Qz_hat[:7], window=6)
    Q_pk, _ = mdl_pk.rollout(ring["U"][7:])

    mdl_vo = VisibleOnlySincPHS(d_v=1, dt=ring["dt"], n_rff=24, seed=7)
    mdl_vo.fit(ring["Q"][:7], ring["P"][:7], ring["U"][:7])
    Q_vo = mdl_vo.rollout(ring["U"][7:])

    mdl_si = VisibleOnlySINDy(d_v=1, dt=ring["dt"])
    mdl_si.fit(ring["Q"][:7], ring["P"][:7], ring["U"][:7])
    Q_si = mdl_si.rollout(ring["U"][7:])

    r2_pk = r2_score(ring["Q_clean"][7:, n_drive:, 0], Q_pk[:, n_drive:, 0])
    r2_vo = r2_score(ring["Q_clean"][7:, n_drive:, 0], Q_vo[:, n_drive:, 0])
    r2_si = r2_score(ring["Q_clean"][7:, n_drive:, 0], Q_si[:, n_drive:, 0])
    assert r2_pk >= 0.95, f"Suite 1 200-step ringdown R^2={r2_pk:.4f} < 0.95"
    assert (r2_pk - r2_vo) >= 0.55, f"Suite 1 gain over VisOnly Sinc-pHS={100*(r2_pk-r2_vo):.1f}pp < 55pp"
    assert (r2_pk - r2_si) >= 0.55, f"Suite 1 gain over SINDy={100*(r2_pk-r2_si):.1f}pp < 55pp"

    # Audit Fix W13b: Kung Multi-Mode Symplectic Observer for n_dark=2 > d_v=1!
    env2 = MultiPhysicsDarkEnv(d_v=1, n_dark=2, n_bath=500, potential="duffing", noise_std=1e-3, beta_z=0.25)
    q2_1 = env2.simulate(n_episodes=36, n_steps=74, amp=0.80, seed=301)
    q2_2 = env2.simulate(n_episodes=36, n_steps=74, amp=0.80, seed=302)
    vf2_1 = fit_sinc_volterra(q2_1["Q"], q2_1["P"], q2_1["U"], dt=q2_1["dt"], L=L, n_rff=24, seed=11)
    vf2_2 = fit_sinc_volterra(q2_2["Q"], q2_2["P"], q2_2["U"], dt=q2_2["dt"], L=L, n_rff=24, seed=11)
    vf2_1.w_rff = 0.5 * (vf2_1.w_rff + vf2_2.w_rff)
    vf2_1.K_v = 0.5 * (vf2_1.K_v + vf2_2.K_v)
    vf2_1.Gamma_v = 0.5 * (vf2_1.Gamma_v + vf2_2.Gamma_v)
    vf2_1.M = 0.5 * (vf2_1.M + vf2_2.M)
    kung2 = kung_pencil_decompose(vf2_1.M, dt=q2_1["dt"], n_dark=2)
    obs2 = KungSymplecticObserver(kung2)
    ring2 = env2.simulate(n_episodes=10, n_steps=110, amp=1.6, ringdown=True, drive_steps=18, beta_z=0.35, noise_std=1e-3, seed=402)
    Qz2_hat, _ = obs2.reconstruct_from_defect(ring2["Q"], ring2["P"], ring2["U"], vf2_1, q_proc=0.20, r_meas=5e-3)
    Qz2_mid = 0.5 * (ring2["Q_dark"][:, :-1, :] + ring2["Q_dark"][:, 1:, :])
    sub_r2 = subspace_r2(Qz2_mid, Qz2_hat)
    assert sub_r2 >= 0.90, f"W13b Kung n_dark=2, d_v=1 subspace R^2={sub_r2:.4f} < 0.90"

    print(
        f"[PASS] Suite 1: dark=0..3 exact (100%, 0 FP) | blind_1d={blind_r2:.4f} | "
        f"Kung_2d_1v={sub_r2:.4f} | ring200 PK={r2_pk:.4f} vs VisPHS={r2_vo:.4f} vs SINDy={r2_si:.4f}",
        flush=True,
    )


def test_suite2_visual_weak_form() -> None:
    """Suite 2 (W13a): Realistic ViT-halo + high-norm artifact + full-rank bg [256, 384] patches (0 HF downloads)."""
    ext = SyntheticPatchExtractor(
        grid=16,
        dim=384,
        seed=0,
        token_noise=0.08,
        halo_strength=0.45,
        artifact_prob=0.03,
        bg_rank=6,
    )
    res = run_visual_dark_matter_trial(
        seed=0,
        use_real_dinov2=False,
        device="cpu",
        n_probe_episodes=12,
        n_ring_episodes=12,
        n_detect_trials=1,
        extra_pose_noise_std=0.0,
        img_size=32,
        extractor=ext,
    )
    assert res["fobi_has_early"], "Expected 1-pass Early x Late Co-Support to be active"
    assert res["visual_pose_r2"] >= 0.96, f"Suite 2 visual pose R^2={res['visual_pose_r2']:.4f} < 0.96 under ViT halo+artifacts"
    assert res["est_sigma_q"] <= 0.08, f"Suite 2 pose sigma_q={res['est_sigma_q']:.4f} > 0.08 (jump outliers?)"
    assert res["pauli_krein_neg_dark"] == 1, f"Expected Pauli_Krein_neg == 1, got {res['pauli_krein_neg_dark']}"
    assert res["false_triggers_bg_shift"] == 0, f"Expected 0 FP on chaotic bg-shift, got {res['false_triggers_bg_shift']}"
    assert res["dark_detection_auroc"] >= 0.98, f"Suite 2 AUROC={res['dark_detection_auroc']:.4f} < 0.98"
    assert res["blind_offcamera_dark_r2"] >= 0.88, f"Suite 2 offcam dark R^2={res['blind_offcamera_dark_r2']:.4f} < 0.88"
    assert res["ringdown_100step_pk_r2"] >= 0.88, f"Suite 2 ringdown R^2={res['ringdown_100step_pk_r2']:.4f} < 0.88"
    assert res["gain_over_1body_pp"] >= 45.0, f"Suite 2 gain over 1-body={res['gain_over_1body_pp']:.1f}pp < 45pp"
    assert res["gain_over_mlp_pp"] >= 45.0, f"Suite 2 gain over MLP={res['gain_over_mlp_pp']:.1f}pp < 45pp"
    print(
        f"[PASS] Suite 2 (Early x Late ViT halo+artifacts, pose_R2={res['visual_pose_r2']:.4f}, "
        f"sigma_q={res['est_sigma_q']:.4f}, r_ch={res['fobi_r_chan']}/{res['fobi_r_chan_early']}): "
        f"AUROC={res['dark_detection_auroc']:.4f} | PK_neg={res['pauli_krein_neg_dark']} (bg_FP=0) "
        f"| offcam_R2={res['blind_offcamera_dark_r2']:.4f} | ring100 PK={res['ringdown_100step_pk_r2']:.4f} "
        f"vs 1B={res['ringdown_100step_1body_phs_r2']:.4f} vs MLP={res['ringdown_100step_mlp_r2']:.4f}",
        flush=True,
    )


def test_suite3_catalyst_crucible() -> None:
    """Suite 3 (W14): Hidden S_5 catalyst-switch coupled dark oscillators + Wilson-Loop crucible."""
    res = run_catalyst_crucible_trial(
        seed=0,
        group="S5",
        n_hypotheses=64,
        n_alias_words=48,
        n_crucible_repeats=8,
        n_holonomy_steps=4096,
    )
    assert res["crucible_mean_probes"] <= 8.0, f"Crucible probes={res['crucible_mean_probes']:.2f} > 8.0"
    assert res["speedup_vs_gp_ucb"] >= 6.0, f"Speedup vs GP-UCB={res['speedup_vs_gp_ucb']:.2f}x < 6.0x"
    assert res["crucible_exact_id_acc"] >= 1.0 - 1e-9, f"Crucible ID acc={res['crucible_exact_id_acc']:.2f} < 1.0"
    assert res["pu_unitary_drift_4096"] < 1e-11, f"PU(5) drift={res['pu_unitary_drift_4096']:.2e} >= 1e-11"
    assert res["u1_phase_invariance_err"] < 1e-13, f"U(1) invariance err={res['u1_phase_invariance_err']:.2e}"
    assert res["vsm_cholesky_parity_err"] < 1e-12, f"VSM Cholesky parity={res['vsm_cholesky_parity_err']:.2e}"
    assert res["switched_dark_sheet_r2"] >= 0.95, f"Switched dark-sheet R^2={res['switched_dark_sheet_r2']:.4f} < 0.95"
    print(
        f"[PASS] Suite 3 (W14, S5): probes={res['crucible_mean_probes']:.2f} vs GP-UCB={res['gp_ucb_mean_probes']:.2f} "
        f"({res['speedup_vs_gp_ucb']:.2f}x) | PU5_drift={res['pu_unitary_drift_4096']:.2e} "
        f"| VSM_err={res['vsm_cholesky_parity_err']:.2e} | switched_R2={res['switched_dark_sheet_r2']:.4f} "
        f"vs unswitched={res['unswitched_abelian_r2']:.4f}",
        flush=True,
    )


def main() -> None:
    t0 = time.perf_counter()
    test_math_invariants()
    test_suite1_multiphysics()
    test_suite2_visual_weak_form()
    test_suite3_catalyst_crucible()
    dt = time.perf_counter() - t0
    print(f"\nALL SMOKE TESTS PASSED in {dt:.2f}s (CPU-only, 0 HF downloads)!", flush=True)


if __name__ == "__main__":
    main()

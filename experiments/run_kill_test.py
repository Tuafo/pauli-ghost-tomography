"""Track G (Pauli-Krein Algorithmic Ghost Tomography) 3-Suite Kill-Test Runner.

Executes all 3 pre-registered Suites (across seeds [0, 1, 2] in --mode l4, or 1 fast seed in
--mode smoke) and writes strict honest PASS / KILL verdicts to results/kill_test_results.json.

Suites:
  - Suite 1: Multi-Physics Dark-Particle Counting & Nonlinear Reconstruction (d_v in {1, 2}
    Duffing/Kepler + 500-mode Debye bath + n_dark in {0, 1, 2, 3} + Kung n_dark=2, d_v=1 +
    200-step ringdown beat-revival vs VisibleOnly Sinc-pHS & SINDy).
  - Suite 2: Zero-Pixel Off-Camera Dark-Matter Body Video Discovery on REAL facebook/dinov2-small
    ([256, 384] patches, 95% chaotic bg + 200 bath modes, signed bipolar MP-FOBI + Weak-Form
    sinc-Volterra W13a + chaotic bg-shift dark=0 controls + 100-step visual ringdown).
  - Suite 3: Hidden Non-Abelian S_4/S_5 Catalyst-Switch Coupled Dark Oscillators (W14:
    Wilson-Loop Duhem-Quine Crucible vs GP-UCB + Pade [3/3] PU(b) + O(L) p-adic VSM +
    switched coupled dark-sheet Sinc-pHS rollout).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from pauli_ghost import (
    CoupledDarkSincPHS,
    DinoV2SmallPatchExtractor,
    KungSymplecticObserver,
    MultiPhysicsDarkEnv,
    SyntheticPatchExtractor,
    VisibleOnlySINDy,
    VisibleOnlySincPHS,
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


def run_suite1_seed(seed: int, n_bath: int = 500, n_probe_ep: int = 36, n_ring_steps: int = 218) -> dict:
    """Suite 1: Multi-Physics Dark-Particle Counting, Kung Observer (W13b), & 200-Step Beat-Revival."""
    t0 = time.perf_counter()
    L = 35
    count_records = []

    # 1A. Exact dark-body counting across d_v=1 (Duffing) AND d_v=2 (Kepler) behind 500-mode Debye bath
    configs = [
        (1, "duffing", 0),
        (1, "duffing", 1),
        (1, "duffing", 2),
        (1, "duffing", 3),
        (2, "kepler", 0),
        (2, "kepler", 1),
        (2, "kepler", 2),
    ]
    n_correct = 0
    fp_dark0 = 0
    svd_correct = 0
    max_sinc_err = 0.0

    for cfg_idx, (dv, pot, nd) in enumerate(configs):
        env = MultiPhysicsDarkEnv(d_v=dv, n_dark=nd, n_bath=n_bath, potential=pot, noise_std=1e-3, beta_z=0.25)
        ep1 = env.simulate(n_episodes=n_probe_ep, n_steps=74, amp=0.85, seed=100 * seed + 20 * cfg_idx + 1)
        ep2 = env.simulate(n_episodes=n_probe_ep, n_steps=74, amp=0.85, seed=100 * seed + 20 * cfg_idx + 2)
        vf1 = fit_sinc_volterra(ep1["Q"], ep1["P"], ep1["U"], dt=ep1["dt"], L=L, n_rff=24, seed=7 + seed)
        vf2 = fit_sinc_volterra(ep2["Q"], ep2["P"], ep2["U"], dt=ep2["dt"], L=L, n_rff=24, seed=7 + seed)
        pk = pauli_krein_hankel(vf1.M, vf2.M, c_alpha=2.0, lag_start=2)
        max_sinc_err = max(max_sinc_err, vf1.sinc_error, vf2.sinc_error)

        ok = pk.n_dark_hat == nd
        n_correct += int(ok)
        if nd == 0 and pk.n_dark_hat > 0:
            fp_dark0 += 1
        # Blind Hankel-SVD predicts rank / 2 oscillatory pairs if unconstrained; check if raw rank matches 2*nd
        svd_ok = pk.hankel_svd_rank == (2 * nd)
        svd_correct += int(svd_ok)
        count_records.append({
            "d_v": dv,
            "potential": pot,
            "true_n_dark": nd,
            "pauli_krein_hat": pk.n_dark_hat,
            "hankel_svd_rank": pk.hankel_svd_rank,
            "min_eigs": [float(x) for x in np.round(pk.eigs[:4], 4)],
            "tau_null": float(pk.tau_null),
            "exact": bool(ok),
        })

    # 1B. Blind dark trajectory reconstruction (n_dark <= d_v: d_v=1, n_dark=1) + 200-step ringdown beat-revival!
    n_drive = 18
    env1 = MultiPhysicsDarkEnv(d_v=1, n_dark=1, n_bath=n_bath, potential="duffing", noise_std=1e-3, beta_z=0.15)
    p1 = env1.simulate(n_episodes=n_probe_ep, n_steps=74, amp=0.95, seed=500 + 31 * seed + 1)
    p2 = env1.simulate(n_episodes=n_probe_ep, n_steps=74, amp=0.95, seed=500 + 31 * seed + 2)
    vf1 = fit_sinc_volterra(p1["Q"], p1["P"], p1["U"], dt=p1["dt"], L=L, n_rff=24, seed=7 + seed)
    vf2 = fit_sinc_volterra(p2["Q"], p2["P"], p2["U"], dt=p2["dt"], L=L, n_rff=24, seed=7 + seed)
    vf_avg = vf1
    vf_avg.w_rff = 0.5 * (vf1.w_rff + vf2.w_rff)
    vf_avg.K_v = 0.5 * (vf1.K_v + vf2.K_v)
    vf_avg.Gamma_v = 0.5 * (vf1.Gamma_v + vf2.Gamma_v)
    vf_avg.M = 0.5 * (vf1.M + vf2.M)
    kung1 = kung_pencil_decompose(vf_avg.M, dt=p1["dt"], n_dark=1)

    # Strong nonlinear dark quartic beta_z=1.1 on 200-step held-out free-ringdown beat-revival!
    ring = env1.simulate(
        n_episodes=14,
        n_steps=n_ring_steps,
        amp=2.1,
        ringdown=True,
        drive_steps=n_drive,
        beta_z=1.10,
        noise_std=1e-3,
        seed=700 + 31 * seed,
    )
    Qz_hat, _ = reconstruct_dark_algebraic(ring["Q"], ring["P"], ring["U"], vf_avg, kung1)
    Qz_true_mid = 0.5 * (ring["Q_dark"][:, :-1, :] + ring["Q_dark"][:, 1:, :])
    blind_dark_1d_r2 = gauge_r2_score(Qz_true_mid[7:, :, 0], Qz_hat[7:, :, 0])

    # Fit CoupledDarkSincPHS on train half [:7], evaluate 200-step ringdown on test half [7:]
    mdl_pk = CoupledDarkSincPHS(d_v=1, n_dark=1, dt=ring["dt"], M_bath=kung1.M_bath, n_rff_v=24, n_rff_z=16, seed=7 + seed)
    mdl_pk.fit(ring["Q"][:7], ring["P"][:7], ring["U"][:7], Qz_hat[:7], window=6, reg_v=1e-4, reg_z=1e-3)
    Q_pk_roll, _ = mdl_pk.rollout(ring["U"][7:])

    # Baseline 1: Visible-only SincSymplecticPHS
    mdl_vo = VisibleOnlySincPHS(d_v=1, dt=ring["dt"], n_rff=24, seed=7 + seed)
    mdl_vo.fit(ring["Q"][:7], ring["P"][:7], ring["U"][:7], reg=1e-4)
    Q_vo_roll = mdl_vo.rollout(ring["U"][7:])

    # Baseline 2: Visible-only STLSQ SINDy
    mdl_sindy = VisibleOnlySINDy(d_v=1, dt=ring["dt"], threshold=1e-3, ridge=1e-4)
    mdl_sindy.fit(ring["Q"][:7], ring["P"][:7], ring["U"][:7])
    Q_sindy_roll = mdl_sindy.rollout(ring["U"][7:])

    ring_pk_r2 = r2_score(ring["Q_clean"][7:, n_drive:, 0], Q_pk_roll[:, n_drive:, 0])
    ring_vo_r2 = r2_score(ring["Q_clean"][7:, n_drive:, 0], Q_vo_roll[:, n_drive:, 0])
    ring_sindy_r2 = r2_score(ring["Q_clean"][7:, n_drive:, 0], Q_sindy_roll[:, n_drive:, 0])

    # 1C. CRITICAL AUDIT FIX W13b: Kung Multi-Mode Symplectic Observer for n_dark=2 > d_v=1!
    env2 = MultiPhysicsDarkEnv(d_v=1, n_dark=2, n_bath=n_bath, potential="duffing", noise_std=1e-3, beta_z=0.25)
    q2_1 = env2.simulate(n_episodes=n_probe_ep, n_steps=74, amp=0.80, seed=900 + 31 * seed + 1)
    q2_2 = env2.simulate(n_episodes=n_probe_ep, n_steps=74, amp=0.80, seed=900 + 31 * seed + 2)
    vf2_1 = fit_sinc_volterra(q2_1["Q"], q2_1["P"], q2_1["U"], dt=q2_1["dt"], L=L, n_rff=24, seed=11 + seed)
    vf2_2 = fit_sinc_volterra(q2_2["Q"], q2_2["P"], q2_2["U"], dt=q2_2["dt"], L=L, n_rff=24, seed=11 + seed)
    vf2_avg = vf2_1
    vf2_avg.w_rff = 0.5 * (vf2_1.w_rff + vf2_2.w_rff)
    vf2_avg.K_v = 0.5 * (vf2_1.K_v + vf2_2.K_v)
    vf2_avg.Gamma_v = 0.5 * (vf2_1.Gamma_v + vf2_2.Gamma_v)
    vf2_avg.M = 0.5 * (vf2_1.M + vf2_2.M)
    kung2 = kung_pencil_decompose(vf2_avg.M, dt=q2_1["dt"], n_dark=2)
    obs2 = KungSymplecticObserver(kung2)

    ring2 = env2.simulate(
        n_episodes=10, n_steps=110, amp=1.6, ringdown=True, drive_steps=18, beta_z=0.35, noise_std=1e-3, seed=1100 + 31 * seed
    )
    Qz2_hat, _ = obs2.reconstruct_from_defect(ring2["Q"], ring2["P"], ring2["U"], vf2_avg, q_proc=0.20, r_meas=5e-3)
    Qz2_true_mid = 0.5 * (ring2["Q_dark"][:, :-1, :] + ring2["Q_dark"][:, 1:, :])
    kung_2dark_1vis_subspace_r2 = subspace_r2(Qz2_true_mid, Qz2_hat)

    # Also test 2D Kepler (d_v=2, n_dark=2 <= d_v) blind algebraic reconstruction!
    env_k2 = MultiPhysicsDarkEnv(d_v=2, n_dark=2, n_bath=n_bath, potential="kepler", noise_std=1e-3, beta_z=0.25)
    qk_1 = env_k2.simulate(n_episodes=n_probe_ep, n_steps=74, amp=0.80, seed=1300 + 31 * seed + 1)
    qk_2 = env_k2.simulate(n_episodes=n_probe_ep, n_steps=74, amp=0.80, seed=1300 + 31 * seed + 2)
    vfk1 = fit_sinc_volterra(qk_1["Q"], qk_1["P"], qk_1["U"], dt=qk_1["dt"], L=L, n_rff=24, seed=19 + seed)
    vfk2 = fit_sinc_volterra(qk_2["Q"], qk_2["P"], qk_2["U"], dt=qk_2["dt"], L=L, n_rff=24, seed=19 + seed)
    vfk_avg = vfk1
    vfk_avg.w_rff = 0.5 * (vfk1.w_rff + vfk2.w_rff)
    vfk_avg.K_v = 0.5 * (vfk1.K_v + vfk2.K_v)
    vfk_avg.Gamma_v = 0.5 * (vfk1.Gamma_v + vfk2.Gamma_v)
    vfk_avg.M = 0.5 * (vfk1.M + vfk2.M)
    kung_k2 = kung_pencil_decompose(vfk_avg.M, dt=qk_1["dt"], n_dark=2)
    ring_k2 = env_k2.simulate(
        n_episodes=8, n_steps=100, amp=1.4, ringdown=True, drive_steps=18, beta_z=0.35, noise_std=1e-3, seed=1500 + 31 * seed
    )
    Qzk_hat, _ = reconstruct_dark_algebraic(ring_k2["Q"], ring_k2["P"], ring_k2["U"], vfk_avg, kung_k2)
    Qzk_true_mid = 0.5 * (ring_k2["Q_dark"][:, :-1, :] + ring_k2["Q_dark"][:, 1:, :])
    kepler_2d_blind_r2 = subspace_r2(Qzk_true_mid, Qzk_hat)

    return {
        "seed": int(seed),
        "runtime_sec": float(time.perf_counter() - t0),
        "exact_dark_count_acc": float(n_correct / len(configs)),
        "false_positives_dark0": int(fp_dark0),
        "hankel_svd_exact_acc": float(svd_correct / len(configs)),
        "sinc_chain_rule_max_err": float(max_sinc_err),
        "blind_dark_1d_r2": float(blind_dark_1d_r2),
        "blind_dark_2d_kepler_r2": float(kepler_2d_blind_r2),
        "kung_2dark_1vis_subspace_r2": float(kung_2dark_1vis_subspace_r2),
        "ringdown_200step_pk_r2": float(ring_pk_r2),
        "ringdown_200step_visonly_phs_r2": float(ring_vo_r2),
        "ringdown_200step_sindy_r2": float(ring_sindy_r2),
        "gain_over_visonly_phs_pp": float(100.0 * (ring_pk_r2 - ring_vo_r2)),
        "gain_over_sindy_pp": float(100.0 * (ring_pk_r2 - ring_sindy_r2)),
        "count_records": count_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Track G PK-GHT 3-Suite Kill-Test")
    parser.add_argument("--mode", choices=["smoke", "l4"], default="smoke")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds (default: 0 for smoke, 0,1,2 for l4)")
    parser.add_argument("--max-minutes", type=float, default=35.0)
    parser.add_argument("--out", type=str, default="results/kill_test_v3_results.json")
    args = parser.parse_args()

    t_start = time.perf_counter()
    if args.seeds is not None:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    else:
        seeds = [0] if args.mode == "smoke" else [0, 1, 2]

    use_cuda = args.device == "cuda" and torch.cuda.is_available()
    run_dev = "cuda" if use_cuda else "cpu"
    use_real_dinov2 = (args.mode == "l4")

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    print(f"[PK-GHT Kill-Test] mode={args.mode} device={run_dev} seeds={seeds} real_dinov2={use_real_dinov2}", flush=True)

    # ---- Suite 1 ----
    print("\n=== Suite 1: Multi-Physics Dark-Particle Counting & Nonlinear Reconstruction (500-mode Debye bath) ===", flush=True)
    s1_runs = []
    for sd in seeds:
        r = run_suite1_seed(seed=sd, n_bath=500, n_probe_ep=36, n_ring_steps=218)
        s1_runs.append(r)
        print(
            f"  [S1 seed={sd}] count_acc={r['exact_dark_count_acc']*100:.1f}% (FP0={r['false_positives_dark0']}, "
            f"SVD={r['hankel_svd_exact_acc']*100:.1f}%) | blind_1d={r['blind_dark_1d_r2']:.4f} "
            f"| blind_kepler2d={r['blind_dark_2d_kepler_r2']:.4f} | kung_2d_1v={r['kung_2dark_1vis_subspace_r2']:.4f} "
            f"| ring200 PK={r['ringdown_200step_pk_r2']:.4f} vs VisPHS={r['ringdown_200step_visonly_phs_r2']:.4f} "
            f"vs SINDy={r['ringdown_200step_sindy_r2']:.4f} ({r['runtime_sec']:.1f}s)",
            flush=True,
        )

    s1_summary = {
        "exact_dark_count_acc": float(np.mean([r["exact_dark_count_acc"] for r in s1_runs])),
        "total_false_positives_dark0": int(sum(r["false_positives_dark0"] for r in s1_runs)),
        "hankel_svd_exact_acc": float(np.mean([r["hankel_svd_exact_acc"] for r in s1_runs])),
        "sinc_chain_rule_max_err": float(max(r["sinc_chain_rule_max_err"] for r in s1_runs)),
        "blind_dark_1d_r2": float(np.mean([r["blind_dark_1d_r2"] for r in s1_runs])),
        "blind_dark_2d_kepler_r2": float(np.mean([r["blind_dark_2d_kepler_r2"] for r in s1_runs])),
        "kung_2dark_1vis_subspace_r2": float(np.mean([r["kung_2dark_1vis_subspace_r2"] for r in s1_runs])),
        "ringdown_200step_pk_r2": float(np.mean([r["ringdown_200step_pk_r2"] for r in s1_runs])),
        "ringdown_200step_visonly_phs_r2": float(np.mean([r["ringdown_200step_visonly_phs_r2"] for r in s1_runs])),
        "ringdown_200step_sindy_r2": float(np.mean([r["ringdown_200step_sindy_r2"] for r in s1_runs])),
        "gain_over_visonly_phs_pp": float(np.mean([r["gain_over_visonly_phs_pp"] for r in s1_runs])),
        "gain_over_sindy_pp": float(np.mean([r["gain_over_sindy_pp"] for r in s1_runs])),
    }
    s1_gates = {
        "exact_dark_count_100pct": s1_summary["exact_dark_count_acc"] >= 1.0 - 1e-12,
        "zero_fp_dark0": s1_summary["total_false_positives_dark0"] == 0,
        "beats_hankel_svd": s1_summary["exact_dark_count_acc"] > s1_summary["hankel_svd_exact_acc"],
        "blind_dark_r2_ge_096": s1_summary["blind_dark_1d_r2"] >= 0.96,
        "kung_2dark_1vis_r2_ge_090": s1_summary["kung_2dark_1vis_subspace_r2"] >= 0.90,
        "ringdown_200_r2_ge_095": s1_summary["ringdown_200step_pk_r2"] >= 0.95,
        "gain_over_visonly_ge_55pp": s1_summary["gain_over_visonly_phs_pp"] >= 55.0,
        "gain_over_sindy_ge_55pp": s1_summary["gain_over_sindy_pp"] >= 55.0,
    }
    s1_pass = all(s1_gates.values())
    print(f"  => Suite 1 Verdict: {'PASS' if s1_pass else 'KILL'} | gates={s1_gates}", flush=True)

    # ---- Suite 2 ----
    print("\n=== Suite 2: Zero-Pixel Off-Camera Dark-Matter Body Video Discovery ===", flush=True)
    # Load frozen DINOv2-small ONCE across seeds on L4 to save time & VRAM
    shared_extractor = None
    if use_real_dinov2:
        t_load = time.perf_counter()
        shared_extractor = DinoV2SmallPatchExtractor(torch.device(run_dev), early_layer=3)
        print(f"  Loaded real facebook/dinov2-small (1-pass Early-L3 x Late-L12 co-support, [256, 384] patches) in {time.perf_counter()-t_load:.1f}s", flush=True)

    s2_runs = []
    for sd in seeds:
        t_s2 = time.perf_counter()
        ext = (
            shared_extractor
            if use_real_dinov2
            else SyntheticPatchExtractor(
                grid=16, dim=384, seed=sd, token_noise=0.08, halo_strength=0.45, artifact_prob=0.03, bg_rank=6
            ).to(run_dev)
        )
        r = run_visual_dark_matter_trial(
            seed=sd,
            use_real_dinov2=use_real_dinov2,
            device=run_dev,
            n_probe_episodes=24 if args.mode == "l4" else 14,
            n_ring_episodes=12,
            n_detect_trials=6 if args.mode == "l4" else 1,
            extra_pose_noise_std=0.0,
            img_size=224 if use_real_dinov2 else 32,
            extractor=ext,
        )
        r["runtime_sec"] = float(time.perf_counter() - t_s2)
        s2_runs.append(r)
        print(
            f"  [S2 seed={sd}] pose_r2={r['visual_pose_r2']:.4f} (sigma_q={r['est_sigma_q']:.4f}, "
            f"WF_atten={r['weak_form_noise_attenuation']:.1f}x) | AUROC={r['dark_detection_auroc']:.4f} "
            f"| PK_neg={r['pauli_krein_neg_dark']} (bg_shift_FP={r['false_triggers_bg_shift']}) "
            f"| offcam_dark_R2={r['blind_offcamera_dark_r2']:.4f} | ring100 PK={r['ringdown_100step_pk_r2']:.4f} "
            f"vs 1B_pHS={r['ringdown_100step_1body_phs_r2']:.4f} vs MLP={r['ringdown_100step_mlp_r2']:.4f} "
            f"({r['runtime_sec']:.1f}s)",
            flush=True,
        )
    if shared_extractor is not None:
        del shared_extractor
        if use_cuda:
            torch.cuda.empty_cache()

    s2_summary = {
        "use_real_dinov2": bool(use_real_dinov2),
        "visual_pose_r2": float(np.mean([r["visual_pose_r2"] for r in s2_runs])),
        "est_sigma_q": float(np.mean([r["est_sigma_q"] for r in s2_runs])),
        "dark_detection_auroc": float(np.mean([r["dark_detection_auroc"] for r in s2_runs])),
        "all_pauli_krein_neg_eq_1": all(r["pauli_krein_neg_dark"] == 1 for r in s2_runs),
        "total_false_triggers_bg_shift": int(sum(r["false_triggers_bg_shift"] for r in s2_runs)),
        "blind_offcamera_dark_r2": float(np.mean([r["blind_offcamera_dark_r2"] for r in s2_runs])),
        "ringdown_100step_pk_r2": float(np.mean([r["ringdown_100step_pk_r2"] for r in s2_runs])),
        "ringdown_100step_1body_phs_r2": float(np.mean([r["ringdown_100step_1body_phs_r2"] for r in s2_runs])),
        "ringdown_100step_mlp_r2": float(np.mean([r["ringdown_100step_mlp_r2"] for r in s2_runs])),
        "gain_over_1body_pp": float(np.mean([r["gain_over_1body_pp"] for r in s2_runs])),
        "gain_over_mlp_pp": float(np.mean([r["gain_over_mlp_pp"] for r in s2_runs])),
    }
    s2_gates = {
        "auroc_ge_098": s2_summary["dark_detection_auroc"] >= 0.98,
        "pauli_krein_neg_eq_1": s2_summary["all_pauli_krein_neg_eq_1"],
        "zero_fp_bg_shift": s2_summary["total_false_triggers_bg_shift"] == 0,
        "blind_offcamera_dark_r2_ge_088": s2_summary["blind_offcamera_dark_r2"] >= 0.88,
        "ringdown_100_r2_ge_088": s2_summary["ringdown_100step_pk_r2"] >= 0.88,
        "gain_over_1body_ge_45pp": s2_summary["gain_over_1body_pp"] >= 45.0,
        "gain_over_mlp_ge_45pp": s2_summary["gain_over_mlp_pp"] >= 45.0,
    }
    s2_pass = all(s2_gates.values())
    print(f"  => Suite 2 Verdict: {'PASS' if s2_pass else 'KILL'} | gates={s2_gates}", flush=True)

    # ---- Suite 3 ----
    print("\n=== Suite 3: Hidden Non-Abelian S4/S5 Catalyst-Switch Coupled Dark Oscillators (W14) ===", flush=True)
    s3_runs = []
    for idx_s, sd in enumerate(seeds):
        t_s3 = time.perf_counter()
        grp = "S5" if (idx_s % 2 == 0) else "S4"
        r = run_catalyst_crucible_trial(
            seed=sd,
            group=grp,
            n_hypotheses=64,
            n_alias_words=48,
            n_crucible_repeats=20 if args.mode == "l4" else 10,
            n_holonomy_steps=4096,
        )
        r["runtime_sec"] = float(time.perf_counter() - t_s3)
        s3_runs.append(r)
        print(
            f"  [S3 seed={sd} {grp}] probes={r['crucible_mean_probes']:.2f} vs GP-UCB={r['gp_ucb_mean_probes']:.2f} "
            f"({r['speedup_vs_gp_ucb']:.2f}x) | id_acc={r['crucible_exact_id_acc']*100:.1f}% "
            f"| PU_drift={r['pu_unitary_drift_4096']:.2e} | VSM_err={r['vsm_cholesky_parity_err']:.2e} "
            f"| switched_R2={r['switched_dark_sheet_r2']:.4f} vs unswitched={r['unswitched_abelian_r2']:.4f} "
            f"vs visOnly={r['vis_only_sinc_phs_r2']:.4f} ({r['runtime_sec']:.1f}s)",
            flush=True,
        )

    s3_summary = {
        "crucible_mean_probes": float(np.mean([r["crucible_mean_probes"] for r in s3_runs])),
        "gp_ucb_mean_probes": float(np.mean([r["gp_ucb_mean_probes"] for r in s3_runs])),
        "speedup_vs_gp_ucb": float(np.mean([r["speedup_vs_gp_ucb"] for r in s3_runs])),
        "crucible_exact_id_acc": float(np.mean([r["crucible_exact_id_acc"] for r in s3_runs])),
        "max_pu_unitary_drift_4096": float(max(r["pu_unitary_drift_4096"] for r in s3_runs)),
        "max_u1_invariance_err": float(max(r["u1_phase_invariance_err"] for r in s3_runs)),
        "max_vsm_cholesky_err": float(max(r["vsm_cholesky_parity_err"] for r in s3_runs)),
        "switched_dark_sheet_r2": float(np.mean([r["switched_dark_sheet_r2"] for r in s3_runs])),
        "unswitched_abelian_r2": float(np.mean([r["unswitched_abelian_r2"] for r in s3_runs])),
        "vis_only_sinc_phs_r2": float(np.mean([r["vis_only_sinc_phs_r2"] for r in s3_runs])),
    }
    s3_gates = {
        "probes_le_8": s3_summary["crucible_mean_probes"] <= 8.0,
        "speedup_vs_gp_ucb_ge_6x": s3_summary["speedup_vs_gp_ucb"] >= 6.0,
        "switched_dark_sheet_r2_ge_095": s3_summary["switched_dark_sheet_r2"] >= 0.95,
        "pu_drift_lt_1e11": s3_summary["max_pu_unitary_drift_4096"] < 1e-11,
        "vsm_parity_lt_1e12": s3_summary["max_vsm_cholesky_err"] < 1e-12,
    }
    s3_pass = all(s3_gates.values())
    print(f"  => Suite 3 Verdict: {'PASS' if s3_pass else 'KILL'} | gates={s3_gates}", flush=True)

    total_sec = float(time.perf_counter() - t_start)
    peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0
    overall_pass = bool(s1_pass and s2_pass and s3_pass)
    verdict = "PASS" if overall_pass else "KILL"

    report = {
        "track": "G",
        "repo": "pauli-ghost-tomography",
        "mode": args.mode,
        "device": run_dev,
        "seeds": seeds,
        "total_runtime_sec": total_sec,
        "peak_vram_gb": peak_vram_gb,
        "verdict": verdict,
        "suites_passed": int(s1_pass) + int(s2_pass) + int(s3_pass),
        "suites_total": 3,
        "suite1": {"pass": s1_pass, "gates": s1_gates, "summary": s1_summary, "per_seed": s1_runs},
        "suite2": {"pass": s2_pass, "gates": s2_gates, "summary": s2_summary, "per_seed": s2_runs},
        "suite3": {"pass": s3_pass, "gates": s3_gates, "summary": s3_summary, "per_seed": s3_runs},
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"\n[FINAL VERDICT] {verdict} ({report['suites_passed']}/3 Suites PASS) | "
        f"wall={total_sec:.1f}s | peak_vram={peak_vram_gb:.2f} GB | saved -> {out_path}",
        flush=True,
    )
    if not overall_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

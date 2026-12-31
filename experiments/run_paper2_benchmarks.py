"""Paper-2 Live Benchmark Runner: Passive Unforced FDT + Non-Smooth Contact Mechanics.

Runs both high-leverage Paper-2 breakthroughs locally (CPU / local CUDA GPU) and
atomically writes full live benchmark results to:
    results/paper2_passive_and_contact_results.json

Breakthrough 1 — Passive Unforced Ghost Discovery (`PassiveFDTGhostTomography`, ZERO known u(t)!):
  - 3 seeds x n_dark in {0, 1, 2, 3} behind a 200-mode passive thermal Debye bath (exact 2nd FDT).
  - Colored Ornstein-Uhlenbeck ambient noise negative controls (n_dark = 0, 3 rates x 3 seeds).
  - Noisy pose-only weak-form passive discovery (sigma_q = 0.04, ZERO velocity sensor, ZERO u(t)!).
  - Exact dark-body counting accuracy, 0 FP at n_dark = 0, AUROC vs Unsigned Hankel-SVD & Welch
    PSD-Peak baselines, blind dark frequency error, and blind dark trajectory reconstruction R^2.

Breakthrough 2 — Non-Smooth Friction & Stick-Slip Operator I (`NonSmoothFrictionOperatorI`):
  - (a) 100% LIVE real physical hardware `EMPS` (`nonlinear-benchmarks`, `is_synthetic=False`):
        Paper-2 multi-scale directional Coulomb/Stribeck + PassiveContactPHS vs Paper-1 Smooth PK-GHT
        (17.08 mm), Paper-1 single Stribeck (8.59 mm), and 1,200-epoch MLP (9.91 mm).
  - (b) Coupled Discontinuous Moreau-Jean Stick-Slip + Hidden Dark Oscillator Benchmark
        (3 seeds x n_dark in {0, 1, 2} + 100-mode passive bath): Smooth PK-GHT (FP = 100% at n_dark=0)
        vs NonSmoothFrictionOperatorI + PK-GHT (0% FP at n_dark=0, 100% detection & blind R^2 >= 0.90).

Strict safety & integrity invariants:
  - ZERO `.clamp()` or `.clip()` calls across ALL new Paper-2 Python files (AST verified).
  - ZERO force `u(t)` leakage in `PassiveFDTGhostTomography`.
  - 100% LIVE real physical EMPS hardware (`is_synthetic=False`).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from pauli_ghost.nonsmooth_contact import (
    NonSmoothFrictionOperatorI,
    StickSlipDarkEnv,
    reconstruct_dark_stick_slip,
    run_live_emps_contact_benchmark,
)
from pauli_ghost.passive_fdt import (
    PassiveFDTGhostTomography,
    PassiveThermalBathEnv,
    compute_auroc,
    psd_peak_baseline_score,
    unsigned_hankel_svd_score,
)
from pauli_ghost.pauli_krein import subspace_r2


NEW_PAPER2_FILES = (
    "pauli_ghost/passive_fdt.py",
    "pauli_ghost/nonsmooth_contact.py",
    "experiments/run_paper2_benchmarks.py",
    "tests/test_paper2_passive_contact.py",
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _ast_audit_zero_clamp_clip(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """AST-verify ZERO `.clamp()` / `.clamp_()` / `.clip()` calls across all new Paper-2 modules."""
    per_file: dict[str, list[dict[str, Any]]] = {}
    total_hits = 0
    for rel in NEW_PAPER2_FILES:
        p = repo_root / rel
        if not p.exists():
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        hits: list[dict[str, Any]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                if name in ("clamp", "clamp_", "clip"):
                    hits.append({"line": int(node.lineno), "name": str(name)})
        per_file[rel] = hits
        total_hits += len(hits)
    return {"total_hits": int(total_hits), "zero_clamp_clip_pass": bool(total_hits == 0), "per_file": per_file}


def _mean_rel_freq_error_pct(true_om: np.ndarray, est_om: list[float]) -> float | None:
    """Mean relative frequency error (%) between sorted true and Kung-estimated dark frequencies."""
    if len(true_om) == 0 or len(est_om) != len(true_om):
        return None
    t_sorted = np.sort(np.asarray(true_om, dtype=np.float64))
    e_sorted = np.sort(np.asarray(est_om, dtype=np.float64))
    return float(100.0 * np.mean(np.abs(e_sorted - t_sorted) / np.maximum(t_sorted, 1e-8)))


def run_breakthrough1_passive_fdt(seeds: list[int], smoke: bool = False) -> dict[str, Any]:
    """Benchmark Breakthrough 1: Passive Unforced Ghost Discovery (ZERO known force u(t)!)."""
    t0 = time.perf_counter()
    op = PassiveFDTGhostTomography(L=46, pad=20, c_alpha=2.0, lag_start=2, weak_window=6, reg_d2=0.025)
    n_blocks = 64 if smoke else 120
    n_steps = 1600 if smoke else 2600
    burn_in = 350 if smoke else 500
    nd_list = [0, 1, 2] if smoke else [0, 1, 2, 3]

    # 1A. Thermal Debye Bath (200 modes) + n_dark in {0, 1, 2, 3}, ZERO known u(t)!
    thermal_records: list[dict[str, Any]] = []
    auroc_labels: list[int] = []
    auroc_pk_scores: list[float] = []
    auroc_svd_scores: list[float] = []
    auroc_psd_scores: list[float] = []

    print("\n=== [Breakthrough 1A] Passive Unforced Thermal Bath (200 modes, ZERO u(t)) ===", flush=True)
    for sd in seeds:
        for nd in nd_list:
            ts = time.perf_counter()
            env = PassiveThermalBathEnv(n_dark=nd, n_bath=200)
            sim = env.simulate(n_blocks=n_blocks, n_steps=n_steps, burn_in=burn_in, seed=100 * sd + 10 * nd + 7)
            fit = op.fit(sim["Q"], sim["V"], sim["dt"])
            pk = fit.pk
            est_om = [float(dm.Omega) for dm in fit.kung.dark_modes]
            freq_err_pct = _mean_rel_freq_error_pct(sim["true_Omega"], est_om)

            blind_r2 = None
            if nd > 0 and pk.n_dark_hat == nd:
                qz_hat, _ = op.reconstruct_dark(sim["Q"][:6, :500], fit, V=sim["V"][:6, :500])
                qz_true = 0.5 * (sim["Q_dark"][:6, :499, :] + sim["Q_dark"][:6, 1:500, :])
                blind_r2 = float(subspace_r2(qz_true[:, 50:-50, :], qz_hat[:, 50:-50, :]))

            svd_sc = unsigned_hankel_svd_score(pk)
            psd_sc = psd_peak_baseline_score(sim["V"], sim["dt"])

            auroc_labels.append(1 if nd > 0 else 0)
            auroc_pk_scores.append(float(pk.dark_score))
            auroc_svd_scores.append(svd_sc)
            auroc_psd_scores.append(psd_sc)

            rec = {
                "seed": int(sd),
                "n_dark_true": int(nd),
                "n_dark_hat": int(pk.n_dark_hat),
                "exact_count": bool(pk.n_dark_hat == nd),
                "dark_score": float(pk.dark_score),
                "tau_null": float(pk.tau_null),
                "min_eigs": [float(x) for x in pk.eigs[:5]],
                "hankel_svd_rank": int(pk.hankel_svd_rank),
                "unsigned_svd_score": float(svd_sc),
                "psd_peak_score": float(psd_sc),
                "true_Omega": [float(x) for x in sim["true_Omega"]],
                "est_Omega": est_om,
                "freq_rel_err_pct": freq_err_pct,
                "blind_dark_r2": blind_r2,
                "runtime_sec": float(time.perf_counter() - ts),
            }
            thermal_records.append(rec)
            print(
                f"  [FDT seed={sd} nd={nd}] hat={pk.n_dark_hat} (sc={pk.dark_score:.2f}, tau={pk.tau_null:.3f}, "
                f"svd_rk={pk.hankel_svd_rank}) | freq_err={f'{freq_err_pct:.2f}%' if freq_err_pct is not None else 'n/a'} "
                f"| blind_R2={f'{blind_r2:.4f}' if blind_r2 is not None else 'n/a'} ({rec['runtime_sec']:.1f}s)",
                flush=True,
            )

    # 1B. Colored Ornstein-Uhlenbeck Ambient Noise Negative Controls (n_dark = 0!)
    print("\n=== [Breakthrough 1B] Colored Ambient OU Noise Negative Controls (n_dark=0) ===", flush=True)
    colored_records: list[dict[str, Any]] = []
    colored_cfgs = [(1.5, 0.9)] if smoke else [(0.6, 0.7), (1.5, 0.9), (3.5, 1.1)]
    for sd in seeds:
        for rate, amp in colored_cfgs:
            env_c = PassiveThermalBathEnv(n_dark=0, n_bath=200, colored_amp=amp, colored_rate=rate)
            sim_c = env_c.simulate(n_blocks=n_blocks, n_steps=n_steps, burn_in=burn_in, seed=500 + 31 * sd + int(rate * 10))
            fit_c = op.fit(sim_c["Q"], sim_c["V"], sim_c["dt"])
            pk_c = fit_c.pk
            svd_sc = unsigned_hankel_svd_score(pk_c)
            psd_sc = psd_peak_baseline_score(sim_c["V"], sim_c["dt"])

            auroc_labels.append(0)
            auroc_pk_scores.append(float(pk_c.dark_score))
            auroc_svd_scores.append(svd_sc)
            auroc_psd_scores.append(psd_sc)

            rec_c = {
                "seed": int(sd),
                "colored_rate": float(rate),
                "colored_amp": float(amp),
                "n_dark_true": 0,
                "n_dark_hat": int(pk_c.n_dark_hat),
                "false_positive": bool(pk_c.n_dark_hat > 0),
                "dark_score": float(pk_c.dark_score),
                "tau_null": float(pk_c.tau_null),
                "hankel_svd_rank": int(pk_c.hankel_svd_rank),
                "unsigned_svd_score": float(svd_sc),
                "psd_peak_score": float(psd_sc),
            }
            colored_records.append(rec_c)
            print(
                f"  [COLORED OU seed={sd} rate={rate} amp={amp}] hat={pk_c.n_dark_hat} "
                f"(sc={pk_c.dark_score:.3f}, svd_rk={pk_c.hankel_svd_rank}, psd_sc={psd_sc:.3f})",
                flush=True,
            )

    # 1C. Pose-Only Noisy Observations (sigma_q = 0.04, ZERO velocity sensor, ZERO u(t)!)
    print("\n=== [Breakthrough 1C] Pose-Only Noisy Weak-Form Passive FDT (sigma_q=0.04, ZERO v, ZERO u) ===", flush=True)
    pose_records: list[dict[str, Any]] = []
    pose_nds = [0, 1] if smoke else [0, 1, 2]
    for sd in seeds:
        for nd in pose_nds:
            env_p = PassiveThermalBathEnv(n_dark=nd, n_bath=200, obs_noise_q=0.04)
            sim_p = env_p.simulate(n_blocks=n_blocks, n_steps=n_steps, burn_in=burn_in, seed=800 + 31 * sd + nd)
            fit_p = op.fit_from_positions(sim_p["Q"], sim_p["dt"])
            pk_p = fit_p.pk
            est_om = [float(dm.Omega) for dm in fit_p.kung.dark_modes]
            freq_err_pct = _mean_rel_freq_error_pct(sim_p["true_Omega"], est_om)

            blind_r2 = None
            if nd > 0 and pk_p.n_dark_hat == nd:
                qz_p, _ = op.reconstruct_dark(sim_p["Q"][:6, :500], fit_p, V=None)
                blind_r2 = float(subspace_r2(sim_p["Q_dark"][:6, 50:450, :], qz_p[:, 50:450, :]))

            rec_p = {
                "seed": int(sd),
                "obs_noise_q_true": 0.04,
                "obs_noise_q_est": float(fit_p.est_obs_noise_q),
                "n_dark_true": int(nd),
                "n_dark_hat": int(pk_p.n_dark_hat),
                "exact_count": bool(pk_p.n_dark_hat == nd),
                "dark_score": float(pk_p.dark_score),
                "tau_null": float(pk_p.tau_null),
                "true_Omega": [float(x) for x in sim_p["true_Omega"]],
                "est_Omega": est_om,
                "freq_rel_err_pct": freq_err_pct,
                "blind_dark_r2": blind_r2,
            }
            pose_records.append(rec_p)
            print(
                f"  [POSE-ONLY seed={sd} nd={nd}] hat={pk_p.n_dark_hat} (sc={pk_p.dark_score:.2f}, "
                f"sig_est={fit_p.est_obs_noise_q:.4f}) | freq_err={f'{freq_err_pct:.2f}%' if freq_err_pct is not None else 'n/a'} "
                f"| blind_R2={f'{blind_r2:.4f}' if blind_r2 is not None else 'n/a'}",
                flush=True,
            )

    # 1D. Merged-Peak / Damped Tuned-Mass-Damper (TMD) Stress Test (where Welch PSD merges into 1 peak!)
    print("\n=== [Breakthrough 1D] Damped Merged-Peak Tuned-Mass-Damper (TMD) Passive Discovery ===", flush=True)
    tmd_records: list[dict[str, Any]] = []
    for sd in seeds:
        env_tmd = PassiveThermalBathEnv(
            n_dark=1,
            n_bath=200,
            alpha_z=0.30,
            custom_om0=(1.15,),
            custom_kd=(0.65,),
        )
        sim_tmd = env_tmd.simulate(n_blocks=n_blocks, n_steps=n_steps, burn_in=burn_in, seed=1200 + 31 * sd)
        fit_tmd = op.fit(sim_tmd["Q"], sim_tmd["V"], sim_tmd["dt"])
        pk_tmd = fit_tmd.pk
        svd_sc = unsigned_hankel_svd_score(pk_tmd)
        psd_sc = psd_peak_baseline_score(sim_tmd["V"], sim_tmd["dt"])

        auroc_labels.append(1)
        auroc_pk_scores.append(float(pk_tmd.dark_score))
        auroc_svd_scores.append(svd_sc)
        auroc_psd_scores.append(psd_sc)

        rec_tmd = {
            "seed": int(sd),
            "n_dark_true": 1,
            "n_dark_hat": int(pk_tmd.n_dark_hat),
            "detected": bool(pk_tmd.n_dark_hat >= 1),
            "dark_score": float(pk_tmd.dark_score),
            "tau_null": float(pk_tmd.tau_null),
            "unsigned_svd_score": float(svd_sc),
            "psd_peak_score": float(psd_sc),
        }
        tmd_records.append(rec_tmd)
        print(
            f"  [TMD seed={sd}] PK hat={pk_tmd.n_dark_hat} (sc={pk_tmd.dark_score:.2f}) | "
            f"PSD_peak_sc={psd_sc:.4f} (blind!) | SVD_sc={svd_sc:.2f}",
            flush=True,
        )

    # Aggregate Breakthrough 1 summary
    freq_errs = [r["freq_rel_err_pct"] for r in thermal_records if r["freq_rel_err_pct"] is not None]
    blind_r2s = [r["blind_dark_r2"] for r in thermal_records if r["blind_dark_r2"] is not None]
    blind_r2_nd1 = [r["blind_dark_r2"] for r in thermal_records if r["n_dark_true"] == 1 and r["blind_dark_r2"] is not None]
    pose_r2s = [r["blind_dark_r2"] for r in pose_records if r["blind_dark_r2"] is not None]

    auroc_pk = compute_auroc(auroc_labels, auroc_pk_scores)
    auroc_svd = compute_auroc(auroc_labels, auroc_svd_scores)
    auroc_psd = compute_auroc(auroc_labels, auroc_psd_scores)

    summary = {
        "n_seeds": len(seeds),
        "exact_count_acc": float(np.mean([r["exact_count"] for r in thermal_records])),
        "n_exact_count": int(sum(int(r["exact_count"]) for r in thermal_records)),
        "n_total_thermal": int(len(thermal_records)),
        "false_positives_dark0_thermal": int(sum(1 for r in thermal_records if r["n_dark_true"] == 0 and r["n_dark_hat"] > 0)),
        "false_positives_colored_ou": int(sum(1 for r in colored_records if r["false_positive"])),
        "total_colored_ou_trials": int(len(colored_records)),
        "tmd_detection_rate": float(np.mean([r["detected"] for r in tmd_records])),
        "tmd_psd_detection_rate": float(np.mean([r["psd_peak_score"] > 0.05 for r in tmd_records])),
        "auroc_passive_pk_ght": float(auroc_pk),
        "auroc_unsigned_hankel_svd": float(auroc_svd),
        "auroc_psd_peak_baseline": float(auroc_psd),
        "mean_freq_rel_err_pct": float(np.mean(freq_errs)) if freq_errs else None,
        "mean_blind_dark_r2": float(np.mean(blind_r2s)) if blind_r2s else None,
        "mean_blind_dark_r2_nd1": float(np.mean(blind_r2_nd1)) if blind_r2_nd1 else None,
        "pose_only_exact_count_acc": float(np.mean([r["exact_count"] for r in pose_records])),
        "pose_only_fp_dark0": int(sum(1 for r in pose_records if r["n_dark_true"] == 0 and r["n_dark_hat"] > 0)),
        "pose_only_mean_sigma_q_est": float(np.mean([r["obs_noise_q_est"] for r in pose_records])),
        "pose_only_mean_blind_r2": float(np.mean(pose_r2s)) if pose_r2s else None,
    }

    return {
        "summary": summary,
        "thermal_bath_records": thermal_records,
        "colored_ambient_negative_controls": colored_records,
        "tmd_merged_peak_records": tmd_records,
        "pose_only_noisy_records": pose_records,
        "runtime_sec": float(time.perf_counter() - t0),
    }


def run_breakthrough2_stick_slip_dark(seeds: list[int], smoke: bool = False) -> dict[str, Any]:
    """Benchmark Breakthrough 2B: Heavy Discontinuous Stick-Slip + Hidden Dark Oscillator (3 seeds)."""
    t0 = time.perf_counter()
    print("\n=== [Breakthrough 2B] Coupled Discontinuous Stick-Slip + Hidden Dark Oscillator ===", flush=True)
    # Identical hyperparameters (reg_d2, c_alpha, L, lag_start) for BOTH Smooth and NonSmooth branches!
    op = NonSmoothFrictionOperatorI(
        L=35,
        c_alpha=2.0,
        lag_start=2,
        reg_v=1e-5,
        reg_m0=2e-3,
        reg_d2=0.50,
        directional=False,
        include_breakaway=True,
    )
    n_ep = 96 if smoke else 112
    records: list[dict[str, Any]] = []

    for sd in seeds:
        for nd in (0, 1, 2):
            ts = time.perf_counter()
            env = StickSlipDarkEnv(n_dark=nd, n_bath=100)
            s1 = env.simulate(n_episodes=n_ep, n_steps=78, amp=2.8, seed=100 * sd + 10 * nd + 1)
            s2 = env.simulate(n_episodes=n_ep, n_steps=78, amp=2.8, seed=100 * sd + 10 * nd + 2)
            res = op.fit_episodes(s1["Q"], s1["P"], s1["U"], s2["Q"], s2["P"], s2["U"], dt=s1["dt"])

            est_om = [float(dm.Omega) for dm in res.kung.dark_modes] if res.kung is not None else []
            freq_err_pct = _mean_rel_freq_error_pct(s1["true_Omega"], est_om)

            blind_r2 = None
            if nd > 0 and res.n_dark_hat == nd:
                sr = env.simulate(n_episodes=10, n_steps=120, amp=3.0, seed=500 + 100 * sd + nd)
                qz_hat, _ = reconstruct_dark_stick_slip(sr["Q"], sr["P"], sr["U"], res)
                qz_mid = 0.5 * (sr["Q_dark"][:, :-1, :] + sr["Q_dark"][:, 1:, :])
                blind_r2 = float(subspace_r2(qz_mid, qz_hat))

            rec = {
                "seed": int(sd),
                "n_dark_true": int(nd),
                "stick_fraction": float(0.5 * (s1["stick_fraction"] + s2["stick_fraction"])),
                "smooth_n_dark_hat": int(res.pk_smooth.n_dark_hat),
                "smooth_dark_score": float(res.pk_smooth.dark_score),
                "smooth_min_eig": float(res.pk_smooth.eigs[0]),
                "smooth_exact_count": bool(res.pk_smooth.n_dark_hat == nd),
                "nonsmooth_regime": res.regime,
                "nonsmooth_n_dark_hat": int(res.n_dark_hat),
                "nonsmooth_raw_n_dark_hat": int(res.raw_pk_friction_n_dark),
                "nonsmooth_dark_score": float(res.pk_friction.dark_score),
                "nonsmooth_min_eig": float(res.pk_friction.eigs[0]),
                "nonsmooth_tau_null": float(res.pk_friction.tau_null),
                "nonsmooth_exact_count": bool(res.n_dark_hat == nd),
                "krein_min_eig_drop_factor": float(res.min_eig_drop_factor),
                "r2_nomem_smooth": float(res.r2_nomem_smooth),
                "r2_nomem_friction": float(res.r2_nomem_friction),
                "r2_wf_friction": float(res.r2_wf_friction),
                "true_Omega": [float(x) for x in s1["true_Omega"]],
                "est_Omega": est_om,
                "freq_rel_err_pct": freq_err_pct,
                "blind_dark_r2": blind_r2,
                "runtime_sec": float(time.perf_counter() - ts),
            }
            records.append(rec)
            print(
                f"  [STICK-SLIP seed={sd} nd={nd} stick={rec['stick_fraction']*100:.1f}%] "
                f"SMOOTH nd={rec['smooth_n_dark_hat']} (sc={rec['smooth_dark_score']:.2f}) | "
                f"NONSMOOTH nd={rec['nonsmooth_n_dark_hat']} (sc={rec['nonsmooth_dark_score']:.2f}, "
                f"drop={rec['krein_min_eig_drop_factor']:.1f}x) | "
                f"blind_R2={f'{blind_r2:.4f}' if blind_r2 is not None else 'n/a'} ({rec['runtime_sec']:.1f}s)",
                flush=True,
            )

    dark0_recs = [r for r in records if r["n_dark_true"] == 0]
    darkpos_recs = [r for r in records if r["n_dark_true"] > 0]
    r2_list = [r["blind_dark_r2"] for r in darkpos_recs if r["blind_dark_r2"] is not None]
    freq_errs = [r["freq_rel_err_pct"] for r in darkpos_recs if r["freq_rel_err_pct"] is not None]

    summary = {
        "n_seeds": len(seeds),
        "smooth_fp_rate_dark0": float(np.mean([r["smooth_n_dark_hat"] > 0 for r in dark0_recs])),
        "smooth_exact_count_acc": float(np.mean([r["smooth_exact_count"] for r in records])),
        "nonsmooth_fp_rate_dark0": float(np.mean([r["nonsmooth_n_dark_hat"] > 0 for r in dark0_recs])),
        "nonsmooth_exact_count_acc": float(np.mean([r["nonsmooth_exact_count"] for r in records])),
        "nonsmooth_darkpos_detection_rate": float(np.mean([r["nonsmooth_n_dark_hat"] == r["n_dark_true"] for r in darkpos_recs])),
        "mean_krein_drop_dark0": float(np.mean([r["krein_min_eig_drop_factor"] for r in dark0_recs])),
        "mean_freq_rel_err_pct": float(np.mean(freq_errs)) if freq_errs else None,
        "mean_blind_dark_r2": float(np.mean(r2_list)) if r2_list else None,
        "min_blind_dark_r2": float(np.min(r2_list)) if r2_list else None,
    }

    return {
        "summary": summary,
        "records": records,
        "runtime_sec": float(time.perf_counter() - t0),
    }


def _compute_gates(
    b1: dict[str, Any] | None,
    b2_emps: dict[str, Any] | None,
    b2_ss: dict[str, Any] | None,
    ast_audit: dict[str, Any],
) -> dict[str, bool]:
    gates: dict[str, bool] = {
        "ast_zero_clamp_clip_all_new_modules": bool(ast_audit["zero_clamp_clip_pass"]),
    }
    if b1 is not None:
        s1 = b1["summary"]
        gates["passive_fdt_exact_count_100pct"] = bool(s1["exact_count_acc"] >= 1.0 - 1e-12)
        gates["passive_fdt_zero_fp_dark0_thermal"] = bool(s1["false_positives_dark0_thermal"] == 0)
        gates["passive_fdt_zero_fp_colored_ou"] = bool(s1["false_positives_colored_ou"] == 0)
        gates["passive_fdt_auroc_ge_099"] = bool(s1["auroc_passive_pk_ght"] >= 0.99)
        gates["passive_fdt_beats_svd_and_psd"] = bool(
            s1["auroc_passive_pk_ght"] > s1["auroc_unsigned_hankel_svd"]
            and s1["auroc_passive_pk_ght"] > s1["auroc_psd_peak_baseline"]
        )
        gates["passive_fdt_freq_err_lt_5pct"] = bool(
            s1["mean_freq_rel_err_pct"] is not None and s1["mean_freq_rel_err_pct"] < 5.0
        )
        gates["passive_fdt_blind_r2_ge_085"] = bool(
            s1["mean_blind_dark_r2"] is not None and s1["mean_blind_dark_r2"] >= 0.85
        )
        gates["passive_fdt_pose_only_zero_fp_and_r2_ge_085"] = bool(
            s1["pose_only_fp_dark0"] == 0
            and s1["pose_only_exact_count_acc"] >= 1.0 - 1e-12
            and s1["pose_only_mean_blind_r2"] is not None
            and s1["pose_only_mean_blind_r2"] >= 0.85
        )
    if b2_emps is not None:
        det = b2_emps["detection_comparison"]["paper2_nonsmooth_operator_i"]
        tr = b2_emps["test_rollout"]
        gates["emps_live_real_hardware_zero_synthetic"] = bool(not b2_emps["is_synthetic"])
        gates["emps_paper2_beats_paper1_stribeck_8_59mm"] = bool(
            tr["paper2_passive_contact_phs"]["rmse_mm"] < tr["paper1_sinc_phs_single_stribeck"]["rmse_mm"]
            and tr["paper2_passive_contact_phs"]["rmse_mm"] < 8.59
        )
        gates["emps_paper2_beats_mlp_1200ep"] = bool(
            tr["paper2_passive_contact_phs"]["rmse_mm"] < tr["mlp_1200ep"]["rmse_mm"]
        )
        gates["emps_paper2_eliminates_spurious_dark_alarm"] = bool(
            det["n_dark_hat"] == 0 and det["krein_energy_drop_factor"] >= 10.0
        )
        gates["emps_paper2_strictly_passive"] = bool(b2_emps["paper2_diagnostics"]["strictly_passive"])
    if b2_ss is not None:
        s2 = b2_ss["summary"]
        gates["stick_slip_smooth_fails_dark0_fp_100pct"] = bool(s2["smooth_fp_rate_dark0"] >= 1.0 - 1e-12)
        gates["stick_slip_nonsmooth_zero_fp_dark0"] = bool(s2["nonsmooth_fp_rate_dark0"] <= 1e-12)
        gates["stick_slip_nonsmooth_100pct_exact_count"] = bool(s2["nonsmooth_exact_count_acc"] >= 1.0 - 1e-12)
        gates["stick_slip_nonsmooth_blind_r2_ge_090"] = bool(
            s2["mean_blind_dark_r2"] is not None and s2["mean_blind_dark_r2"] >= 0.90
        )
    return gates


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Paper-2 Benchmarks: Passive FDT + Non-Smooth Contact")
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--seeds", type=str, default=None)
    parser.add_argument("--out", type=str, default="results/paper2_passive_and_contact_results.json")
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    smoke = args.mode == "smoke"
    if args.seeds is not None:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    else:
        seeds = [0] if smoke else [0, 1, 2]

    use_cuda = args.device == "cuda" and torch.cuda.is_available()
    run_dev = "cuda" if use_cuda else "cpu"
    out_path = Path(args.out)

    print(
        f"[PK-GHT Paper-2 Benchmarks] mode={args.mode} device={run_dev} seeds={seeds} out={out_path}",
        flush=True,
    )

    ast_audit = _ast_audit_zero_clamp_clip()
    b1: dict[str, Any] | None = None
    b2_emps: dict[str, Any] | None = None
    b2_ss: dict[str, Any] | None = None

    def _build_payload() -> dict[str, Any]:
        gates = _compute_gates(b1, b2_emps, b2_ss, ast_audit)
        complete = (b1 is not None) and (b2_emps is not None) and (b2_ss is not None)
        verdict = "PASS" if (complete and all(gates.values())) else "FAIL"
        return {
            "track": "G-paper2-passive-and-contact",
            "repo": "pauli-ghost-tomography",
            "branch": "paper2-passive-contact",
            "mode": args.mode,
            "device": run_dev,
            "seeds": seeds,
            "ast_zero_clamp_clip_audit": ast_audit,
            "total_runtime_sec": float(time.perf_counter() - t_start),
            "verdict": verdict,
            "gates": gates,
            "breakthrough1_passive_fdt": b1,
            "breakthrough2a_live_emps_hardware": b2_emps,
            "breakthrough2b_stick_slip_plus_dark": b2_ss,
        }

    # 1. Breakthrough 2A: Real Physical Hardware EMPS (live, is_synthetic=False!)
    print("\n=== [Breakthrough 2A] Live Physical Hardware EMPS (nonlinear-benchmarks, is_synthetic=False) ===", flush=True)
    b2_emps = run_live_emps_contact_benchmark(
        device=run_dev,
        seed=seeds[0],
        mlp_epochs=150 if smoke else 1200,
        max_nfev_contact=25 if smoke else 100,
        max_nfev_baselines=15 if smoke else 32,
    )
    det_e = b2_emps["detection_comparison"]["paper2_nonsmooth_operator_i"]
    tr_e = b2_emps["test_rollout"]
    print(
        f"  [LIVE EMPS] is_synthetic={b2_emps['is_synthetic']} | Paper2 Op-I: regime={det_e['selected_regime']}, "
        f"n_dark_hat={det_e['n_dark_hat']} (raw={det_e['raw_pk_friction_n_dark']}), "
        f"Krein drop={det_e['krein_energy_drop_factor']:.1f}x, wf_r2_nomem={det_e['weak_form_r2_nomem']:.5f} | "
        f"TEST RMSE: Paper2={tr_e['paper2_passive_contact_phs']['rmse_mm']:.3f}mm "
        f"(R2={tr_e['paper2_passive_contact_phs']['r2']:.5f}) vs Paper1_Stribeck={tr_e['paper1_sinc_phs_single_stribeck']['rmse_mm']:.3f}mm "
        f"vs MLP={tr_e['mlp_1200ep']['rmse_mm']:.3f}mm vs SmoothPK={tr_e['paper1_pk_ght_smooth']['rmse_mm']:.3f}mm",
        flush=True,
    )
    _atomic_write_json(out_path, _build_payload())

    # 2. Breakthrough 2B: Coupled Discontinuous Stick-Slip + Hidden Dark Oscillator
    b2_ss = run_breakthrough2_stick_slip_dark(seeds=seeds, smoke=smoke)
    _atomic_write_json(out_path, _build_payload())

    # 3. Breakthrough 1: Passive Unforced Ghost Discovery (200-mode thermal bath, ZERO u(t)!)
    b1 = run_breakthrough1_passive_fdt(seeds=seeds, smoke=smoke)
    final_payload = _build_payload()
    _atomic_write_json(out_path, final_payload)

    print(
        f"\n[PAPER-2 BENCHMARK VERDICT] {final_payload['verdict']} | "
        f"wall={final_payload['total_runtime_sec']:.1f}s | saved -> {out_path}",
        flush=True,
    )
    if final_payload["verdict"] != "PASS":
        failed = [k for k, v in final_payload["gates"].items() if not v]
        print(f"  Failed gates: {failed}", flush=True)
        raise SystemExit(1)
    return final_payload


if __name__ == "__main__":
    main()

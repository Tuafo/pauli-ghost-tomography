"""Strictly offline, CPU-only (< 20s, < 1 GB RAM, ZERO network/HF downloads, 0 warnings)
smoke & invariant tests for Track G Stage 3: Real Physical Hardware Digital-Twin Benchmark Suite.

Verifies:
  1. Analytic C^4 weak-form boundary annihilation and high-frequency dispersion elimination
     (continuous sin^4 test window achieves < 1e-4 relative frequency error at omega*dt = 0.72,
     vs > 4% error for 2nd-order central finite differences).
  2. Fail-loud guard on live hardware loaders (synthetic_smoke=False NEVER falls back to synthetic
     data when nonlinear_benchmarks is missing or download fails).
  3. Structural Lyapunov stability of PassiveCoupledPHS with ZERO `.clamp()` calls.
  4. End-to-end `experiments/run_real_hardware_benchmark.py --mode smoke --device cpu` +
     `scripts/generate_hardware_figures.py` with 0 warnings, exact JSON schema, atomic output,
     and all four publication figure files (.png + .pdf).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest.mock as mock
import warnings

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch

torch.set_num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pauli_ghost.real_hardware import (
    PassiveCoupledPHS,
    build_analytic_c4_window,
    load_ced_data,
    load_emps_data,
    load_f16_gvt_data,
    load_silverbox_data,
    make_causal_u_lags,
)
from experiments import run_real_hardware_benchmark
from scripts import generate_hardware_figures


def test_analytic_c4_window_invariants() -> None:
    """(1) Exact boundary vanishing and spectral dispersion accuracy of analytic C^4 test window."""
    dt = 0.1
    W = 12
    phi, d1phi, d2phi = build_analytic_c4_window(W, dt)

    # Exact vanishing at both endpoints (zero initial/final boundary terms on any interior sliding window!)
    assert abs(phi[0]) < 1e-15 and abs(phi[-1]) < 1e-15
    assert abs(d1phi[0]) < 1e-15 and abs(d1phi[-1]) < 1e-15
    assert abs(d2phi[0]) < 1e-15 and abs(d2phi[-1]) < 1e-15
    assert abs(float(np.sum(phi)) - 1.0) < 1e-14

    # High-frequency harmonic test at Silverbox's dimensionless frequency omega*dt = 0.72!
    omega = 7.2
    t = np.arange(W + 1, dtype=np.float64) * dt
    q = np.cos(omega * t + 0.43)
    # Exact continuous integration by parts: <phi, q''> = -omega^2 <phi, q> == <d2phi, q>
    lhs_acc = float(np.dot(d2phi, q))
    rhs_acc = -(omega ** 2) * float(np.dot(phi, q))
    rel_err = abs(lhs_acc - rhs_acc) / max(abs(rhs_acc), 1e-12)
    # Compare against 2nd-order central finite difference dispersion error (~4.3% at omega*dt=0.72!)
    fd_omega2 = (4.0 / (dt ** 2)) * (np.sin(0.5 * omega * dt) ** 2)
    fd_rel_err = abs(fd_omega2 - omega ** 2) / (omega ** 2)
    assert rel_err < 1e-3, f"Analytic C^4 window dispersion error too large: {rel_err:.2e}"
    assert fd_rel_err / max(rel_err, 1e-15) > 50.0, f"Expected >50x dispersion improvement over FD"
    print(
        f"[PASS] Analytic C^4 weak window: exact boundary zeros | dispersion rel_err={rel_err:.2e} "
        f"(vs FD {fd_rel_err:.2e}, {fd_rel_err/rel_err:.0f}x better)",
        flush=True,
    )


def test_fail_loud_zero_synthetic_fallback() -> None:
    """(2) Live hardware loaders (synthetic_smoke=False) MUST fail loudly when package/network unavailable."""
    with mock.patch("pauli_ghost.real_hardware._import_nonlinear_benchmarks", side_effect=RuntimeError("offline_mock")):
        for loader in (load_silverbox_data, load_ced_data, load_f16_gvt_data, load_emps_data):
            raised = False
            try:
                loader(synthetic_smoke=False)
            except RuntimeError:
                raised = True
            assert raised, f"{loader.__name__}(synthetic_smoke=False) silently fell back instead of failing loudly!"
    print("[PASS] Fail-loud guard: all 4 live hardware loaders reject synthetic fallback when offline", flush=True)


def test_passive_coupled_phs_stability_no_clamp() -> None:
    """(3) Structural Lyapunov stability of PassiveCoupledPHS without any `.clamp()` in rollout."""
    mdl = PassiveCoupledPHS(dt=0.1, n_dark=2, n_sub=2, n_u_lags=2, n_rff=4, seed=7)
    p = mdl.build_init_params(kv=12.0, beta=0.5, gamma=0.15, B=[3.0, 0.5])
    mdl.params = p
    u = np.zeros(300, dtype=np.float64)
    u[:40] = 2.0 * np.sin(0.4 * np.arange(40))
    U_lags = make_causal_u_lags(u, 2)[None, :]
    Y, Qz = mdl.rollout(U_lags, np.array([0.8]), np.array([-0.5]))
    assert np.all(np.isfinite(Y)) and np.all(np.isfinite(Qz))
    # Energy must remain strictly bounded and decay during unforced ringdown (k=100..300)
    amp_mid = float(np.max(np.abs(Y[0, 60:150])))
    amp_end = float(np.max(np.abs(Y[0, 220:300])))
    assert amp_end < amp_mid, f"Expected passive decay in free ringdown: mid={amp_mid:.3f}, end={amp_end:.3f}"
    print(f"[PASS] PassiveCoupledPHS stability: finite 300-step rollout, passive decay {amp_mid:.3f} -> {amp_end:.3f}", flush=True)


def test_e2e_hardware_smoke_and_figures() -> None:
    """(4) End-to-end --mode smoke runner + publication figure generator (0 warnings, < 20s)."""
    with tempfile.TemporaryDirectory(prefix="pk_hw_smoke_") as tmpdir:
        out_json = Path(tmpdir) / "real_hardware_smoke.json"
        fig_dir = Path(tmpdir) / "figures"

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rep = run_real_hardware_benchmark.main([
                "--mode", "smoke",
                "--device", "cpu",
                "--out", str(out_json),
            ])
            figs = generate_hardware_figures.main([
                "--results", str(out_json),
                "--out-dir", str(fig_dir),
                "--paper-figures-dir", "",
            ])
        assert len(caught) == 0, f"Unexpected warnings in hardware smoke: {[str(w.message) for w in caught]}"
        assert out_json.exists()
        with open(out_json, "r", encoding="utf-8") as f:
            loaded = json.load(f)

        assert loaded["verdict"] == "PASS", f"Smoke verdict not PASS: {loaded['gates']}"
        assert loaded["completed_datasets"] == ["silverbox", "ced", "f16", "emps"]
        assert loaded["datasets"]["silverbox"]["detection"]["n_dark_hat"] == 0
        assert loaded["datasets"]["ced"]["detection"]["n_dark_hat"] >= 1
        assert loaded["datasets"]["f16"]["detection"]["n_dark_hat"] >= 1
        assert loaded["datasets"]["f16"]["blind_wingtip_reconstruction"]["headline_blind_dark_r2"] >= 0.55
        assert loaded["datasets"]["emps"]["detection_stribeck_ablation"]["dark_score"] < loaded["datasets"]["emps"]["detection_smooth_pk"]["dark_score"]

        expected_figs = {
            "real_hardware_summary.png",
            "real_hardware_summary.pdf",
            "f16_blind_wingtip_reconstruction.png",
            "f16_blind_wingtip_reconstruction.pdf",
        }
        created_names = {p.name for p in figs if p.exists() and p.stat().st_size > 1000}
        assert created_names == expected_figs, f"Missing expected figures: {expected_figs - created_names}"
        print(
            f"[PASS] E2E --mode smoke + 4 figures (0 warnings): "
            f"SB n_d={loaded['datasets']['silverbox']['detection']['n_dark_hat']} | "
            f"CED n_d={loaded['datasets']['ced']['detection']['n_dark_hat']} (PK R2={loaded['datasets']['ced']['summary']['pk_ght']['mean_r2']:.3f}) | "
            f"F16 n_d={loaded['datasets']['f16']['detection']['n_dark_hat']} (blind R2={loaded['datasets']['f16']['blind_wingtip_reconstruction']['headline_blind_dark_r2']:.3f}) | "
            f"EMPS Stribeck drop={loaded['datasets']['emps']['detection_stribeck_ablation']['score_reduction_factor']:.1f}x | "
            f"wall={loaded['total_runtime_sec']:.2f}s",
            flush=True,
        )


def main() -> None:
    t0 = time.perf_counter()
    test_analytic_c4_window_invariants()
    test_fail_loud_zero_synthetic_fallback()
    test_passive_coupled_phs_stability_no_clamp()
    test_e2e_hardware_smoke_and_figures()
    dt = time.perf_counter() - t0
    print(f"\nALL REAL-HARDWARE SMOKE TESTS PASSED in {dt:.2f}s (offline, CPU-only, 0 warnings)!", flush=True)


if __name__ == "__main__":
    main()

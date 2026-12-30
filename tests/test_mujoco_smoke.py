"""Strictly CPU-only (< 25s, < 1 GB RAM, ZERO HF downloads, 0 warnings) verification tests for
Track G Stage 2: Real 3D MuJoCo Occluded Coupled-Body Video Benchmark + Off-Resonance Detuning Sweep.

Verifies:
  (a) Strict 224x224 pixel-occlusion invariant: moving hidden dark body, recoloring its geom,
      and resizing its geom with fixed visible kinematics changes front-camera RGB by EXACT 0.0!
  (b) Real MuJoCo physics energy conservation (< 1e-4 undamped RK4 drift) and physical spatial-tendon
      coupling (dark swing > 0.30 rad when k_dark > 0, exact 0.0 when detached k_dark = 0).
  (c) Detuning sweep grid API & end-to-end `experiments/run_mujoco_and_sweep.py --mode smoke --device cpu`
      with 0 warnings and valid JSON output schema!
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time
import warnings

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import torch

torch.set_num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pauli_ghost.mujoco_occluded import (
    MuJoCoOccludedConfig,
    MuJoCoOccludedEnv,
    run_mujoco_occluded_trial,
)
from pauli_ghost.detuning_sweep import (
    ANALYTICAL_K_DARK_GRID,
    ANALYTICAL_R_OMEGA_GRID,
    MUJOCO_R_OMEGA_GRID,
)
from experiments import run_mujoco_and_sweep


def test_strict_pixel_occlusion() -> None:
    """(a) Strict 224x224 pixel-occlusion invariant: exact 0.0 RGB diff under dark-body edits."""
    with MuJoCoOccludedEnv(MuJoCoOccludedConfig(img_size=224), create_renderer=False) as env:
        occ = env.verify_strict_pixel_occlusion(size=224)
    assert occ["max_abs_diff_move_dark"] == 0, f"Move dark leaked pixels: {occ}"
    assert occ["max_abs_diff_recolor_dark"] == 0, f"Recolor dark leaked pixels: {occ}"
    assert occ["max_abs_diff_resize_geom"] == 0, f"Resize dark geom leaked pixels: {occ}"
    assert occ["strict_zero_pixel_occlusion"] is True
    print(f"[PASS] Strict 224x224 pixel occlusion: {occ}", flush=True)


def test_mujoco_physics_energy_and_coupling() -> None:
    """(b) Real MuJoCo RK4 energy conservation and spatial-tendon coupling sanity."""
    with MuJoCoOccludedEnv(MuJoCoOccludedConfig(r_omega=1.0, k_dark=2.15), create_renderer=False) as env:
        phys = env.verify_physics_energy_and_coupling()
    assert phys["undamped_rel_energy_drift"] < 1e-4, f"Energy drift too high: {phys}"
    assert phys["coupled_dark_max_swing_rad"] > 0.30, f"Coupled dark body did not swing: {phys}"
    assert phys["detached_dark_max_swing_rad"] < 1e-12, f"Detached dark body moved: {phys}"
    assert phys["energy_and_coupling_valid"] is True
    print(
        f"[PASS] MuJoCo physics: rel_dE={phys['undamped_rel_energy_drift']:.2e}, "
        f"coupled_swing={phys['coupled_dark_max_swing_rad']:.3f} rad, "
        f"detached_swing={phys['detached_dark_max_swing_rad']:.1e} rad",
        flush=True,
    )


def test_detuning_grids_and_smoke_e2e() -> None:
    """(c) Verify registered detuning grids and end-to-end --mode smoke CLI with 0 warnings."""
    assert len(ANALYTICAL_R_OMEGA_GRID) == 9
    assert len(ANALYTICAL_K_DARK_GRID) == 4
    assert len(MUJOCO_R_OMEGA_GRID) == 5

    with tempfile.TemporaryDirectory(prefix="pk_mj_smoke_") as tmpdir:
        out_json = Path(tmpdir) / "smoke_out.json"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run_mujoco_and_sweep.main(["--mode", "smoke", "--device", "cpu", "--out", str(out_json)])
        assert len(caught) == 0, f"Unexpected warnings in --mode smoke: {[str(w.message) for w in caught]}"
        assert out_json.exists(), "Expected smoke JSON output file to be created"
        with open(out_json, "r", encoding="utf-8") as f:
            rep = json.load(f)

        assert rep["verdict"] == "PASS", f"Smoke verdict was not PASS: {rep['gates']}"
        mj_sum = rep["mujoco_benchmark"]["summary"]
        assert mj_sum["visual_pose_r2"] >= 0.95
        assert mj_sum["dark_detection_auroc"] >= 0.95
        assert mj_sum["total_false_triggers_bg_shift"] == 0
        assert mj_sum["blind_offcamera_dark_r2"] >= 0.85
        assert mj_sum["ringdown_100step_pk_r2"] >= 0.85
        assert mj_sum["gain_over_1body_pp"] >= 40.0
        assert rep["analytical_detuning_sweep"]["summary"]["observability_boundary_detected"] is True
        assert len(rep["mujoco_detuning_sweep"]["cells"]) >= 3
        assert rep["mujoco_detuning_sweep"]["summary"]["mean_auroc"] >= 0.95
        assert rep["mujoco_detuning_sweep"]["summary"]["mean_fp_rate"] == 0.0
        n_mj_pts = len(rep["mujoco_detuning_sweep"]["cells"])
        print(
            f"[PASS] E2E --mode smoke (0 warnings): pose_R2={mj_sum['visual_pose_r2']:.4f} "
            f"| AUROC={mj_sum['dark_detection_auroc']:.4f} | bg_FP={mj_sum['total_false_triggers_bg_shift']} "
            f"| offcam_R2={mj_sum['blind_offcamera_dark_r2']:.4f} | PK_R2={mj_sum['ringdown_100step_pk_r2']:.4f} "
            f"(+{mj_sum['gain_over_1body_pp']:.1f}pp vs 1B, +{mj_sum['gain_over_mlp_pp']:.1f}pp vs MLP) "
            f"| MuJoCo {n_mj_pts}-pt sweep mean_AUROC={rep['mujoco_detuning_sweep']['summary']['mean_auroc']:.3f} "
            f"| wall={rep['total_runtime_sec']:.2f}s",
            flush=True,
        )


def test_zero_dark_return_traces_guard() -> None:
    """(d) Regression guard: return_traces=True with n_dark_hat == 0 raises 0 errors and 0 warnings."""
    import numpy as np

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = run_mujoco_occluded_trial(
            seed=0,
            r_omega=1.0,
            k_dark=0.0,
            use_real_dinov2=False,
            device="cpu",
            n_probe_episodes=6,
            n_ring_episodes=4,
            n_detect_trials=1,
            img_size=32,
            return_traces=True,
        )
    assert len(caught) == 0, f"Unexpected warnings in zero-dark return_traces test: {[str(w.message) for w in caught]}"
    assert res["pauli_krein_neg_dark"] == 0, f"Expected n_dark_hat == 0 for k_dark=0.0, got {res['pauli_krein_neg_dark']}"
    assert res["blind_offcamera_dark_r2"] == 0.0
    assert "traces" in res
    q_hat = np.asarray(res["traces"]["q_dark_blind_hat_rad"], dtype=np.float64)
    assert q_hat.ndim == 1 and q_hat.size > 0
    assert np.all(np.isfinite(q_hat)), "Expected finite q_dark_blind_hat_rad trace"
    assert float(np.max(np.abs(q_hat))) == 0.0, f"Expected exact 0.0 trace when n_dark_hat == 0, got max={np.max(np.abs(q_hat))}"
    print(f"[PASS] Zero-dark return_traces guard: n_dark_hat=0, trace len={q_hat.size}, 0 warnings, 0 errors", flush=True)


def test_only_mujoco_sweep_merge_into() -> None:
    """(e) Verify --only-mujoco-sweep --merge-into preserves steps 1-3 untouched and updates MuJoCo sweep cleanly."""
    with tempfile.TemporaryDirectory(prefix="pk_mj_merge_") as tmpdir:
        base_json = Path(tmpdir) / "base_partial.json"
        merged_json = Path(tmpdir) / "merged_full.json"

        # Seed a realistic partial Stage 2 JSON (simulating budget-stopped 1/5 MuJoCo sweep)
        base_rep = {
            "track": "G-stage2",
            "repo": "pauli-ghost-tomography",
            "mode": "smoke",
            "device": "cpu",
            "mujoco_gl_backend": "default",
            "seeds": [0],
            "max_minutes": 25.0,
            "budget_exhausted": True,
            "total_runtime_sec": 123.4,
            "peak_vram_gb": 0.71,
            "verdict": "PASS",
            "gates": {"stale_sentinel": False},
            "occlusion_proof": {
                "max_abs_diff_move_dark": 0,
                "max_abs_diff_recolor_dark": 0,
                "max_abs_diff_resize_geom": 0,
                "strict_zero_pixel_occlusion": True,
            },
            "physics_proof": {
                "undamped_rel_energy_drift": 8.47e-11,
                "coupled_dark_max_swing_rad": 0.645,
                "detached_dark_max_swing_rad": 0.0,
                "energy_and_coupling_valid": True,
            },
            "mujoco_benchmark": {
                "summary": {
                    "use_real_dinov2": False,
                    "img_size": 32,
                    "visual_pose_r2": 0.9958,
                    "est_sigma_q": 0.0118,
                    "dark_detection_auroc": 1.0,
                    "all_pauli_krein_neg_eq_1": True,
                    "total_false_triggers_bg_shift": 0,
                    "exact_count_acc": 1.0,
                    "mean_dark_score": 3.24,
                    "blind_offcamera_dark_r2": 0.9827,
                    "ringdown_100step_pk_r2": 0.9805,
                    "ringdown_100step_1body_phs_r2": -0.0799,
                    "ringdown_100step_mlp_r2": 0.4872,
                    "gain_over_1body_pp": 106.04,
                    "gain_over_mlp_pp": 49.33,
                    "runtime_sec": 50.0,
                },
                "per_seed": [{"seed": 0, "sentinel": "must_stay_untouched"}],
            },
            "analytical_detuning_sweep": {
                "r_omega_grid": [0.65, 1.0, 2.0],
                "k_dark_grid": [0.40, 2.15],
                "seeds": [0],
                "pose_noise_std": 0.03,
                "summary": {
                    "n_cells": 6,
                    "n_seeds": 1,
                    "budget_stopped": False,
                    "observability_boundary_detected": True,
                },
                "cells": [{"sentinel_cell": 42}],
            },
            "mujoco_detuning_sweep": {
                "r_omega_grid": [0.6, 0.8, 1.0, 1.3, 1.7],
                "k_dark": 2.15,
                "seeds": [0],
                "use_real_dinov2": False,
                "summary": {"n_r_omega": 1, "budget_stopped": True, "runtime_sec": 20.0},
                "cells": [{"r_omega": 0.6}],
            },
        }
        with open(base_json, "w", encoding="utf-8") as f:
            json.dump(base_rep, f, indent=2)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run_mujoco_and_sweep.main([
                "--mode", "smoke",
                "--device", "cpu",
                "--only-mujoco-sweep",
                "--merge-into", str(base_json),
                "--mujoco-r-omega", "0.6,0.8,1.0,1.3,1.7",
                "--out", str(merged_json),
            ])
        assert len(caught) == 0, f"Unexpected warnings in --only-mujoco-sweep --merge-into: {[str(w.message) for w in caught]}"
        assert merged_json.exists(), "Expected merged JSON output file to be created"
        with open(merged_json, "r", encoding="utf-8") as f:
            merged = json.load(f)

        # Existing sections must be preserved identically!
        for preserved_key in (
            "occlusion_proof",
            "physics_proof",
            "mujoco_benchmark",
            "analytical_detuning_sweep",
        ):
            assert merged[preserved_key] == base_rep[preserved_key], f"Preserved key '{preserved_key}' was mutated!"

        # Gates and verdict must be honestly recomputed (not copied stale!)
        assert "stale_sentinel" not in merged["gates"]
        assert len(merged["gates"]) == 10 and all(merged["gates"].values())
        assert merged["verdict"] == "PASS"
        assert merged["budget_exhausted"] is False

        # MuJoCo detuning sweep must now contain all 5/5 frequencies cleanly!
        mj_sw = merged["mujoco_detuning_sweep"]
        assert mj_sw["summary"]["budget_stopped"] is False
        assert mj_sw["summary"]["n_r_omega"] == 5
        assert mj_sw["summary"]["n_r_omega_target"] == 5
        assert [c["r_omega"] for c in mj_sw["cells"]] == [0.6, 0.8, 1.0, 1.3, 1.7]
        assert mj_sw["summary"]["mean_auroc"] >= 0.95
        assert mj_sw["summary"]["mean_blind_dark_r2"] >= 0.85
        assert mj_sw["summary"]["mean_pk_ringdown_r2"] >= 0.85
        assert mj_sw["summary"]["mean_gain_over_1body_pp"] >= 50.0
        assert mj_sw["summary"]["mean_fp_rate"] <= 0.25
        print(
            f"[PASS] --only-mujoco-sweep --merge-into (0 warnings): preserved 4/4 sections identically | "
            f"updated MuJoCo sweep 5/5 freqs (budget_stopped=False, mean_AUROC={mj_sw['summary']['mean_auroc']:.3f}, "
            f"mean_FP={mj_sw['summary']['mean_fp_rate']:.3f})",
            flush=True,
        )


def main() -> None:
    t0 = time.perf_counter()
    test_strict_pixel_occlusion()
    test_mujoco_physics_energy_and_coupling()
    test_detuning_grids_and_smoke_e2e()
    test_zero_dark_return_traces_guard()
    test_only_mujoco_sweep_merge_into()
    dt = time.perf_counter() - t0
    print(f"\nALL MUJOCO & SWEEP SMOKE TESTS PASSED in {dt:.2f}s (CPU-only, 0 HF downloads, 0 warnings)!", flush=True)


if __name__ == "__main__":
    main()

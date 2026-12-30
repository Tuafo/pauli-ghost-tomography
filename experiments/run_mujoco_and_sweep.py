"""Stage 2 Runner: Real 3D MuJoCo Occluded Coupled-Body Video Benchmark + Off-Resonance Detuning Phase Diagram.

Runs:
  1. Strict 3D MuJoCo Zero-Pixel Occlusion Proof & Mechanical Energy/Coupling Verification.
  2. Real 3D MuJoCo Occluded Coupled-Body Video Benchmark (3 seeds on 1x L4 with real
     `facebook/dinov2-small` 224x224 RGB video, or 1 fast CPU seed in `--mode smoke`).
  3. Full 9 x 4 Off-Resonance Detuning & Coupling Phase Diagram (analytical nonlinear oscillator
     behind 200-mode Debye thermal bath with realistic sigma_q=0.03 visual pose noise).
  4. Real 3D MuJoCo Rigid-Body Off-Resonance Detuning Sweep across r_omega in [0.6, 0.8, 1.0, 1.3, 1.7].

Also supports `--only-mujoco-sweep --merge-into <existing_json>` to complete Step 4 across all
5/5 real-DINOv2 MuJoCo detuning frequencies cleanly while preserving existing `occlusion_proof`,
`physics_proof`, `mujoco_benchmark`, and `analytical_detuning_sweep` untouched and recomputing
`budget_exhausted`, `gates`, and `verdict` honestly.

Saves complete structured metrics (plus traces for publication figures) to
`results/mujoco_and_sweep_results.json`.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Configure headless MuJoCo GL backend BEFORE importing mujoco via pauli_ghost.mujoco_occluded
from pauli_ghost.mujoco_occluded import (
    MuJoCoOccludedConfig,
    MuJoCoOccludedEnv,
    ensure_mujoco_gl,
    run_mujoco_occluded_trial,
)
from pauli_ghost.detuning_sweep import (
    ANALYTICAL_K_DARK_GRID,
    ANALYTICAL_R_OMEGA_GRID,
    MUJOCO_R_OMEGA_GRID,
    run_analytical_detuning_sweep,
    run_mujoco_detuning_sweep,
)
from pauli_ghost.visual_dark_matter import DinoV2SmallPatchExtractor, SyntheticPatchExtractor


_REQUIRED_MERGE_KEYS: tuple[str, ...] = (
    "occlusion_proof",
    "physics_proof",
    "mujoco_benchmark",
    "analytical_detuning_sweep",
)


def _compute_stage2_gates(
    occ_proof: dict[str, Any],
    phys_proof: dict[str, Any],
    mj_summary: dict[str, Any],
    analytical_sweep: dict[str, Any],
) -> dict[str, bool]:
    """Compute the 10 pre-registered Stage 2 PASS/FAIL gates honestly from structured metrics."""
    return {
        "strict_zero_pixel_occlusion": bool(occ_proof["strict_zero_pixel_occlusion"]),
        "physics_energy_and_coupling_valid": bool(phys_proof["energy_and_coupling_valid"]),
        "mujoco_pose_r2_ge_095": bool(mj_summary["visual_pose_r2"] >= 0.95),
        "mujoco_auroc_ge_095": bool(mj_summary["dark_detection_auroc"] >= 0.95),
        "mujoco_zero_fp_bg_shift": bool(mj_summary["total_false_triggers_bg_shift"] == 0),
        "mujoco_blind_dark_r2_ge_085": bool(mj_summary["blind_offcamera_dark_r2"] >= 0.85),
        "mujoco_ringdown_pk_r2_ge_085": bool(mj_summary["ringdown_100step_pk_r2"] >= 0.85),
        "mujoco_gain_over_1body_ge_40pp": bool(mj_summary["gain_over_1body_pp"] >= 40.0),
        "mujoco_gain_over_mlp_ge_35pp": bool(mj_summary["gain_over_mlp_pp"] >= 35.0),
        "detuning_observability_boundary_detected": bool(
            analytical_sweep["summary"]["observability_boundary_detected"]
        ),
    }


def _parse_float_grid(spec: str) -> tuple[float, ...]:
    vals = tuple(float(tok.strip()) for tok in spec.split(",") if tok.strip())
    if not vals:
        raise ValueError(f"Empty float grid specification: {spec!r}")
    return vals


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Track G Stage 2: MuJoCo Occluded Benchmark + Detuning Sweep")
    parser.add_argument("--mode", choices=["smoke", "l4"], default="smoke")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds (default: 0 for smoke, 0,1,2 for l4)")
    parser.add_argument("--max-minutes", type=float, default=20.0)
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output JSON path (defaults to --merge-into when merging, else results/mujoco_and_sweep_results.json)",
    )
    parser.add_argument(
        "--only-mujoco-sweep",
        action="store_true",
        help="Run ONLY Step 4 (Real 3D MuJoCo Off-Resonance Detuning Sweep across all r_omega frequencies).",
    )
    parser.add_argument(
        "--merge-into",
        type=str,
        default=None,
        help="Existing Stage 2 JSON to merge into (requires --only-mujoco-sweep); preserves steps 1-3 untouched.",
    )
    parser.add_argument(
        "--mujoco-r-omega",
        type=str,
        default=None,
        help="Optional comma-separated MuJoCo detuning ratios r_omega (default: 5/5 grid in l4, 3-pt grid in smoke).",
    )
    args = parser.parse_args(argv)

    if args.merge_into is not None and not args.only_mujoco_sweep:
        raise ValueError("--merge-into requires --only-mujoco-sweep.")

    base_report: dict[str, Any] | None = None
    if args.merge_into is not None:
        merge_path = Path(args.merge_into)
        if not merge_path.exists():
            raise FileNotFoundError(f"--merge-into JSON not found: {merge_path}")
        with open(merge_path, "r", encoding="utf-8") as f:
            base_report = json.load(f)
        missing = [k for k in _REQUIRED_MERGE_KEYS if k not in base_report]
        if missing:
            raise KeyError(f"--merge-into JSON {merge_path} missing required sections: {missing}")

    out_path = Path(
        args.out
        if args.out is not None
        else (args.merge_into if args.merge_into is not None else "results/mujoco_and_sweep_results.json")
    )

    t_start = time.perf_counter()
    deadline: float | None = (
        t_start + float(args.max_minutes) * 60.0 if float(args.max_minutes) > 0.0 else None
    )
    budget_exhausted = False
    gl_backend = ensure_mujoco_gl()

    if args.seeds is not None:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    elif base_report is not None and base_report.get("mode") == args.mode and base_report.get("seeds"):
        seeds = [int(s) for s in base_report["seeds"]]
    else:
        seeds = [0] if args.mode == "smoke" else [0, 1, 2]

    use_cuda = args.device == "cuda" and torch.cuda.is_available()
    run_dev = "cuda" if use_cuda else "cpu"
    use_real_dinov2 = (args.mode == "l4")
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    print(
        f"[PK-GHT Stage 2] mode={args.mode} device={run_dev} seeds={seeds} "
        f"real_dinov2={use_real_dinov2} mujoco_gl={gl_backend} max_minutes={args.max_minutes:.1f} "
        f"only_mujoco_sweep={args.only_mujoco_sweep} merge_into={args.merge_into}",
        flush=True,
    )

    # Load frozen facebook/dinov2-small ONCE across all MuJoCo runs on L4
    shared_extractor = None
    if use_real_dinov2:
        t_load = time.perf_counter()
        shared_extractor = DinoV2SmallPatchExtractor(torch.device(run_dev), early_layer=3)
        print(
            f"  Loaded facebook/dinov2-small (Early-L3 x Late-L12 co-support) in {time.perf_counter() - t_load:.1f}s",
            flush=True,
        )

    occ_proof: dict[str, Any] | None = None
    phys_proof: dict[str, Any] | None = None
    mj_benchmark: dict[str, Any] | None = None
    analytical_sweep: dict[str, Any] | None = None

    if args.only_mujoco_sweep:
        if base_report is not None:
            print(
                f"\n=== [MERGE] Preserving existing occlusion_proof, physics_proof, mujoco_benchmark, "
                f"and analytical_detuning_sweep from {args.merge_into} untouched ===",
                flush=True,
            )
            occ_proof = copy.deepcopy(base_report["occlusion_proof"])
            phys_proof = copy.deepcopy(base_report["physics_proof"])
            mj_benchmark = copy.deepcopy(base_report["mujoco_benchmark"])
            analytical_sweep = copy.deepcopy(base_report["analytical_detuning_sweep"])
    else:
        # 1. Strict 3D MuJoCo Pixel-Occlusion & Physics Sanity Verification
        print("\n=== [1/4] Strict 3D MuJoCo Zero-Pixel Occlusion & Physics Coupling Verification ===", flush=True)
        with MuJoCoOccludedEnv(MuJoCoOccludedConfig(img_size=224), create_renderer=False) as env_verify:
            occ_proof = env_verify.verify_strict_pixel_occlusion(size=224)
            phys_proof = env_verify.verify_physics_energy_and_coupling()
        print(f"  Occlusion proof (224x224): {occ_proof}", flush=True)
        print(f"  Physics proof: {phys_proof}", flush=True)

        # 2. Real 3D MuJoCo Occluded Coupled-Body Video Benchmark (r_omega=1.0, k_dark=2.15)
        print("\n=== [2/4] Real 3D MuJoCo Occluded Coupled-Body Video Benchmark ===", flush=True)
        mj_runs: list[dict[str, Any]] = []
        t_mj = time.perf_counter()
        for idx_s, sd in enumerate(seeds):
            if deadline is not None and idx_s > 0 and time.perf_counter() >= deadline:
                budget_exhausted = True
                print(
                    f"  [BUDGET] Reached --max-minutes={args.max_minutes:.1f} after {len(mj_runs)}/{len(seeds)} MuJoCo seeds.",
                    flush=True,
                )
                break
            t_s = time.perf_counter()
            ext = (
                shared_extractor
                if use_real_dinov2
                else SyntheticPatchExtractor(
                    grid=16, dim=384, seed=sd, token_noise=0.08, halo_strength=0.45, artifact_prob=0.03, bg_rank=6
                ).to(run_dev)
            )
            r = run_mujoco_occluded_trial(
                seed=sd,
                r_omega=1.0,
                k_dark=2.15,
                use_real_dinov2=use_real_dinov2,
                device=run_dev,
                n_probe_episodes=20 if args.mode == "l4" else 8,
                n_ring_episodes=12 if args.mode == "l4" else 6,
                n_detect_trials=3 if args.mode == "l4" else 1,
                img_size=224 if use_real_dinov2 else 32,
                extractor=ext,
                broadband_ringdown=False,
                return_traces=(idx_s == 0),
            )
            r["runtime_sec"] = float(time.perf_counter() - t_s)
            mj_runs.append(r)
            print(
                f"  [MuJoCo seed={sd}] pose_R2={r['visual_pose_r2']:.4f} (sigma_q={r['est_sigma_q']:.4f}) "
                f"| AUROC={r['dark_detection_auroc']:.4f} PK_neg={r['pauli_krein_neg_dark']} "
                f"(bg_FP={r['false_triggers_bg_shift']}, score={r['dark_score']:.2f}) "
                f"| offcam_R2={r['blind_offcamera_dark_r2']:.4f} "
                f"| ring100 PK={r['ringdown_100step_pk_r2']:.4f} vs 1B={r['ringdown_100step_1body_phs_r2']:.4f} "
                f"({r['gain_over_1body_pp']:+.1f}pp) vs MLP={r['ringdown_100step_mlp_r2']:.4f} "
                f"({r['gain_over_mlp_pp']:+.1f}pp) ({r['runtime_sec']:.1f}s)",
                flush=True,
            )

        mj_summary = {
            "use_real_dinov2": bool(use_real_dinov2),
            "img_size": 224 if use_real_dinov2 else 32,
            "visual_pose_r2": float(np.mean([r["visual_pose_r2"] for r in mj_runs])),
            "est_sigma_q": float(np.mean([r["est_sigma_q"] for r in mj_runs])),
            "dark_detection_auroc": float(np.mean([r["dark_detection_auroc"] for r in mj_runs])),
            "all_pauli_krein_neg_eq_1": all(r["pauli_krein_neg_dark"] == 1 for r in mj_runs),
            "total_false_triggers_bg_shift": int(sum(r["false_triggers_bg_shift"] for r in mj_runs)),
            "exact_count_acc": float(np.mean([r["exact_count_acc"] for r in mj_runs])),
            "mean_dark_score": float(np.mean([r["dark_score"] for r in mj_runs])),
            "blind_offcamera_dark_r2": float(np.mean([r["blind_offcamera_dark_r2"] for r in mj_runs])),
            "ringdown_100step_pk_r2": float(np.mean([r["ringdown_100step_pk_r2"] for r in mj_runs])),
            "ringdown_100step_1body_phs_r2": float(np.mean([r["ringdown_100step_1body_phs_r2"] for r in mj_runs])),
            "ringdown_100step_mlp_r2": float(np.mean([r["ringdown_100step_mlp_r2"] for r in mj_runs])),
            "gain_over_1body_pp": float(np.mean([r["gain_over_1body_pp"] for r in mj_runs])),
            "gain_over_mlp_pp": float(np.mean([r["gain_over_mlp_pp"] for r in mj_runs])),
            "runtime_sec": float(time.perf_counter() - t_mj),
        }
        mj_benchmark = {"summary": mj_summary, "per_seed": mj_runs}

        # 3. Full Off-Resonance Detuning & Coupling Phase Diagram (Analytical Nonlinear Oscillator)
        print("\n=== [3/4] Off-Resonance Detuning & Coupling Phase Diagram (Analytical Nonlinear Oscillator) ===", flush=True)
        if args.mode == "l4":
            ana_r_grid = ANALYTICAL_R_OMEGA_GRID
            ana_k_grid = ANALYTICAL_K_DARK_GRID
            ana_probe_ep = 20
            ana_det = 3
            ana_ring_ep = 10
            ana_bath = 200
        else:
            ana_r_grid = (0.65, 1.00, 2.00)
            ana_k_grid = (0.40, 2.15)
            ana_probe_ep = 12
            ana_det = 1
            ana_ring_ep = 8
            ana_bath = 80

        analytical_sweep = run_analytical_detuning_sweep(
            r_omega_grid=ana_r_grid,
            k_dark_grid=ana_k_grid,
            seeds=seeds,
            pose_noise_std=0.03,
            n_probe_episodes=ana_probe_ep,
            n_detect_trials=ana_det,
            n_ring_episodes=ana_ring_ep,
            n_bath=ana_bath,
            verbose=True,
            deadline=deadline,
        )
        if analytical_sweep["summary"].get("budget_stopped", False):
            budget_exhausted = True
        print(f"  Analytical sweep summary: {analytical_sweep['summary']}", flush=True)

    # 4. Real 3D MuJoCo Rigid-Body Off-Resonance Detuning Sweep
    print("\n=== [4/4] Real 3D MuJoCo Rigid-Body Off-Resonance Detuning Sweep ===", flush=True)
    if args.mode == "l4":
        default_mj_r_grid = MUJOCO_R_OMEGA_GRID
        mj_sw_probe = 14
        mj_sw_det = 2
        mj_sw_ring = 8
        mj_sw_img = 224
        mj_sw_visual = True
    else:
        default_mj_r_grid = (0.60, 1.00, 1.70)
        mj_sw_probe = 12
        mj_sw_det = 1
        mj_sw_ring = 6
        mj_sw_img = 32
        mj_sw_visual = False

    mj_r_grid = _parse_float_grid(args.mujoco_r_omega) if args.mujoco_r_omega is not None else default_mj_r_grid

    mujoco_sweep = run_mujoco_detuning_sweep(
        r_omega_grid=mj_r_grid,
        k_dark=2.15,
        seeds=seeds,
        use_real_dinov2=use_real_dinov2,
        device=run_dev,
        n_probe_episodes=mj_sw_probe,
        n_detect_trials=mj_sw_det,
        n_ring_episodes=mj_sw_ring,
        img_size=mj_sw_img,
        extractor=shared_extractor,
        visual=mj_sw_visual,
        verbose=True,
        deadline=deadline,
    )
    if mujoco_sweep["summary"].get("budget_stopped", False):
        budget_exhausted = True
    print(f"  MuJoCo detuning sweep summary: {mujoco_sweep['summary']}", flush=True)

    if shared_extractor is not None:
        del shared_extractor
        if use_cuda:
            torch.cuda.empty_cache()

    run_wall_sec = float(time.perf_counter() - t_start)
    run_peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0

    if args.only_mujoco_sweep and base_report is None:
        gates = {
            "mujoco_sweep_nonempty": bool(len(mujoco_sweep["cells"]) > 0),
            "mujoco_sweep_auroc_ge_095": bool(mujoco_sweep["summary"]["mean_auroc"] >= 0.95),
            "mujoco_sweep_zero_fp": bool(mujoco_sweep["summary"]["mean_fp_rate"] == 0.0),
        }
        overall_pass = all(gates.values())
        report = {
            "track": "G-stage2-mujoco-sweep",
            "repo": "pauli-ghost-tomography",
            "mode": args.mode,
            "device": run_dev,
            "mujoco_gl_backend": gl_backend,
            "seeds": seeds,
            "max_minutes": float(args.max_minutes),
            "budget_exhausted": bool(mujoco_sweep["summary"].get("budget_stopped", False)),
            "total_runtime_sec": run_wall_sec,
            "peak_vram_gb": run_peak_vram_gb,
            "verdict": "PASS" if overall_pass else "FAIL",
            "gates": gates,
            "mujoco_detuning_sweep": mujoco_sweep,
        }
    else:
        assert occ_proof is not None and phys_proof is not None
        assert mj_benchmark is not None and analytical_sweep is not None
        mj_summary_final = mj_benchmark["summary"]
        gates = _compute_stage2_gates(occ_proof, phys_proof, mj_summary_final, analytical_sweep)
        overall_pass = all(gates.values())

        if base_report is not None:
            ana_stopped = bool(analytical_sweep.get("summary", {}).get("budget_stopped", False))
            mj_sw_stopped = bool(mujoco_sweep.get("summary", {}).get("budget_stopped", False))
            base_seeds = base_report.get("seeds", seeds)
            mj_bench_incomplete = len(mj_benchmark.get("per_seed", [])) < len(base_seeds)
            budget_exhausted = bool(ana_stopped or mj_sw_stopped or mj_bench_incomplete)

            prev_total = float(base_report.get("total_runtime_sec", 0.0))
            prev_sw = float(base_report.get("mujoco_detuning_sweep", {}).get("summary", {}).get("runtime_sec", 0.0))
            total_sec = max(0.0, prev_total - prev_sw) + run_wall_sec
            peak_vram_gb = max(float(base_report.get("peak_vram_gb", 0.0)), run_peak_vram_gb)
            report = {
                "track": base_report.get("track", "G-stage2"),
                "repo": base_report.get("repo", "pauli-ghost-tomography"),
                "mode": base_report.get("mode", args.mode),
                "device": base_report.get("device", run_dev),
                "mujoco_gl_backend": base_report.get("mujoco_gl_backend", gl_backend),
                "seeds": base_seeds,
                "max_minutes": float(args.max_minutes),
                "budget_exhausted": bool(budget_exhausted),
                "total_runtime_sec": float(total_sec),
                "peak_vram_gb": float(peak_vram_gb),
                "verdict": "PASS" if overall_pass else "FAIL",
                "gates": gates,
                "occlusion_proof": occ_proof,
                "physics_proof": phys_proof,
                "mujoco_benchmark": mj_benchmark,
                "analytical_detuning_sweep": analytical_sweep,
                "mujoco_detuning_sweep": mujoco_sweep,
                "merge_metadata": {
                    "only_mujoco_sweep": True,
                    "source_json": str(args.merge_into),
                    "sweep_mode": args.mode,
                    "sweep_device": run_dev,
                    "sweep_seeds": seeds,
                    "sweep_runtime_sec": run_wall_sec,
                    "n_r_omega_completed": len(mujoco_sweep["cells"]),
                    "n_r_omega_target": len(mj_r_grid),
                },
            }
        else:
            report = {
                "track": "G-stage2",
                "repo": "pauli-ghost-tomography",
                "mode": args.mode,
                "device": run_dev,
                "mujoco_gl_backend": gl_backend,
                "seeds": seeds,
                "max_minutes": float(args.max_minutes),
                "budget_exhausted": bool(budget_exhausted),
                "total_runtime_sec": run_wall_sec,
                "peak_vram_gb": run_peak_vram_gb,
                "verdict": "PASS" if overall_pass else "FAIL",
                "gates": gates,
                "occlusion_proof": occ_proof,
                "physics_proof": phys_proof,
                "mujoco_benchmark": mj_benchmark,
                "analytical_detuning_sweep": analytical_sweep,
                "mujoco_detuning_sweep": mujoco_sweep,
            }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"\n[STAGE 2 VERDICT] {report['verdict']} | budget_exhausted={report['budget_exhausted']} "
        f"| wall={report['total_runtime_sec']:.1f}s | peak_vram={report['peak_vram_gb']:.2f} GB "
        f"| saved -> {out_path}",
        flush=True,
    )
    if not overall_pass:
        failed = [k for k, v in gates.items() if not v]
        print(f"  Failed gates: {failed}", flush=True)
        raise SystemExit(1)
    return report


if __name__ == "__main__":
    main()

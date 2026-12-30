"""Track G Stage 3 Runner: Real Physical Hardware Digital-Twin Benchmark Suite.

Evaluates Pauli-Krein Algorithmic Ghost Tomography (PK-GHT) on four real physical hardware
benchmarks from `nonlinearbenchmark.org` (`nonlinear-benchmarks`):
  1. Silverbox: Real analog 1-DOF Duffing oscillator circuit (negative control: n_dark_hat == 0!).
  2. Coupled Electric Drives (CED): Real 2-motor + flexible belt + spring-tensioned jockey pulley.
  3. F-16 Ground Vibration Test (F-16 GVT): Full-scale fighter jet wing shaker + hidden wingtip payload!
  4. EMPS: Robotic prismatic joint with non-smooth Coulomb/Stribeck friction (honest stress test!).

Strict integrity rules:
  - In `--mode l4`, `synthetic_smoke=False` ALWAYS (ZERO synthetic fallback; fails loudly if any live
    real-hardware dataset cannot be downloaded or read!).
  - In `--mode smoke`, uses offline schema-matched synthetic stubs for fast (< 20s) CPU-only CI/smoke.
  - Atomically flushes `results/real_hardware_benchmark_results.json` after EACH completed dataset!
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

import torch

from pauli_ghost.real_hardware import (
    run_ced_benchmark,
    run_emps_benchmark,
    run_f16_benchmark,
    run_silverbox_benchmark,
)


ALL_DATASETS: tuple[str, ...] = ("silverbox", "ced", "f16", "emps")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON via temp sibling + os.replace so partial results never corrupt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _compute_gates(datasets_out: dict[str, Any], is_smoke: bool) -> dict[str, bool]:
    """Compute honest structured PASS/FAIL gates from completed hardware benchmark results."""
    gates: dict[str, bool] = {}

    if "silverbox" in datasets_out:
        sb = datasets_out["silverbox"]
        gates["silverbox_zero_false_dark"] = bool(sb["detection"]["n_dark_hat"] == 0)
        sb_ms = sb["test_splits"]["test_multisine"]
        gates["silverbox_sinc_phs_r2_ge_098"] = bool(sb_ms["sinc_phs_1body"]["r2"] >= 0.98)
        gates["silverbox_beats_linear_ss"] = bool(
            sb_ms["sinc_phs_1body"]["rmse"] < sb_ms["linear_ss"]["rmse"]
        )

    if "ced" in datasets_out:
        ced = datasets_out["ced"]
        gates["ced_dark_detected"] = bool(ced["detection"]["n_dark_hat"] >= 1)
        gates["ced_pk_ght_r2_ge_075"] = bool(ced["summary"]["pk_ght"]["mean_r2"] >= 0.75)
        gates["ced_pk_ght_beats_linear_ss"] = bool(
            ced["summary"]["pk_ght"]["mean_rmse"] < ced["summary"]["linear_ss"]["mean_rmse"]
        )

    if "f16" in datasets_out:
        f16 = datasets_out["f16"]
        gates["f16_dark_detected"] = bool(f16["detection"]["n_dark_hat"] >= 1)
        gates["f16_blind_wingtip_r2_ge_055"] = bool(
            f16["blind_wingtip_reconstruction"]["headline_blind_dark_r2"] >= 0.55
        )
        gates["f16_wing_forecast_pk_beats_1body"] = bool(
            f16["wing_forecast"]["pk_ght"]["r2"] > f16["wing_forecast"]["sinc_phs_1body"]["r2"]
        )

    if "emps" in datasets_out:
        emps = datasets_out["emps"]
        gates["emps_stress_test_completed"] = bool(
            emps["test_rollout"]["pk_ght_smooth"]["r2"] > 0.80
        )
        gates["emps_stribeck_ablation_reduces_score"] = bool(
            emps["detection_stribeck_ablation"]["dark_score"]
            < emps["detection_smooth_pk"]["dark_score"]
        )

    if not is_smoke:
        gates["all_live_real_hardware_zero_synthetic"] = all(
            not bool(v.get("is_synthetic", True)) for v in datasets_out.values()
        )
    return gates


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Track G Stage 3: Real Physical Hardware Benchmark Suite")
    parser.add_argument("--mode", choices=["smoke", "l4"], default="smoke")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-minutes", type=float, default=25.0)
    parser.add_argument("--datasets", type=str, default="silverbox,ced,f16,emps")
    parser.add_argument("--fast", action="store_true", help="Reduced TRF iterations / MLP epochs for quick local preview")
    parser.add_argument(
        "--out",
        type=str,
        default="results/real_hardware_benchmark_results.json",
        help="Output JSON path (flushed atomically after every hardware dataset).",
    )
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    deadline = (t_start + float(args.max_minutes) * 60.0) if float(args.max_minutes) > 0.0 else None
    is_smoke = (args.mode == "smoke")
    use_cuda = (args.device == "cuda") and torch.cuda.is_available()
    run_dev = "cuda" if use_cuda else "cpu"
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    requested = [tok.strip().lower() for tok in args.datasets.split(",") if tok.strip()]
    for name in requested:
        if name not in ALL_DATASETS:
            raise ValueError(f"Unknown dataset '{name}'; expected subset of {ALL_DATASETS}")

    out_path = Path(args.out)
    print(
        f"[PK-GHT Real Hardware] mode={args.mode} device={run_dev} seed={args.seed} "
        f"synthetic_smoke={is_smoke} fast={args.fast} datasets={requested} max_minutes={args.max_minutes:.1f}",
        flush=True,
    )

    runners = {
        "silverbox": run_silverbox_benchmark,
        "ced": run_ced_benchmark,
        "f16": run_f16_benchmark,
        "emps": run_emps_benchmark,
    }

    datasets_out: dict[str, Any] = {}
    budget_exhausted = False

    def _build_report() -> dict[str, Any]:
        gates = _compute_gates(datasets_out, is_smoke=is_smoke)
        completed_all = all(k in datasets_out for k in requested)
        overall_pass = completed_all and bool(gates) and all(gates.values())
        peak_vram = float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0
        return {
            "track": "G-stage3-real-hardware",
            "repo": "pauli-ghost-tomography",
            "mode": args.mode,
            "device": run_dev,
            "seed": int(args.seed),
            "synthetic_smoke": bool(is_smoke),
            "max_minutes": float(args.max_minutes),
            "requested_datasets": requested,
            "completed_datasets": list(datasets_out.keys()),
            "budget_exhausted": bool(budget_exhausted),
            "total_runtime_sec": float(time.perf_counter() - t_start),
            "peak_vram_gb": peak_vram,
            "verdict": "PASS" if overall_pass else "FAIL",
            "gates": gates,
            "datasets": datasets_out,
        }

    for idx, ds_name in enumerate(requested):
        if deadline is not None and idx > 0 and time.perf_counter() >= deadline:
            budget_exhausted = True
            print(
                f"  [BUDGET] Reached --max-minutes={args.max_minutes:.1f} before '{ds_name}'.",
                flush=True,
            )
            break

        print(f"\n=== [{idx + 1}/{len(requested)}] Running hardware benchmark: {ds_name.upper()} ===", flush=True)
        res = runners[ds_name](
            synthetic_smoke=is_smoke,
            device=run_dev,
            seed=args.seed,
            fast_mode=bool(args.fast),
        )
        datasets_out[ds_name] = res

        # Concise live summary
        if ds_name == "silverbox":
            det = res["detection"]
            ms = res["test_splits"]["test_multisine"]
            ar = res["test_splits"]["test_arrow_no_extrap"]
            print(
                f"  [SILVERBOX] n_dark={det['n_dark_hat']} (score={det['dark_score']:.3f}, wf_R2={det['weak_form_r2']:.5f}) "
                f"| multisine Sinc-pHS={ms['sinc_phs_1body']['rmse_mv']:.3f}mV (R2={ms['sinc_phs_1body']['r2']:.5f}) "
                f"vs LinSS={ms['linear_ss']['rmse_mv']:.3f}mV vs MLP={ms['mlp']['rmse_mv']:.3f}mV "
                f"| arrow Sinc-pHS={ar['sinc_phs_1body']['rmse_mv']:.3f}mV ({res['runtime_sec']:.1f}s)",
                flush=True,
            )
        elif ds_name == "ced":
            det = res["detection"]
            sm = res["summary"]
            print(
                f"  [CED] n_dark={det['n_dark_hat']} (score={det['dark_score']:.2f}, wf_R2={det['weak_form_r2']:.3f}) "
                f"| mean RMSE: PK-GHT={sm['pk_ght']['mean_rmse']:.4f} (R2={sm['pk_ght']['mean_r2']:.4f}) "
                f"vs 1B={sm['sinc_phs_1body']['mean_rmse']:.4f} vs LinSS={sm['linear_ss']['mean_rmse']:.4f} "
                f"vs MLP={sm['mlp']['mean_rmse']:.4f} ({res['runtime_sec']:.1f}s)",
                flush=True,
            )
        elif ds_name == "f16":
            det = res["detection"]
            bw = res["blind_wingtip_reconstruction"]
            wf = res["wing_forecast"]
            print(
                f"  [F-16 GVT] n_dark={det['n_dark_hat']} (score={det['dark_score']:.2f}, freqs_Hz={[round(f,2) for f in det['discovered_dark_freqs_hz']]}) "
                f"| Blind Wingtip a2 pure-force R2={bw['acceleration_a2']['blind_dark_only_pure_force_r2']:.4f}, "
                f"v2 RTS dark-only R2={bw['velocity_v2']['blind_dark_only_rts_r2']:.4f} (dark+vis={bw['velocity_v2']['dark_plus_vis_r2']:.4f}, rel_defl={bw['velocity_v2']['rel_deflection_r2']:.4f}) "
                f"| Wing Forecast: PK-GHT R2={wf['pk_ght']['r2']:.4f} vs 1B={wf['sinc_phs_1body']['r2']:.4f} "
                f"vs LinSS={wf['linear_ss']['r2']:.4f} vs MLP={wf['mlp']['r2']:.4f} ({res['runtime_sec']:.1f}s)",
                flush=True,
            )
        elif ds_name == "emps":
            d_sm = res["detection_smooth_pk"]
            d_co = res["detection_stribeck_ablation"]
            tr_r = res["test_rollout"]
            print(
                f"  [EMPS] Smooth PK-GHT: n_dark={d_sm['n_dark_hat']} (score={d_sm['dark_score']:.2f}, wf_0={d_sm['weak_form_r2_nomem']:.4f}) "
                f"| +Stribeck ablation: n_dark={d_co['n_dark_hat']} (score={d_co['dark_score']:.2f}, {d_co['score_reduction_factor']:.1f}x drop, wf_0={d_co['weak_form_r2_nomem']:.4f}) "
                f"| Test RMSE: SmoothPK={tr_r['pk_ght_smooth']['rmse_mm']:.2f}mm (R2={tr_r['pk_ght_smooth']['r2']:.4f}), "
                f"1B+Stribeck={tr_r['sinc_phs_1body_plus_stribeck']['rmse_mm']:.2f}mm (R2={tr_r['sinc_phs_1body_plus_stribeck']['r2']:.4f}), "
                f"MLP={tr_r['mlp']['rmse_mm']:.2f}mm ({res['runtime_sec']:.1f}s)",
                flush=True,
            )

        # Atomic flush after EVERY hardware dataset!
        report = _build_report()
        _atomic_write_json(out_path, report)
        print(f"  [FLUSH] Atomically saved ({len(datasets_out)}/{len(requested)} datasets) -> {out_path}", flush=True)

    final_report = _build_report()
    _atomic_write_json(out_path, final_report)

    print(
        f"\n[REAL HARDWARE VERDICT] {final_report['verdict']} | completed={len(datasets_out)}/{len(requested)} "
        f"| wall={final_report['total_runtime_sec']:.1f}s | saved -> {out_path}",
        flush=True,
    )
    if final_report["verdict"] != "PASS":
        failed = [k for k, v in final_report["gates"].items() if not v]
        print(f"  Failed gates: {failed}", flush=True)
        raise SystemExit(1)
    return final_report


if __name__ == "__main__":
    main()

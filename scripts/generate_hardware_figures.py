"""Generate Publication-Ready Real Physical Hardware Benchmark Figures for Track G (PK-GHT).

Reads `results/real_hardware_benchmark_results.json` and produces (in `results/figures/` and
optionally synced to `paper/figures/`):
  1. real_hardware_summary.{png,pdf}:
     4-panel overview across Silverbox (1-DOF Duffing negative control), Coupled Electric Drives (CED),
     F-16 Ground Vibration Test (GVT), and EMPS (Stribeck friction boundary-of-validity stress test).
  2. f16_blind_wingtip_reconstruction.{png,pdf}:
     4-panel deep-dive proof on the full-scale F-16 fighter jet GVT showing visible right-wing
     forecasting, blind hidden wingtip payload (`ch2`) velocity & acceleration reconstruction,
     and Pauli-Krein spectrum + Kung modal frequencies overlaid on the wingtip payload PSD!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _style_mpl() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "legend.fontsize": 8.3,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })


def generate_real_hardware_summary(out_dir: Path, results: dict) -> tuple[Path, Path]:
    """Generate 4-panel Real Physical Hardware Benchmark Summary Figure (PNG + PDF)."""
    ds = results["datasets"]
    sb = ds["silverbox"]
    ced = ds["ced"]
    f16 = ds["f16"]
    emps = ds["emps"]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0), constrained_layout=True)
    mode_tag = "Real Physical Hardware (nonlinearbenchmark.org)" if not results.get("synthetic_smoke", False) else "Smoke Schema Stubs"
    fig.suptitle(
        f"Pauli-Krein Ghost Tomography: {mode_tag} Digital-Twin Benchmark Suite",
        fontsize=12.8,
        fontweight="bold",
    )

    # Panel A: Normalized Pauli-Krein Krein Spectra across all 4 physical benchmarks (+ EMPS Stribeck ablation)
    ax = axes[0, 0]
    spec_items = [
        ("Silverbox\n(1-DOF Ctrl)", sb["detection"]["min_eigs"], sb["detection"]["tau_null"], "#1565c0"),
        ("CED\n(Belt+Pulley)", ced["detection"]["min_eigs"], ced["detection"]["tau_null"], "#d95f02"),
        ("F-16 GVT\n(Wing+Payload)", f16["detection"]["min_eigs"], f16["detection"]["tau_null"], "#c62828"),
        ("EMPS\n(Smooth)", emps["detection_smooth_pk"]["min_eigs"], emps["detection_smooth_pk"]["tau_null"], "#6a1b9a"),
        ("EMPS\n(+Stribeck)", emps["detection_stribeck_ablation"]["min_eigs"], emps["detection_stribeck_ablation"]["tau_null"], "#2e7d32"),
    ]
    xs = np.arange(len(spec_items), dtype=np.float64)
    w = 0.22
    for ei, alpha_bar, lbl in [(0, 0.95, r"$\lambda_1/\tau_{\mathrm{null}}$"), (1, 0.60, r"$\lambda_2/\tau_{\mathrm{null}}$"), (2, 0.35, r"$\lambda_3/\tau_{\mathrm{null}}$")]:
        vals = []
        cols = []
        for _, eigs, tau, col in spec_items:
            t_eff = max(float(tau), 1e-9)
            v = float(eigs[ei]) / t_eff if ei < len(eigs) else 0.0
            # Soft log-compressed display only if extreme so Silverbox (-0.88) and F-16 (-83) are both readable!
            vals.append(v)
            cols.append(col)
        # Use symlog y-axis so true exact values are plotted with zero distortion!
        ax.bar(xs + (ei - 1.0) * w, vals, width=w, color=cols, alpha=alpha_bar, edgecolor="#222222", lw=0.6, label=lbl)

    ax.axhline(-1.0, color="#111111", ls="--", lw=1.6, label=r"Null Threshold $-\tau_{\mathrm{null}}$ ($\lambda/\tau=-1$)")
    ax.axhline(0.0, color="#888888", lw=0.8)
    ax.set_yscale("symlog", linthresh=2.0)
    min_norm_eig = min(
        float(eigs[0]) / max(float(tau), 1e-9) for _, eigs, tau, _ in spec_items if len(eigs) > 0
    )
    ax.set_ylim(min(-12.0, min_norm_eig * 2.2), 0.3)
    ax.set_xticks(xs)
    ax.set_xticklabels([it[0] for it in spec_items], fontsize=8.4)
    ax.set_ylabel(r"Normalized Krein Eigenvalue $\lambda_i / \tau_{\mathrm{null}}$ (symlog)")
    ax.set_title(
        f"A. Pauli-Krein Inertia Across Real Hardware (Silverbox $n_d={sb['detection']['n_dark_hat']}$, CED $n_d={ced['detection']['n_dark_hat']}$, F-16 $n_d={f16['detection']['n_dark_hat']}$)"
    )
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.92)

    # Panel B: Silverbox Negative Control (1-Body Sinc-pHS vs Linear SS vs MLP RMSE in mV!)
    ax = axes[0, 1]
    sb_splits = ["test_multisine", "test_arrow_no_extrap"]
    sb_labels = ["Test Multisine\n(21.6k steps)", "Test Arrow No-Extrap\n(32.0k steps)"]
    x_sb = np.arange(len(sb_splits), dtype=np.float64)
    w_sb = 0.24
    m_specs_sb = [
        ("sinc_phs_1body", "PK-GHT -> 1-Body Sinc-pHS ($n_d=0$)", "#00796b"),
        ("linear_ss", "Linear State-Space", "#546e7a"),
        ("mlp", "Autoregressive MLP", "#e65100"),
    ]
    for mi, (mk, mlbl, mcol) in enumerate(m_specs_sb):
        vals = [float(sb["test_splits"][sp][mk]["rmse_mv"]) for sp in sb_splits]
        bars = ax.bar(x_sb + (mi - 1.0) * w_sb, vals, width=w_sb, color=mcol, edgecolor="#222222", lw=0.7, label=mlbl)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v * 1.06, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    max_sb_v = max(float(sb["test_splits"][sp][mk]["rmse_mv"]) for sp in sb_splits for mk, _, _ in m_specs_sb)
    min_sb_v = min(float(sb["test_splits"][sp][mk]["rmse_mv"]) for sp in sb_splits for mk, _, _ in m_specs_sb)
    ax.set_yscale("log")
    ax.set_ylim(max(0.05, min_sb_v * 0.55), max_sb_v * 3.8)
    ax.set_xticks(x_sb)
    ax.set_xticklabels(sb_labels)
    ax.set_ylabel("Free-Run Test Simulation RMSE (mV, log)")
    ms_r2 = sb["test_splits"]["test_multisine"]["sinc_phs_1body"]["r2"]
    ax.set_title(f"B. Silverbox Analog 1-DOF Duffing Control ($n_d=0$, $R^2={ms_r2:.5f}$)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel C: CED Coupled Electric Drives (PK-GHT vs 1-Body Sinc-pHS vs Linear SS vs MLP)
    ax = axes[1, 0]
    ced_splits = ["test_low_amp", "test_high_amp"]
    ced_labels = ["Test 1 (Low Amp)", "Test 2 (High Amp)"]
    x_ced = np.arange(len(ced_splits), dtype=np.float64)
    w_ced = 0.19
    m_specs_ced = [
        ("pk_ght", "PK-GHT (CoupledDarkPHS)", "#c62828"),
        ("sinc_phs_1body", "1-Body Sinc-pHS", "#1976d2"),
        ("linear_ss", "Linear State-Space", "#607d8b"),
        ("mlp", "Autoregressive MLP", "#ef6c00"),
    ]
    for mi, (mk, mlbl, mcol) in enumerate(m_specs_ced):
        vals = [float(ced["test_splits"][sp][mk]["rmse"]) for sp in ced_splits]
        bars = ax.bar(x_ced + (mi - 1.5) * w_ced, vals, width=w_ced, color=mcol, edgecolor="#222222", lw=0.7, label=mlbl)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x_ced)
    ax.set_xticklabels(ced_labels)
    ax.set_ylabel("Free-Run Test Simulation RMSE (ticks/s)")
    ax.set_ylim(0, max(ced["test_splits"][sp][mk]["rmse"] for sp in ced_splits for mk, _, _ in m_specs_ced) * 1.24)
    ax.set_title(
        f"C. Coupled Electric Drives ($n_d={ced['detection']['n_dark_hat']}$, PK-GHT Mean $R^2={ced['summary']['pk_ght']['mean_r2']:.3f}$)"
    )
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel D: F-16 Wing Forecast & EMPS Stribeck Friction Stress Test (R^2 comparison)
    ax = axes[1, 1]
    wf = f16["wing_forecast"]
    em = emps["test_rollout"]
    groups = [
        ("F-16 GVT\nWing Forecast", [wf["pk_ght"]["r2"], wf["sinc_phs_1body"]["r2"], wf["linear_ss"]["r2"], wf["mlp"]["r2"]]),
        ("EMPS Stress Test\n(Stribeck Friction)", [em["pk_ght_smooth"]["r2"], em["sinc_phs_1body"]["r2"], em["linear_ss"]["r2"], em["mlp"]["r2"]]),
    ]
    x_g = np.arange(len(groups), dtype=np.float64)
    for mi, (_, mlbl, mcol) in enumerate(m_specs_ced):
        vals = [max(-0.25, float(g[1][mi])) for g in groups]
        raw_vals = [float(g[1][mi]) for g in groups]
        bars = ax.bar(x_g + (mi - 1.5) * w_ced, vals, width=w_ced, color=mcol, edgecolor="#222222", lw=0.7, label=mlbl)
        for bar, v, rv in zip(bars, vals, raw_vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, max(v, 0.0) + 0.02, f"{rv:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    # Overlay EMPS +Stribeck diagnostic marker
    r2_strib = float(em["sinc_phs_1body_plus_stribeck"]["r2"])
    ax.plot(1.0, r2_strib, marker="*", markersize=13, color="#2e7d32", markeredgecolor="black", zorder=6, label=f"EMPS 1B+Stribeck ($R^2={r2_strib:.3f}$)")
    ax.axhline(0.0, color="#888888", lw=0.8)
    ax.set_xticks(x_g)
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel(r"Held-Out Free-Run Simulation $R^2$")
    ax.set_ylim(-0.32, 1.44)
    ax.set_title(
        f"D. F-16 Wing Forecast (PK-GHT $+{100*(wf['pk_ght']['r2']-wf['sinc_phs_1body']['r2']):.1f}$pp vs 1B) & EMPS Stress Test"
    )
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper center", ncol=2, fontsize=7.6, frameon=True, framealpha=0.94)

    out_png = out_dir / "real_hardware_summary.png"
    out_pdf = out_dir / "real_hardware_summary.pdf"
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    return out_png, out_pdf


def generate_f16_wingtip_figure(out_dir: Path, results: dict) -> tuple[Path, Path]:
    """Generate 4-panel F-16 Full-Scale Aircraft Blind Wingtip Payload Reconstruction Figure (PNG + PDF)."""
    f16 = results["datasets"]["f16"]
    tr = f16["traces"]
    det = f16["detection"]
    bw_a = f16["blind_wingtip_reconstruction"]["acceleration_a2"]
    bw_v = f16["blind_wingtip_reconstruction"]["velocity_v2"]
    wf = f16["wing_forecast"]

    dt = float(tr["dt_phys"])
    y_w_gt = np.asarray(tr["wing_forecast_true"], dtype=np.float64)
    y_w_pk = np.asarray(tr["wing_forecast_pk_ght"], dtype=np.float64)
    y_w_1b = np.asarray(tr["wing_forecast_1body"], dtype=np.float64)
    y_w_mlp = np.asarray(tr["wing_forecast_mlp"], dtype=np.float64)
    t_w = np.arange(len(y_w_gt), dtype=np.float64) * dt

    a2_gt = np.asarray(tr["wingtip_a2_true"], dtype=np.float64)
    a2_pf = np.asarray(tr["wingtip_a2_pure_force_dark"], dtype=np.float64)
    v2_gt = np.asarray(tr["wingtip_v2_true"], dtype=np.float64)
    v2_dk = np.asarray(tr["wingtip_v2_rts_dark_only"], dtype=np.float64)
    v2_dv = np.asarray(tr["wingtip_v2_rts_dark_plus_vis"], dtype=np.float64)
    t_b = np.arange(len(a2_gt), dtype=np.float64) * dt
    n_zoom = min(200, len(a2_gt))

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), constrained_layout=True)
    fig.suptitle(
        f"Full-Scale F-16 Aircraft Ground Vibration Test ({f16['test_file']}): Blind Wingtip Payload Tomography",
        fontsize=12.6,
        fontweight="bold",
    )

    # Panel A: Held-out visible wing free-run forecast
    ax = axes[0, 0]
    ax.plot(t_w, y_w_gt, color="#111111", lw=2.3, label="True F-16 Right-Wing Response")
    ax.plot(t_w, y_w_pk, color="#d95f02", lw=1.9, label=f"PK-GHT CoupledDarkPHS ($R^2={wf['pk_ght']['r2']:.3f}$)")
    ax.plot(t_w, y_w_1b, color="#1976d2", lw=1.4, ls="--", alpha=0.85, label=f"1-Body Sinc-pHS ($R^2={wf['sinc_phs_1body']['r2']:.3f}$)")
    ax.plot(t_w, y_w_mlp, color="#7f7f7f", lw=1.3, ls=":", alpha=0.85, label=f"MLP Baseline ($R^2={wf['mlp']['r2']:.3f}$)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized Wing Displacement")
    yw_span = max(float(np.max(np.abs(y_w_gt))), 1.0)
    ax.set_ylim(-1.25 * yw_span, 1.65 * yw_span)
    ax.set_title("A. Held-Out Free-Run Visible Right-Wing Forecast (Shaker Port)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True, framealpha=0.94)

    # Panel B: Blind Hidden Wingtip Payload Velocity v2(t) via Kung RTS Dark Modes
    ax = axes[0, 1]
    ax.plot(t_b[:n_zoom], v2_gt[:n_zoom], color="#00695c", lw=2.2, label="True Hidden Wingtip Velocity $v_2(t)$ (Unseen!)")
    ax.plot(t_b[:n_zoom], v2_dk[:n_zoom], color="#d81b60", lw=1.7, ls="--", label=f"Blind Dark Modes ONLY ($R^2={bw_v['blind_dark_only_rts_r2']:.3f}$)")
    ax.plot(t_b[:n_zoom], v2_dv[:n_zoom], color="#1565c0", lw=1.3, ls=":", alpha=0.9, label=f"Dark + Vis ($R^2={bw_v['dark_plus_vis_r2']:.3f}$, $+{bw_v['gain_over_vis_only_pp']:.1f}$pp)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Wingtip Payload Velocity (m/s)")
    v2_span = max(float(np.max(np.abs(v2_gt[:n_zoom]))), 1e-4)
    ax.set_ylim(-1.20 * v2_span, 1.55 * v2_span)
    ax.set_title(
        f"B. Blind Hidden Wingtip Velocity Recovery (Rel. Deflection $R^2={bw_v['rel_deflection_r2']:.3f}$)"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94)

    # Panel C: Pure-Force Free-Run Blind Wingtip Payload Acceleration a2(t) (Shaker Force u(t) ONLY!)
    ax = axes[1, 0]
    ax.plot(t_b[:n_zoom], a2_gt[:n_zoom], color="#111111", lw=2.2, label="True Hidden Wingtip Accelerometer $a_2(t)$")
    ax.plot(t_b[:n_zoom], a2_pf[:n_zoom], color="#c62828", lw=1.7, ls="--", label=f"Pure-Force PK-GHT Dark Modes ONLY ($R^2={bw_a['blind_dark_only_pure_force_r2']:.3f}$)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"Wingtip Payload Acceleration ($\mathrm{m/s}^2$)")
    a2_span = max(float(np.max(np.abs(a2_gt[:n_zoom]))), 1e-4)
    ax.set_ylim(-1.20 * a2_span, 1.48 * a2_span)
    ax.set_title("C. Pure-Force Blind Wingtip Acceleration (Zero Wing/Wingtip Sensors at Rollout!)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94)

    # Panel D: Held-Out Wingtip Payload PSD + Kung-Pencil Blindly Discovered Modal Frequencies
    ax = axes[1, 1]
    freqs = np.asarray(tr["psd_freqs_hz"], dtype=np.float64)
    psd = np.asarray(tr["psd_wingtip_a2"], dtype=np.float64)
    ax.semilogy(freqs, np.maximum(psd, 1e-12), color="#00695c", lw=2.1, label="True Hidden Wingtip Payload $a_2$ PSD")
    dark_fs = det.get("discovered_dark_freqs_hz", [])
    for idx_f, f_hz in enumerate(dark_fs):
        if 0.0 < f_hz <= 25.0:
            ax.axvline(
                f_hz,
                color="#c62828",
                ls="--",
                lw=1.7,
                label=f"Blind Kung Dark Modes ({', '.join(f'{x:.2f} Hz' for x in dark_fs)})" if idx_f == 0 else None,
            )
    ax.set_xlim(0.0, 22.0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"Wingtip Acceleration PSD ($(\mathrm{m/s}^2)^2/\mathrm{Hz}$)")
    ax.set_title(
        f"D. Blind Kung Frequencies vs True Wingtip PSD ($n_d={det['n_dark_hat']}$, Krein Score={det['dark_score']:.1f})"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    out_png = out_dir / "f16_blind_wingtip_reconstruction.png"
    out_pdf = out_dir / "f16_blind_wingtip_reconstruction.pdf"
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    return out_png, out_pdf


def sync_figures_to_paper(fig_paths: list[Path], paper_figures_dir: Path) -> list[Path]:
    paper_figures_dir.mkdir(parents=True, exist_ok=True)
    synced: list[Path] = []
    for src in fig_paths:
        if src.exists():
            dst = paper_figures_dir / src.name
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            synced.append(dst)
    return synced


def main(argv: list[str] | None = None) -> list[Path]:
    parser = argparse.ArgumentParser(description="Generate Track G Stage 3 Real-Hardware Publication Figures")
    parser.add_argument("--results", type=str, default="results/real_hardware_benchmark_results.json")
    parser.add_argument("--out-dir", type=str, default="results/figures")
    parser.add_argument(
        "--paper-figures-dir",
        type=str,
        default="paper/figures",
        help="Destination directory for automatic paper figure syncing (pass empty string to disable).",
    )
    args = parser.parse_args(argv)

    _style_mpl()
    res_path = Path(args.results)
    if not res_path.exists():
        raise FileNotFoundError(
            f"Results JSON not found: {res_path}. Run experiments/run_real_hardware_benchmark.py first."
        )
    with open(res_path, "r", encoding="utf-8") as f:
        results = json.load(f)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    p1_png, p1_pdf = generate_real_hardware_summary(out_dir, results)
    p2_png, p2_pdf = generate_f16_wingtip_figure(out_dir, results)
    generated = [p1_png, p1_pdf, p2_png, p2_pdf]

    print("Saved Real-Hardware figures:", flush=True)
    for p in generated:
        print(f"  - {p}", flush=True)

    if args.paper_figures_dir:
        synced = sync_figures_to_paper(generated, Path(args.paper_figures_dir))
        print(f"Synced {len(synced)} figure files -> {args.paper_figures_dir}", flush=True)
    return generated


if __name__ == "__main__":
    main()

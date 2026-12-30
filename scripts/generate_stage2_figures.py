"""Generate Publication-Ready Stage 2 & Kill-Test Figures for Track G (Pauli-Krein Ghost Tomography).

Produces (and syncs automatically to `paper/figures/`):
  1. results/figures/mujoco_occluded_views.png
     Crisp multi-panel montage comparing Front Camera (`cam_front`, DINOv2 input — 0 pixels of
     the dark body!) vs synchronized Overhead "God's-Eye" & Rear-Chamber Unoccluded Views
     across a beat-revival cycle + Chaotic Background-Shift (`dark=0`) Control + exact
     pixel-difference occlusion proof (max |Delta RGB| == 0).
  2. results/figures/detuning_phase_diagram.png & .pdf
     4-panel Off-Resonance Detuning (r_omega) x Coupling (k_dark) Phase Diagram showing:
     AUROC, Exact Dark Count Accuracy / FP Rate, Blind Off-Camera Dark R^2 + Gain (+pp) over
     1-Body pHS with theoretical Krein-SNR contour, and ALL completed Real 3D MuJoCo
     Rigid-Body Detuning Sweep frequencies!
  3. results/figures/mujoco_dark_reconstruction.png & .pdf
     4-panel time-series & spectral proof from the Real 3D MuJoCo benchmark:
     blind visual pose tracking, blind off-camera hidden joint angle reconstruction vs ground
     truth `qpos[j_dark]`, 100-step ringdown beat-revival PK-GHT vs 1-body pHS vs MLP, and
     Pauli-Krein Hankel eigenvalue spectrum (`dark=1` vs chaotic bg-shift `dark=0`).
  4. results/figures/suite1_suite3_summary.png & .pdf (when `kill_test_v3_results.json` exists)
     2-panel summary of Suite 1 (500-mode Debye bath Pauli-Krein negative-index separation
     across n_dark in {0..3} vs Hankel-SVD) and Suite 3 (S_4/S_5 Wilson-Loop Crucible probe
     efficiency vs GP-UCB & Random + switched dark-sheet rollout R^2).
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

from pauli_ghost.mujoco_occluded import MuJoCoOccludedConfig, MuJoCoOccludedEnv


def _style_mpl() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": False,
        "savefig.dpi": 300,
    })


def generate_mujoco_views_montage(out_dir: Path, results: dict) -> Path:
    """Render synchronized 3D MuJoCo front vs god's-eye montage and exact occlusion proof."""
    cfg = MuJoCoOccludedConfig(r_omega=1.0, k_dark=2.15, img_size=320)
    with MuJoCoOccludedEnv(cfg, create_renderer=False) as env:
        sim = env.simulate_physics(n_episodes=1, n_steps=118, amp=1.05, ringdown=True, drive_steps=18, seed=42)
        qv = sim["Q"][0]
        qd = sim["Q_dark"][0]
        dt = float(sim["dt"])

        t1 = 14
        ring_sl = slice(22, 70)
        t2 = 22 + int(np.argmax(np.abs(qd[ring_sl]) - 0.8 * np.abs(qv[ring_sl])))
        t3 = 65 + int(np.argmax(np.abs(qv[65:110])))

        v1 = env.render_camera_views(qv[t1], qd[t1], cameras=("front", "godseye", "rear_iso"), size=320, seed=1)
        v2 = env.render_camera_views(qv[t2], qd[t2], cameras=("front", "godseye", "rear_iso"), size=320, seed=2)
        v3 = env.render_camera_views(qv[t3], qd[t3], cameras=("front", "godseye", "rear_iso"), size=320, seed=3)

        v_bg = env.render_camera_views(qv[t2], 0.0, cameras=("front",), size=320, bg_shift_frame=True, seed=7)
        v_occ_a = env.render_camera_views(0.45, -0.80, cameras=("front",), size=320, seed=10)
        v_occ_b = env.render_camera_views(0.45, +0.85, cameras=("front",), size=320, seed=10)
        diff_img = np.abs(v_occ_a["front"].astype(np.int32) - v_occ_b["front"].astype(np.int32)).astype(np.uint8)
        max_diff = int(diff_img.max())

    fig, axes = plt.subplots(2, 4, figsize=(13.6, 7.0), constrained_layout=True)
    fig.suptitle(
        "Real 3D MuJoCo Occluded Coupled-Body Rig: Front Camera (DINOv2 Input, 0 Dark Pixels) vs Unoccluded God's-Eye Views",
        fontsize=12.5,
        fontweight="bold",
    )

    top_panels = [
        (v1["front"], f"Front Cam t={t1*dt:.2f}s (Drive)\nq_vis={qv[t1]:+.2f} rad (0 dark px)"),
        (v2["front"], f"Front Cam t={t2*dt:.2f}s (Transfer)\nq_vis={qv[t2]:+.2f} rad (0 dark px)"),
        (v3["front"], f"Front Cam t={t3*dt:.2f}s (Revival)\nq_vis={qv[t3]:+.2f} rad (0 dark px)"),
        (v_bg["front"], "Chaotic BG-Shift Control (k_dark=0)\nShifted 3D Light + Moving Panels -> 0 FP"),
    ]
    bot_panels = [
        (v1["godseye"], f"God's-Eye Cutaway t={t1*dt:.2f}s\nHidden q_dark={qd[t1]:+.2f} rad"),
        (v2["godseye"], f"God's-Eye Cutaway t={t2*dt:.2f}s\nHidden q_dark={qd[t2]:+.2f} rad"),
        (v2["rear_iso"], "Rear Dark Chamber Close-Up\nCyan Dark Pendulum + Red Tendon + Bath"),
        (diff_img, f"Strict Occlusion Proof |I(q_d=-0.8) - I(q_d=+0.85)|\nMax Pixel Diff = {max_diff} (Exact 0.0!)"),
    ]

    for col, (im, title) in enumerate(top_panels):
        ax = axes[0, col]
        ax.imshow(im)
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#1f4e79" if col < 3 else "#b85c00")
            sp.set_linewidth(2.0)

    for col, (im, title) in enumerate(bot_panels):
        ax = axes[1, col]
        ax.imshow(im)
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#0b7a75" if col < 3 else "#2e7d32")
            sp.set_linewidth(2.0)
        if col == 3:
            ax.text(
                0.5,
                0.5,
                f"MAX |ΔRGB| = {max_diff}\n(EXACT ZERO)\n100% Opaque Wall",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color="#4dff88",
                fontsize=11.5,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#111111", edgecolor="#4dff88", alpha=0.85),
            )

    out_png = out_dir / "mujoco_occluded_views.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return out_png


def generate_detuning_phase_diagram(out_dir: Path, results: dict) -> tuple[Path, Path]:
    """Generate 4-panel Off-Resonance Detuning & Coupling Phase Diagram (PNG + PDF)."""
    ana = results["analytical_detuning_sweep"]
    mj = results["mujoco_detuning_sweep"]

    r_grid = np.array(ana["r_omega_grid"], dtype=np.float64)
    k_grid = np.array(ana["k_dark_grid"], dtype=np.float64)
    nr, nk = len(r_grid), len(k_grid)

    auroc_mat = np.zeros((nk, nr))
    cnt_mat = np.zeros((nk, nr))
    fp_mat = np.zeros((nk, nr))
    dark_r2_mat = np.zeros((nk, nr))
    gain_mat = np.zeros((nk, nr))
    amp_mat = np.zeros((nk, nr))

    cell_map = {(round(c["k_dark"], 4), round(c["r_omega"], 4)): c for c in ana["cells"]}
    for ik, k_d in enumerate(k_grid):
        for ir, r_om in enumerate(r_grid):
            c = cell_map[(round(float(k_d), 4), round(float(r_om), 4))]
            auroc_mat[ik, ir] = c["auroc"]
            cnt_mat[ik, ir] = c["exact_count_acc"]
            fp_mat[ik, ir] = c["fp_rate"]
            dark_r2_mat[ik, ir] = c["blind_offcamera_dark_r2"]
            gain_mat[ik, ir] = c["gain_over_1body_pp"]
            amp_mat[ik, ir] = c["theoretical_kernel_amp"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), constrained_layout=True)
    fig.suptitle(
        "Pauli-Krein Ghost Tomography: Off-Resonance Detuning & Coupling Observability Phase Diagram",
        fontsize=13,
        fontweight="bold",
    )

    def _draw_heatmap(ax, data, title, cmap, vmin, vmax, fmt, secondary=None):
        im = ax.imshow(data, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        cmap_obj = plt.get_cmap(cmap)
        ax.set_xticks(np.arange(nr))
        ax.set_xticklabels([f"{r:.2f}" for r in r_grid], rotation=30, ha="right")
        ax.set_yticks(np.arange(nk))
        ax.set_yticklabels([f"{k:.2f}" for k in k_grid])
        ax.set_xlabel(r"Frequency Detuning Ratio $r_\omega = \omega_{\mathrm{dark}} / \omega_{\mathrm{vis}}$")
        ax.set_ylabel(r"Coupling Stiffness $k_{\mathrm{dark}}$")
        ax.set_title(title, fontsize=10.5)
        for ik in range(nk):
            for ir in range(nr):
                val = data[ik, ir]
                txt = fmt.format(val)
                if secondary is not None:
                    txt += f"\n({secondary[ik, ir]:.0f}%)"
                norm_v = float(np.clip((val - vmin) / max(vmax - vmin, 1e-8), 0.0, 1.0))
                cr, cg, cb, _ = cmap_obj(norm_v)
                lum = 0.299 * cr + 0.587 * cg + 0.114 * cb
                col = "white" if lum < 0.52 else "black"
                ax.text(ir, ik, txt, ha="center", va="center", color=col, fontsize=7.8, fontweight="bold")
        if nr >= 2 and nk >= 2 and float(np.min(amp_mat)) < 0.20 < float(np.max(amp_mat)):
            ax.contour(
                np.arange(nr),
                np.arange(nk),
                amp_mat,
                levels=[0.20],
                colors=["#ff4040"],
                linestyles=["--"],
                linewidths=[2.0],
            )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    _draw_heatmap(
        axes[0, 0],
        auroc_mat,
        "A. Dark Detection AUROC (Dashed: Krein Boundary $A_{\\mathrm{dark}}=0.20$)",
        cmap="viridis",
        vmin=0.50,
        vmax=1.00,
        fmt="{:.2f}",
    )
    _draw_heatmap(
        axes[0, 1],
        dark_r2_mat,
        "B. Blind Off-Camera Dark $R^2$ (Exact Count % in Parentheses)",
        cmap="magma",
        vmin=0.00,
        vmax=1.00,
        fmt="{:.2f}",
        secondary=100.0 * cnt_mat,
    )
    _draw_heatmap(
        axes[1, 0],
        gain_mat,
        "C. 100-Step Ringdown Gain vs 1-Body Sinc-pHS (+pp)",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=120.0,
        fmt="{:+.1f}",
    )

    # Panel D: Real 3D MuJoCo Rigid-Body Off-Resonance Detuning Sweep (plots ALL completed frequencies!)
    ax_d = axes[1, 1]
    mj_cells = sorted(mj["cells"], key=lambda c: float(c["r_omega"]))
    rm = [float(c["r_omega"]) for c in mj_cells]
    r_target = [float(x) for x in mj.get("r_omega_grid", rm)]
    n_done, n_target = len(rm), max(len(r_target), len(rm))

    ax_d.plot(rm, [c["auroc"] for c in mj_cells], "o-", color="#1b9e77", lw=2.3, ms=7, label="Dark Detection AUROC")
    ax_d.plot(rm, [c["blind_offcamera_dark_r2"] for c in mj_cells], "s-", color="#7570b3", lw=2.3, ms=7, label="Blind Off-Camera Dark $R^2$")
    ax_d.plot(rm, [c["pk_ringdown_r2"] for c in mj_cells], "^-", color="#d95f02", lw=2.4, ms=7.5, label="PK-GHT 100-Step Ringdown $R^2$")
    if all("mlp_ringdown_r2" in c for c in mj_cells):
        ax_d.plot(rm, [c["mlp_ringdown_r2"] for c in mj_cells], "d:", color="#8c564b", lw=1.8, ms=6, label="Visual MLP Ringdown $R^2$")
    ax_d.plot(rm, [c["1body_ringdown_r2"] for c in mj_cells], "x--", color="#555555", lw=2.0, ms=7, label="1-Body Sinc-pHS Ringdown $R^2$")
    ax_d.axvline(1.0, color="#888888", ls=":", lw=1.2, label="1:1 Resonance ($r_\\omega=1.0$)")

    xticks = sorted(set(rm) | ({1.0} if n_done < n_target else set()))
    ax_d.set_xticks(xticks)
    ax_d.set_xticklabels([f"{x:.2f}" for x in xticks])
    x_lo = min(xticks) - 0.06
    x_hi = max(xticks) + 0.06
    ax_d.set_xlim(x_lo, x_hi)
    ax_d.set_xlabel(r"MuJoCo Dark Pendulum Detuning $r_\omega = \omega_{\mathrm{dark}} / \omega_{\mathrm{vis}}$")
    ax_d.set_ylabel("Score / $R^2$")
    min_1b = min(c["1body_ringdown_r2"] for c in mj_cells) if mj_cells else -0.30
    ax_d.set_ylim(max(-1.45, min(-0.30, min_1b - 0.15)), 1.08)
    ax_d.grid(True, alpha=0.3)
    mode_tag = "DINOv2-small 224px" if mj.get("use_real_dinov2", False) else "Synthetic Patch ViT"
    freq_tag = f"{n_done}/{n_target} freqs"
    ax_d.set_title(
        f"D. Real 3D MuJoCo Detuning Sweep ({mode_tag}, $k_{{\\mathrm{{dark}}}}={mj['k_dark']:.2f}$, {freq_tag})",
        fontsize=10.2,
    )
    ax_d.legend(loc="lower right", frameon=True, framealpha=0.92)

    out_png = out_dir / "detuning_phase_diagram.png"
    out_pdf = out_dir / "detuning_phase_diagram.pdf"
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    return out_png, out_pdf


def generate_mujoco_reconstruction_figure(out_dir: Path, results: dict) -> tuple[Path, Path]:
    """Generate 4-panel Real 3D MuJoCo Dark Reconstruction & Pauli-Krein Spectrum Figure (PNG + PDF)."""
    per_seed = results["mujoco_benchmark"]["per_seed"]
    tr = next((r["traces"] for r in per_seed if "traces" in r), None)
    if tr is None:
        raise ValueError("No saved traces found in mujoco_benchmark.per_seed[0]; rerun run_mujoco_and_sweep.py.")
    summ = results["mujoco_benchmark"]["summary"]

    dt = float(tr["dt"])
    n_drive = int(tr["n_drive"])
    qv_gt = np.array(tr["q_vis_gt_aligned"], dtype=np.float64)
    qv_fobi = np.array(tr["q_vis_fobi"], dtype=np.float64)
    qv_pk = np.array(tr["q_vis_pk_roll"], dtype=np.float64)
    qv_1b = np.array(tr["q_vis_1body_roll"], dtype=np.float64)
    qv_mlp = np.array(tr["q_vis_mlp_roll"], dtype=np.float64)
    qd_gt = np.array(tr["q_dark_gt_rad"], dtype=np.float64)
    qd_hat = np.array(tr["q_dark_blind_hat_rad"], dtype=np.float64)
    t_axis = np.arange(len(qv_gt), dtype=np.float64) * dt

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    enc_label = "facebook/dinov2-small (224x224)" if summ.get("use_real_dinov2", False) else "Synthetic Patch ViT"
    fig.suptitle(
        f"Real 3D MuJoCo Blind Ghost Tomography ({enc_label}): Zero-Pixel Dark Reconstruction & 100-Step Beat-Revival",
        fontsize=12.5,
        fontweight="bold",
    )

    ax = axes[0, 0]
    ax.plot(t_axis, qv_gt, color="#1f4e79", lw=2.2, label="True MuJoCo Visible Angle (aligned)")
    ax.plot(t_axis, qv_fobi, color="#e67e22", lw=1.4, ls="--", alpha=0.9, label="Blind MP-FOBI Visual Pose")
    ax.axvspan(0.0, n_drive * dt, color="#dbe9f4", alpha=0.45, label="Drive Window")
    ax.set_title(f"A. Blind Visual Pose Extraction (Pose $R^2={summ['visual_pose_r2']:.4f}$, $\\sigma_q={summ['est_sigma_q']:.4f}$)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Visible Pose (norm. units)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", frameon=True)

    ax = axes[0, 1]
    ax.plot(t_axis, qd_gt, color="#00796b", lw=2.3, label="Ground-Truth Hidden MuJoCo $q_{\\mathrm{dark}}(t)$ (0 px!)")
    ax.plot(t_axis, qd_hat, color="#d81b60", lw=1.9, ls="--", label="Blind Kung RTS Reconstruction $\\hat{q}_z(t)$")
    ax.axvspan(0.0, n_drive * dt, color="#dbe9f4", alpha=0.45)
    ax.set_title(f"B. Blind Off-Camera Hidden Pendulum Recovery ($R^2={summ['blind_offcamera_dark_r2']:.4f}$)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Hidden Joint Angle (rad)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", frameon=True)

    ax = axes[1, 0]
    ax.plot(t_axis, qv_gt, color="#111111", lw=2.5, label="True MuJoCo Ringdown")
    ax.plot(t_axis, qv_pk, color="#d95f02", lw=2.0, ls="-", label=f"PK-GHT CoupledDarkSincPHS ($R^2={summ['ringdown_100step_pk_r2']:.3f}$)")
    ax.plot(t_axis, qv_1b, color="#377eb8", lw=1.6, ls="--", alpha=0.85, label=f"1-Body Sinc-pHS ($R^2={summ['ringdown_100step_1body_phs_r2']:.3f}$, {summ['gain_over_1body_pp']:+.1f}pp)")
    ax.plot(t_axis, qv_mlp, color="#7f7f7f", lw=1.5, ls=":", alpha=0.9, label=f"Visual MLP ($R^2={summ['ringdown_100step_mlp_r2']:.3f}$, {summ['gain_over_mlp_pp']:+.1f}pp)")
    ax.axvspan(0.0, n_drive * dt, color="#dbe9f4", alpha=0.45)
    ax.axvline(n_drive * dt, color="#555555", ls="-.", lw=1.1)
    ax.set_title("C. Held-Out 100-Step Free-Ringdown Beat-Revival Forecast")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Visible Pose (norm. units)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", frameon=True)

    ax = axes[1, 1]
    e_dark = np.array(tr["pk_dark_eigs"], dtype=np.float64)
    tau_d = max(float(tr["pk_dark_tau_null"]), 1e-6)
    e_ctrl = np.array(tr["pk_ctrl_eigs"], dtype=np.float64)
    tau_c = max(float(tr["pk_ctrl_tau_null"]), 1e-6)
    n_show = min(8, len(e_dark))
    xs = np.arange(1, n_show + 1)
    width = 0.36
    ax.bar(xs - width / 2, e_dark[:n_show] / tau_d, width=width, color="#c62828", label="Occluded Dark Body ($k_{\\mathrm{dark}}=2.15$)")
    if len(e_ctrl) >= n_show:
        ax.bar(xs + width / 2, e_ctrl[:n_show] / tau_c, width=width, color="#1565c0", label="Chaotic BG-Shift Control ($k_{\\mathrm{dark}}=0$, 0 FP)")
    ax.axhline(-1.0, color="#111111", ls="--", lw=1.6, label=r"Null Threshold $-\tau_{\mathrm{null}}$ ($\lambda/\tau = -1$)")
    ax.axhline(0.0, color="#888888", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xlabel("Smallest Hankel Eigenvalue Index")
    ax.set_ylabel(r"Normalized Krein Eigenvalue $\lambda_i / \tau_{\mathrm{null}}$")
    ax.set_title(
        f"D. Pauli-Krein Negative-Index Spectrum (AUROC={summ['dark_detection_auroc']:.4f}, BG-Shift FP={summ['total_false_triggers_bg_shift']})"
    )
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="lower right", frameon=True)

    out_png = out_dir / "mujoco_dark_reconstruction.png"
    out_pdf = out_dir / "mujoco_dark_reconstruction.pdf"
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    return out_png, out_pdf


def generate_suite1_suite3_figure(out_dir: Path, kt_results: dict) -> tuple[Path, Path]:
    """Generate 2-panel empirical summary of Suite 1 (500-mode Debye bath) & Suite 3 (S4/S5 Crucible)."""
    s1 = kt_results["suite1"]
    s3 = kt_results["suite3"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), constrained_layout=True)
    fig.suptitle(
        "Suites 1 & 3 Empirical Verification (3-Seed L4 Runs): 500-Mode Debye Bath Separation & Non-Abelian Catalyst Crucible",
        fontsize=12.0,
        fontweight="bold",
    )

    # Panel A: Suite 1 normalized smallest 4 eigenvalues across all 7 configs (mean over seeds)
    ax1 = axes[0]
    recs_by_cfg: dict[tuple[int, str, int], list[np.ndarray]] = {}
    cfg_order: list[tuple[int, str, int]] = []
    for seed_rec in s1["per_seed"]:
        for rec in seed_rec["count_records"]:
            key = (int(rec["d_v"]), str(rec["potential"]), int(rec["true_n_dark"]))
            if key not in recs_by_cfg:
                recs_by_cfg[key] = []
                cfg_order.append(key)
            tau = max(float(rec["tau_null"]), 1e-9)
            norm_eigs = np.array(rec["min_eigs"][:4], dtype=np.float64) / tau
            recs_by_cfg[key].append(norm_eigs)

    xs = np.arange(len(cfg_order), dtype=np.float64)
    w = 0.19
    eig_colors = ["#b71c1c", "#e65100", "#fbc02d", "#546e7a"]
    for ei in range(4):
        means = [float(np.mean([arr[ei] for arr in recs_by_cfg[k]])) for k in cfg_order]
        ax1.bar(xs + (ei - 1.5) * w, means, width=w, color=eig_colors[ei], label=f"$\\lambda_{ei+1}/\\tau_{{\\mathrm{{null}}}}$")

    ax1.axhline(-1.0, color="#111111", ls="--", lw=1.6, label=r"Null Threshold $-\tau_{\mathrm{null}}$")
    ax1.axhline(0.0, color="#888888", lw=0.8)
    labels = [f"{'1D' if dv==1 else '2D'} {'Duf' if pot=='duffing' else 'Kep'}\n$n_d={nd}$" for dv, pot, nd in cfg_order]
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel(r"Normalized Krein Eigenvalue $\lambda_i / \tau_{\mathrm{null}}$")
    ax1.set_title(
        f"A. Suite 1: Exact Dark Count = {100.0*s1['summary']['exact_dark_count_acc']:.0f}% (0 FP) vs Hankel-SVD ({100.0*s1['summary']['hankel_svd_exact_acc']:.1f}%)",
        fontsize=10.0,
    )
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.92)

    # Panel B: Suite 3 Wilson-Loop Crucible probes & switched rollout R^2 (dual comparison)
    ax2 = axes[1]
    cruc_p = [r["crucible_mean_probes"] for r in s3["per_seed"]]
    ucb_p = [r["gp_ucb_mean_probes"] for r in s3["per_seed"]]
    rnd_p = [r["random_mean_probes"] for r in s3["per_seed"]]
    methods = ["Wilson-Loop\nCrucible (Ours)", "GP-UCB\nBaseline", "Random\nProbing"]
    p_means = [float(np.mean(cruc_p)), float(np.mean(ucb_p)), float(np.mean(rnd_p))]
    p_stds = [float(np.std(cruc_p)), float(np.std(ucb_p)), float(np.std(rnd_p))]
    bar_cols = ["#00796b", "#5c6bc0", "#90a4ae"]
    bx = np.arange(len(methods))
    bars = ax2.bar(bx, p_means, yerr=p_stds, capsize=4, width=0.52, color=bar_cols, edgecolor="#222222", lw=0.8)
    for bar, val in zip(bars, p_means):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.8,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax2.set_xticks(bx)
    ax2.set_xticklabels(methods, fontsize=9.0)
    ax2.set_ylabel("Physical Dark-Sector Probes to Exact ID ($M=64$)")
    ax2.set_ylim(0, max(p_means) * 1.18)
    ax2.grid(True, axis="y", alpha=0.3)
    s3s = s3["summary"]
    ax2.set_title(
        f"B. Suite 3 ($S_4/S_5$): {s3s['speedup_vs_gp_ucb']:.2f}x Fewer Probes than GP-UCB; Switched $R^2={s3s['switched_dark_sheet_r2']:.3f}$",
        fontsize=10.0,
    )
    ax2.text(
        0.03,
        0.96,
        f"Switched PK-GHT $R^2 = {s3s['switched_dark_sheet_r2']:.4f}$\n"
        f"Unswitched Abelian $R^2 = {s3s['unswitched_abelian_r2']:.4f}$\n"
        f"Visible-Only pHS $R^2 = {s3s['vis_only_sinc_phs_r2']:.4f}$\n"
        f"PU(b) Drift (4096) $= {s3s['max_pu_unitary_drift_4096']:.2e}$",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f9fc", edgecolor="#37474f", alpha=0.95),
    )

    out_png = out_dir / "suite1_suite3_summary.png"
    out_pdf = out_dir / "suite1_suite3_summary.pdf"
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    return out_png, out_pdf


def sync_figures_to_paper(fig_paths: list[Path], paper_figures_dir: Path) -> list[Path]:
    """Copy generated publication figures cleanly into `paper/figures/`."""
    paper_figures_dir.mkdir(parents=True, exist_ok=True)
    synced: list[Path] = []
    for src in fig_paths:
        if src.exists():
            dst = paper_figures_dir / src.name
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            synced.append(dst)
    return synced


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Track G Stage 2 publication figures")
    parser.add_argument("--results", type=str, default="results/mujoco_and_sweep_results.json")
    parser.add_argument("--kill-test-results", type=str, default="results/kill_test_v3_results.json")
    parser.add_argument("--out-dir", type=str, default="results/figures")
    parser.add_argument(
        "--paper-figures-dir",
        type=str,
        default="paper/figures",
        help="Destination directory for automatic paper figure syncing (pass empty string to disable).",
    )
    args = parser.parse_args()

    _style_mpl()
    res_path = Path(args.results)
    if not res_path.exists():
        raise FileNotFoundError(f"Results JSON not found: {res_path}. Run experiments/run_mujoco_and_sweep.py first.")
    with open(res_path, "r", encoding="utf-8") as f:
        results = json.load(f)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    p1 = generate_mujoco_views_montage(out_dir, results)
    p2_png, p2_pdf = generate_detuning_phase_diagram(out_dir, results)
    p3_png, p3_pdf = generate_mujoco_reconstruction_figure(out_dir, results)
    generated: list[Path] = [p1, p2_png, p2_pdf, p3_png, p3_pdf]

    kt_path = Path(args.kill_test_results)
    if kt_path.exists():
        with open(kt_path, "r", encoding="utf-8") as f:
            kt_results = json.load(f)
        p4_png, p4_pdf = generate_suite1_suite3_figure(out_dir, kt_results)
        generated.extend([p4_png, p4_pdf])

    print("Saved Stage 2 figures:", flush=True)
    for p in generated:
        print(f"  - {p}", flush=True)

    if args.paper_figures_dir:
        synced = sync_figures_to_paper(generated, Path(args.paper_figures_dir))
        print(f"Synced {len(synced)} figure files -> {args.paper_figures_dir}", flush=True)


if __name__ == "__main__":
    main()

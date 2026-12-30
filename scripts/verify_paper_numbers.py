"""Programmatic Manuscript & Grounding Verification for Track G (Pauli-Krein Ghost Tomography).

Checks:
  1. LaTeX syntax invariants on `paper/main.tex`:
     - Balanced `{` / `}` braces (ignoring escaped braces and `%` comments).
     - Balanced `\\begin{...}` / `\\end{...}` environment nesting.
     - Every `\\ref{...}` and `\\eqref{...}` resolves to a `\\label{...}` in `paper/main.tex`.
  2. Bibliography integrity (`paper/main.tex` vs `paper/references.bib`):
     - Every cited key exists in `paper/references.bib` (zero missing keys).
     - Every BibTeX entry in `paper/references.bib` is cited (zero dead entries) and has
       non-empty `author`, `title`, and `year` fields.
  3. Figure integrity (`paper/main.tex` & `PAPER.md` vs `paper/figures/`):
     - Every `\\includegraphics{...}` in `paper/main.tex` exists in `paper/` and is non-empty.
     - Every Markdown image `![...](...)` in `PAPER.md` exists in the repo and is non-empty.
  4. Exact numerical grounding against `results/kill_test_v3_results.json`,
     `results/mujoco_and_sweep_results.json`, and
     `results/real_hardware_benchmark_results.json` (zero hallucinated or drifted numbers!).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "paper"
TEX_PATH = PAPER_DIR / "main.tex"
BIB_PATH = PAPER_DIR / "references.bib"
MD_PATH = REPO_ROOT / "PAPER.md"
KT_JSON = REPO_ROOT / "results" / "kill_test_v3_results.json"
ST2_JSON = REPO_ROOT / "results" / "mujoco_and_sweep_results.json"
HW_JSON = REPO_ROOT / "results" / "real_hardware_benchmark_results.json"


def _strip_tex_comments(tex: str) -> str:
    """Remove unescaped LaTeX `%` comments line by line."""
    lines = []
    for line in tex.splitlines():
        out = []
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "\\" and i + 1 < len(line):
                out.append(ch)
                out.append(line[i + 1])
                i += 2
                continue
            if ch == "%":
                break
            out.append(ch)
            i += 1
        lines.append("".join(out))
    return "\n".join(lines)


def check_latex_balance(tex_clean: str) -> None:
    """Verify balanced braces, balanced begin/end environments, and valid cross-references."""
    depth = 0
    i = 0
    n = len(tex_clean)
    while i < n:
        ch = tex_clean[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                raise AssertionError(f"Unmatched closing brace '}}' near char {i}")
        i += 1
    if depth != 0:
        raise AssertionError(f"Unclosed braces in paper/main.tex: net depth={depth}")

    env_stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", tex_clean):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            env_stack.append(env)
        else:
            if not env_stack or env_stack[-1] != env:
                top = env_stack[-1] if env_stack else "<empty>"
                raise AssertionError(f"Mismatched \\end{{{env}}} (expected \\end{{{top}}})")
            env_stack.pop()
    if env_stack:
        raise AssertionError(f"Unclosed LaTeX environments: {env_stack}")

    labels = set(re.findall(r"\\label\{([^}]+)\}", tex_clean))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex_clean))
    missing_refs = sorted(refs - labels)
    if missing_refs:
        raise AssertionError(f"Undefined \\ref/\\eqref targets in paper/main.tex: {missing_refs}")


def parse_bib_entries(bib_text: str) -> dict[str, dict[str, str]]:
    """Parse BibTeX entries with arbitrary nested braces and verify required author/title/year fields."""
    entries: dict[str, dict[str, str]] = {}
    pattern = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", re.MULTILINE)
    matches = list(pattern.finditer(bib_text))
    for idx, m in enumerate(matches):
        etype = m.group(1).lower()
        key = m.group(2).strip()
        if etype in {"comment", "preamble", "string"}:
            continue
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(bib_text)
        body = bib_text[start:end]
        if key in entries:
            raise AssertionError(f"Duplicate BibTeX key: {key}")
        fields: dict[str, str] = {}
        i = 0
        nb = len(body)
        while i < nb:
            fm = re.search(r"([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*", body[i:])
            if not fm:
                break
            fkey = fm.group(1).lower()
            pos = i + fm.end()
            if pos >= nb:
                break
            if body[pos] == "{":
                depth = 1
                j = pos + 1
                while j < nb and depth > 0:
                    if body[j] == "{":
                        depth += 1
                    elif body[j] == "}":
                        depth -= 1
                    j += 1
                fval = body[pos + 1 : j - 1].strip()
                i = j
            elif body[pos] == '"':
                j = pos + 1
                while j < nb and body[j] != '"':
                    j += 1
                fval = body[pos + 1 : j].strip()
                i = j + 1
            else:
                j = pos
                while j < nb and body[j] not in ",}\r\n":
                    j += 1
                fval = body[pos:j].strip()
                i = j
            fields[fkey] = fval
        for req in ("author", "title", "year"):
            if not fields.get(req):
                raise AssertionError(f"BibTeX entry '{key}' missing required field '{req}'")
        entries[key] = fields
    return entries


def check_citations(tex_clean: str, bib_text: str) -> tuple[int, int]:
    """Verify 100% citation match between paper/main.tex and paper/references.bib."""
    entries = parse_bib_entries(bib_text)
    cite_pat = re.compile(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}")
    cited: set[str] = set()
    for m in cite_pat.finditer(tex_clean):
        for k in m.group(1).split(","):
            ks = k.strip()
            if ks:
                cited.add(ks)

    bib_keys = set(entries.keys())
    missing = sorted(cited - bib_keys)
    unused = sorted(bib_keys - cited)
    if missing:
        raise AssertionError(f"Citations missing from paper/references.bib: {missing}")
    if unused:
        raise AssertionError(f"Uncited entries in paper/references.bib: {unused}")
    return len(cited), len(bib_keys)


def check_figures(tex_clean: str, md_text: str) -> tuple[int, int]:
    """Verify every figure referenced in main.tex and PAPER.md exists and is non-empty."""
    tex_figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_clean)
    if not tex_figs:
        raise AssertionError("No \\includegraphics found in paper/main.tex")
    for rel in tex_figs:
        p = PAPER_DIR / rel
        if not p.exists() or p.stat().st_size == 0:
            raise AssertionError(f"Missing or empty LaTeX figure: {p}")

    md_figs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md_text)
    if not md_figs:
        raise AssertionError("No Markdown figures found in PAPER.md")
    for rel in md_figs:
        p = REPO_ROOT / rel
        if not p.exists() or p.stat().st_size == 0:
            raise AssertionError(f"Missing or empty Markdown figure: {p}")
    return len(tex_figs), len(md_figs)


def _fmt_sci_tex(val: float) -> str:
    s = f"{val:.2e}"
    mant, exp = s.split("e")
    return f"{mant}\\times 10^{{{int(exp)}}}"


def _assert_present(text: str, needle: str, label: str, doc_name: str) -> None:
    if needle not in text:
        raise AssertionError(f"[{doc_name}] Missing grounded metric '{label}': expected token {needle!r}")


def check_numerical_grounding(
    tex_text: str, md_text: str, kt_json: Path, st2_json: Path, hw_json: Path
) -> int:
    """Verify exact numerical agreement between manuscript files and archived JSON logs."""
    with open(kt_json, "r", encoding="utf-8") as f:
        kt = json.load(f)
    with open(st2_json, "r", encoding="utf-8") as f:
        st2 = json.load(f)
    with open(hw_json, "r", encoding="utf-8") as f:
        hw = json.load(f)

    # Verify Stage 3 Real Physical Hardware Benchmark 12/12 PASS (zero synthetic!)
    assert hw.get("verdict") == "PASS", f"Stage 3 HW verdict is not PASS: {hw.get('verdict')}"
    assert hw.get("synthetic_smoke") is False, "Expected Stage 3 HW synthetic_smoke == False"
    assert hw.get("budget_exhausted") is False, "Expected Stage 3 HW budget_exhausted == False"
    hw_gates = hw.get("gates", {})
    assert len(hw_gates) == 12 and all(hw_gates.values()), (
        f"Expected 12/12 Stage 3 HW gates True, got {sum(bool(v) for v in hw_gates.values())}/{len(hw_gates)}"
    )
    hw_ds = hw["datasets"]
    for ds_name in ("silverbox", "ced", "f16", "emps"):
        assert ds_name in hw_ds, f"Missing dataset '{ds_name}' in real_hardware_benchmark_results.json"
        assert hw_ds[ds_name].get("is_synthetic") is False, f"Dataset '{ds_name}' is marked synthetic!"

    sb = hw_ds["silverbox"]
    ced = hw_ds["ced"]
    f16 = hw_ds["f16"]
    emps = hw_ds["emps"]

    s1 = kt["suite1"]["summary"]
    s2 = kt["suite2"]["summary"]
    s3 = kt["suite3"]["summary"]
    s3_rnd = float(np.mean([r["random_mean_probes"] for r in kt["suite3"]["per_seed"]]))

    occ = st2["occlusion_proof"]
    phys = st2["physics_proof"]
    mj = st2["mujoco_benchmark"]["summary"]
    mj_seeds = st2["mujoco_benchmark"]["per_seed"]
    ana_sum = st2["analytical_detuning_sweep"]["summary"]
    ana_cells = st2["analytical_detuning_sweep"]["cells"]
    mj_sw = st2["mujoco_detuning_sweep"]
    mj_sw_sum = mj_sw["summary"]

    # Verify full 5/5 Stage 2 completion cleanly (zero stale budget_stopped!)
    assert st2.get("verdict") == "PASS", f"Stage 2 verdict is not PASS: {st2.get('verdict')}"
    assert st2.get("budget_exhausted") is False, "Expected budget_exhausted == False after 5/5 merge"
    assert mj_sw_sum.get("budget_stopped") is False, "Expected mujoco_detuning_sweep budget_stopped == False"
    assert len(mj_sw["cells"]) == len(mj_sw["r_omega_grid"]) == 5, (
        f"Expected complete 5/5 MuJoCo detuning sweep, got {len(mj_sw['cells'])}/{len(mj_sw['r_omega_grid'])}"
    )
    mj_sw_mean_mlp_gain = float(np.mean([c["gain_over_mlp_pp"] for c in mj_sw["cells"]]))
    mj_sw_mean_mlp_r2 = float(np.mean([c["mlp_ringdown_r2"] for c in mj_sw["cells"]]))

    k215_cells = [c for c in ana_cells if abs(c["k_dark"] - 2.15) < 1e-6]
    k040_cells = [c for c in ana_cells if abs(c["k_dark"] - 0.40) < 1e-6]

    # Exact checks against paper/main.tex
    tex_checks: list[tuple[str, str]] = [
        # Suite 1
        ("S1 exact count acc", f"{100.0 * s1['exact_dark_count_acc']:.1f}\\%"),
        ("S1 Hankel-SVD acc", f"{100.0 * s1['hankel_svd_exact_acc']:.1f}\\%"),
        ("S1 sinc chain rule err", _fmt_sci_tex(s1["sinc_chain_rule_max_err"])),
        ("S1 blind 1D R2", f"{s1['blind_dark_1d_r2']:.4f}"),
        ("S1 blind 2D Kepler R2", f"{s1['blind_dark_2d_kepler_r2']:.4f}"),
        ("S1 Kung 2-dark 1-vis R2", f"{s1['kung_2dark_1vis_subspace_r2']:.4f}"),
        ("S1 ringdown 200 PK R2", f"{s1['ringdown_200step_pk_r2']:.4f}"),
        ("S1 ringdown 200 VisOnly R2", f"{abs(s1['ringdown_200step_visonly_phs_r2']):.4f}"),
        ("S1 ringdown 200 SINDy R2", f"{abs(s1['ringdown_200step_sindy_r2']):.4f}"),
        ("S1 gain over VisOnly", f"+{s1['gain_over_visonly_phs_pp']:.1f}"),
        ("S1 gain over SINDy", f"+{s1['gain_over_sindy_pp']:.1f}"),
        # Suite 2
        ("S2 visual pose R2", f"{s2['visual_pose_r2']:.4f}"),
        ("S2 est sigma_q", f"{s2['est_sigma_q']:.4f}"),
        ("S2 weak-form atten", f"{kt['suite2']['per_seed'][0]['weak_form_noise_attenuation']:.1f}"),
        ("S2 AUROC", f"{s2['dark_detection_auroc']:.4f}"),
        ("S2 blind offcam dark R2", f"{s2['blind_offcamera_dark_r2']:.4f}"),
        ("S2 ringdown 100 PK R2", f"{s2['ringdown_100step_pk_r2']:.4f}"),
        ("S2 ringdown 100 1B R2", f"{s2['ringdown_100step_1body_phs_r2']:.4f}"),
        ("S2 ringdown 100 MLP R2", f"{s2['ringdown_100step_mlp_r2']:.4f}"),
        ("S2 gain over 1B", f"+{s2['gain_over_1body_pp']:.1f}"),
        ("S2 gain over MLP", f"+{s2['gain_over_mlp_pp']:.1f}"),
        # Suite 3
        ("S3 crucible probes", f"{s3['crucible_mean_probes']:.2f}"),
        ("S3 GP-UCB probes", f"{s3['gp_ucb_mean_probes']:.2f}"),
        ("S3 random probes", f"{s3_rnd:.2f}"),
        ("S3 speedup vs GP-UCB", f"{s3['speedup_vs_gp_ucb']:.2f}"),
        ("S3 PU unitary drift", _fmt_sci_tex(s3["max_pu_unitary_drift_4096"])),
        ("S3 U(1) invariance err", _fmt_sci_tex(s3["max_u1_invariance_err"])),
        ("S3 VSM Cholesky err", _fmt_sci_tex(s3["max_vsm_cholesky_err"])),
        ("S3 switched R2", f"{s3['switched_dark_sheet_r2']:.4f}"),
        ("S3 unswitched R2", f"{abs(s3['unswitched_abelian_r2']):.4f}"),
        ("S3 vis-only R2", f"{s3['vis_only_sinc_phs_r2']:.4f}"),
        # Stage 2 Occlusion & Physics Proofs
        ("Stage 2 occlusion proof", f"{occ['max_abs_diff_move_dark']}/{occ['max_abs_diff_recolor_dark']}/{occ['max_abs_diff_resize_geom']}"),
        ("Stage 2 RK4 energy drift", _fmt_sci_tex(phys["undamped_rel_energy_drift"])),
        ("Stage 2 coupled dark swing", f"{phys['coupled_dark_max_swing_rad']:.4f}"),
        # Stage 2 Main MuJoCo Benchmark
        ("MuJoCo pose R2", f"{mj['visual_pose_r2']:.4f}"),
        ("MuJoCo est sigma_q", f"{mj['est_sigma_q']:.4f}"),
        ("MuJoCo AUROC", f"{mj['dark_detection_auroc']:.4f}"),
        ("MuJoCo mean dark score", f"{mj['mean_dark_score']:.3f}"),
        ("MuJoCo offcam dark R2", f"{mj['blind_offcamera_dark_r2']:.4f}"),
        ("MuJoCo ringdown 100 PK R2", f"{mj['ringdown_100step_pk_r2']:.4f}"),
        ("MuJoCo ringdown 100 1B R2", f"{abs(mj['ringdown_100step_1body_phs_r2']):.4f}"),
        ("MuJoCo ringdown 100 MLP R2", f"{mj['ringdown_100step_mlp_r2']:.4f}"),
        ("MuJoCo gain over 1B", f"+{mj['gain_over_1body_pp']:.1f}"),
        ("MuJoCo gain over MLP", f"+{mj['gain_over_mlp_pp']:.1f}"),
        # Stage 2 Per-Seed Appendix Table
        ("MuJoCo seed0 pose R2", f"{mj_seeds[0]['visual_pose_r2']:.4f}"),
        ("MuJoCo seed1 pose R2", f"{mj_seeds[1]['visual_pose_r2']:.4f}"),
        ("MuJoCo seed2 pose R2", f"{mj_seeds[2]['visual_pose_r2']:.4f}"),
        ("MuJoCo seed0 offcam R2", f"{mj_seeds[0]['blind_offcamera_dark_r2']:.4f}"),
        ("MuJoCo seed1 offcam R2", f"{mj_seeds[1]['blind_offcamera_dark_r2']:.4f}"),
        ("MuJoCo seed2 offcam R2", f"{mj_seeds[2]['blind_offcamera_dark_r2']:.4f}"),
        ("MuJoCo seed0 PK R2", f"{mj_seeds[0]['ringdown_100step_pk_r2']:.4f}"),
        ("MuJoCo seed1 PK R2", f"{mj_seeds[1]['ringdown_100step_pk_r2']:.4f}"),
        ("MuJoCo seed2 PK R2", f"{mj_seeds[2]['ringdown_100step_pk_r2']:.4f}"),
        # Analytical 36-cell Phase Diagram
        ("Analytical overall FP rate", f"{100.0 * ana_sum['overall_fp_rate']:.2f}\\%"),
        ("Analytical plateau exact count", f"{100.0 * ana_sum['strong_offres_plateau_exact_count_acc']:.1f}\\%"),
        ("Analytical plateau dark R2", f"{ana_sum['strong_offres_plateau_dark_r2']:.4f}"),
        ("Analytical plateau PK R2", f"{ana_sum['strong_offres_plateau_pk_r2']:.4f}"),
        ("Analytical plateau gain pp", f"+{ana_sum['strong_offres_plateau_gain_pp']:.1f}"),
        ("Analytical weak-far dark score", f"{ana_sum['weak_far_boundary_dark_score']:.3f}"),
        ("Analytical k=2.15 row dark R2", f"{float(np.mean([c['blind_offcamera_dark_r2'] for c in k215_cells])):.4f}"),
        ("Analytical k=2.15 row PK R2", f"{float(np.mean([c['pk_ringdown_r2'] for c in k215_cells])):.4f}"),
        ("Analytical k=2.15 row gain", f"+{float(np.mean([c['gain_over_1body_pp'] for c in k215_cells])):.1f}"),
        ("Analytical k=0.40 row AUROC", f"{float(np.mean([c['auroc'] for c in k040_cells])):.3f}"),
        ("Analytical k=0.40 row PK R2", f"{float(np.mean([c['pk_ringdown_r2'] for c in k040_cells])):.4f}"),
        # Complete 5/5 Real-DINOv2 MuJoCo Detuning Sweep
        ("MuJoCo sweep completion fraction", f"{len(mj_sw['cells'])}/{len(mj_sw['r_omega_grid'])}"),
        ("MuJoCo sweep mean pose R2", f"{mj_sw_sum['mean_visual_pose_r2']:.4f}"),
        ("MuJoCo sweep mean exact count", f"{100.0 * mj_sw_sum['mean_exact_count_acc']:.1f}\\%"),
        ("MuJoCo sweep mean dark R2", f"{mj_sw_sum['mean_blind_dark_r2']:.4f}"),
        ("MuJoCo sweep mean PK R2", f"{mj_sw_sum['mean_pk_ringdown_r2']:.4f}"),
        ("MuJoCo sweep mean 1B R2", f"{abs(mj_sw_sum['mean_1body_ringdown_r2']):.4f}"),
        ("MuJoCo sweep mean MLP R2", f"{mj_sw_mean_mlp_r2:.4f}"),
        ("MuJoCo sweep mean gain 1B pp", f"+{mj_sw_sum['mean_gain_over_1body_pp']:.1f}"),
        ("MuJoCo sweep mean gain MLP pp", f"+{mj_sw_mean_mlp_gain:.1f}"),
        ("MuJoCo sweep runtime", f"{mj_sw_sum['runtime_sec']:.1f}"),
        # Compute footprint
        ("Kill-test peak VRAM", f"{kt['peak_vram_gb']:.2f}"),
        ("Kill-test runtime", f"{kt['total_runtime_sec']:.1f}"),
        ("Stage 2 peak VRAM", f"{st2['peak_vram_gb']:.2f}"),
        ("Stage 2 runtime", f"{st2['total_runtime_sec']:.1f}"),
        # Stage 3 Real Physical Hardware Benchmark (PASS 12/12)
        ("HW total runtime", f"{hw['total_runtime_sec']:.1f}"),
        ("HW peak VRAM", f"{hw['peak_vram_gb']:.2f}"),
        ("HW Silverbox dark score", f"{sb['detection']['dark_score']:.3f}"),
        ("HW Silverbox multisine 1B mV", f"{sb['test_splits']['test_multisine']['sinc_phs_1body']['rmse_mv']:.3f}"),
        ("HW Silverbox multisine 1B R2", f"{sb['test_splits']['test_multisine']['sinc_phs_1body']['r2']:.5f}"),
        ("HW Silverbox multisine MLP mV", f"{sb['test_splits']['test_multisine']['mlp']['rmse_mv']:.3f}"),
        ("HW Silverbox multisine LSS mV", f"{sb['test_splits']['test_multisine']['linear_ss']['rmse_mv']:.3f}"),
        ("HW Silverbox arrow 1B mV", f"{sb['test_splits']['test_arrow_no_extrap']['sinc_phs_1body']['rmse_mv']:.3f}"),
        ("HW Silverbox arrow 1B R2", f"{sb['test_splits']['test_arrow_no_extrap']['sinc_phs_1body']['r2']:.5f}"),
        ("HW Silverbox arrow MLP mV", f"{sb['test_splits']['test_arrow_no_extrap']['mlp']['rmse_mv']:.3f}"),
        ("HW Silverbox arrow LSS mV", f"{sb['test_splits']['test_arrow_no_extrap']['linear_ss']['rmse_mv']:.3f}"),
        ("HW CED dark score", f"{ced['detection']['dark_score']:.3f}"),
        ("HW CED dark freq Hz", f"{ced['detection']['discovered_dark_freqs_hz'][0]:.2f}"),
        ("HW CED low-amp PK RMSE", f"{ced['test_splits']['test_low_amp']['pk_ght']['rmse']:.4f}"),
        ("HW CED high-amp PK RMSE", f"{ced['test_splits']['test_high_amp']['pk_ght']['rmse']:.4f}"),
        ("HW CED mean PK RMSE", f"{ced['summary']['pk_ght']['mean_rmse']:.4f}"),
        ("HW CED mean PK R2", f"{ced['summary']['pk_ght']['mean_r2']:.4f}"),
        ("HW CED mean 1B RMSE", f"{ced['summary']['sinc_phs_1body']['mean_rmse']:.4f}"),
        ("HW CED mean 1B R2", f"{ced['summary']['sinc_phs_1body']['mean_r2']:.4f}"),
        ("HW CED mean MLP RMSE", f"{ced['summary']['mlp']['mean_rmse']:.4f}"),
        ("HW CED mean MLP R2", f"{ced['summary']['mlp']['mean_r2']:.4f}"),
        ("HW CED mean LSS RMSE", f"{ced['summary']['linear_ss']['mean_rmse']:.4f}"),
        ("HW CED mean LSS R2", f"{abs(ced['summary']['linear_ss']['mean_r2']):.4f}"),
        ("HW F16 dark score", f"{f16['detection']['dark_score']:.2f}"),
        ("HW F16 freq 0 Hz", f"{f16['detection']['discovered_dark_freqs_hz'][0]:.2f}"),
        ("HW F16 freq 1 Hz", f"{f16['detection']['discovered_dark_freqs_hz'][1]:.2f}"),
        ("HW F16 freq 2 Hz", f"{f16['detection']['discovered_dark_freqs_hz'][2]:.2f}"),
        ("HW F16 freq 3 Hz", f"{f16['detection']['discovered_dark_freqs_hz'][3]:.2f}"),
        ("HW F16 a2 pure-force R2", f"{f16['blind_wingtip_reconstruction']['acceleration_a2']['blind_dark_only_pure_force_r2']:.4f}"),
        ("HW F16 a2 RTS R2", f"{f16['blind_wingtip_reconstruction']['acceleration_a2']['blind_dark_only_rts_r2']:.4f}"),
        ("HW F16 a2 dark+vis R2", f"{f16['blind_wingtip_reconstruction']['acceleration_a2']['dark_plus_vis_r2']:.4f}"),
        ("HW F16 a2 vis-only R2", f"{f16['blind_wingtip_reconstruction']['acceleration_a2']['vis_only_r2']:.4f}"),
        ("HW F16 a2 gain pp", f"+{f16['blind_wingtip_reconstruction']['acceleration_a2']['gain_over_vis_only_pp']:.1f}"),
        ("HW F16 v2 pure-force R2", f"{f16['blind_wingtip_reconstruction']['velocity_v2']['blind_dark_only_pure_force_r2']:.4f}"),
        ("HW F16 v2 RTS R2", f"{f16['blind_wingtip_reconstruction']['velocity_v2']['blind_dark_only_rts_r2']:.4f}"),
        ("HW F16 v2 dark+vis R2", f"{f16['blind_wingtip_reconstruction']['velocity_v2']['dark_plus_vis_r2']:.4f}"),
        ("HW F16 v2 vis-only R2", f"{f16['blind_wingtip_reconstruction']['velocity_v2']['vis_only_r2']:.4f}"),
        ("HW F16 v2 gain pp", f"+{f16['blind_wingtip_reconstruction']['velocity_v2']['gain_over_vis_only_pp']:.1f}"),
        ("HW F16 v2 rel defl R2", f"{f16['blind_wingtip_reconstruction']['velocity_v2']['rel_deflection_r2']:.4f}"),
        ("HW F16 wing PK R2", f"{f16['wing_forecast']['pk_ght']['r2']:.4f}"),
        ("HW F16 wing PK RMSE", f"{f16['wing_forecast']['pk_ght']['rmse']:.4f}"),
        ("HW F16 wing 1B R2", f"{f16['wing_forecast']['sinc_phs_1body']['r2']:.4f}"),
        ("HW F16 wing LSS R2", f"{f16['wing_forecast']['linear_ss']['r2']:.4f}"),
        ("HW F16 wing MLP R2", f"{abs(f16['wing_forecast']['mlp']['r2']):.4f}"),
        ("HW EMPS smooth dark score", f"{emps['detection_smooth_pk']['dark_score']:.2f}"),
        ("HW EMPS stribeck dark score", f"{emps['detection_stribeck_ablation']['dark_score']:.2f}"),
        ("HW EMPS score reduction factor", f"{emps['detection_stribeck_ablation']['score_reduction_factor']:.2f}"),
        ("HW EMPS smooth PK mm", f"{emps['test_rollout']['pk_ght_smooth']['rmse_mm']:.2f}"),
        ("HW EMPS smooth 1B mm", f"{emps['test_rollout']['sinc_phs_1body']['rmse_mm']:.2f}"),
        ("HW EMPS stribeck 1B mm", f"{emps['test_rollout']['sinc_phs_1body_plus_stribeck']['rmse_mm']:.2f}"),
        ("HW EMPS stribeck 1B R2", f"{emps['test_rollout']['sinc_phs_1body_plus_stribeck']['r2']:.4f}"),
        ("HW EMPS LSS mm", f"{emps['test_rollout']['linear_ss']['rmse_mm']:.2f}"),
        ("HW EMPS MLP mm", f"{emps['test_rollout']['mlp']['rmse_mm']:.2f}"),
        ("HW EMPS MLP R2", f"{emps['test_rollout']['mlp']['r2']:.4f}"),
    ]

    for c in mj_sw["cells"]:
        rw = c["r_omega"]
        tex_checks.extend([
            (f"MuJoCo sweep r={rw:.2f} pose R2", f"{c['visual_pose_r2']:.4f}"),
            (f"MuJoCo sweep r={rw:.2f} exact count", f"{100.0 * c['exact_count_acc']:.1f}\\%"),
            (f"MuJoCo sweep r={rw:.2f} dark R2", f"{c['blind_offcamera_dark_r2']:.4f}"),
            (f"MuJoCo sweep r={rw:.2f} PK R2", f"{c['pk_ringdown_r2']:.4f}"),
            (f"MuJoCo sweep r={rw:.2f} gain 1B", f"+{c['gain_over_1body_pp']:.1f}"),
            (f"MuJoCo sweep r={rw:.2f} gain MLP", f"+{c['gain_over_mlp_pp']:.1f}"),
        ])

    for label, needle in tex_checks:
        _assert_present(tex_text, needle, label, "paper/main.tex")

    # Core checks against PAPER.md mirror
    md_checks: list[tuple[str, str]] = [
        ("S1 ringdown 200 PK R2", f"{s1['ringdown_200step_pk_r2']:.4f}"),
        ("S1 Hankel-SVD acc", f"{100.0 * s1['hankel_svd_exact_acc']:.1f}%"),
        ("S2 pose R2", f"{s2['visual_pose_r2']:.4f}"),
        ("S2 offcam dark R2", f"{s2['blind_offcamera_dark_r2']:.4f}"),
        ("S2 ringdown 100 PK R2", f"{s2['ringdown_100step_pk_r2']:.4f}"),
        ("S3 crucible probes", f"{s3['crucible_mean_probes']:.2f}"),
        ("S3 speedup vs GP-UCB", f"{s3['speedup_vs_gp_ucb']:.2f}"),
        ("S3 switched R2", f"{s3['switched_dark_sheet_r2']:.4f}"),
        ("MuJoCo pose R2", f"{mj['visual_pose_r2']:.4f}"),
        ("MuJoCo offcam dark R2", f"{mj['blind_offcamera_dark_r2']:.4f}"),
        ("MuJoCo ringdown 100 PK R2", f"{mj['ringdown_100step_pk_r2']:.4f}"),
        ("MuJoCo gain over 1B", f"+{mj['gain_over_1body_pp']:.1f}"),
        ("Analytical plateau dark R2", f"{ana_sum['strong_offres_plateau_dark_r2']:.4f}"),
        ("Analytical plateau gain pp", f"+{ana_sum['strong_offres_plateau_gain_pp']:.1f}"),
        ("MuJoCo sweep completion fraction", f"{len(mj_sw['cells'])}/{len(mj_sw['r_omega_grid'])}"),
        ("MuJoCo sweep mean pose R2", f"{mj_sw_sum['mean_visual_pose_r2']:.4f}"),
        ("MuJoCo sweep mean exact count", f"{100.0 * mj_sw_sum['mean_exact_count_acc']:.1f}%"),
        ("MuJoCo sweep mean dark R2", f"{mj_sw_sum['mean_blind_dark_r2']:.4f}"),
        ("MuJoCo sweep mean PK R2", f"{mj_sw_sum['mean_pk_ringdown_r2']:.4f}"),
        ("MuJoCo sweep mean gain 1B pp", f"+{mj_sw_sum['mean_gain_over_1body_pp']:.1f}"),
        ("MuJoCo sweep mean gain MLP pp", f"+{mj_sw_mean_mlp_gain:.1f}"),
        ("Stage 2 peak VRAM", f"{st2['peak_vram_gb']:.2f}"),
        ("Stage 2 runtime", f"{st2['total_runtime_sec']:.1f}"),
        # Stage 3 Real Physical Hardware Benchmark (PASS 12/12)
        ("HW total runtime", f"{hw['total_runtime_sec']:.1f}"),
        ("HW peak VRAM", f"{hw['peak_vram_gb']:.2f}"),
        ("HW Silverbox multisine 1B mV", f"{sb['test_splits']['test_multisine']['sinc_phs_1body']['rmse_mv']:.3f}"),
        ("HW Silverbox multisine MLP mV", f"{sb['test_splits']['test_multisine']['mlp']['rmse_mv']:.3f}"),
        ("HW Silverbox arrow 1B mV", f"{sb['test_splits']['test_arrow_no_extrap']['sinc_phs_1body']['rmse_mv']:.3f}"),
        ("HW CED mean PK RMSE", f"{ced['summary']['pk_ght']['mean_rmse']:.4f}"),
        ("HW CED mean PK R2", f"{ced['summary']['pk_ght']['mean_r2']:.4f}"),
        ("HW CED mean MLP RMSE", f"{ced['summary']['mlp']['mean_rmse']:.4f}"),
        ("HW CED mean 1B RMSE", f"{ced['summary']['sinc_phs_1body']['mean_rmse']:.4f}"),
        ("HW F16 a2 pure-force R2", f"{f16['blind_wingtip_reconstruction']['acceleration_a2']['blind_dark_only_pure_force_r2']:.4f}"),
        ("HW F16 v2 pure-force R2", f"{f16['blind_wingtip_reconstruction']['velocity_v2']['blind_dark_only_pure_force_r2']:.4f}"),
        ("HW F16 v2 dark+vis R2", f"{f16['blind_wingtip_reconstruction']['velocity_v2']['dark_plus_vis_r2']:.4f}"),
        ("HW F16 v2 vis-only R2", f"{f16['blind_wingtip_reconstruction']['velocity_v2']['vis_only_r2']:.4f}"),
        ("HW F16 v2 gain pp", f"+{f16['blind_wingtip_reconstruction']['velocity_v2']['gain_over_vis_only_pp']:.1f}"),
        ("HW F16 wing PK R2", f"{f16['wing_forecast']['pk_ght']['r2']:.4f}"),
        ("HW EMPS smooth PK mm", f"{emps['test_rollout']['pk_ght_smooth']['rmse_mm']:.2f}"),
        ("HW EMPS stribeck 1B mm", f"{emps['test_rollout']['sinc_phs_1body_plus_stribeck']['rmse_mm']:.2f}"),
        ("HW EMPS MLP mm", f"{emps['test_rollout']['mlp']['rmse_mm']:.2f}"),
        ("HW EMPS score reduction factor", f"{emps['detection_stribeck_ablation']['score_reduction_factor']:.2f}"),
    ]
    for c in mj_sw["cells"]:
        rw = c["r_omega"]
        md_checks.extend([
            (f"MuJoCo sweep r={rw:.2f} pose R2", f"{c['visual_pose_r2']:.4f}"),
            (f"MuJoCo sweep r={rw:.2f} exact count", f"{100.0 * c['exact_count_acc']:.1f}%"),
            (f"MuJoCo sweep r={rw:.2f} dark R2", f"{c['blind_offcamera_dark_r2']:.4f}"),
            (f"MuJoCo sweep r={rw:.2f} PK R2", f"{c['pk_ringdown_r2']:.4f}"),
            (f"MuJoCo sweep r={rw:.2f} gain 1B", f"+{c['gain_over_1body_pp']:.1f}"),
            (f"MuJoCo sweep r={rw:.2f} gain MLP", f"+{c['gain_over_mlp_pp']:.1f}"),
        ])
    for label, needle in md_checks:
        _assert_present(md_text, needle, label, "PAPER.md")

    return len(tex_checks) + len(md_checks)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Verify Track G manuscript syntax, citations, figures, and JSON grounding.")
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="Directory containing kill_test_v3_results.json and mujoco_and_sweep_results.json (default: <repo>/results).",
    )
    args = parser.parse_args(argv)
    res_dir = Path(args.results_dir) if args.results_dir else (REPO_ROOT / "results")
    kt_json = res_dir / "kill_test_v3_results.json"
    st2_json = res_dir / "mujoco_and_sweep_results.json"
    hw_json = res_dir / "real_hardware_benchmark_results.json"

    for req_path in (TEX_PATH, BIB_PATH, MD_PATH, kt_json, st2_json, hw_json):
        if not req_path.exists():
            raise FileNotFoundError(f"Required file missing: {req_path}")

    tex_text = TEX_PATH.read_text(encoding="utf-8")
    bib_text = BIB_PATH.read_text(encoding="utf-8")
    md_text = MD_PATH.read_text(encoding="utf-8")
    tex_clean = _strip_tex_comments(tex_text)

    check_latex_balance(tex_clean)
    n_cited, n_bib = check_citations(tex_clean, bib_text)
    n_tex_figs, n_md_figs = check_figures(tex_clean, md_text)
    n_num = check_numerical_grounding(tex_text, md_text, kt_json, st2_json, hw_json)

    print(
        f"[PASS] verify_paper_numbers.py: LaTeX braces/envs/refs balanced | "
        f"citations={n_cited}/{n_bib} verified in references.bib (0 missing, 0 unused) | "
        f"figures={n_tex_figs} LaTeX + {n_md_figs} Markdown all present | "
        f"numerical grounding={n_num}/{n_num} exact JSON matches!",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[FAIL] verify_paper_numbers.py: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)

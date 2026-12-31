"""Automated Verification Suite for Paper 2 (Passive FDT & Non-Smooth Contact Mechanics).

Checks:
  1. AST zero-clamp / zero-clip audit across ALL new/modified Paper-2 Python files.
  2. Pure ASCII encoding of paper2/main.tex, paper2/references.bib, and PAPER2.md.
  3. Zero internal codenames across paper2/main.tex, paper2/references.bib, and PAPER2.md.
  4. LaTeX structural integrity (balanced braces, environments, refs/labels, resizebox tables,
     required author/ORCID/date/Companion Paper-1 Zenodo DOI, Marulho preamble).
  5. 100% BibTeX citation consistency (0 missing citations, 0 unused BibTeX entries).
  6. Strict GitHub MathJax audit on PAPER2.md (0 forbidden macros, 0 risky inline math).
  7. Presence and non-emptiness of all 4 publication figures (both PDF and PNG).
  8. >= 150 exact live numerical assertions verifying results/paper2_passive_and_contact_results.json
     and exact grounding inside BOTH paper2/main.tex and PAPER2.md.

Strict safety invariant: ZERO `.clamp()` or `.clip()` calls in this script itself!
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]

PAPER2_PY_FILES = (
    "pauli_ghost/passive_fdt.py",
    "pauli_ghost/nonsmooth_contact.py",
    "pauli_ghost/__init__.py",
    "experiments/run_paper2_benchmarks.py",
    "tests/test_paper2_passive_contact.py",
    "scripts/generate_paper2_figures.py",
    "scripts/verify_paper2_numbers.py",
)

EXPECTED_FIGURES = (
    "fig1_passive_fdt_overview",
    "fig2_pose_only_and_psd_separation",
    "fig3_emps_live_hardware",
    "fig4_stick_slip_dark_separation",
)

FORBIDDEN_CODENAMES = (
    "push-g-paper2",
    "verify-s5",
    "paper-e2",
    "Track G",
    "track_g",
    "swarm",
    "Colab",
    "Phase 1",
    "Phase 2",
    "coordinator",
)

BAD_MD_MACROS = re.compile(
    r"\\(operatorname|coloneqq|textsc|DeclareMathOperator|newcommand|def|bm|boldsymbol|llbracket|rrbracket)\b"
)
INLINE_MD_MATH = re.compile(r"(?<!\$)\$(?!\$)(?!`)([^\$\n]+?)(?<!`)(?<!\$)\$(?!\$)")


class Verifier:
    def __init__(self) -> None:
        self.passed = 0
        self.failed: list[str] = []

    def check(self, cond: bool, desc: str) -> None:
        if cond:
            self.passed += 1
        else:
            self.failed.append(desc)

    def check_close(self, a: float, b: float, tol: float, desc: str) -> None:
        ok = abs(float(a) - float(b)) <= float(tol)
        self.check(ok, f"{desc} (got {a}, expected {b} +/- {tol})")


def _audit_ast_zero_clamp_clip(v: Verifier) -> None:
    for rel in PAPER2_PY_FILES:
        p = REPO_ROOT / rel
        v.check(p.exists(), f"Python module exists: {rel}")
        if not p.exists():
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        hits: list[tuple[int, str]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                if name in ("clamp", "clamp_", "clip"):
                    hits.append((int(node.lineno), str(name)))
        v.check(len(hits) == 0, f"AST 0 .clamp()/.clip() in {rel} (found {hits})")


def _audit_ascii_and_codenames(v: Verifier, files: dict[str, str]) -> None:
    for label, txt in files.items():
        non_ascii = [(i + 1, ch, ord(ch)) for i, line in enumerate(txt.splitlines()) for ch in line if ord(ch) > 127]
        v.check(len(non_ascii) == 0, f"Pure ASCII in {label} (non-ASCII samples: {non_ascii[:5]})")
        low = txt.lower()
        for code in FORBIDDEN_CODENAMES:
            v.check(code.lower() not in low, f"Zero internal codename '{code}' in {label}")


def _audit_latex_structure(v: Verifier, tex: str, bib: str) -> tuple[int, int]:
    # Strip comments (unescaped %)
    clean_lines = [re.sub(r"(?<!\\)%.*", "", ln) for ln in tex.splitlines()]
    clean = "\n".join(clean_lines)

    # Balanced braces outside verbatim/escaped \{ \}
    brace_bal = 0
    min_bal = 0
    i = 0
    n = len(clean)
    while i < n:
        ch = clean[i]
        if ch == "\\" and i + 1 < n and clean[i + 1] in ("{", "}"):
            i += 2
            continue
        if ch == "{":
            brace_bal += 1
        elif ch == "}":
            brace_bal -= 1
            if brace_bal < min_bal:
                min_bal = brace_bal
        i += 1
    v.check(brace_bal == 0 and min_bal >= 0, f"Balanced LaTeX braces (final={brace_bal}, min={min_bal})")

    # Balanced \begin{env} / \end{env}
    stack: list[str] = []
    env_ok = True
    for m in re.finditer(r"\\(begin|end)\{([a-zA-Z0-9*]+)\}", clean):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            if not stack or stack[-1] != env:
                env_ok = False
                break
            stack.pop()
    v.check(env_ok and len(stack) == 0, f"Balanced LaTeX environments (unclosed={stack})")

    # No stray single Markdown backticks in LaTeX (allow standard LaTeX opening double quotes ``)
    v.check(re.search(r"(?<!`)`(?!`)", clean) is None, "Zero stray single Markdown backticks in paper2/main.tex")

    # Every \ref / \eqref resolves to an existing \label
    labels = set(re.findall(r"\\label\{([^}]+)\}", clean))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", clean))
    missing_refs = sorted(refs - labels)
    v.check(len(missing_refs) == 0, f"All LaTeX refs resolve to labels (missing={missing_refs})")
    v.check(len(labels) >= 12, f"Sufficient LaTeX labels defined ({len(labels)})")

    # All wide tables wrapped in \resizebox{\linewidth}{!}
    tables = re.findall(r"\\begin\{table\}.*?\\end\{table\}", clean, flags=re.S)
    v.check(len(tables) == 4, f"Expected 4 tables in paper2/main.tex (found {len(tables)})")
    for idx, tb in enumerate(tables, 1):
        v.check(r"\resizebox{\linewidth}{!}" in tb, f"Table {idx} wrapped in \\resizebox{{\\linewidth}}{{!}}")

    # Required Marulho / Zenodo metadata & preamble checks
    for token in (
        r"\pdfoutput=1",
        r"\documentclass[11pt]{article}",
        r"\usepackage{lmodern}",
        r"\usepackage{microtype}",
        r"\usepackage{placeins}",
        r"\emergencystretch=1.5em",
        "Thiago Maceno Rocha Goulart",
        "0009-0003-1050-2012",
        "December 2026",
        "goulart2026pauli",
        r"\fbox{\parbox",
    ):
        v.check(token in tex, f"Required LaTeX preamble/metadata token present: {token}")

    # BibTeX 100% match (0 missing, 0 unused)
    bib_keys = set(re.findall(r"@\w+\{\s*([^,\s]+)\s*,", bib))
    cited_keys: set[str] = set()
    for m in re.finditer(r"\\cite[a-zA-Z*]*?(?:\[[^\]]*\])*\{([^}]+)\}", clean):
        for k in m.group(1).split(","):
            kk = k.strip()
            if kk:
                cited_keys.add(kk)
    missing_bib = sorted(cited_keys - bib_keys)
    unused_bib = sorted(bib_keys - cited_keys)
    v.check(len(bib_keys) >= 30, f"Rich web-verified bibliography ({len(bib_keys)} entries)")
    v.check(len(missing_bib) == 0, f"0 missing BibTeX keys (missing={missing_bib})")
    v.check(len(unused_bib) == 0, f"0 unused BibTeX keys (unused={unused_bib})")
    v.check("10.5281/zenodo.25806018" in bib, "Companion Paper 1 live Zenodo DOI in paper2/references.bib")

    # Every \includegraphics target exists
    inc_figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean)
    v.check(len(inc_figs) == 4, f"Expected 4 included figures in paper2/main.tex (found {len(inc_figs)})")
    for rel_f in inc_figs:
        fp = REPO_ROOT / "paper2" / rel_f
        v.check(fp.exists() and fp.stat().st_size > 1000, f"LaTeX figure exists & non-empty: paper2/{rel_f}")

    return len(cited_keys), len(bib_keys)


def _audit_md_mathjax(v: Verifier, md: str) -> None:
    in_code = False
    bad_macros: list[tuple[int, str]] = []
    risky_inline: list[tuple[int, str]] = []
    for lineno, line in enumerate(md.splitlines(), 1):
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        for m in BAD_MD_MACROS.finditer(line):
            bad_macros.append((lineno, m.group(0)))
        no_code = re.sub(r"`[^`]*`", "", line)
        for m in INLINE_MD_MATH.finditer(no_code):
            expr = m.group(1)
            if expr.count("_") >= 2 or expr.count("*") >= 2 or r"\_" in expr or r"\{" in expr:
                risky_inline.append((lineno, expr[:80]))
    v.check(len(bad_macros) == 0, f"0 forbidden MathJax macros in PAPER2.md (found {bad_macros[:5]})")
    v.check(len(risky_inline) == 0, f"0 risky inline math spans in PAPER2.md (found {risky_inline[:5]})")


def _audit_figures(v: Verifier, tex: str, md: str) -> None:
    fig_dir = REPO_ROOT / "paper2" / "figures"
    for stem in EXPECTED_FIGURES:
        p_pdf = fig_dir / f"{stem}.pdf"
        p_png = fig_dir / f"{stem}.png"
        v.check(p_pdf.exists() and p_pdf.stat().st_size > 10_000, f"PDF figure exists & non-empty: {stem}.pdf")
        v.check(p_png.exists() and p_png.stat().st_size > 50_000, f"PNG figure exists & non-empty: {stem}.png")
        v.check(f"figures/{stem}.pdf" in tex, f"paper2/main.tex embeds figures/{stem}.pdf")
        v.check(f"paper2/figures/{stem}.png" in md, f"PAPER2.md embeds paper2/figures/{stem}.png")


def _audit_live_json_and_grounding(v: Verifier, data: dict, tex: str, md: str) -> None:
    # Top-level verdict & all 18 gates
    v.check(data["verdict"] == "PASS", "JSON top-level verdict == PASS")
    v.check(data["mode"] == "full", "JSON mode == full")
    v.check(data["seeds"] == [0, 1, 2], "JSON 3 seeds == [0, 1, 2]")
    v.check(data["ast_zero_clamp_clip_audit"]["total_hits"] == 0, "JSON AST total_hits == 0")
    v.check(data["ast_zero_clamp_clip_audit"]["zero_clamp_clip_pass"] is True, "JSON AST pass == True")
    gates = data["gates"]
    v.check(len(gates) == 18, f"Expected 18 benchmark gates (got {len(gates)})")
    for gk, gv in gates.items():
        v.check(gv is True, f"Gate PASS: {gk}")

    # Breakthrough 1: Passive FDT
    b1 = data["breakthrough1_passive_fdt"]
    s1 = b1["summary"]
    th = b1["thermal_bath_records"]
    ou = b1["colored_ambient_negative_controls"]
    tmd = b1["tmd_merged_peak_records"]
    pose = b1["pose_only_noisy_records"]

    v.check(len(th) == 12, "B1A: 12 thermal bath records (3 seeds x 4 nd)")
    v.check(len(ou) == 9, "B1B: 9 colored OU negative controls (3 seeds x 3 rates)")
    v.check(len(pose) == 9, "B1C: 9 pose-only noisy records (3 seeds x 3 nd)")
    v.check(len(tmd) == 3, "B1D: 3 damped merged-peak TMD records")

    # Verify EVERY thermal record exact count & bounds
    for r in th:
        tag = f"B1A s{r['seed']} nd={r['n_dark_true']}"
        v.check(r["exact_count"] is True and r["n_dark_hat"] == r["n_dark_true"], f"{tag} exact count")
        if r["n_dark_true"] == 0:
            v.check(r["dark_score"] < 1.0, f"{tag} dark_score < 1.0")
            v.check(r["hankel_svd_rank"] >= 1, f"{tag} unsigned SVD fooled (rank >= 1)")
        else:
            v.check(r["dark_score"] > 5.0, f"{tag} strong dark_score > 5.0")
            v.check(r["freq_rel_err_pct"] < 2.0, f"{tag} freq error < 2%")
            v.check(r["blind_dark_r2"] > 0.84, f"{tag} blind R^2 > 0.84")

    # Verify EVERY colored OU negative control
    for r in ou:
        tag = f"B1B OU s{r['seed']} rate={r['colored_rate']}"
        v.check(r["false_positive"] is False and r["n_dark_hat"] == 0, f"{tag} 0 FP")
        v.check(r["dark_score"] < 1.0, f"{tag} dark_score < 1.0")
        v.check(r["hankel_svd_rank"] >= 1, f"{tag} unsigned SVD rank >= 1")

    # Verify EVERY pose-only record
    for r in pose:
        tag = f"B1C pose s{r['seed']} nd={r['n_dark_true']}"
        v.check(r["exact_count"] is True and r["n_dark_hat"] == r["n_dark_true"], f"{tag} exact count")
        v.check_close(r["obs_noise_q_est"], 0.04, 0.001, f"{tag} zero-oracle sigma_q_est ~ 0.04")
        if r["n_dark_true"] == 0:
            v.check(r["dark_score"] < 1.0, f"{tag} 0 FP score < 1.0")
        else:
            v.check(r["blind_dark_r2"] > 0.89, f"{tag} pose-only blind R^2 > 0.89")

    # Verify EVERY TMD record
    for r in tmd:
        tag = f"B1D TMD s{r['seed']}"
        v.check(r["detected"] is True and r["n_dark_hat"] == 1, f"{tag} PK-GHT detects TMD")
        v.check(r["dark_score"] > 2.0, f"{tag} TMD dark_score > 2.0")
        v.check(r["psd_peak_score"] == 0.0, f"{tag} Welch PSD blind (0.0)")

    # Cross-check summary aggregates directly against raw records
    v.check_close(s1["exact_count_acc"], 1.0, 1e-12, "B1 summary exact_count_acc == 1.0")
    v.check(s1["n_exact_count"] == 12 and s1["n_total_thermal"] == 12, "B1 12/12 exact count")
    v.check(s1["false_positives_dark0_thermal"] == 0, "B1 0 thermal FP")
    v.check(s1["false_positives_colored_ou"] == 0, "B1 0 colored OU FP")
    v.check_close(s1["auroc_passive_pk_ght"], 1.0, 1e-12, "B1 AUROC PK == 1.0")
    v.check_close(s1["auroc_psd_peak_baseline"], 0.875, 1e-12, "B1 AUROC PSD == 0.875")
    v.check_close(s1["auroc_unsigned_hankel_svd"], 37.0 / 72.0, 1e-9, "B1 AUROC SVD == 0.513888...")
    v.check_close(s1["mean_freq_rel_err_pct"], 0.740620413, 1e-6, "B1 mean_freq_rel_err_pct")
    v.check_close(s1["mean_blind_dark_r2"], 0.927078902, 1e-6, "B1 mean_blind_dark_r2")
    v.check_close(s1["mean_blind_dark_r2_nd1"], 0.948699434, 1e-6, "B1 mean_blind_dark_r2_nd1")
    v.check_close(s1["pose_only_mean_sigma_q_est"], 0.0400851935, 1e-7, "B1 pose_only_mean_sigma_q_est")
    v.check_close(s1["pose_only_mean_blind_r2"], 0.930663924, 1e-6, "B1 pose_only_mean_blind_r2")

    # Check per-nd averages quoted in tables
    nd2_r2 = sum(r["blind_dark_r2"] for r in th if r["n_dark_true"] == 2) / 3.0
    nd3_r2 = sum(r["blind_dark_r2"] for r in th if r["n_dark_true"] == 3) / 3.0
    pose_ferr = sum(r["freq_rel_err_pct"] for r in pose if r["freq_rel_err_pct"] is not None) / 6.0
    v.check_close(nd2_r2, 0.938071966, 1e-6, "B1A nd=2 mean R^2 == 0.9381")
    v.check_close(nd3_r2, 0.894465306, 1e-6, "B1A nd=3 mean R^2 == 0.8945")
    v.check_close(pose_ferr, 0.7182053, 1e-5, "B1C pose mean freq error == 0.72%")

    # Breakthrough 2A: Live EMPS Hardware
    b2a = data["breakthrough2a_live_emps_hardware"]
    det = b2a["detection_comparison"]
    roll = b2a["test_rollout"]
    diag = b2a["paper2_diagnostics"]

    v.check(b2a["is_synthetic"] is False, "B2A EMPS is_synthetic == False (100% live hardware)")
    v.check(b2a["n_train"] == 1243 and b2a["n_test_eval"] == 1223, "B2A EMPS n_train=1243, n_test_eval=1223")
    v.check(det["paper1_smooth_pk"]["n_dark_hat"] == 4, "B2A P1 smooth n_dark_hat == 4")
    v.check(det["paper1_single_stribeck"]["n_dark_hat"] == 3, "B2A P1 single Stribeck n_dark_hat == 3")
    p2_det = det["paper2_nonsmooth_operator_i"]
    v.check(p2_det["selected_regime"] == "nonsmooth_friction_only", "B2A P2 regime == nonsmooth_friction_only")
    v.check(p2_det["n_dark_hat"] == 0, "B2A P2 n_dark_hat == 0")
    v.check(p2_det["raw_pk_friction_n_dark"] == 1, "B2A P2 raw_pk_friction_n_dark == 1 (transparently logged)")
    v.check_close(p2_det["krein_energy_drop_factor"], 27.600886, 1e-4, "B2A Krein drop factor == 27.60x")
    v.check_close(p2_det["min_eig_drop_factor"], 13.753630, 1e-4, "B2A min-eig drop factor == 13.75x")
    v.check_close(p2_det["weak_form_r2_nomem"], 0.9996785, 1e-5, "B2A wf_r2_nomem == 0.99968")
    v.check_close(p2_det["delta_r2_mem"], 5.09503e-5, 1e-7, "B2A delta_r2_mem == 5.10e-5")

    v.check_close(roll["paper2_passive_contact_phs"]["rmse_mm"], 5.288658, 1e-4, "B2A P2 RMSE == 5.289 mm")
    v.check_close(roll["paper2_passive_contact_phs"]["nrmse_pct"], 6.448464, 1e-4, "B2A P2 NRMSE == 6.45%")
    v.check_close(roll["paper2_passive_contact_phs"]["r2"], 0.9958417, 1e-5, "B2A P2 R^2 == 0.99584")
    v.check_close(roll["paper1_sinc_phs_single_stribeck"]["rmse_mm"], 8.591793, 1e-4, "B2A P1 Stribeck == 8.592 mm")
    v.check_close(roll["mlp_1200ep"]["rmse_mm"], 9.906970, 1e-4, "B2A MLP 1200ep == 9.907 mm")
    v.check_close(roll["paper1_pk_ght_smooth"]["rmse_mm"], 17.081434, 1e-4, "B2A P1 smooth == 17.081 mm")
    v.check_close(diag["train_rmse_mm"], 2.016684, 1e-4, "B2A P2 train_rmse == 2.017 mm")
    v.check(diag["opt_nfev"] == 29, "B2A P2 opt_nfev == 29")
    v.check(diag["strictly_passive"] is True and diag["min_dissipation_power"] == 0.0, "B2A P2 strictly passive (0.0)")

    # Breakthrough 2B: Moreau-Jean Stick-Slip + Hidden Dark Bodies
    b2b = data["breakthrough2b_stick_slip_plus_dark"]
    s2b = b2b["summary"]
    ss_recs = b2b["records"]
    v.check(len(ss_recs) == 9, "B2B: 9 stick-slip records (3 seeds x 3 nd)")
    v.check_close(s2b["smooth_fp_rate_dark0"], 1.0, 1e-12, "B2B Smooth FP == 100%")
    v.check_close(s2b["smooth_exact_count_acc"], 1.0 / 9.0, 1e-9, "B2B Smooth exact == 1/9 (11.1%)")
    v.check_close(s2b["nonsmooth_fp_rate_dark0"], 0.0, 1e-12, "B2B NonSmooth FP == 0%")
    v.check_close(s2b["nonsmooth_exact_count_acc"], 1.0, 1e-12, "B2B NonSmooth exact == 9/9 (100%)")
    v.check_close(s2b["mean_krein_drop_dark0"], 192.578159, 1e-4, "B2B mean Krein drop == 192.6x")
    v.check_close(s2b["mean_freq_rel_err_pct"], 1.970399, 1e-4, "B2B mean freq err == 1.97%")
    v.check_close(s2b["mean_blind_dark_r2"], 0.9865394, 1e-5, "B2B mean blind R^2 == 0.9865")
    v.check_close(s2b["min_blind_dark_r2"], 0.9708173, 1e-5, "B2B min blind R^2 == 0.9708")

    for r in ss_recs:
        tag = f"B2B s{r['seed']} nd={r['n_dark_true']}"
        v.check(r["nonsmooth_exact_count"] is True and r["nonsmooth_n_dark_hat"] == r["n_dark_true"], f"{tag} NS exact count")
        v.check(0.10 <= r["stick_fraction"] <= 0.16, f"{tag} realistic stick fraction 10-16%")
        if r["n_dark_true"] == 0:
            v.check(r["smooth_n_dark_hat"] >= 1, f"{tag} Smooth FP confirmed")
            v.check(r["nonsmooth_raw_n_dark_hat"] == 0, f"{tag} NonSmooth raw_n_dark == 0")
            v.check(r["krein_min_eig_drop_factor"] > 100.0, f"{tag} Krein drop > 100x")
        else:
            v.check(r["blind_dark_r2"] >= 0.97, f"{tag} blind R^2 >= 0.97")

    # Verify exact manuscript grounding in BOTH paper2/main.tex AND PAPER2.md!
    grounded_tokens = (
        "12/12",
        "0.74",
        "0.9271",
        "0.9487",
        "0.9381",
        "0.8945",
        "0/9",
        "0.0401",
        "0.040085",
        "0.9307",
        "1.0000",
        "0.8750",
        "0.5139",
        "27.60",
        "13.75",
        "0.99968",
        "5.10",
        "5.289",
        "6.45",
        "0.99584",
        "8.592",
        "9.907",
        "17.081",
        "2.017",
        "38.4",
        "46.6",
        "192.6",
        "1.97",
        "0.9865",
        "0.9708",
        "0.9966",
        "0.9765",
        "11.1",
        "0009-0003-1050-2012",
    )
    for tok in grounded_tokens:
        v.check(tok in tex, f"Grounded metric '{tok}' present in paper2/main.tex")
        v.check(tok in md, f"Grounded metric '{tok}' present in PAPER2.md")


def main() -> int:
    v = Verifier()

    tex_path = REPO_ROOT / "paper2" / "main.tex"
    bib_path = REPO_ROOT / "paper2" / "references.bib"
    md_path = REPO_ROOT / "PAPER2.md"
    json_path = REPO_ROOT / "results" / "paper2_passive_and_contact_results.json"

    for p in (tex_path, bib_path, md_path, json_path):
        v.check(p.exists(), f"Required artifact exists: {p.relative_to(REPO_ROOT)}")

    tex = tex_path.read_text(encoding="utf-8")
    bib = bib_path.read_text(encoding="utf-8")
    md = md_path.read_text(encoding="utf-8")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    _audit_ast_zero_clamp_clip(v)
    _audit_ascii_and_codenames(v, {"paper2/main.tex": tex, "paper2/references.bib": bib, "PAPER2.md": md})
    n_cited, n_bib = _audit_latex_structure(v, tex, bib)
    _audit_md_mathjax(v, md)
    _audit_figures(v, tex, md)
    _audit_live_json_and_grounding(v, data, tex, md)

    total = v.passed + len(v.failed)
    print(f"Paper-2 Verification Summary: {v.passed}/{total} assertions PASS (BibTeX: {n_cited}/{n_bib} exact match)")
    if v.failed:
        print("FAILURES:")
        for msg in v.failed:
            print(f"  - {msg}")
        return 1
    if total < 150:
        print(f"ERROR: Expected >= 150 assertions, only ran {total}!")
        return 1
    print("ALL PAPER-2 GATES PASSED (100% PASS, 0 AST clamp/clip, 0 MathJax issues, 0 BibTeX mismatches)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Unit & mathematical invariant tests for Paper-2 Breakthroughs:
  1. Passive Unforced Ghost Discovery (`PassiveFDTGhostTomography`, ZERO known force u(t)!)
  2. Built-In Non-Smooth Friction & Stick-Slip Operator I (`NonSmoothFrictionOperatorI` & `PassiveContactPHS`)

Strictly CPU-only, offline-safe, zero warnings, zero `.clamp()` / `.clip()` calls anywhere!
"""
from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path
import sys
import unittest.mock as mock

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pauli_ghost.nonsmooth_contact import (
    NonSmoothFrictionBasis,
    NonSmoothFrictionOperatorI,
    PassiveContactPHS,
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
from pauli_ghost.real_hardware import make_causal_u_lags


NEW_PAPER2_MODULES = (
    "pauli_ghost/passive_fdt.py",
    "pauli_ghost/nonsmooth_contact.py",
    "experiments/run_paper2_benchmarks.py",
    "tests/test_paper2_passive_contact.py",
)


def test_ast_zero_clamp_clip_all_new_modules() -> None:
    """(1) AST-verify ZERO `.clamp()`, `.clamp_()`, or `.clip()` calls across ALL new Paper-2 modules."""
    for rel in NEW_PAPER2_MODULES:
        path = REPO_ROOT / rel
        assert path.exists(), f"Missing expected Paper-2 module: {rel}"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        hits: list[tuple[int, str]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                if name in ("clamp", "clamp_", "clip"):
                    hits.append((int(node.lineno), str(name)))
        assert len(hits) == 0, f"Forbidden clamp/clip calls found in {rel}: {hits}"


def test_passive_fdt_zero_force_leakage_invariant() -> None:
    """(2) Architectural guarantee: PassiveFDTGhostTomography accepts ZERO force u(t) / xi(t) inputs."""
    forbidden = {"u", "U", "force", "xi", "U_in", "u_train", "u_test"}
    for meth_name in ("__init__", "fit", "fit_from_positions", "reconstruct_dark"):
        sig = inspect.signature(getattr(PassiveFDTGhostTomography, meth_name))
        overlap = set(sig.parameters.keys()) & forbidden
        assert not overlap, f"Force parameter leaked into PassiveFDTGhostTomography.{meth_name}: {overlap}"

    env = PassiveThermalBathEnv(n_dark=0, n_bath=40)
    sim = env.simulate(n_blocks=4, n_steps=40, burn_in=10, seed=0)
    assert not (set(sim.keys()) & forbidden), f"PassiveThermalBathEnv exposed force keys: {set(sim.keys()) & forbidden}"


def test_passive_fdt_thermal_bath_colored_control_and_blind_reconstruction() -> None:
    """(3) Passive FDT: 0 FP at n_dark=0 (thermal + colored OU), exact n_dark=1 & blind R^2 >= 0.88."""
    op = PassiveFDTGhostTomography(L=42, pad=18, c_alpha=2.0, lag_start=2, reg_d2=0.025)

    # Negative control A: 200-mode passive thermal Debye bath (n_dark = 0)
    sim0 = PassiveThermalBathEnv(n_dark=0, n_bath=200).simulate(n_blocks=48, n_steps=1400, burn_in=300, seed=11)
    fit0 = op.fit(sim0["Q"], sim0["V"], sim0["dt"])
    assert fit0.pk.n_dark_hat == 0, f"False positive on thermal bath n_dark=0: score={fit0.pk.dark_score:.2f}"
    assert fit0.Gamma_v[0, 0] >= -1e-12, f"Non-passive Gamma_v={fit0.Gamma_v[0, 0]}"

    # Negative control B: 200-mode thermal bath + colored Ornstein-Uhlenbeck ambient noise (n_dark = 0)
    sim_col = PassiveThermalBathEnv(n_dark=0, n_bath=200, colored_amp=0.9, colored_rate=1.5).simulate(
        n_blocks=48, n_steps=1400, burn_in=300, seed=19
    )
    fit_col = op.fit(sim_col["Q"], sim_col["V"], sim_col["dt"])
    assert fit_col.pk.n_dark_hat == 0, f"False positive on colored OU noise: score={fit_col.pk.dark_score:.2f}"

    # Positive test: n_dark = 1 hidden conservative dark body behind 200-mode thermal bath, ZERO u(t)!
    sim1 = PassiveThermalBathEnv(n_dark=1, n_bath=200).simulate(n_blocks=48, n_steps=1400, burn_in=300, seed=23)
    fit1 = op.fit(sim1["Q"], sim1["V"], sim1["dt"])
    assert fit1.pk.n_dark_hat == 1, f"Failed to detect n_dark=1 passively: hat={fit1.pk.n_dark_hat}, score={fit1.pk.dark_score:.2f}"
    om_true = float(sim1["true_Omega"][0])
    om_est = float(fit1.kung.dark_modes[0].Omega)
    rel_err = abs(om_est - om_true) / om_true
    assert rel_err < 0.04, f"Passive frequency error too large: est={om_est:.3f} vs true={om_true:.3f}"

    qz_hat, _ = op.reconstruct_dark(sim1["Q"][:6, :450], fit1, V=sim1["V"][:6, :450])
    qz_true = 0.5 * (sim1["Q_dark"][:6, :449, :] + sim1["Q_dark"][:6, 1:450, :])
    r2_blind = subspace_r2(qz_true[:, 40:-40, :], qz_hat[:, 40:-40, :])
    assert r2_blind >= 0.88, f"Passive blind dark reconstruction R^2={r2_blind:.4f} < 0.88"

    # Baseline AUROC helper sanity check
    auroc = compute_auroc([0, 0, 1], [fit0.pk.dark_score, fit_col.pk.dark_score, fit1.pk.dark_score])
    assert abs(auroc - 1.0) < 1e-12
    assert unsigned_hankel_svd_score(fit0.pk) >= 0.0
    assert psd_peak_baseline_score(sim1["V"], sim1["dt"]) >= 0.0


def test_passive_fdt_pose_only_noisy_weak_form() -> None:
    """(4) Pose-only weak-form Passive FDT under sigma_q = 0.04 noise (ZERO velocity sensor, ZERO u(t)!)."""
    op = PassiveFDTGhostTomography(L=42, pad=18, c_alpha=2.0, lag_start=2, weak_window=6, reg_d2=0.025)

    sim0 = PassiveThermalBathEnv(n_dark=0, n_bath=200, obs_noise_q=0.04).simulate(
        n_blocks=56, n_steps=1400, burn_in=300, seed=31
    )
    fit0 = op.fit_from_positions(sim0["Q"], sim0["dt"])
    assert fit0.mode == "pose_weak_form"
    assert abs(fit0.est_obs_noise_q - 0.04) < 0.005, f"Lag-0 noise estimator inaccurate: {fit0.est_obs_noise_q:.4f}"
    assert fit0.pk.n_dark_hat == 0, f"Pose-only false positive at n_dark=0: score={fit0.pk.dark_score:.2f}"

    sim1 = PassiveThermalBathEnv(n_dark=1, n_bath=200, obs_noise_q=0.04).simulate(
        n_blocks=56, n_steps=1400, burn_in=300, seed=37
    )
    fit1 = op.fit_from_positions(sim1["Q"], sim1["dt"])
    assert fit1.pk.n_dark_hat == 1, f"Pose-only failed to detect n_dark=1: hat={fit1.pk.n_dark_hat}"
    qz_hat, _ = op.reconstruct_dark(sim1["Q"][:6, :450], fit1, V=None)
    r2_pose = subspace_r2(sim1["Q_dark"][:6, 40:410, :], qz_hat[:, 40:410, :])
    assert r2_pose >= 0.85, f"Pose-only blind dark RTS R^2={r2_pose:.4f} < 0.85"


def test_nonsmooth_friction_basis_strict_passivity() -> None:
    """(5) Every basis function in NonSmoothFrictionBasis satisfies v * phi_j(v) >= 0 identically."""
    v = np.linspace(-4.0, 4.0, 801)
    for directional in (False, True):
        basis = NonSmoothFrictionBasis(v_scales=(0.005, 0.03, 0.12, 0.40), directional=directional, include_breakaway=True)
        feats = basis.evaluate_basis(v)
        assert len(feats) == len(basis.feature_names())
        for fn, fv in zip(basis.feature_names(), feats):
            min_pow = float(np.min(v * fv))
            assert min_pow >= -1e-15, f"Basis {fn} violated passivity: min(v*phi)={min_pow:.3e}"
        coeffs = np.linspace(0.1, 1.0, len(feats))
        f_tot = basis.eval_force(v, coeffs)
        assert float(np.min(v * f_tot)) >= -1e-15


def test_passive_contact_phs_stability_and_passivity_no_clamp() -> None:
    """(6) Structural Lyapunov passivity and bounded ringdown of PassiveContactPHS with ZERO .clamp()."""
    mdl = PassiveContactPHS(dt=0.1, n_dark=1, n_sub=2, n_u_lags=2)
    mdl.params = mdl.build_init_params(kv=1.5, gv_pos=0.25, gv_neg=0.35, fc_pos1=0.12, fc_neg1=0.10, fst_pos=0.05, fst_neg=0.04)

    v_grid = np.linspace(-3.0, 3.0, 601)
    f_curve = mdl.eval_friction_curve(v_grid)
    assert float(np.min(v_grid * f_curve)) >= -1e-12, "PassiveContactPHS violated global passivity!"

    u = np.zeros(240, dtype=np.float64)
    u[:30] = 2.0 * np.sin(0.5 * np.arange(30))
    Q, Qz = mdl.rollout(make_causal_u_lags(u, 2)[None, :, :], np.array([0.5]), np.array([-0.4]))
    assert np.all(np.isfinite(Q)) and np.all(np.isfinite(Qz))
    assert float(np.max(np.abs(Q[0, 180:]))) < float(np.max(np.abs(Q[0, 30:100])))


def test_stick_slip_dark_separation_and_reconstruction() -> None:
    """(7) Moreau-Jean Stick-Slip + 100-mode Bath: Smooth FP at nd=0 vs NonSmooth 0 FP + exact nd=1 & R^2>=0.90."""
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

    # n_dark = 0: heavy discontinuous stick-slip + 100-mode bath
    env0 = StickSlipDarkEnv(n_dark=0, n_bath=100)
    s0_1 = env0.simulate(n_episodes=112, n_steps=78, amp=2.8, seed=101)
    s0_2 = env0.simulate(n_episodes=112, n_steps=78, amp=2.8, seed=102)
    assert s0_1["stick_fraction"] > 0.05, f"Expected genuine stiction arrest, got {s0_1['stick_fraction']:.3f}"
    res0 = op.fit_episodes(s0_1["Q"], s0_1["P"], s0_1["U"], s0_2["Q"], s0_2["P"], s0_2["U"], dt=s0_1["dt"])

    # Active-set QP must keep every friction weight >= 0!
    assert np.all(res0.theta_local_friction[2:] >= -1e-10), "Active-set QP violated nonnegative passive friction!"
    assert res0.pk_smooth.n_dark_hat >= 1, f"Expected smooth PK-GHT FP on heavy stick-slip, got {res0.pk_smooth.n_dark_hat}"
    assert res0.n_dark_hat == 0 and res0.regime == "nonsmooth_friction_only", (
        f"NonSmooth Operator I failed at nd=0: nd={res0.n_dark_hat}, regime={res0.regime}, sc={res0.pk_friction.dark_score:.2f}"
    )
    assert res0.min_eig_drop_factor >= 10.0, f"Expected >10x Krein drop, got {res0.min_eig_drop_factor:.1f}x"

    # n_dark = 1: hidden conservative dark body coexisting with heavy stick-slip + 100-mode bath
    env1 = StickSlipDarkEnv(n_dark=1, n_bath=100)
    s1_1 = env1.simulate(n_episodes=112, n_steps=78, amp=2.8, seed=201)
    s1_2 = env1.simulate(n_episodes=112, n_steps=78, amp=2.8, seed=202)
    res1 = op.fit_episodes(s1_1["Q"], s1_1["P"], s1_1["U"], s1_2["Q"], s1_2["P"], s1_2["U"], dt=s1_1["dt"])
    assert res1.n_dark_hat == 1 and res1.regime == "nonsmooth_friction_plus_dark"

    sr = env1.simulate(n_episodes=8, n_steps=120, amp=3.0, seed=301)
    qz_hat, _ = reconstruct_dark_stick_slip(sr["Q"], sr["P"], sr["U"], res1)
    qz_mid = 0.5 * (sr["Q_dark"][:, :-1, :] + sr["Q_dark"][:, 1:, :])
    r2_ss = subspace_r2(qz_mid, qz_hat)
    assert r2_ss >= 0.90, f"Stick-slip + dark blind reconstruction R^2={r2_ss:.4f} < 0.90"


def test_emps_live_zero_synthetic_guard_and_continuous_operator() -> None:
    """(8) Live EMPS runner rejects synthetic data, and continuous Analytic-C^4 Operator I clears dry friction."""
    with mock.patch("pauli_ghost.nonsmooth_contact.load_emps_data", return_value={"is_synthetic": True}):
        raised = False
        try:
            run_live_emps_contact_benchmark()
        except RuntimeError:
            raised = True
        assert raised, "run_live_emps_contact_benchmark failed to reject synthetic data!"

    # Offline continuous dry-friction trajectory verifying fit_continuous regime selection
    dt = 0.1
    N = 900
    rg = np.random.default_rng(7)
    freqs = np.linspace(0.45, 3.2, 8)
    phases = rg.uniform(0.0, 2.0 * np.pi, size=len(freqs))
    amps = np.linspace(0.55, 0.15, len(freqs))

    def _ref(ts: float) -> tuple[float, float]:
        qr = float(sum(a * np.sin(f * ts + p) for a, f, p in zip(amps, freqs, phases)))
        vr = float(sum(a * f * np.cos(f * ts + p) for a, f, p in zip(amps, freqs, phases)))
        return qr, vr

    q = np.zeros(N, dtype=np.float64)
    v = np.zeros(N, dtype=np.float64)
    u = np.zeros(N, dtype=np.float64)
    qc, vc = _ref(0.0)
    h = dt / 4.0
    for k in range(N):
        q[k], v[k] = qc, vc
        qr0, vr0 = _ref(k * dt)
        u[k] = 18.0 * (qr0 - qc) + 4.5 * (vr0 - vc)
        for s in range(4):
            ts = k * dt + s * h
            qr_s, vr_s = _ref(ts)
            uk = 18.0 * (qr_s - qc) + 4.5 * (vr_s - vc)
            a1 = uk - (0.35 if vc >= 0 else 0.48) * vc - (0.65 if vc >= 0 else 0.50) * np.tanh(vc / 0.015)
            vm = vc + 0.5 * h * a1
            qr_m, vr_m = _ref(ts + 0.5 * h)
            um = 18.0 * (qr_m - (qc + 0.5 * h * vc)) + 4.5 * (vr_m - vm)
            a2 = um - (0.35 if vm >= 0 else 0.48) * vm - (0.65 if vm >= 0 else 0.50) * np.tanh(vm / 0.015)
            qc = qc + h * vm
            vc = vc + h * a2

    half = N // 2
    op_c = NonSmoothFrictionOperatorI(L=20, window=10, c_alpha=2.5, reg_d2=2.5, directional=True, include_breakaway=False)
    res_c = op_c.fit_continuous([(q[:half], u[:half])], [(q[half:], u[half:])], dt=dt)
    assert res_c.has_nonsmooth_friction
    assert res_c.pk_smooth.n_dark_hat >= 1
    assert res_c.n_dark_hat == 0 and res_c.regime == "nonsmooth_friction_only"
    assert res_c.min_eig_drop_factor > 5.0

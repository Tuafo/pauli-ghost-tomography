"""Pauli-Krein Algorithmic Ghost Tomography (PK-GHT).

Core operators (Operators I-III + Audit Upgrades W13a, W13b, W14):
- volterra_resolvent: Exact sinc-Volterra Noether-defect resolvent & Doubly-Integrated
  Weak-Form sinc-Volterra Balance (W13a, zero finite-difference derivatives on noisy poses).
- pauli_krein: FTC-Quotiented Pauli-Widder-Krein Hankel inertia, Kung-Pencil bath purification,
  Kung-Realized Multi-Mode Symplectic Observer (W13b for n_dark > d_v & visual smoothing),
  and coupled dark+visible SincSymplecticPHS rollout.
- physics_envs: Multi-physics Duffing/Kepler visible ports + 500-mode Debye thermal bath +
  invisible nonlinear dark particles.
- visual_dark_matter: Zero-pixel off-camera dark-matter video discovery with signed bipolar
  MP-FOBI pose extraction on unpooled DINOv2-small [256, 384] patches + Weak-Form Volterra.
- catalyst_crucible: Hidden non-Abelian S4/S5 catalyst-switch coupled dark oscillators
  discovered via Wilson-Loop Duhem-Quine crucibles, projective Pade [3/3] PU(b) holonomy,
  and O(L) p-adic VSM sheet switching (W14).
"""
from .volterra_resolvent import (
    SincRFFPotential,
    StrongFormVolterraFit,
    WeakFormVolterraFit,
    build_weak_test_window,
    fit_sinc_volterra,
    fit_weak_form_volterra,
)
from .pauli_krein import (
    PauliKreinResult,
    KungDecomposition,
    KungSymplecticObserver,
    CoupledDarkSincPHS,
    VisibleOnlySincPHS,
    VisibleOnlySINDy,
    pauli_krein_hankel,
    kung_pencil_decompose,
    reconstruct_dark_algebraic,
    r2_score,
    subspace_r2,
)
from .physics_envs import (
    MultiPhysicsDarkEnv,
    simulate_multiphysics_episodes,
)
from .visual_dark_matter import (
    DinoV2SmallPatchExtractor,
    SyntheticPatchExtractor,
    MPFOBIVisualPoseExtractor,
    VisualDarkMatterEnv,
    VisualMLPWorldModel,
    run_visual_dark_matter_trial,
)
from .catalyst_crucible import (
    Pade33Holonomy,
    PadicVSM,
    CatalystDarkOscillatorEnv,
    WilsonLoopCrucible,
    run_catalyst_crucible_trial,
)
from .detuning_sweep import (
    ANALYTICAL_K_DARK_GRID,
    ANALYTICAL_R_OMEGA_GRID,
    MUJOCO_R_OMEGA_GRID,
    evaluate_analytical_detuning_cell,
    run_analytical_detuning_sweep,
    run_mujoco_detuning_sweep,
)
from .real_hardware import (
    HardwareMLPBaseline,
    PassiveCoupledPHS,
    SlidingWeakFormFit,
    build_analytic_c4_window,
    fit_sliding_weak_form_volterra,
    load_ced_data,
    load_emps_data,
    load_f16_gvt_data,
    load_silverbox_data,
    run_ced_benchmark,
    run_emps_benchmark,
    run_f16_benchmark,
    run_silverbox_benchmark,
)
from .passive_fdt import (
    PassiveFDTFit,
    PassiveFDTGhostTomography,
    PassiveThermalBathEnv,
    compute_auroc,
    psd_peak_baseline_score,
    unsigned_hankel_svd_score,
)
from .nonsmooth_contact import (
    NonSmoothContactResult,
    NonSmoothFrictionBasis,
    NonSmoothFrictionOperatorI,
    PassiveContactPHS,
    StickSlipDarkEnv,
    reconstruct_dark_stick_slip,
    rts_contact_smoother,
    run_live_emps_contact_benchmark,
)

try:
    from .mujoco_occluded import (
        MuJoCoOccludedConfig,
        MuJoCoOccludedEnv,
        build_occluded_mjcf,
        ensure_mujoco_gl,
        run_mujoco_occluded_trial,
    )
    _HAS_MUJOCO = True
except ImportError:  # pragma: no cover - allows CPU smoke without optional mujoco extra
    _HAS_MUJOCO = False

__all__ = [
    "SincRFFPotential",
    "StrongFormVolterraFit",
    "WeakFormVolterraFit",
    "build_weak_test_window",
    "fit_sinc_volterra",
    "fit_weak_form_volterra",
    "PauliKreinResult",
    "KungDecomposition",
    "KungSymplecticObserver",
    "CoupledDarkSincPHS",
    "VisibleOnlySincPHS",
    "VisibleOnlySINDy",
    "pauli_krein_hankel",
    "kung_pencil_decompose",
    "reconstruct_dark_algebraic",
    "r2_score",
    "subspace_r2",
    "MultiPhysicsDarkEnv",
    "simulate_multiphysics_episodes",
    "DinoV2SmallPatchExtractor",
    "SyntheticPatchExtractor",
    "MPFOBIVisualPoseExtractor",
    "VisualDarkMatterEnv",
    "VisualMLPWorldModel",
    "run_visual_dark_matter_trial",
    "Pade33Holonomy",
    "PadicVSM",
    "CatalystDarkOscillatorEnv",
    "WilsonLoopCrucible",
    "run_catalyst_crucible_trial",
    "ANALYTICAL_K_DARK_GRID",
    "ANALYTICAL_R_OMEGA_GRID",
    "MUJOCO_R_OMEGA_GRID",
    "evaluate_analytical_detuning_cell",
    "run_analytical_detuning_sweep",
    "run_mujoco_detuning_sweep",
    "HardwareMLPBaseline",
    "PassiveCoupledPHS",
    "SlidingWeakFormFit",
    "build_analytic_c4_window",
    "fit_sliding_weak_form_volterra",
    "load_ced_data",
    "load_emps_data",
    "load_f16_gvt_data",
    "load_silverbox_data",
    "run_ced_benchmark",
    "run_emps_benchmark",
    "run_f16_benchmark",
    "run_silverbox_benchmark",
    "PassiveFDTFit",
    "PassiveFDTGhostTomography",
    "PassiveThermalBathEnv",
    "compute_auroc",
    "psd_peak_baseline_score",
    "unsigned_hankel_svd_score",
    "NonSmoothContactResult",
    "NonSmoothFrictionBasis",
    "NonSmoothFrictionOperatorI",
    "PassiveContactPHS",
    "StickSlipDarkEnv",
    "reconstruct_dark_stick_slip",
    "rts_contact_smoother",
    "run_live_emps_contact_benchmark",
]
if _HAS_MUJOCO:
    __all__.extend([
        "MuJoCoOccludedConfig",
        "MuJoCoOccludedEnv",
        "build_occluded_mjcf",
        "ensure_mujoco_gl",
        "run_mujoco_occluded_trial",
    ])

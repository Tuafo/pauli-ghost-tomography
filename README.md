# Pauli–Krein Ghost Tomography (`PK-GHT`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25806018.svg)](https://doi.org/10.5281/zenodo.25806018) [![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

A zero-backpropagation spectral operator library for discovering, counting, reconstructing, and forecasting **unobserved Hamiltonian bodies** ("dark" degrees of freedom with zero direct sensors or camera pixels) solely from apparent conservation-law defects on visible coordinates.

> Inspired by Wolfgang Pauli's 1930 deduction of the neutrino: when energy vanishes from the coordinates you can observe, how do you distinguish irreversible thermal dissipation (a 500-mode passive bath) from a coherent hidden partner that stores mechanical energy and hands it back?

`pauli-ghost-tomography` answers that question in three closed-form mathematical stages:
1. **Operator I (`volterra_resolvent.py`, `real_hardware.py`):** Extracts the causal Mori–Zwanzig memory kernel $M_{1:2L}$ using exact `sinc` Random Fourier Feature discrete gradients (chain-rule error $3.31 \times 10^{-16}$) and a **Doubly-Integrated Weak-Form Balance** (smooth Hann $W=20$ summation by parts achieving $125.4\times$ acceleration noise attenuation, 2-fold cross-fitted causal Wiener–Volterra instrumental variables, lag-1-inclusive Sobolev $H^2$ smoothing, and a passive damping QP $\mathrm{diag}(\Gamma_v) \ge 0$) so zero finite-difference derivatives ever touch noisy poses.
2. **Operator II (`pauli_krein.py`):** Applies the **Pauli–Krein Negative-Index Separation Theorem** to the static-gauge-quotiented block-Hankel operator $`\widetilde{\mathcal{K}}_{\mathrm{HK}} = P_\perp H_M P_\perp`$. By Bernstein–Widder's theorem, *any* number of passive viscoelastic Debye bath modes stays strictly positive semidefinite ($`\widetilde{\mathcal{K}}_{\mathrm{HK}}^{\mathrm{bath}} \succeq 0`$), whereas every coherent hidden Hamiltonian body injects an exact negative Krein eigenvalue certified below a split-calibrated noise floor $-\tau_{\mathrm{null}}$.
3. **Operator III (`pauli_krein.py`):** Purifies real overdamped bath poles from complex dark poles via minimal-rank SVD-whitened Kung–Pencil realization, reconstructs unobserved hidden trajectories via a multi-mode fixed-interval Rauch–Tung–Striebel (RTS) symplectic observer (resolving both the underdetermined bottleneck $`n_{\mathrm{dark}} > d_v`$ and noisy vision poses), and fits a coercive discrete-gradient port-Hamiltonian world model (`CoupledDarkSincPHS`) conserving coupled energy to $|\Delta H / H| < 10^{-12}$.

Optional modules extend the core pipeline to **raw 224×224 RGB video** with frozen `facebook/dinov2-small` features (`visual_dark_matter.py`, `mujoco_occluded.py` — zero pixel backprop, zero masks, bit-exact `0/0/0`-pixel occlusion) and to **hidden non-Abelian $`S_4/S_5`$ catalyst-switched dark Hamiltonians** (`catalyst_crucible.py`).

See the [Zenodo Preprint (v1.0.0)](https://doi.org/10.5281/zenodo.25806018) (Concept DOI: [`10.5281/zenodo.25806017`](https://doi.org/10.5281/zenodo.25806017)), [PAPER.md](PAPER.md), and [`paper/main.tex`](paper/main.tex) for full derivations, proofs, figures, and verification scripts.

---

## Architecture Pipeline

```text
Input Observation Stream
  ├─ Direct physical sensors: visible trajectories (q_v, p_v, u)
  └─ Raw 224×224 RGB video: frozen DINOv2-small Early-L3 × Late-L12 co-support
                             → Marchenko–Pastur signed FOBI → exact 5×5 Viterbi DP → noisy q_hat_v(t)
       │
       ▼
[Operator I] Exact sinc-Volterra / Doubly-Integrated Weak-Form Balance
  ├─ Exact trigonometric RFF discrete gradient (chain-rule error 3.31e-16)
  ├─ Double summation by parts onto Hann W=20 window (125.4× noise attenuation, 0 finite diffs)
  ├─ 2-fold cross-fitted causal Wiener–Volterra IV + lag-1 H² Sobolev + passive QP (Γ_v ≥ 0)
  └─ Output: two independent split causal memory kernels M^(1), M^(2)
       │
       ▼
[Operator II] Pauli–Krein Indefinite Hankel Certification
  ├─ FTC static-gauge projection: K̃ = ½ P_⊥ (H_{M^(1)} + H_{M^(2)}) P_⊥
  ├─ Bernstein–Widder bath cone: K̃^bath ⪰ 0 for arbitrary N_bath (0 negative eigenvalues)
  └─ Split-calibrated null floor τ_null = (c_α/2)‖K̃^(1) - K̃^(2)‖_op → count n̂_dark & score S_dark
       │
       ▼
[Operator III] Kung Purification, Symplectic RTS Observer & CoupledDarkSincPHS
  ├─ SVD-whitened Kung–Pencil separates real bath poles from complex dark poles
  ├─ Fixed-interval RTS Kalman smoother recovers blind hidden q̂_z(t) (resolves n_dark > d_v & vision)
  └─ Box active-set QP + Schur coercivity + Picard discrete-gradient rollout (|ΔH/H| < 1e-12)
       │
       ▼
[Extension] Non-Abelian Catalyst-Switched Dark Sheets
  └─ Pole-free Padé [3/3] PU(b) holonomy + O(L) p-adic VSM tree + Wilson-Loop Duhem–Quine crucible
```

---

## Scope, Assumptions, and Honest Caveats

* **Zero backpropagation and zero hidden-state clamps:** Every dynamical and visual operator in `pauli_ghost/` uses closed-form linear algebra, convex quadratic programming, Kalman smoothing, or dynamic programming. No gradients are propagated through dynamics or through frozen `facebook/dinov2-small` weights (only the external `MLP` baselines use Adam SGD). Physical positivity ($`K_v, K_z, \beta_v, \beta_z, \Gamma_v, \Gamma_z`$) is enforced via active-set QP and Schur projection rather than post-hoc parameter clamping.
* **Weak-coupling observability floor ($k_{\mathrm{dark}} = 0.40$):** As established by Theorem 1(d) and mapped across a 36-cell phase diagram, when the coherent memory amplitude $`A_{\mathrm{dark}} = k_{\mathrm{dark}}^2 / (\omega_{\mathrm{dark}}^2 + k_{\mathrm{dark}})`$ drops below the split-calibrated noise threshold $\tau_{\mathrm{null}}$, hidden bodies are no longer statistically separable from noise. `PK-GHT` degrades safely with **0.0% false positives** and automatic fallback to 1-body `Sinc-pHS` (50.0% exact count = 100% true negatives, 0% hallucinated triggers).
* **Smooth bilateral coupling vs. discontinuous dry friction (EMPS boundary):** Smooth Mori–Zwanzig Volterra kernels assume smooth coupling. On the real industrial EMPS prismatic robot drive dominated by discontinuous Coulomb/Stribeck friction ($F_c \mathrm{sgn}(v)$), smooth `PK-GHT` honestly registers elevated Krein inertia (`17.08 mm` RMSE, $S_{\mathrm{dark}} = 17.52$); adding a single smooth Stribeck term cuts $S_{\mathrm{dark}}$ by **2.05×** (`8.53`) and lowers error to **8.59 mm** ($R^2 = 0.9890$), beating converged 1,200-epoch `MLP` (`9.91 mm`).
* **Real physical-camera tabletop video remains future work:** While `PK-GHT` is validated on four live physical aircraft and electromechanical hardware sensor streams (`nonlinearbenchmark.org`) and on rendered 3D MuJoCo occluded video with bit-exact `0/0/0`-pixel occlusion proofs, deploying the monocular `DINOv2` pipeline on a live physical-camera tabletop rig with uncalibrated optics and motion blur remains future work. Blind dark trajectories are identifiable up to an affine/orthogonal modal gauge unless geometric priors are supplied.
* **Active probing assumption:** Exact zero-truncation Volterra identification assumes rest-quenched forced probing bursts (or continuous forced excitations via `fit_sliding_weak_form_volterra` on physical hardware streams); purely passive unforced observational regimes require fluctuation–dissipation extensions.

---

## Installation

Requires Python `>= 3.10`, NumPy, SciPy, and PyTorch (`>= 2.1`). Optional extras enable frozen `DINOv2` vision (`vision`), headless 3D MuJoCo simulation (`mujoco`), live physical hardware benchmarks (`hardware`), and `pytest` (`dev`).

```bash
git clone https://github.com/Tuafo/pauli-ghost-tomography.git
cd pauli-ghost-tomography
pip install -e ".[dev]"

# Optional extras as needed:
# pip install -e ".[vision,mujoco,hardware,dev]"
```

Run the CPU-only verification suite (zero HuggingFace downloads, runs in under a minute):

```bash
pytest -q
```

Verify exact numerical agreement between all manuscript tables/prose and the archived JSON logs:

```bash
python -u scripts/verify_paper_numbers.py
```

---

## Quickstart

### Discover, Count, Reconstruct, and Forecast a Hidden Dark Body Behind a 500-Mode Bath

```python
from pauli_ghost import (
    CoupledDarkSincPHS,
    MultiPhysicsDarkEnv,
    fit_sinc_volterra,
    kung_pencil_decompose,
    pauli_krein_hankel,
    r2_score,
    reconstruct_dark_algebraic,
)

# 1. Simulate two independent visible probing splits (500 passive bath modes + 1 unseen dark body)
env = MultiPhysicsDarkEnv(d_v=1, n_dark=1, n_bath=500, potential="duffing", noise_std=1e-3, beta_z=0.15)
p1 = env.simulate(n_episodes=36, n_steps=74, amp=0.95, seed=101)
p2 = env.simulate(n_episodes=36, n_steps=74, amp=0.95, seed=102)

# 2. Operator I: Exact sinc-Volterra causal memory kernels (zero discretization energy leakage)
vf1 = fit_sinc_volterra(p1["Q"], p1["P"], p1["U"], dt=p1["dt"], L=35, n_rff=24, seed=7)
vf2 = fit_sinc_volterra(p2["Q"], p2["P"], p2["U"], dt=p2["dt"], L=35, n_rff=24, seed=7)

# 3. Operator II: Pauli–Krein indefinite Hankel certification (Bernstein–Widder bath cone >= 0)
pk = pauli_krein_hankel(vf1.M, vf2.M, c_alpha=2.0, lag_start=2)
print(f"Certified hidden dark bodies: {pk.n_dark_hat} (Krein score S_dark = {pk.dark_score:.2f})")

# 4. Operator III: Kung bath purification + blind dark reconstruction + 200-step beat-revival rollout
vf1.M = 0.5 * (vf1.M + vf2.M)
vf1.w_rff = 0.5 * (vf1.w_rff + vf2.w_rff)
vf1.K_v = 0.5 * (vf1.K_v + vf2.K_v)
vf1.Gamma_v = 0.5 * (vf1.Gamma_v + vf2.Gamma_v)
kung = kung_pencil_decompose(vf1.M, dt=p1["dt"], n_dark=pk.n_dark_hat)

ring = env.simulate(n_episodes=14, n_steps=218, amp=2.1, ringdown=True, drive_steps=18, beta_z=1.10, seed=202)
Qz_hat, _ = reconstruct_dark_algebraic(ring["Q"], ring["P"], ring["U"], vf1, kung)

model = CoupledDarkSincPHS(d_v=1, n_dark=pk.n_dark_hat, dt=ring["dt"], M_bath=kung.M_bath, n_rff_v=24, n_rff_z=16)
model.fit(ring["Q"][:7], ring["P"][:7], ring["U"][:7], Qz_hat[:7], window=6)
Q_pred, _ = model.rollout(ring["U"][7:])
print(f"Held-out 200-step free-ringdown R^2 = {r2_score(ring['Q_clean'][7:, 18:, 0], Q_pred[:, 18:, 0]):.4f}")
```

---

## Verified Benchmark Results

Every number below matches the archived JSON logs in [`results/`](results/) verbatim (audited by `scripts/verify_paper_numbers.py`). Simulation, video, and detuning benchmarks report 3-seed means on a single NVIDIA L4 GPU (`< 0.8 GB` peak VRAM); physical hardware benchmarks run on live recordings from `nonlinearbenchmark.org` (`0.02 GB` peak VRAM, `12/12` gates PASS).

| Empirical Pillar | Benchmark & Conditions | PK-GHT Result | Key Comparators | Source Log |
| :--- | :--- | :--- | :--- | :--- |
| **1. 500-Mode Debye Bath** | 1D Duffing ($`n_d \in \{0..3\}`$) & 2D Kepler ($`n_d \in \{0..2\}`$), 21 runs | **100.0%** exact count (**0/6** FP); 1D $R^2$ **0.9941**, 2D **0.9761**, Kung ($`n_d{=}2, d_v{=}1`$) **0.9762**; 200-step $R^2$ **0.9958** | Hankel-SVD **14.3%** (6/6 FP); Vis-Only pHS `-0.0407` (**+103.7 pp**); SINDy `-0.0473` (**+104.3 pp**) | [`kill_test_v3_results.json`](results/kill_test_v3_results.json) |
| **2. 2D & 3D MuJoCo Frozen `DINOv2` Video** | Raw 224×224 RGB, 0-pixel occlusion (`0/0/0` max RGB diff), 95% distractors | **2D:** AUROC **1.0000**, 0/18 FP, dark $R^2$ **0.9674**, 100-step **0.9556**<br>**3D MuJoCo:** pose **0.9958**, AUROC **1.0000**, 0/9 FP, dark $R^2$ **0.9827**, 100-step **0.9805** | 2D: 1-Body pHS `0.3013` (+65.4 pp), MLP `0.3869` (+56.9 pp)<br>3D: 1-Body pHS `-0.0799` (**+106.0 pp**), MLP `0.4872` (**+49.3 pp**) | [`kill_test_v3_results.json`](results/kill_test_v3_results.json), [`mujoco_and_sweep_results.json`](results/mujoco_and_sweep_results.json) |
| **3. Non-Abelian $`S_4/S_5`$ Catalyst Switches** | $M=64$ Abelian-aliased switch laws, 200-mode bath | **6.00** probes (100% ID, **7.87×** fewer than GP-UCB); switched rollout $R^2$ **0.9655**; $PU(b)$ drift `2.52e-13`; VSM parity `6.66e-16` | GP-UCB `47.23` probes; Random `62.73` probes; Unswitched Abelian `-0.0958`; Vis-Only `0.2420` | [`kill_test_v3_results.json`](results/kill_test_v3_results.json) |
| **4. Off-Resonance Detuning & Coupling Phase Diagram** | 36-cell analytical grid ($r_\omega \in [0.50, 2.00]$, $k_d \in [0.40, 2.15]$) + **5/5** real-`DINOv2` 3D MuJoCo sweep | **Plateau** ($k_d \ge 1.40$): **99.2%** count, 0% FP, dark **0.9369**, PK **0.9184** (**+112.3 pp**)<br>**Boundary** ($k_d = 0.40$): 0% FP safe fallback<br>**5/5 MuJoCo Mean:** AUROC **1.000**, 0% FP, **96.7%** count, dark **0.9824**, PK **0.9712** | 5/5 MuJoCo: **+121.1 pp** over 1-Body pHS (`-0.2401`) and **+53.0 pp** over Visual MLP (`0.4415`); overall 36-cell FP = **0.31%** | [`mujoco_and_sweep_results.json`](results/mujoco_and_sweep_results.json) |
| **5. Real Physical Hardware (`nonlinearbenchmark.org`, 12/12 PASS)** | **Silverbox** (1-DOF Duffing ctrl)<br>**CED** (hidden elastic belt)<br>**F-16 GVT** (100% unseen wingtip `ch2`)<br>**EMPS** (Stribeck friction boundary) | **Silverbox:** $\hat{n}_d{=}0$, multisine **0.965 mV**, arrow **0.794 mV**<br>**CED:** $\hat{n}_d{=}1$ (9.24 Hz), mean RMSE **0.1043** ($R^2$ **0.9425**)<br>**F-16:** pure-force $a_2$ **0.7719**, $v_2$ **0.7334**, dark+vis $v_2$ **0.7471** (**+38.8 pp**), wing **0.9074**<br>**EMPS:** smooth `17.08 mm` $\to$ +Stribeck **8.59 mm** ($R^2$ **0.9890**, $S_{\mathrm{dark}}$ **2.05×↓**) | **Silverbox:** MLP `2.651`/`2.930 mV`, LSS `7.131`/`6.692 mV`<br>**CED:** MLP `0.1338`, 1B `0.1754`, LSS `0.4128`<br>**F-16:** vis-only $v_2$ `0.3594`, 1B wing `0.8855`, MLP `-0.2570`<br>**EMPS:** converged MLP `9.91 mm` ($R^2$ `0.9854`), LSS `17.75 mm` | [`real_hardware_benchmark_results.json`](results/real_hardware_benchmark_results.json) |

---

## Reproducing Benchmarks

All experiment runners are self-contained under [`experiments/`](experiments/):

```bash
# 1. 500-mode Debye bath, 2D DINOv2 video, and non-Abelian S4/S5 catalyst switches (3 seeds)
python -u experiments/run_kill_test.py --mode l4 --device cuda --out results/kill_test_v3_results.json

# 2. 3D MuJoCo occluded video, 36-cell analytical phase diagram, and 5/5 real-DINOv2 MuJoCo sweep
python -u experiments/run_mujoco_and_sweep.py --mode l4 --device cuda --out results/mujoco_and_sweep_results.json

# 3. Four live physical hardware benchmarks from nonlinearbenchmark.org (Silverbox, CED, F-16, EMPS)
python -u experiments/run_real_hardware_benchmark.py --mode l4 --device cuda --out results/real_hardware_benchmark_results.json

# 4. Programmatic audit of manuscript LaTeX/Markdown numbers, citations, and figures
python -u scripts/verify_paper_numbers.py
```

---

## Repository Layout

```text
pauli-ghost-tomography/
├── pauli_ghost/
│   ├── volterra_resolvent.py       # Operator I: Exact sinc-Volterra & Doubly-Integrated Weak-Form Balance
│   ├── pauli_krein.py              # Operators II–III: Pauli–Krein Hankel, Kung–Pencil, RTS Observer, CoupledDarkSincPHS
│   ├── physics_envs.py             # Multi-physics Duffing/Kepler environments + 500-mode Debye bath + dark bodies
│   ├── visual_dark_matter.py       # Frozen DINOv2-small Early-L3 × Late-L12 MP-FOBI + Viterbi visual tracker
│   ├── mujoco_occluded.py          # Real 3D MuJoCo two-chamber occluded rigid-body rig & 0-pixel occlusion checks
│   ├── detuning_sweep.py           # 36-cell analytical phase diagram & 5-frequency real-DINOv2 MuJoCo detuning sweep
│   ├── catalyst_crucible.py        # Non-Abelian S4/S5 catalyst switches, Padé [3/3] PU(b), O(L) p-adic VSM, Crucible
│   └── real_hardware.py            # Sliding weak-form Volterra, PassiveCoupledPHS & nonlinearbenchmark.org runners
├── experiments/                    # Reproducible benchmark runners (run_kill_test, run_mujoco_and_sweep, run_real_hardware_benchmark)
├── results/                        # Archived JSON benchmark logs
├── paper/                          # LaTeX preprint (main.tex, references.bib, figures/)
├── scripts/                        # Figure generation & automated manuscript grounding verifier (verify_paper_numbers.py)
├── tests/                          # Offline CPU smoke & invariant tests (test_smoke, test_mujoco_smoke, test_hardware_smoke)
├── PAPER.md                        # Readable Markdown mirror of paper/main.tex
└── LICENSE                         # Apache License 2.0
```

---

## Citation

If you use this code or manuscript in your research, please cite the Zenodo preprint:

> Goulart, T. M. R. (2026). Pauli–Krein Ghost Tomography: Spectral Discovery and Symplectic Reconstruction of Unobserved Hamiltonian Bodies from Visible Conservation Defects (Version 1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25806018

* **Version DOI (v1.0.0):** [`10.5281/zenodo.25806018`](https://doi.org/10.5281/zenodo.25806018)
* **Concept DOI (all versions):** [`10.5281/zenodo.25806017`](https://doi.org/10.5281/zenodo.25806017)

```bibtex
@misc{goulart2026paulikrein,
  title     = {Pauli--Krein Ghost Tomography: Spectral Discovery and Symplectic Reconstruction of Unobserved Hamiltonian Bodies from Visible Conservation Defects},
  author    = {Goulart, Thiago Maceno Rocha},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.25806018},
  url       = {https://doi.org/10.5281/zenodo.25806018}
}
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE). Copyright 2026 Thiago Maceno Rocha Goulart.

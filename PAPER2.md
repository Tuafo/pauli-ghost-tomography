# Pauli--Krein Ghost Tomography Without Forcing or Smoothness: Fluctuation--Dissipation Discovery and Non-Smooth Contact Mechanics

**Author:** Thiago Maceno Rocha Goulart ([ORCID: 0009-0003-1050-2012](https://orcid.org/0009-0003-1050-2012))  
**Repository:** [https://github.com/Tuafo/pauli-ghost-tomography](https://github.com/Tuafo/pauli-ghost-tomography)  
**Zenodo Preprint (v1.0.0):** [https://doi.org/10.5281/zenodo.25838137](https://doi.org/10.5281/zenodo.25838137) (Concept DOI: [`10.5281/zenodo.25838136`](https://doi.org/10.5281/zenodo.25838136))  
**Companion Paper 1 (v1.0.0):** [https://doi.org/10.5281/zenodo.25806018](https://doi.org/10.5281/zenodo.25806018) (Concept DOI: [`10.5281/zenodo.25806017`](https://doi.org/10.5281/zenodo.25806017))  
**Date:** December 2026

> **Readable Markdown Mirror of [`paper2/main.tex`](paper2/main.tex)** (Bibliography: [`paper2/references.bib`](paper2/references.bib) -- 34 web-verified citations; Archived Live JSON Log: [`results/paper2_passive_and_contact_results.json`](results/paper2_passive_and_contact_results.json) -- 18/18 acceptance gates PASS).

---

## Abstract

Companion Paper 1 introduced **Pauli--Krein Ghost Tomography (`PK-GHT`)** (`10.5281/zenodo.25806018`), proving that unobserved conservative degrees of freedom ("dark" bodies) inject strictly negative Krein eigenvalues into the gauge-quotiented Hankel operator of a Mori--Zwanzig memory kernel while arbitrarily large passive viscoelastic baths remain positive semidefinite. Yet two physical assumptions restricted its reach: (i) **known active forcing** $u(t)$, blocking purely observational ambient/thermal domains; and (ii) **smooth dissipation**, causing discontinuous dry Coulomb and Stribeck stick-slip friction to trigger spurious negative Krein alarms on real electromechanical contact hardware.

We remove both assumptions with two zero-backpropagation Operator I extensions (AST-verified **0** `.clamp()` / `.clip()` calls) that feed directly into the unchanged Pauli--Krein Hankel theorem (Operator II) and upgraded Operator III observers/simulators:

1. **Breakthrough 1 -- Passive Unforced Fluctuation--Dissipation Tomography (`PassiveFDTGhostTomography`):** Replaces active excitation with stationary autocorrelation renewal, recovering the exact causal Mori--Zwanzig kernel with **zero known force $u(t)$** --- and even from noisy **pose-only** observations via exact $O(\Delta t^6)$ even lag-0 parabolic noise cancellation and even-reflected Analytic-$C^4$ weak-form convolution. We prove analytically that unknown colored Ornstein--Uhlenbeck ambient noise adds a strictly positive completely monotone exponential, preserving Bernstein--Widder positivity ($`\widetilde{\mathcal{K}}_{\mathrm{HK}}^{\mathrm{OU}} \succeq 0`$) with zero false positives.
2. **Breakthrough 2 -- Built-In Non-Smooth Friction & Stick-Slip Operator I (`NonSmoothFrictionOperatorI` + `PassiveContactPHS`):** Jointly identifies causal memory alongside a strictly passive multi-scale directional Coulomb/Stribeck basis ($v \phi_j(v) \ge 0$) evaluated pointwise *before* weak-form integration (or 3-point Gauss--Legendre quadrature) to prevent Jensen's-inequality reversal smearing, paired with Moreau active-slip complementarity weighting and split-calibrated Krein energy-drop regime selection.

Across 3-seed benchmarks and 100% live physical hardware:
- **Passive Unforced FDT (200-mode thermal bath, ZERO $u(t)$):** **12/12 (100.0%)** exact dark counting ($`n_{\mathrm{dark}} \in \{0, 1, 2, 3\}`$), **0/3** thermal FP, **0.74%** mean blind frequency error, **0.9271** mean blind RTS $R^2$; **0/9** colored OU ambient FP; **9/9 (100.0%)** noisy pose-only exact counting ($\sigma_q = 0.04$, zero-oracle $\hat{\sigma}_q = 0.0401$, blind $R^2 = 0.9307$, zero velocity sensor, zero $u(t)$); **3/3 (100%)** damped merged-peak TMD detection vs. **0/3** for Welch PSD-Peak; and **1.0000** pooled AUROC vs. **0.8750** (Welch PSD-Peak) and **0.5139** (Unsigned Hankel-SVD).
- **Live Physical `EMPS` Hardware (`nonlinear-benchmarks`, `is_synthetic=False`, 50 Hz):** Collapses spurious Krein energy by **27.60x** ($8.482 \to 0.307$, $13.75\times$ min-eig drop, $`R^2_{\mathrm{nomem}} = 0.99968`$, $`\Delta R^2_{\mathrm{mem}} = 5.10 \times 10^{-5}`$), cleanly selecting `nonsmooth_friction_only` ($`\hat{n}_{\mathrm{dark}} = 0`$, transparently logging `raw_pk_friction_n_dark = 1`), while strictly passive `PassiveContactPHS` achieves **5.289 mm** blind held-out rollout RMSE ($`R^2 = 0.99584`$, NRMSE `6.45%`, `min_diss_power = 0.0`) --- cutting error by **38.4%** vs. Paper 1 single-Stribeck (`8.592 mm`), **46.6%** vs. a 1,200-epoch MLP (`9.907 mm`), and **69.0%** vs. Paper 1 smooth PK-GHT (`17.081 mm`).
- **Discontinuous Moreau--Jean Stick-Slip + 100-Mode Bath + Dark Bodies ($`n_{\mathrm{dark}} \in \{0, 1, 2\}`$, 10.9%--14.2% exact $v = 0$ arrest):** Eliminates smooth `PK-GHT`'s **100.0% (3/3)** false-positive rate (**0.0% FP**, **192.6x** Krein min-eig collapse at $n_{\mathrm{dark}} = 0$) while achieving **9/9 (100.0%)** exact counting, **1.97%** mean frequency error, and **0.9865** mean blind dark reconstruction $R^2$ (min **0.9708**) via Active-Slip Contact RTS smoothing.

---

## 1. Building Paper 2 Step by Step

### 1.1 Unchanged Pauli--Krein Operator II Contract
In Companion Paper 1 (`10.5281/zenodo.25806018`), eliminating $N_{\mathrm{bath}}$ overdamped bath modes and $n_{\mathrm{dark}}$ conservative dark bodies yields the causal memory kernel:

$$M(\tau) = \sum_{r=1}^{N_{\mathrm{bath}}} C_r e^{-\lambda_r \tau} + \sum_{m=1}^{n_{\mathrm{dark}}} \frac{k_{d,m} k_{d,m}^\top}{\Omega_m^2} e^{-\alpha_m \tau} \left(\cos(\omega_m \tau) + \frac{\alpha_m}{\omega_m}\sin(\omega_m \tau)\right).$$

Operator II forms the FTC static-gauge-quotiented symmetric block-Hankel operator from two independent split estimates ($`M^{(1)}, M^{(2)}`$, skipping lag 1 via $\ell_0 = 2$):

$$\widetilde{\mathcal{K}}_{\mathrm{HK}} = \frac{1}{2} P_\perp \bigl(H_{M^{(1)}} + H_{M^{(2)}}\bigr) P_\perp, \qquad \tau_{\mathrm{null}} = \frac{c_\alpha}{2} \bigl\|P_\perp \bigl(H_{M^{(1)}} - H_{M^{(2)}}\bigr) P_\perp\bigr\|_{\mathrm{op}},$$

counting $`\hat{n}_{\mathrm{dark}} = \#\{\lambda_i(\widetilde{\mathcal{K}}_{\mathrm{HK}}) < -\tau_{\mathrm{null}}\}`$ with continuous score $`S_{\mathrm{dark}} = -\min(\lambda_{\min}(\widetilde{\mathcal{K}}_{\mathrm{HK}}), 0) / \tau_{\mathrm{null}}`$ and certified negative Krein energy $`E_{\mathrm{Krein}} = \sum_{\lambda_i < -\tau_{\mathrm{null}}} |\lambda_i|`$. Any completely monotone passive bath satisfies $`\widetilde{\mathcal{K}}_{\mathrm{HK}}^{\mathrm{bath}} \succeq 0`$ (Bernstein--Widder), whereas any unmodeled sign-flipping dry friction leaks into $M_{1:2L}$ as fake oscillations with negative eigenvalues. Both breakthroughs upgrade Operator I (and Operator III) while keeping Operator II 100% unchanged.

### 1.2 Breakthrough 1: Passive Fluctuation--Dissipation Operator I (Zero Known $u(t)$)

**Why ambient fluctuations reveal the identical Mori--Zwanzig kernel (Theorem 1):** In stationary canonical Gibbs equilibrium ($u(t) \equiv 0$), the Second Fluctuation--Dissipation Theorem guarantees that future thermal forces $F_{\mathrm{th}}(t+\tau)$ ($\tau \ge 0$) are strictly orthogonal to present visible states $`(q_v(t), v_v(t))`$. Right-multiplying the Generalized Langevin Equation by $v_v(t)^\top$ and $q_v(t)^\top$ yields exact joint causal Volterra--Renewal equations:

$$\frac{d}{d\tau} C_{vv}(\tau) = -K_{\mathrm{eff}} C_{qv}(\tau) - \Gamma_v C_{vv}(\tau) - \int_0^\tau M(s) C_{vv}(\tau - s)\,ds,$$

$$\frac{d}{d\tau} C_{vq}(\tau) = -K_{\mathrm{eff}} C_{qq}(\tau) - \Gamma_v C_{vq}(\tau) - \int_0^\tau M(s) C_{vq}(\tau - s)\,ds,$$

where $`C_{vq}(\tau) = -C_{qv}(\tau)`$ by time-reversal stationarity. We solve the joint 2nd-order trapezoidal discretization across an over-padded horizon $2L + \mathrm{pad}$ ($L = 46$, $\mathrm{pad} = 20$) with lag-1-decoupled Sobolev $H^2$ smoothing and an active-set passive damping QP ($\Gamma_v \ge 0$), slicing the well-conditioned interior prefix $M_{1:2L}$ on two disjoint trajectory blocks.

**Why colored Ornstein--Uhlenbeck ambient wind does NOT fake a hidden body (Theorem 1b):** When an unmeasured stationary OU force $`\dot{\xi}_c = -\gamma_c \xi_c + \sigma_c \dot{W}_c`$ ($\gamma_c > 0$, stationary variance $c_0 > 0$) drives an underdamped visible oscillator ($`\Gamma_v^2 < 4 K_v`$), exact unilateral Laplace partial-fraction inversion yields $`\delta = \alpha_0 / \Sigma_v > 0`$, $`\tilde{\gamma}_c = \gamma_c + \delta > 0`$, and an exact strictly positive completely monotone apparent exponential:

$$\Delta M_{\mathrm{OU}}(\tau) = \frac{\delta (\tilde{\gamma}_c^2 - \Gamma_v \tilde{\gamma}_c + K_v)}{\tilde{\gamma}_c} e^{-\tilde{\gamma}_c \tau} > 0.$$

Because $\Delta M_{\mathrm{OU}}(\tau)$ is a positive decaying exponential, $`\widetilde{\mathcal{K}}_{\mathrm{HK}}^{\mathrm{OU}} \succeq 0`$ (0/9 FP), whereas unsigned Hankel-SVD is fooled by its elevated positive singular value (9/9 FP)!

**Pose-only noisy weak-form discovery without velocity or force (Proposition 1):** For noisy positions $`q_{\mathrm{obs}}(t_k) = q_v(t_k) + \varepsilon_k`$ ($`\mathrm{Var}(\varepsilon_k) = \sigma_q^2`$), all lags $k \ge 1$ of $C_{qq}^{\mathrm{raw}}$ are unbiased, while even symmetry around $\tau = 0$ removes the lag-0 noise spike to $O(\Delta t^6)$:

$$\hat{c}_0 = \frac{15 C_{qq}^{\mathrm{raw}}(\Delta t) - 6 C_{qq}^{\mathrm{raw}}(2\Delta t) + C_{qq}^{\mathrm{raw}}(3\Delta t)}{10}, \qquad \hat{\sigma}_q = \sqrt{\max\bigl(C_{qq}^{\mathrm{raw}}(0) - \hat{c}_0, 0\bigr)}.$$

Exact even reflection $`C_{\mathrm{even}}(-k\Delta t) = \hat{C}_{qq}(k\Delta t)`$ eliminates the $O(\Delta t^2)$ corner bias of constant padding; convolving $C_{\mathrm{even}}$ with the Analytic-$C^4$ test triplet $(\psi, \dot{\psi}, \ddot{\psi})$ recovers smooth weak-form $`(C_{qq}^w, C_{qv}^w, C_{vv}^w)`$ with **zero finite-difference derivatives on noisy poses**.

### 1.3 Breakthrough 2: Non-Smooth Friction & Stick-Slip Operator I

Discontinuous dry Coulomb/Stribeck friction obeys Moreau's set-valued differential inclusion:

$$\dot{p}_v(t) + \nabla H_{v,\mathrm{eff}}(q_v) + \Gamma_v v_v + \int_0^t M(t-s) v_v(s)\,ds - B_{\mathrm{in}} u(t) \in -\Bigl(F_c + F_{\mathrm{st}} e^{-(v_v/v_{\mathrm{st}})^2}\Bigr) \partial |v_v|.$$

`NonSmoothFrictionOperatorI` solves both non-smooth obstructions simultaneously (Theorem 2):
- **Strictly Passive Multi-Scale Directional Basis (`NonSmoothFrictionBasis`):** Combines viscous, smooth Coulomb ($\tanh(v/v_{s,j})$), Stribeck decay ($`(v/v_{s,j})e^{-(v/v_{s,j})^2}`$), and Stribeck breakaway ($`\tanh(v/v_{s,0})e^{-(v/v_{s,j})^2}`$) features, optionally split into directional positive/negative branches. Every basis element satisfies $v \phi_j(v) \ge 0$, so active-set QP ($c_j \ge 0$) and smooth softplus maps in `PassiveContactPHS` (zero `.clamp()`/`.clip()`) enforce global passivity $v F_{\mathrm{fric}}(v) \ge 0$.
- **Pointwise Pre-Windowing & 3-Point Gauss--Legendre Quadrature:** Evaluates $\phi_j(v(t))$ pointwise *before* Analytic-$C^4$ window averaging (continuous mode) or at 3-point Gauss--Legendre nodes (episodic mode), preventing Jensen's-inequality smearing across velocity reversals.
- **Moreau Active-Slip Complementarity & Active-Slip Contact RTS:** Restricts regression rows (and sets heteroskedastic RTS noise $`R_{\mathrm{slip}} = 0.01`$ vs. $`R_{\mathrm{stick}} = 10^4`$) to active-slip steps where $`v_k v_{k+1} > 0`$ and $`|v_k|, |v_{k+1}| > v_\varepsilon`$, collapsing $\partial |v|$ to its single-valued sliding branch while preserving the unmasked velocity history inside the causal memory convolution.
- **Split-Calibrated Krein Energy-Drop Regime Selection:** Compares smooth vs. friction branches via Krein energy drop $\rho_E$, min-eigenvalue drop $\rho_\lambda$, and incremental memory gain $`\Delta R^2_{\mathrm{mem}}`$, automatically selecting `"smooth"`, `"nonsmooth_friction_only"`, or `"nonsmooth_friction_plus_dark"`.

### 1.4 Component-to-Code Mapping

| Conceptual Stage | Module (`pauli_ghost/`) | Primary Identifier | Closed-Form / Algorithmic Rule |
| :--- | :--- | :--- | :--- |
| Passive FDT Volterra--Renewal | `passive_fdt` | `PassiveFDTGhostTomography.fit` | Joint $`C_{vv}/C_{vq}`$ over-padded trapz + passive QP |
| Pose-Only Even-Reflected WF | `passive_fdt` | `fit_from_positions` | $O(\Delta t^6)$ lag-0 poly + even Analytic-$C^4$ conv |
| Zero-Force / Pose-Only RTS | `passive_fdt` | `reconstruct_dark` | Defect-cov / augmented Visible+Bath+Dark RTS |
| Thermal / OU / TMD Simulator | `passive_fdt` | `PassiveThermalBathEnv` | Exact BAOAB Langevin-Verlet (200-mode bath) |
| Passive Multi-Scale Basis | `nonsmooth_contact` | `NonSmoothFrictionBasis` | Directional Coulomb + Stribeck ($v\phi_j(v) \ge 0$) |
| Contact Operator I + Selection | `nonsmooth_contact` | `NonSmoothFrictionOperatorI` | Pre-windowed $C^4$ / GL3 + Moreau active-slip QP |
| Strictly Passive Contact PHS | `nonsmooth_contact` | `PassiveContactPHS` | Softplus directional contact + batched-Jac TRF |
| Moreau--Jean Stick-Slip Env | `nonsmooth_contact` | `StickSlipDarkEnv` | Exact proximal $v=0$ arrest + 100-mode bath |
| Active-Slip Contact RTS | `nonsmooth_contact` | `reconstruct_dark_stick_slip` | Gated $`R_{\mathrm{slip}}/R_{\mathrm{stick}}`$ Kung symplectic RTS |

---

## 2. Empirical Results (100% Grounded in Archived Live JSON)

### 2.1 Breakthrough 1: Passive Unforced Ghost Discovery (200-Mode Thermal Bath, Zero $u(t)$)

| Passive Benchmark Regime (3 Seeds, Zero $u(t)$) | Exact Count / Det. | False Pos. | Mean Freq. Err. | Blind Dark $R^2$ |
|---|---:|---:|---:|---:|
| 1A: Thermal Bath Velocity ($`n_{\mathrm{dark}} \in \{0,1,2,3\}`$) | **12/12 (100.0%)** | **0/3 (0.0%)** | **0.74%** | **0.9271** |
| -- Breakdown: $n_d=1$ / $n_d=2$ / $n_d=3$ | 3/3 / 3/3 / 3/3 | -- | 0.15% / 1.06% / 1.01% | 0.9487 / 0.9381 / 0.8945 |
| 1B: Colored OU Ambient Noise ($n_d=0$, $`\gamma_c \in \{0.6, 1.5, 3.5\}`$) | **9/9 (100.0%)** | **0/9 (0.0%)** | -- | -- |
| 1C: Noisy Pose-Only ($\sigma_q=0.04$, **Zero $v$, Zero $u$**) | **9/9 (100.0%)** | **0/3 (0.0%)** | **0.72%** | **0.9307** |
| -- Zero-Oracle Lag-0 Noise Est. $\hat{\sigma}_q$ | Mean **0.0401** (`0.040085`, range `0.03996--0.04030` vs. true `0.0400`) | -- | -- | -- |
| 1D: Damped Merged-Peak TMD ($`\omega_0=1.15, k_d=0.65, \alpha_z=0.30`$) | **3/3 (100.0%)** | -- | -- | -- |

| Pooled 24-Trial Detection Comparison (1A + 1B + 1D) | Pooled AUROC | Neg. Ctrl FP | TMD Recall | Key Failure / Success Mode |
|---|---:|---:|---:|---|
| **Passive PK-GHT (Ours, Zero $u(t)$)** | **1.0000** | **0/12 (0.0%)** | **3/3 (100.0%)** | Signed Krein + Bernstein--Widder positivity |
| Welch PSD-Peak Baseline | 0.8750 | 0/12 (0.0%) | 0/3 (0.0%) | Blind to merged single-hump TMD (`0.0000`) |
| Unsigned Hankel-SVD | 0.5139 | 12/12 (100.0%) | -- | Rank 1--3 on all thermal & OU neg. controls |

![Breakthrough 1: Passive Unforced FDT Ghost Discovery Overview](paper2/figures/fig1_passive_fdt_overview.png)

![Pose-Only Weak-Form Passive Tomography and Damped TMD Separation](paper2/figures/fig2_pose_only_and_psd_separation.png)

### 2.2 Breakthrough 2A: 100% Live Physical `EMPS` Robotic Joint Hardware

Evaluated strictly on real physical hardware (`nonlinear-benchmarks`, `is_synthetic=False`, `50 Hz`, `n_train = 1243` from `DATA_EMPS.mat`, `n_test_eval = 1223` held-out blind free-run steps from `DATA_EMPS_PULSES.mat`):

| Method (Fit Strictly on `DATA_EMPS.mat`) | $\hat{n}_{\mathrm{dark}}$ | $E_{\mathrm{Krein}}$ | $`R^2_{\mathrm{nomem}}`$ | Test RMSE (mm) | NRMSE (%) | Test $R^2$ | Passive? |
|---|---:|---:|---:|---:|---:|---:|---|
| Paper-1 Smooth PK-GHT | 4 | 10.955 | 0.9310 | 17.081 | 20.83 | 0.95662 | Yes |
| 1,200-Epoch Autoregressive MLP | -- | -- | -- | 9.907 | 12.08 | 0.98541 | No |
| Paper-1 1-Body + Single Stribeck | 3 | 1.316 | 0.9969 | 8.592 | 10.48 | 0.98903 | Yes |
| **Paper-2 `NonSmoothOpI` + `PassiveContactPHS`** | **0** (raw=1) | **0.307** | **0.99968** | **5.289** | **6.45** | **0.99584** | **Yes (`0.0`)** |

- **Transparent Alarm Resolution:** Raw friction-branch Hankel count is `raw_pk_friction_n_dark = 1` (`dark_score = 2.055`, `min_eig = -0.3073`, `tau_null = 0.1496`), collapsing by **27.60x** in Krein energy from its matched smooth branch (`8.482 -> 0.307`, `13.75x` min-eig drop) while incremental memory adds only $`\Delta R^2_{\mathrm{mem}} = 5.10 \times 10^{-5}`$ ($`R^2_{\mathrm{wf}} = 0.99973`$ vs. $`R^2_{\mathrm{nomem}} = 0.99968`$), cleanly selecting `nonsmooth_friction_only` ($\hat{n}_{\mathrm{dark}} = 0$).
- **Blind Rollout Breakthrough:** `PassiveContactPHS` (`train_rmse = 2.017 mm`, `29` TRF nfev, `min_diss_power = 0.0`, zero `.clamp()`/`.clip()`) cuts blind held-out error by **38.4%** vs. Paper 1 single-Stribeck (`8.592 mm`), **46.6%** vs. the 1,200-epoch MLP (`9.907 mm`), and **69.0%** vs. smooth `PK-GHT` (`17.081 mm`).

![Breakthrough 2A: Live Physical EMPS Hardware Results](paper2/figures/fig3_emps_live_hardware.png)

### 2.3 Breakthrough 2B: Discontinuous Moreau--Jean Stick-Slip + Hidden Dark Bodies

Evaluated across 3 seeds ($`n_{\mathrm{dark}} \in \{0, 1, 2\}`$, 100-mode passive Debye bath, `10.9%--14.2%` exact $v = 0$ stiction arrest, identical hyperparameters $`L=35, c_\alpha=2.0, \lambda_2=0.50`$):

| Method | $n_{\mathrm{dark}}$ | Stick Frac. | FP Rate ($n_d=0$) | Exact Count | Mean $S_{\mathrm{dark}}$ | Mean Freq. Err. | Blind Dark $R^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Smooth PK-GHT (Paper 1) | 0 | 11.3% | 100.0% (3/3) | 0/3 | 1.47 | -- | -- |
| Smooth PK-GHT (Paper 1) | 1 | 12.6% | -- | 0/3 | 1.54 | -- | -- |
| Smooth PK-GHT (Paper 1) | 2 | 13.7% | -- | 1/3 | 1.81 | -- | -- |
| **Smooth PK-GHT Overall** | **0..2** | **12.5%** | **100.0% (3/3)** | **1/9 (11.1%)** | -- | -- | -- |
| `NonSmoothOpI` + PK-GHT | 0 | 11.3% | **0.0% (0/3)** | **3/3** | **0.50** (**192.6x** drop) | -- | -- |
| `NonSmoothOpI` + PK-GHT | 1 | 12.6% | -- | **3/3** | **27.22** | **1.51%** | **0.9966** |
| `NonSmoothOpI` + PK-GHT | 2 | 13.7% | -- | **3/3** | **34.75** | **2.43%** | **0.9765** |
| **`NonSmoothOpI` Overall** | **0..2** | **12.5%** | **0.0% (0/3)** | **9/9 (100.0%)** | -- | **1.97%** | **0.9865** (min 0.9708) |

![Breakthrough 2B: Discontinuous Stick-Slip Plus Hidden Dark Oscillator Separation](paper2/figures/fig4_stick_slip_dark_separation.png)

---

## 3. Honest Scope and Limitations

1. **Narrowband Non-Equilibrium Ambient Excitation:** Theorem 1b guarantees zero false positives for completely monotone thermal and colored OU noise; an unmeasured periodic narrowband disturbance (e.g., an unmeasured rotating machine tone) is fundamentally indistinguishable from a hidden oscillator using a single output-only channel without a reference sensor.
2. **Extreme Sticking Regimes and Rigid Impacts:** Active-slip complementarity requires sufficient active-slip transitions to condition the Volterra design matrix; trajectories stuck $>85\%$ of the time or undergoing discontinuous impulsive impacts ($\Delta v \neq 0$) require future impulse-measure weak extensions.
3. **Bistable Potentials and Multi-Axis Friction Cones:** Extending linearized equilibrium stiffness $K_{\mathrm{eff}}$ to rare barrier-hopping multi-well systems and generalizing scalar directional friction to multi-DOF coupled Coulomb cones ($`\|F_t\| \le \mu F_n`$) remain natural next steps.

---

## 4. Reproducibility and Verification

```bash
# Run full Paper-1 + Paper-2 offline test suite (21 tests)
python -m pytest -q

# Re-run full 3-seed Passive FDT + live EMPS + Moreau-Jean stick-slip benchmark
python experiments/run_paper2_benchmarks.py --mode full --device cuda

# Regenerate all 4 300-dpi PDF + PNG figures
python scripts/generate_paper2_figures.py

# Run complete Paper-2 automated consistency, BibTeX, MathJax, and AST zero-clamp verifier
python scripts/verify_paper2_numbers.py
```

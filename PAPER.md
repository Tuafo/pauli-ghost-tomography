# Pauli–Krein Ghost Tomography: Spectral Discovery and Symplectic Reconstruction of Unobserved Hamiltonian Bodies from Visible Conservation Defects

**Author:** Thiago Maceno Rocha Goulart ([ORCID: 0009-0003-1050-2012](https://orcid.org/0009-0003-1050-2012))  
**Repository:** [https://github.com/Tuafo/pauli-ghost-tomography](https://github.com/Tuafo/pauli-ghost-tomography)  
**Zenodo Preprint (v1.0.0):** [https://doi.org/10.5281/zenodo.25806018](https://doi.org/10.5281/zenodo.25806018) · **Concept DOI (all versions):** [`10.5281/zenodo.25806017`](https://doi.org/10.5281/zenodo.25806017)  
**Date:** December 2026

> **Readable Markdown Mirror of [`paper/main.tex`](paper/main.tex)** (Bibliography: [`paper/references.bib`](paper/references.bib) — 36 verified citations; Archived JSON Logs: [`results/kill_test_v3_results.json`](results/kill_test_v3_results.json), [`results/mujoco_and_sweep_results.json`](results/mujoco_and_sweep_results.json), and [`results/real_hardware_benchmark_results.json`](results/real_hardware_benchmark_results.json)).

---

## Abstract

Discovering unobserved physical degrees of freedom solely from apparent conservation-law violations on visible coordinates—the classical inverse problem exemplified by Pauli's 1930 inference of the neutrino—requires distinguishing **passive irreversible dissipation** (an arbitrarily large viscoelastic or thermal bath) from **coherent unobserved Hamiltonian bodies** ("dark" degrees of freedom with zero direct sensors or pixels). We present **Pauli–Krein Ghost Tomography (`PK-GHT`)**, a zero-backpropagation operator pipeline built step by step from Mori–Zwanzig projection theory and Krein indefinite inner-product spaces:

1. **Operator I — Exact `sinc`-Volterra & Doubly-Integrated Weak-Form Balance:** Exact trigonometric RFF discrete gradients (chain-rule error $3.31 \times 10^{-16}$) and weak-form Hann-window summation by parts ($125.4\times$ acceleration noise attenuation) with 2-fold cross-fitted causal Wiener–Volterra instrumental variables, lag-1-inclusive Sobolev $H^2$ smoothing, and an active-set passive damping QP ($\mathrm{diag}(\Gamma_v) \ge 0$).
2. **Operator II — Pauli–Krein Indefinite Hankel Negative-Index Theorem:** After FTC static-potential gauge projection $P_\perp$, any number of passive Debye bath modes ($N_{\mathrm{bath}} \in [200, 500]$) yields a strictly positive-semidefinite Hankel operator ($`\widetilde{\mathcal{K}}_{\mathrm{HK}}^{\mathrm{bath}} \succeq 0`$ by Bernstein–Widder's theorem), whereas each unobserved coherent dark body injects a strictly negative Krein eigenvalue below a split-calibrated null floor $-\tau_{\mathrm{null}}$.
3. **Operator III — Minimal-Rank Kung Purification, Symplectic RTS Observer & Energy-Conserving `CoupledDarkSincPHS`:** SVD-whitened Kung–Pencil realization purifies real bath poles from complex dark poles, initializes an observable multi-mode Rauch–Tung–Striebel (RTS) symplectic observer resolving both $`n_{\mathrm{dark}} > d_v`$ and noisy pixel poses, and fits a coercive discrete-gradient port-Hamiltonian rollout conserving coupled energy to $|\Delta H / H| < 10^{-12}$.

Across five empirical pillars (single GPU, $< 0.8\text{ GB}$ peak VRAM), `PK-GHT` achieves **100.0%** exact dark counting behind 500-mode Debye baths (**0** FP vs. **14.3%** for Hankel-SVD; 200-step ringdown $R^2 = 0.9958$), **1.0000 AUROC / 0 FP** on both 2D and real 3D MuJoCo occluded `facebook/dinov2-small` videos (bit-exact `0/0/0`-pixel occlusion, off-camera dark $R^2 = 0.9827$, 100-step ringdown $R^2 = 0.9805$, **+106.0 pp** over 1-body pHS), **7.87×** fewer probes than GP-UCB on hidden non-Abelian $`S_4/S_5`$ catalyst switches (**6.00** probes, switched $R^2 = 0.9655$), a complete 36-cell analytical phase diagram ($k_{\mathrm{dark}} = 0.40$ boundary) and **5/5-frequency** real-`DINOv2` 3D MuJoCo off-resonance detuning sweep (`AUROC = 1.000`, `0%` FP, off-camera dark $R^2 = 0.9824$, 100-step $R^2 = 0.9712$, **+121.1 pp** over 1-body pHS), and **12/12 PASS** on four real physical hardware benchmarks from `nonlinearbenchmark.org` (Silverbox `n_dark = 0`, `0.965 mV` vs. MLP `2.651 mV`; Coupled Electric Drives `n_dark = 1`, `0.1043` / $R^2 = 0.9425$ vs. MLP `0.1338` and 1-body `0.1754`; full-scale F-16 GVT 100% hidden wingtip `ch2` with literal `t = 0` zero-sensor pure-force $a_2$ $R^2 = 0.7719$, $v_2$ $R^2 = 0.7334$, dark+vis $v_2 = 0.7471$ [`+38.8 pp`], wing forecast $0.9074$; and EMPS Stribeck friction stress test `17.08 mm` smooth $\to$ `8.59 mm` with Stribeck vs. MLP `9.91 mm`).

---

## 1. Building `PK-GHT` Step by Step

### 1.1 Physical Setup: Mori–Zwanzig Memory Decomposition
When an observer pushes a visible subsystem $`(q_v, p_v)`$ coupled to $N_{\mathrm{bath}}$ passive overdamped viscoelastic bath modes ($`C_r \succeq 0, \lambda_r > 0`$) and $n_{\mathrm{dark}}$ unobserved conservative/underdamped dark bodies, integrating out the hidden neighbors from rest produces a causal memory integral over past visible velocities:

$$\dot{p}_v(t) = -\nabla H_{v,\mathrm{eff}}(q_v(t)) - \Gamma_v \dot{q}_v(t) - \int_0^t \bigl(M_{\mathrm{bath}}(t-\tau) + M_{\mathrm{dark}}(t-\tau)\bigr)\dot{q}_v(\tau)\,d\tau + B_{\mathrm{in}} u(t) + \eta_{\mathrm{nl}}(t).$$

A passive bath only *forgets* via a completely monotone sum of decaying exponentials $`M_{\mathrm{bath}}(\tau) = \sum_{r=1}^{N_{\mathrm{bath}}} C_r e^{-\lambda_r \tau}`$, whereas each coherent dark body *rings* via a damped cosine with characteristic zero-lag amplitude:

$$A_{\mathrm{dark}} = \frac{k_{\mathrm{dark}}^2}{\omega_{\mathrm{dark}}^2 + k_{\mathrm{dark}}}.$$

### 1.2 Operator I: Exact `sinc` Discrete Gradient & Weak-Form Causal-IV Balance
- **Fixing discretization energy leakage:** For trigonometric RFF features $`\phi_a(q) = \sqrt{2/P}\cos(\omega_a^\top q + b_a)`$, the exact discrete gradient $`D_{\phi_a}(q_0, q_1) = -\sqrt{2/P}\sin(\omega_a^\top \bar{q} + b_a)\mathrm{sinc}(\omega_a^\top \Delta q / 2)\omega_a`$ satisfies $`(D_\phi^\top w)^\top \Delta q \equiv H_w(q_1) - H_w(q_0)`$ to $3.31 \times 10^{-16}$.
- **Fixing differentiation noise explosion on visual poses:** Second finite differences amplify pose noise variance by $6/\Delta t^4$ ($\sim 1.5\times 10^5$ at $\Delta t = 0.08\text{ s}$). Contracting against a smooth compactly-supported Hann window $\psi$ ($W=20$) transfers every derivative onto analytic window weights $(\dot\psi, \ddot\psi)$ via exact discrete summation by parts ($125.4\times$ acceleration noise attenuation; zero finite-difference derivatives ever touch noisy poses). Two-fold cross-fitted strictly causal Wiener–Volterra instrumental variables $Z = X(Q_{\mathrm{iv}}(U))$ eliminate errors-in-variables bias, lag-1-inclusive $H^2$ Sobolev smoothing eliminates fake-inertia collinearity, and an active-set QP enforces physical passivity $\mathrm{diag}(\Gamma_v) \ge 0$.

### 1.3 Operator II: Pauli–Krein Indefinite Hankel Theorem
Unsigned Hankel-SVD inspects $`|\lambda_i(H_M)|`$, so a 500-mode thermal bath inflates the apparent rank even at $n_{\mathrm{dark}} = 0$. Instead, we form the FTC static-gauge-quotiented symmetric block-Hankel operator $`\widetilde{\mathcal{K}}_{\mathrm{HK}} = \frac{1}{2} P_\perp (H_{M^{(1)}} + H_{M^{(2)}}) P_\perp`$ (skipping lag 1, $`P_\perp = (I_H - \frac{1}{H}\mathbf{1}\mathbf{1}^\top) \otimes I_{d_v}`$) and split-calibrated null threshold $`\tau_{\mathrm{null}} = \frac{c_\alpha}{2} \|P_\perp(H_{M^{(1)}} - H_{M^{(2)}})P_\perp\|_{\mathrm{op}}`$:
- **Static Gauge Annihilation:** $`P_\perp H_{M_{\mathrm{const}}} P_\perp = 0`$ identically.
- **Bernstein–Widder Bath Positivity:** $`H_{M_{\mathrm{bath}}} = \sum_r (v_r v_r^\top) \otimes C_r \succeq 0 \implies \kappa_-(\widetilde{\mathcal{K}}_{\mathrm{HK}}^{\mathrm{bath}}) = 0`$ for *any* $N_{\mathrm{bath}} \ge 1$.
- **Coherent Dark-Mode Negative Index:** By the half-lag angle-addition identity, each underdamped dark mode factorizes as $`\sec\varphi_m (cc^\top - ss^\top) \otimes S_m`$, injecting a strictly negative Krein eigenvalue certified via $`\hat{n}_{\mathrm{dark}} = \#\{\lambda_i(\widetilde{\mathcal{K}}_{\mathrm{HK}}) < -\tau_{\mathrm{null}}\}`$ and continuous score $`S_{\mathrm{dark}} = -\lambda_{\min}(\widetilde{\mathcal{K}}_{\mathrm{HK}})/\tau_{\mathrm{null}}`$.

### 1.4 Operator III: Kung Purification, Symplectic RTS Observer & `CoupledDarkSincPHS`
Minimal-rank SVD-whitened Kung–Pencil realization separates real overdamped bath poles ($z_b \in (0, 1)$, projected onto PSD residues) from complex-conjugate dark poles $`z_m = e^{(-\alpha_m \pm i\omega_m)\Delta t}`$. A vectorized fixed-interval Rauch–Tung–Striebel (RTS) symplectic observer resolves both the multi-mode rank bottleneck ($`n_{\mathrm{dark}} > d_v`$) and noisy visual poses (reading only raw $\hat{q}_v(t)$ with 3-step train-only EM refinement of $B_{\mathrm{in}}$ and $\beta_z$). `CoupledDarkSincPHS` fits coupled nonlinear Hamiltonians inside the coercive passive port-Hamiltonian cone via an active-set box-constrained ridge QP (Schur complement $`\sum_m k_{vz,m}k_{zv,m}/K_{z,m} \le 0.92 K_v`$) and rolls out via a Picard discrete-gradient integrator conserving coupled energy to $|\Delta H / H| < 10^{-12}$.

### 1.5 Zero-Backprop `DINOv2` Visual Tracking & Non-Abelian Catalyst Switches
- **Frozen `facebook/dinov2-small` Visual Tracking (0 pixel backprop, 0 masks):** Single-pass Early-L3 (parameter-free `LayerNorm`) × Late-L12 co-support suppresses deep ViT attention halos and high-norm background artifact/register patches; 2-fold cross-fitted Marchenko–Pastur bulk-ratio channel selection + equal-variance signed whitened FOBI + 2-pass self-excluded background median + Graph-Laplacian halo deconvolution + zero-phase $5\times 5$ temporal-transport coherence + exact global Viterbi DP sub-patch centroid.
- **Non-Abelian Catalyst Switches:** Pole-free diagonal Padé `[3/3]` $PU(b)$ holonomy ($\lambda = \sqrt{10}$ exact reflections), center-free projective adjoint invariant $`\psi_{PU(b)}(P) = \mathrm{Re}\mathrm{diag}(P D_{\mathrm{reg}} P^H)`$, $O(L)$ $p$-adic VSM tree, and a Wilson-Loop Duhem–Quine active probing crucible.

### 1.6 Component-to-Code Mapping

All stages below run in closed form (linear algebra, convex QP, Kalman smoothing, or Viterbi DP) with zero gradient backpropagation:

| Conceptual Stage | Module (`pauli_ghost/`) | Primary Identifier | Closed-Form / Algorithmic Rule |
| :--- | :--- | :--- | :--- |
| Exact `sinc` RFF & Volterra | `volterra_resolvent` | `SincRFFPotential`, `fit_sinc_volterra` | Exact `sinc` grad + Cholesky |
| Weak-form causal-IV balance | `volterra_resolvent` | `fit_weak_form_volterra` | Hann $W=20$ SBP + IV + passive QP |
| Sliding weak-form (hardware) | `real_hardware` | `fit_sliding_weak_form_volterra` | Analytic $C^4$ window + active-set QP |
| Pauli–Krein Hankel witness | `pauli_krein` | `pauli_krein_hankel` | FTC $`P_\perp H_M P_\perp`$ + split $\tau_{\mathrm{null}}$ |
| Kung–Pencil purification | `pauli_krein` | `kung_pencil_decompose` | SVD shift pencil + PSD bath poles |
| Symplectic RTS observer | `pauli_krein` | `KungSymplecticObserver` | Fixed-interval Kalman smoother |
| Coupled energy rollout | `pauli_krein` | `CoupledDarkSincPHS` | Box QP + Schur + Picard DG |
| Zero-backprop visual tracker | `visual_dark_matter` | `MPFOBIVisualPoseExtractor` | `DINOv2` L3×L12 + MP-FOBI + Viterbi |
| Non-Abelian holonomy & tree | `catalyst_crucible` | `Pade33Holonomy`, `PadicVSM` | Padé `[3/3]` $PU(b)$ + $O(L)$ VSM |
| Active commutator probing | `catalyst_crucible` | `WilsonLoopCrucible` | Wilson-loop Duhem–Quine splits |

---

## 2. Empirical Results (100% Grounded in Archived JSON Logs)

### 2.1 Multi-Physics Dark Counting & Reconstruction Behind a 500-Mode Debye Bath

| Metric (3-Seed Mean on 1× L4) | **PK-GHT (Ours)** | Hankel-SVD | Vis-Only pHS | Vis-Only SINDy |
|---|---:|---:|---:|---:|
| Exact Dark Count Acc. (21 runs, $`n_d \in \{0..3\}`$) | **100.0%** | 14.3% | — | — |
| False Positives at $n_{\mathrm{dark}} = 0$ | **0 / 6** | 6 / 6 | — | — |
| `sinc` Discrete Gradient Max Chain-Rule Err | **3.31e-16** | — | — | — |
| Blind Dark $R^2$ (1D Duffing) | **0.9941** | — | — | — |
| Blind Dark Subspace $R^2$ (2D Kepler) | **0.9761** | — | — | — |
| Kung Observer Subspace $R^2$ ($`n_d = 2, d_v = 1`$) | **0.9762** | — | — | — |
| 200-Step Ringdown Forecast $R^2$ | **0.9958** | — | -0.0407 | -0.0473 |
| Gain over Visible-Only Baseline | — | — | **+103.7 pp** | **+104.3 pp** |

![Multi-Physics Debye Bath and Non-Abelian Catalyst-Switch Summary](paper/figures/suite1_suite3_summary.png)

### 2.2 Occluded Visual Tomography with Frozen `DINOv2` Features (2D and 3D MuJoCo)

In the real 3D MuJoCo rigid-body rig, a completely opaque 3D wall separates a visible articulated robotic arm from a concealed dark pendulum and 3 real overdamped Maxwell damper bodies:
- **Strict 224×224 Zero-Pixel Occlusion Proof:** `max_abs_diff = 0 / 0 / 0` across dark-arm swing `[-0.85, +0.92]` rad, vivid magenta recolor, and geom resize (`0.135 -> 0.22 m`).
- **Real MuJoCo RK4 Physics Proof:** Undamped relative energy drift `8.47e-11`; coupled dark swing `0.6449` rad vs detached `0.0000` rad.

![Real 3D MuJoCo Occluded Rig Views](paper/figures/mujoco_occluded_views.png)

| Metric (3-Seed Mean, Frozen `facebook/dinov2-small` 224×224) | 2D Chaotic Video (`DINOv2`) | 3D MuJoCo Rig (`DINOv2`) |
|---|---:|---:|
| Unsupervised Visual Pose $R^2$ (est. $\sigma_q$) | 0.9908 (0.0577) | **0.9958** (0.0118) |
| Dark-Body Detection AUROC | **1.0000** | **1.0000** |
| Chaotic BG-Shift False Positives ($n_{\mathrm{dark}} = 0$) | **0 / 18** | **0 / 9** |
| Blind Off-Camera Dark Trajectory $R^2$ | **0.9674** | **0.9827** |
| 100-Step Ringdown PK-GHT $R^2$ | **0.9556** | **0.9805** |
| 100-Step Ringdown 1-Body `Sinc-pHS` $R^2$ (Gain) | 0.3013 (+65.4 pp) | -0.0799 (**+106.0 pp**) |
| 100-Step Ringdown Visual MLP $R^2$ (Gain) | 0.3869 (+56.9 pp) | 0.4872 (**+49.3 pp**) |

![Real 3D MuJoCo Dark Reconstruction and Krein Spectrum](paper/figures/mujoco_dark_reconstruction.png)

### 2.3 Hidden Non-Abelian $`S_4/S_5`$ Catalyst-Switched Dark Oscillators

| Metric (3-Seed Mean, $M = 64$ Abelian-Aliased Hypotheses) | Value |
|---|---:|
| Wilson-Loop Crucible Probes to Exact ID (100.0% Acc.) | **6.00** |
| GP-UCB Baseline Probes (Speedup) | 47.23 (**7.87×**) |
| Random Probing Baseline (Speedup) | 62.73 (10.5×) |
| Max Padé `[3/3]` $PU(b)$ Unitary Drift ($T = 4{,}096$) | `2.52e-13` |
| Max $U(1)$ Phase Invariance Error | `8.88e-16` |
| Max $O(L)$ $p$-Adic VSM vs. Dense Cholesky Parity Error | `6.66e-16` |
| Switched Coupled Dark-Sheet Rollout $R^2$ | **0.9655** |
| Unswitched Abelian / Visible-Only `Sinc-pHS` $R^2$ | -0.0958 / 0.2420 |

### 2.4 Off-Resonance Detuning & Coupling Observability Phase Diagram

We evaluate all 36 cells ($`r_\omega \in \{0.50, 0.65, 0.80, 0.90, 1.00, 1.15, 1.35, 1.60, 2.00\} \times k_{\mathrm{dark}} \in \{0.40, 0.80, 1.40, 2.15\}`$, 3 seeds, 200-mode bath, $\sigma_q = 0.03$) plus the complete **5/5-frequency** real-`DINOv2` 3D MuJoCo detuning sweep ($`r_\omega \in \{0.60, 0.80, 1.00, 1.30, 1.70\}`$, 3 seeds per frequency, `budget_stopped=false`, `PASS 10/10`).

![Off-Resonance Detuning Phase Diagram](paper/figures/detuning_phase_diagram.png)

| Regime / Sweep Point | AUROC | FP Rate | Exact Count | Dark $R^2$ | PK $R^2$ | Gain vs. 1B (MLP) |
|---|---:|---:|---:|---:|---:|---:|
| **Analytical Strong Plateau** ($`k_d \ge 1.40, r_\omega \in [0.65, 1.60]`$) | 1.000 | 0.000 | 99.2% | 0.9369 | 0.9184 | **+112.3 pp** |
| **Analytical Strongest Row** ($k_d = 2.15$, all 9 $r_\omega \in [0.50, 2.00]$) | 1.000 | 0.000 | 98.8% | 0.9800 | 0.9588 | **+108.5 pp** |
| **Analytical Weak-Coupling Boundary** ($k_d = 0.40$, all 9 $r_\omega$) | 0.473 | 0.000 | 50.0%* | 0.0000 | 0.9108 | +0.0 pp |
| **3D MuJoCo** $r_\omega = 0.60$ (pose $R^2 = 0.9947$) | 1.000 | 0.000 | 100.0% | 0.9739 | 0.9363 | **+203.4 pp** (+68.6) |
| **3D MuJoCo** $r_\omega = 0.80$ (pose $R^2 = 0.9957$) | 1.000 | 0.000 | 100.0% | 0.9875 | 0.9684 | **+157.6 pp** (+69.1) |
| **3D MuJoCo** $r_\omega = 1.00$ (pose $R^2 = 0.9962$) | 1.000 | 0.000 | 100.0% | 0.9824 | 0.9766 | **+97.7 pp** (+52.6) |
| **3D MuJoCo** $r_\omega = 1.30$ (pose $R^2 = 0.9952$) | 1.000 | 0.000 | 100.0% | 0.9926 | 0.9886 | **+35.3 pp** (+42.9) |
| **3D MuJoCo** $r_\omega = 1.70$ (pose $R^2 = 0.9950$) | 1.000 | 0.000 | 83.3% | 0.9756 | 0.9860 | **+111.6 pp** (+31.7) |
| **3D MuJoCo 5/5 Sweep Mean** (pose $R^2 = 0.9953$) | **1.000** | **0.000** | **96.7%** | **0.9824** | **0.9712** | **+121.1 pp** (+53.0) |

*\*At $k_{\mathrm{dark}} = 0.40$, $A_{\mathrm{dark}} \in [0.032, 0.233]$ falls below the split-calibrated noise floor ($S_{\mathrm{dark}} \in [0.19, 0.40] < 1.0$, weak-far mean `0.246`). `PK-GHT` triggers **0.0%** false positives across all 9 cells and safely falls back to 1-body pHS (`50.0%` exact count = 100% true negatives, 0% hallucinated detections). Overall FP across all 36 analytical cells (324 negative trials) is **0.31%**.*

### 2.5 Real Physical Hardware Validation Across Four Nonlinear Systems (`nonlinearbenchmark.org`, PASS 12/12)

We validate `PK-GHT` on four live real physical hardware datasets from `nonlinearbenchmark.org` (`synthetic_smoke=false`, `12/12` pre-registered gates PASS, `157.8 s` total runtime, `0.02 GB` peak VRAM) against 1-body `Sinc-pHS`, linear state-space (`Linear-SS`), and a converged 1,200-epoch autoregressive `MLP`:

| Hardware Rig (Role) | $\hat{n}_{\mathrm{dark}}$ ($S_{\mathrm{dark}}$) | Primary Metric | **PK-GHT** | 1-Body pHS | Linear-SS | MLP (Conv.) |
|---|---|---|---:|---:|---:|---:|
| **Silverbox** (1-DOF Duffing Ctrl) | **0** (0.882) | Multisine RMSE (mV) ↓ | **0.965** ($R^2$=0.99968) | **0.965** | 7.131 | 2.651 |
| **Silverbox** (Arrow Test) | **0** (0.882) | Arrow RMSE (mV) ↓ | **0.794** ($R^2$=0.99966) | **0.794** | 6.692 | 2.930 |
| **CED** (Hidden Elastic Belt) | **1** (2.628, 9.24 Hz) | Mean RMSE (ticks/s) ↓ | **0.1043** ($R^2$=**0.9425**) | 0.1754 (0.8426) | 0.4128 (-0.0623) | 0.1338 (0.9087) |
| **F-16 GVT** (Right-Wing Forecast) | **7** (83.26, 4 modes) | 200-Step Wing $R^2$ ↑ | **0.9074** (0.3450) | 0.8855 | 0.8898 | -0.2570 |
| **F-16 GVT** (100% Hidden `ch2`) | `{4.74, 6.66, 8.90, 10.32}` Hz | Pure-Force $R^2$ ($a_2$ / $v_2$) ↑ | **0.7719 / 0.7334** | 0.6726 / 0.3594* | — | — |
| **F-16 GVT** (Dark+Vis `ch2`) | 100% Unseen Wingtip | Dark+Vis $R^2$ ($a_2$ / $v_2$) ↑ | **0.7925 / 0.7471** (**+38.8 pp**) | — | — | — |
| **EMPS** (Smooth Friction Stress) | 4 (17.52) | Rollout RMSE (mm) ↓ | 17.08 (0.9566) | 15.18 (0.9657) | 17.75 (0.9532) | 9.91 (0.9854) |
| **EMPS** (+Stribeck Ablation) | 3 (8.53, **2.05×↓**) | Rollout RMSE (mm) ↓ | — | **8.59** ($R^2$=**0.9890**) | 17.75 | 9.91 |

*\*F-16 GVT `vis_only_r2` baseline from right-wing sensor alone; blind `PK-GHT` uses literal `t=0` zero-sensor pure-force dark modes ONLY (RTS dark-only: $a_2 = 0.7238$, $v_2 = 0.7265$; relative wing-to-tip deflection $R^2 = 0.3761$). CED split RMSEs: low-amp `0.0924` ($R^2=0.9307$) and high-amp `0.1161` ($R^2=0.9543$).*

![Real Physical Hardware Benchmark Summary](paper/figures/real_hardware_summary.png)

![F-16 Blind Wingtip Payload Reconstruction](paper/figures/f16_blind_wingtip_reconstruction.png)

---

## 3. Limitations & Scope

1. **Weak-Coupling Observability Floor:** When $`A_{\mathrm{dark}} = k_{\mathrm{dark}}^2/(\omega_{\mathrm{dark}}^2 + k_{\mathrm{dark}}) \lesssim \tau_{\mathrm{null}}`$ (as explicitly mapped at $k_{\mathrm{dark}} = 0.40$), dark modes drop below statistical detectability. `PK-GHT` fails safely with 0% FP and 1-body fallback, but recovering weaker couplings requires longer horizons, lower pose noise, or higher excitation energy.
2. **Smooth Coupled Mechanics vs. Discontinuous Contact-Rich / Deformable Regimes:** Smooth Mori–Zwanzig Volterra kernels assume smooth bilateral coupling; as confirmed by the real EMPS hardware stress test (Section 2.5), discontinuous Coulomb/Stribeck friction inflates smooth Krein inertia (`17.08 mm`, `S_dark = 17.52`), whereas adding a single smooth Stribeck term cuts `S_dark` `2.05×` (`8.53`) and reduces error to `8.59 mm` (beating converged MLP `9.91 mm`). General unilateral impacts or continuum elasticity require hybrid or PDE extensions.
3. **Real Physical-Camera Video & Modal Gauge:** While `PK-GHT` is validated on four real aircraft/electromechanical hardware sensor streams (Section 2.5) and rendered 3D MuJoCo video (Section 2.2), deploying the monocular `DINOv2` pipeline on a real physical-camera tabletop video rig remains future work. Unsupervised MP-FOBI assumes a single dominant controllable foreground object without severe visible-body self-occlusion, and blind hidden trajectories are identifiable up to modal affine/orthogonal gauge.
4. **Rest-Quenched Active Probing Assumption:** Exact zero-truncation Volterra identification assumes rest-quenched probing bursts with known actuation $u(t)$ (or continuous forced excitations via sliding weak-form balance); purely passive unforced observational settings require fluctuation–dissipation or blind input deconvolution extensions.

---

## 4. Verification & Compute Footprint

- **Peak VRAM / Runtime:** `0.78 GB` / `328.8 s` (500-mode Debye bath, 2D `DINOv2`, and non-Abelian catalyst suite on 1× L4); `0.72 GB` / `1491.2 s` (3D MuJoCo occluded benchmark + 36-cell phase diagram + complete 5/5 real-`DINOv2` MuJoCo sweep merged via `--only-mujoco-sweep --merge-into`, `budget_exhausted=false`, `10/10` gates PASS); `0.02 GB` / `157.8 s` (four live physical hardware benchmarks from `nonlinearbenchmark.org`, `synthetic_smoke=false`, `12/12` gates PASS).
- **Automated Grounding Check:** `python -u scripts/verify_paper_numbers.py` verifies LaTeX brace/environment balance, all 36 citations in `paper/references.bib`, all figures in `paper/figures/`, and exact numerical agreement against all three JSON logs (`kill_test_v3_results.json`, `mujoco_and_sweep_results.json`, `real_hardware_benchmark_results.json`).

"""Multi-Physics Dark-Sector Simulators (Suite 1 & shared physics primitives).

Simulates visible nonlinear canonical ports (d_v in {1, 2}: 1D Duffing or 2D Duffing/Kepler
central-force oscillator) coupled simultaneously to:
  - N_bath = 500 viscoelastic Debye thermal bath modes (strictly passive Bernstein-Widder bath),
  - n_dark in {0, 1, 2, 3} unobserved nonlinear symplectic dark bodies ("Pauli ghosts") with
    ZERO sensors on dark states or bath modes.

Uses symplectic Velocity-Verlet sub-stepping with exact exponential bath integration.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class MultiPhysicsDarkEnv:
    """Configuration for a multi-physics visible + 500-mode Debye bath + dark-body system."""

    d_v: int = 1
    n_dark: int = 1
    n_bath: int = 500
    potential: str = "duffing"  # "duffing" or "kepler" (for d_v=2)
    dt_sub: float = 0.02
    substeps: int = 4
    gamma_v: float = 0.08
    bath_strength: float = 0.75
    beta_z: float = 0.25
    noise_std: float = 1e-3

    @property
    def dt(self) -> float:
        return self.dt_sub * self.substeps

    def _dark_params(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (omega0 [n_dark], K_d [d_v, n_dark]) for n_dark in {0, 1, 2, 3}."""
        nd = int(self.n_dark)
        if nd == 0:
            return np.zeros(0, dtype=np.float64), np.zeros((self.d_v, 0), dtype=np.float64)
        om_pool = np.array([1.45, 2.55, 3.65, 4.80], dtype=np.float64)[:nd]
        kd_mag = np.array([1.35, 2.05, 2.95, 3.60], dtype=np.float64)[:nd]
        if self.d_v == 1:
            K_d = kd_mag[None, :]
        else:
            # Distinct coupling directions across visible ports for d_v >= 2
            angles = np.linspace(0.25, 0.25 + np.pi * (nd - 1) / max(nd, 2), nd)
            K_d = np.zeros((self.d_v, nd), dtype=np.float64)
            for m in range(nd):
                K_d[0, m] = kd_mag[m] * np.cos(angles[m])
                K_d[1, m] = kd_mag[m] * np.sin(angles[m])
        return om_pool, K_d

    def _vis_potential_force(self, qv: np.ndarray) -> np.ndarray:
        """Conservative visible force -grad H_v(q_v) for Duffing (1D/2D) or regularized Kepler (2D)."""
        if self.d_v == 1 or self.potential == "duffing":
            if self.d_v == 1:
                return -(1.10 * qv + 0.35 * (qv ** 3))
            # Coupled 2D anisotropic Duffing
            r2 = np.sum(qv ** 2, axis=-1, keepdims=True)
            k_diag = np.array([1.10, 1.35], dtype=np.float64)[None, :]
            return -(k_diag * qv + 0.30 * r2 * qv)
        elif self.potential == "kepler":
            # Softened central-force Kepler-like well: V(q) = -mu / sqrt(|q|^2 + a^2) + 0.5*k_trap*|q|^2
            r2 = np.sum(qv ** 2, axis=-1, keepdims=True)
            a2 = 1.25
            mu = 1.60
            k_trap = 0.65
            return -(mu * qv / ((r2 + a2) ** 1.5) + k_trap * qv)
        raise ValueError(f"Unknown potential '{self.potential}'")

    def simulate(
        self,
        n_episodes: int = 36,
        n_steps: int = 74,
        amp: float = 0.60,
        ringdown: bool = False,
        drive_steps: int = 18,
        beta_z: float | None = None,
        noise_std: float | None = None,
        seed: int = 1,
    ) -> dict[str, np.ndarray | float]:
        """Simulate E rest-quenched trajectories with 500-mode Debye bath and n_dark invisible bodies."""
        rg = np.random.default_rng(seed)
        E, N, d_v = int(n_episodes), int(n_steps), int(self.d_v)
        nd = int(self.n_dark)
        dt_s = self.dt_sub
        dt = self.dt
        bz = self.beta_z if beta_z is None else float(beta_z)
        ns = self.noise_std if noise_std is None else float(noise_std)

        # 500-mode viscoelastic Debye thermal bath (strictly positive relaxation spectrum)
        lam_b = np.geomspace(0.3, 8.5, self.n_bath)
        k_b = self.bath_strength * (lam_b ** 0.25) / float(self.n_bath)
        ez = np.exp(-lam_b * dt_s)[None, None, :]  # (1, 1, n_bath)

        om0, K_d = self._dark_params()  # om0: (nd,), K_d: (d_v, nd)
        # Coupling norm squared per dark mode (ensures positive-definite harmonic interaction 0.5*||k_d . qv - qz||^2)
        if nd > 0:
            kd_norm = np.linalg.norm(K_d, axis=0)  # (nd,)
            kd_unit = K_d / np.maximum(kd_norm[None, :], 1e-12)  # (d_v, nd)
        else:
            kd_norm = np.zeros(0, dtype=np.float64)
            kd_unit = np.zeros((d_v, 0), dtype=np.float64)

        if ringdown:
            U = np.zeros((E, N, d_v), dtype=np.float64)
            ds = min(int(drive_steps), N)
            tg = np.arange(ds, dtype=np.float64)[None, :, None] * dt
            phases = rg.uniform(0.0, 2.0 * np.pi, size=(E, 1, d_v))
            freqs = rg.uniform(1.35, 2.15, size=(1, 1, d_v))
            U[:, :ds, :] = amp * np.sin(freqs * tg + phases)
        else:
            U = amp * rg.normal(0.0, 1.0, size=(E, N, d_v))

        qv = np.zeros((E, d_v), dtype=np.float64)
        pv = np.zeros((E, d_v), dtype=np.float64)
        w = np.zeros((E, d_v, self.n_bath), dtype=np.float64)
        qz = np.zeros((E, nd), dtype=np.float64)
        pz = np.zeros((E, nd), dtype=np.float64)

        Qs = np.zeros((E, N, d_v), dtype=np.float64)
        Ps = np.zeros((E, N, d_v), dtype=np.float64)
        QZs = np.zeros((E, N, nd), dtype=np.float64)
        PZs = np.zeros((E, N, nd), dtype=np.float64)

        for k in range(N):
            Qs[:, k, :] = qv
            Ps[:, k, :] = pv
            if nd > 0:
                QZs[:, k, :] = qz
                PZs[:, k, :] = pz
            ut = U[:, k, :]

            for _ in range(self.substeps):
                # Bath force: -sum_r k_b[r] * (qv - w_r)
                fb = -np.sum(k_b[None, None, :] * (qv[:, :, None] - w), axis=-1)
                if nd > 0:
                    # Interaction potential: 0.5 * sum_m kd_norm[m] * (kd_unit[:,m]^T qv - qz_m)^2
                    # Force on qv: -sum_m kd_norm[m] * (proj_m - qz_m) * kd_unit[:,m]
                    # Force on qz_m: +kd_norm[m] * (proj_m - qz_m) - om0[m]^2 * qz_m - bz * qz_m^3
                    proj = qv @ kd_unit  # (E, nd)
                    diff = proj - qz     # (E, nd)
                    fd_v = -(diff * kd_norm[None, :]) @ kd_unit.T
                    fd_z = diff * kd_norm[None, :] - (om0[None, :] ** 2) * qz - bz * (qz ** 3)
                else:
                    fd_v = 0.0
                    fd_z = np.zeros((E, 0), dtype=np.float64)

                fv = self._vis_potential_force(qv) - self.gamma_v * pv + ut + fb + fd_v
                pvh = pv + 0.5 * dt_s * fv
                pzh = pz + 0.5 * dt_s * fd_z

                qvn = qv + dt_s * pvh
                qzn = qz + dt_s * pzh
                # Exact exponential integration for overdamped bath modes
                w = ez * w + (1.0 - ez) * (0.5 * (qv + qvn))[:, :, None]

                fbn = -np.sum(k_b[None, None, :] * (qvn[:, :, None] - w), axis=-1)
                if nd > 0:
                    proj_n = qvn @ kd_unit
                    diff_n = proj_n - qzn
                    fd_vn = -(diff_n * kd_norm[None, :]) @ kd_unit.T
                    fd_zn = diff_n * kd_norm[None, :] - (om0[None, :] ** 2) * qzn - bz * (qzn ** 3)
                else:
                    fd_vn = 0.0
                    fd_zn = np.zeros((E, 0), dtype=np.float64)

                fvn = self._vis_potential_force(qvn) - self.gamma_v * pvh + ut + fbn + fd_vn
                pv = pvh + 0.5 * dt_s * fvn
                pz = pzh + 0.5 * dt_s * fd_zn
                qv, qz = qvn, qzn

        Q_obs = Qs + rg.normal(0.0, ns * 0.2, size=Qs.shape)
        P_obs = Ps + rg.normal(0.0, ns, size=Ps.shape)
        return {
            "Q": Q_obs,
            "P": P_obs,
            "Q_clean": Qs,
            "P_clean": Ps,
            "U": U,
            "Q_dark": QZs,
            "P_dark": PZs,
            "dt": dt,
        }


def simulate_multiphysics_episodes(
    d_v: int = 1,
    n_dark: int = 1,
    n_bath: int = 500,
    potential: str = "duffing",
    n_episodes: int = 36,
    n_steps: int = 74,
    amp: float = 0.60,
    ringdown: bool = False,
    drive_steps: int = 18,
    beta_z: float = 0.25,
    noise_std: float = 1e-3,
    seed: int = 1,
) -> dict[str, np.ndarray | float]:
    """Convenience wrapper for MultiPhysicsDarkEnv.simulate."""
    env = MultiPhysicsDarkEnv(
        d_v=d_v,
        n_dark=n_dark,
        n_bath=n_bath,
        potential=potential,
        beta_z=beta_z,
        noise_std=noise_std,
    )
    return env.simulate(
        n_episodes=n_episodes,
        n_steps=n_steps,
        amp=amp,
        ringdown=ringdown,
        drive_steps=drive_steps,
        seed=seed,
    )

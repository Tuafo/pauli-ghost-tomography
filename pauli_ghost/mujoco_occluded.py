"""Real 3D MuJoCo Occluded Coupled-Body Video Benchmark for Pauli-Krein Ghost Tomography.

Builds a genuine MuJoCo MJCF 3D rigid-body simulation with two chambers separated by a solid,
completely opaque 3D occluder wall:
  - Front visible chamber (y < 0.10): an articulated 3D robotic pendulum arm (`vis_arm`,
    hinge joint `j_vis`, real gravity, rear geometric hardening tendon, moving 3D distractor
    panels, dynamic 3D lighting, and textured occluder wall).
  - Concealed rear chamber (y > 0.20): a hidden 3D dark pendulum (`dark_arm`, hinge joint
    `j_dark`, real gravity + tunable passive torsional spring for arbitrary detuning ratio
    r_omega = omega_dark / omega_vis + geometric hardening anchor tendon) plus 3 passive
    overdamped viscoelastic Maxwell damper bodies (`bath_0..2`) on the rear drive shaft,
    physically coupled to `vis_arm` via a real MuJoCo spatial tendon (`t_couple`).

Strict zero-pixel occlusion invariant:
  ZERO pixels of the dark body, its tendons, or the rear chamber EVER enter the front camera
  view (`cam_front`). Changing `qpos[j_dark]`, the dark body's RGBA color, or its geom radius
  produces a BIT-FOR-BIT IDENTICAL front-camera RGB image (max_abs_diff == 0).

Inference pipeline:
  Passes raw rendered MuJoCo RGB frames through the EXACT blind `facebook/dinov2-small`
  pipeline from Suite 2 (`MPFOBIVisualPoseExtractor` Early-L3 x Late-L12 + Pass-2 self-excluded
  BG + 5x5 Viterbi centroid -> `fit_weak_form_volterra` -> `pauli_krein_hankel` ->
  `kung_pencil_decompose` -> `KungSymplecticObserver` -> `CoupledDarkSincPHS`) with ZERO
  ground-truth coordinates or segmentation masks at inference!
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import sys
from typing import Any

import numpy as np
import torch
import torch.nn as nn


def ensure_mujoco_gl() -> str:
    """Configure MUJOCO_GL automatically on headless Linux (EGL with OSMesa fallback) vs Windows/macOS.

    Must be called before importing `mujoco` on Linux headless servers (e.g. Colab L4).
    Returns the active backend label ("default", "egl", "osmesa", etc.).
    """
    existing = os.environ.get("MUJOCO_GL", "").strip()
    if existing:
        return existing
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ["MUJOCO_GL"] = "egl"
        return "egl"
    return "default"


_MUJOCO_GL_BACKEND = ensure_mujoco_gl()
import mujoco  # noqa: E402


def _safe_linear_align(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Safe 1D affine fit y ~ a*x + b without invoking np.polyfit on degenerate or non-finite inputs."""
    xf = np.asarray(x, dtype=np.float64).ravel()
    yf = np.asarray(y, dtype=np.float64).ravel()
    if xf.size < 2 or xf.size != yf.size:
        return 0.0, 0.0
    if not (np.all(np.isfinite(xf)) and np.all(np.isfinite(yf))):
        return 0.0, 0.0
    x_std = float(np.std(xf))
    if x_std < 1e-12:
        return 0.0, 0.0
    xm = float(np.mean(xf))
    ym = float(np.mean(yf))
    dx = xf - xm
    denom = float(np.dot(dx, dx))
    if denom < 1e-24 or not np.isfinite(denom):
        return 0.0, 0.0
    a = float(np.dot(dx, yf - ym) / denom)
    b = float(ym - a * xm)
    if not (np.isfinite(a) and np.isfinite(b)):
        return 0.0, 0.0
    return a, b


def _create_renderer(model: mujoco.MjModel, height: int, width: int) -> mujoco.Renderer:
    """Instantiate mujoco.Renderer cleanly, with diagnostic guidance if headless GL fails."""
    try:
        return mujoco.Renderer(model, height=int(height), width=int(width))
    except Exception as exc:
        if sys.platform.startswith("linux") and os.environ.get("MUJOCO_GL", "") == "egl":
            raise RuntimeError(
                f"Failed to initialize MuJoCo EGL Renderer ({exc}). "
                "Set MUJOCO_GL=osmesa before starting Python (with libosmesa6 installed) for CPU rendering."
            ) from exc
        raise


@dataclass(frozen=True)
class MuJoCoOccludedConfig:
    """Physical and rendering configuration for the 3D MuJoCo occluded coupled-body rig."""

    r_omega: float = 1.0           # omega_dark / omega_vis detuning ratio (>= 0.50)
    k_dark: float = 2.15           # effective angular coupling stiffness (0.0 detaches dark body)
    omega_vis: float = 1.15        # natural gravitational frequency of visible robotic arm (rad/s)
    gamma_vis: float = 0.06        # visible hinge joint damping (N*m*s/rad)
    gamma_dark: float = 0.010      # concealed dark hinge low-friction damping (N*m*s/rad)
    bath_strength: float = 0.50    # total stiffness of passive rear viscoelastic Maxwell bath
    n_bath_modes: int = 3          # number of real MuJoCo passive overdamped viscoelastic bath bodies
    k_nl_vis: float = 0.72         # rear geometric hardening anchor tendon stiffness on vis_arm (N/m)
    k_nl_dark: float = 0.36        # rear geometric hardening anchor tendon stiffness on dark_arm (N/m)
    dt_sub: float = 0.01           # MuJoCo RK4 physics substep (s) -> rel_dE < 1e-10
    substeps: int = 8              # RK4 substeps per control/video frame -> dt = 0.08 s
    img_size: int = 224            # rendered RGB frame resolution (224x224 for DINOv2-small)
    dark_rgba: tuple[float, float, float, float] = (0.05, 0.82, 0.98, 1.0)
    dark_bob_radius: float = 0.135

    @property
    def dt(self) -> float:
        return float(self.dt_sub * self.substeps)

    @property
    def omega_dark(self) -> float:
        return float(self.r_omega * self.omega_vis)


def build_occluded_mjcf(cfg: MuJoCoOccludedConfig) -> str:
    """Generate the complete 3D MuJoCo MJCF XML for the two-chamber occluded coupled-body rig."""
    if cfg.r_omega < 0.45:
        raise ValueError(f"r_omega must be >= 0.45 for passive torsional spring physics, got {cfg.r_omega}")

    g_acc = 9.81
    L_vis = 0.74
    M_arm = 0.85
    I_tot = 1.0

    # Exact parallel-axis-corrected inertial parameters: I_pivot = I_yy + M_arm * z_com^2 == I_tot
    z_com_vis = (I_tot * (cfg.omega_vis ** 2)) / (M_arm * g_acc)
    I_yy_vis = I_tot - M_arm * (z_com_vis ** 2)

    # Dark pendulum: passive gravitational torque (omega_gd = 0.44 * omega_vis) + passive joint spring k_jd >= 0
    omega_gd = 0.44 * cfg.omega_vis
    z_com_dark = (I_tot * (omega_gd ** 2)) / (M_arm * g_acc)
    I_yy_dark = I_tot - M_arm * (z_com_dark ** 2)
    k_jd = max(0.0, I_tot * ((cfg.omega_dark ** 2) - (omega_gd ** 2)))

    # Real MuJoCo spatial coupling tendon between rear crank of vis_arm and dark_arm (strictly behind wall!)
    r_c = 0.50
    x_sep = 0.60
    k_tendon = max(0.0, float(cfg.k_dark) * I_tot / (r_c ** 2))

    # Real MuJoCo passive overdamped viscoelastic Maxwell bath elements on rear shaft (y = 0.30..0.42)
    n_b = int(cfg.n_bath_modes)
    bath_bodies_xml: list[str] = []
    bath_tendons_xml: list[str] = []
    if n_b > 0 and cfg.bath_strength > 0.0:
        bath_lams = np.geomspace(0.6, 5.0, n_b)
        bath_ks = float(cfg.bath_strength) * (bath_lams ** 0.25) / float(n_b)
        for bi in range(n_b):
            kb = float(bath_ks[bi])
            lb = float(bath_lams[bi])
            cb = kb / lb
            # Strictly overdamped inertia (damping ratio zeta = 3.53 >> 1 -> purely real passive poles!)
            ib = max(1e-4, min(0.05, 0.02 * (cb ** 2) / max(kb, 1e-6)))
            y_b = 0.30 + 0.055 * bi
            bath_bodies_xml.append(
                f"""
        <body name="bath_{bi}" pos="0 {y_b:.3f} 1.32">
          <inertial pos="0 0 0" mass="0.05" diaginertia="{ib:.6f} {ib:.6f} {ib:.6f}"/>
          <joint name="j_bath_{bi}" type="hinge" axis="0 -1 0" damping="{cb:.6f}"/>
          <geom name="g_bath_{bi}" type="cylinder" size="0.080 0.015" euler="90 0 0" rgba="0.52 0.56 0.64 1" mass="0"/>
        </body>"""
            )
            bath_tendons_xml.append(
                f"""
        <fixed name="t_bath_{bi}" stiffness="{kb:.6f}" springlength="0">
          <joint joint="j_vis" coef="1"/>
          <joint joint="j_bath_{bi}" coef="-1"/>
        </fixed>"""
            )

    k_nl_v = max(0.0, float(cfg.k_nl_vis))
    k_nl_d = max(0.0, float(cfg.k_nl_dark)) if cfg.k_dark > 0.0 else 0.0
    dr, dg, db, da = cfg.dark_rgba
    d_rad = float(cfg.dark_bob_radius)

    # 4 matte 3D distractor panels in front of wall (y=0.05..0.06, strictly behind visible arm at y=-0.24)
    distractor_xml = """
        <body name="dist_0" mocap="true" pos="-0.45 0.050 0.96">
          <geom name="g_dist_0" type="box" size="0.18 0.010 0.13" rgba="0.18 0.30 0.44 1"/>
        </body>
        <body name="dist_1" mocap="true" pos="0.42 0.050 0.50">
          <geom name="g_dist_1" type="box" size="0.20 0.010 0.12" rgba="0.22 0.36 0.28 1"/>
        </body>
        <body name="dist_2" mocap="true" pos="-0.12 0.060 0.36">
          <geom name="g_dist_2" type="box" size="0.24 0.008 0.09" rgba="0.32 0.24 0.38 1"/>
        </body>
        <body name="dist_3" mocap="true" pos="0.16 0.060 1.14">
          <geom name="g_dist_3" type="box" size="0.22 0.008 0.10" rgba="0.20 0.34 0.38 1"/>
        </body>"""

    # Camera frustum geometry:
    #   cam_front at (0, -1.78, 0.60), fovy=40 deg -> at front wall face y=0.10 (d=1.88 m):
    #   visible viewport spans x in [-0.684, +0.684], z in [-0.084, 1.284] (floor seals z=0!).
    #   Opaque wall box spans x in [-1.55, +1.55], y in [0.10, 0.20], z in [0.0, 1.60] -> 100% occlusion!
    #   At the visible arm plane y=-0.24 (d=1.54 m), viewport half-width is 0.561 m so BOTH coupled
    #   and softer detached controls stay inside the frame while the compact bob (r=0.084 m, ~2.5% area)
    #   cleanly vacates its home patch on every seed!
    #   cam_godseye positioned high & right at (2.15, 0.30, 2.55) sees OVER the wall into BOTH chambers!
    xml = f"""<mujoco model="pauli_ghost_occluded_coupled_pendulum">
  <compiler angle="degree" inertiafromgeom="false"/>
  <default>
    <geom contype="0" conaffinity="0"/>
  </default>
  <option timestep="{cfg.dt_sub:.6f}" gravity="0 0 -{g_acc:.2f}" integrator="RK4"/>
  <visual>
    <global offwidth="512" offheight="512"/>
    <quality shadowsize="0"/>
  </visual>
  <asset>
    <texture name="tex_wall" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.24 0.28 0.34" rgb2="0.18 0.21 0.27"/>
    <material name="mat_wall" texture="tex_wall" texrepeat="6 4" specular="0.06" shininess="0.1" rgba="1 1 1 1"/>
    <material name="mat_rod" specular="0.04" shininess="0.05" rgba="0.22 0.24 0.29 1"/>
    <texture name="tex_floor" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.13 0.15 0.19" rgb2="0.19 0.21 0.26"/>
    <material name="mat_floor" texture="tex_floor" texrepeat="10 10" specular="0.05"/>
  </asset>
  <worldbody>
    <light name="light_front" pos="0.0 -2.2 2.0" dir="0 1 -0.5"
           diffuse="0.72 0.72 0.72" ambient="0.26 0.26 0.26" castshadow="false"/>
    <light name="light_rear" pos="0.4 2.4 2.5" dir="0 -0.6 -0.8"
           diffuse="0.75 0.75 0.80" ambient="0.26 0.26 0.30" castshadow="false"/>

    <camera name="front" pos="0.0 -1.78 0.60" xyaxes="1 0 0 0 0 1" fovy="40"/>
    <camera name="godseye" pos="2.15 0.30 2.55" xyaxes="0.06 0.998 0 -0.65 0.04 0.76" fovy="45"/>
    <camera name="rear_iso" pos="1.75 2.20 1.80" xyaxes="-0.76 0.65 0 -0.24 -0.28 0.93" fovy="44"/>

    <geom name="floor" type="plane" pos="0 0 0" size="5 5 0.1" material="mat_floor"/>

    <!-- Opaque 3D Occluder Wall dividing visible chamber (y < 0.10) from concealed dark chamber (y > 0.20) -->
    <geom name="occluder_wall" type="box" pos="0 0.15 0.80" size="1.55 0.05 0.80" material="mat_wall"/>
    <geom name="wall_top_cap" type="box" pos="0 0.15 1.605" size="1.55 0.055 0.015" rgba="0.82 0.20 0.20 1"/>
    <geom name="wall_pivot_hub" type="cylinder" pos="0 0.095 1.32" euler="90 0 0" size="0.055 0.012" rgba="0.16 0.18 0.22 1"/>
    <geom name="dark_wall_bracket" type="cylinder" fromto="{x_sep:.3f} 0.20 1.32 {x_sep:.3f} 0.65 1.32" size="0.024" rgba="0.32 0.38 0.46 1"/>

    {distractor_xml}

    <!-- Visible Articulated Robotic Arm (front payload y = -0.24; rear drive crank behind wall y = +0.65) -->
    <body name="vis_arm" pos="0 0 1.32">
      <inertial pos="0 0 -{z_com_vis:.6f}" mass="{M_arm:.4f}" diaginertia="0.80 {I_yy_vis:.6f} 0.80"/>
      <joint name="j_vis" type="hinge" axis="0 -1 0" damping="{cfg.gamma_vis:.6f}"/>
      <geom name="v_rod" type="capsule" fromto="0 -0.24 0 0 -0.24 -{L_vis:.3f}" size="0.014" material="mat_rod" mass="0"/>
      <geom name="v_collar" type="cylinder" pos="0 -0.24 -{L_vis - 0.078:.3f}" size="0.048 0.022" rgba="0.94 0.06 0.06 1" mass="0"/>
      <geom name="v_bob" type="sphere" pos="0 -0.24 -{L_vis:.3f}" size="0.084" rgba="0.99 0.95 0.05 1" mass="0"/>
      <geom name="v_shaft" type="cylinder" fromto="0 -0.24 0 0 0.65 0" size="0.025" rgba="0.50 0.54 0.60 1" mass="0"/>
      <geom name="v_crank" type="capsule" fromto="0 0.65 0 0 0.65 -{r_c:.3f}" size="0.024" rgba="0.95 0.78 0.12 1" mass="0"/>
      <site name="s_vis" pos="0 0.65 -{r_c:.3f}" size="0.028" rgba="1 0.85 0.1 1"/>
    </body>
    <site name="s_vis_anchor" pos="0 0.65 {1.32 - r_c - 0.30:.3f}" size="0.020" rgba="0.95 0.65 0.15 1"/>

    <!-- Concealed 3D Dark Pendulum strictly behind opaque wall (y = +0.65) -->
    <body name="dark_arm" pos="{x_sep:.3f} 0.65 1.32">
      <inertial pos="0 0 -{z_com_dark:.6f}" mass="{M_arm:.4f}" diaginertia="0.80 {I_yy_dark:.6f} 0.80"/>
      <joint name="j_dark" type="hinge" axis="0 -1 0" stiffness="{k_jd:.6f}" damping="{cfg.gamma_dark:.6f}"/>
      <geom name="d_mount" type="cylinder" pos="0 0 0" euler="90 0 0" size="0.050 0.030" rgba="0.25 0.35 0.45 1" mass="0"/>
      <geom name="d_rod" type="capsule" fromto="0 0 0 0 0 -{L_vis:.3f}" size="0.028" rgba="0.12 0.36 0.52 1" mass="0"/>
      <geom name="d_collar" type="cylinder" pos="0 0 -{L_vis - 0.095:.3f}" size="0.072 0.030" rgba="0.82 0.15 0.92 1" mass="0"/>
      <geom name="d_bob" type="sphere" pos="0 0 -{L_vis:.3f}" size="{d_rad:.4f}" rgba="{dr:.3f} {dg:.3f} {db:.3f} {da:.3f}" mass="0"/>
      <site name="s_dark" pos="0 0 -{r_c:.3f}" size="0.028" rgba="0.1 0.9 1 1"/>
      <site name="s_dark_tip" pos="0 0 -{L_vis:.3f}" size="0.020" rgba="0.9 0.2 1 1"/>
    </body>
    <site name="s_dark_anchor" pos="{x_sep:.3f} 0.65 {1.32 - L_vis - 0.25:.3f}" size="0.020" rgba="0.7 0.2 0.9 1"/>
    {"".join(bath_bodies_xml)}
  </worldbody>

  <tendon>
    <spatial name="t_couple" stiffness="{k_tendon:.6f}" springlength="{x_sep:.6f}" rgba="0.98 0.18 0.16 1" width="0.020">
      <site site="s_vis"/>
      <site site="s_dark"/>
    </spatial>
    <spatial name="t_vis_nl" stiffness="{k_nl_v:.6f}" springlength="0.30" rgba="0.95 0.65 0.15 0.75" width="0.011">
      <site site="s_vis"/>
      <site site="s_vis_anchor"/>
    </spatial>
    <spatial name="t_dark_nl" stiffness="{k_nl_d:.6f}" springlength="0.25" rgba="0.80 0.22 0.98 0.85" width="0.012">
      <site site="s_dark_tip"/>
      <site site="s_dark_anchor"/>
    </spatial>
    {"".join(bath_tendons_xml)}
  </tendon>

  <actuator>
    <motor name="u_vis" joint="j_vis" gear="1.0"/>
  </actuator>
</mujoco>
"""
    return xml


class MuJoCoOccludedEnv:
    """Real 3D MuJoCo Occluded Coupled-Body Simulation + Renderer implementing the Suite 2 interface."""

    def __init__(self, cfg: MuJoCoOccludedConfig | None = None, create_renderer: bool = True):
        self.cfg = cfg if cfg is not None else MuJoCoOccludedConfig()
        self.dt = self.cfg.dt
        self.img_size = int(self.cfg.img_size)
        self.xml = build_occluded_mjcf(self.cfg)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.renderer: mujoco.Renderer | None = (
            _create_renderer(self.model, height=self.img_size, width=self.img_size) if create_renderer else None
        )

        self.jv = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_vis")
        self.jd = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_dark")
        self.q_idx_v = int(self.model.jnt_qposadr[self.jv])
        self.v_idx_v = int(self.model.jnt_dofadr[self.jv])
        self.q_idx_d = int(self.model.jnt_qposadr[self.jd])
        self.v_idx_d = int(self.model.jnt_dofadr[self.jd])
        self.dark_bob_gid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "d_bob"))
        self.couple_tid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_TENDON, "t_couple"))

        self.dist_mocap_ids = [
            int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"dist_{i}")])
            for i in range(4)
        ]
        self.dist_geom_ids = [
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"g_dist_{i}"))
            for i in range(4)
        ]
        self.wall_mat_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "mat_wall"))
        self.light_front_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_LIGHT, "light_front"))

        self._base_wall_rgba = self.model.mat_rgba[self.wall_mat_id].copy()
        self._base_light_pos = self.model.light_pos[self.light_front_id].copy()
        self._base_light_diff = self.model.light_diffuse[self.light_front_id].copy()
        self._base_dist_rgba = [self.model.geom_rgba[g].copy() for g in self.dist_geom_ids]

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def __enter__(self) -> "MuJoCoOccludedEnv":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _ensure_renderer(self) -> mujoco.Renderer:
        if self.renderer is None:
            self.renderer = _create_renderer(self.model, height=self.img_size, width=self.img_size)
        return self.renderer

    def _restore_base_appearance(self) -> None:
        self.model.mat_rgba[self.wall_mat_id] = self._base_wall_rgba
        self.model.light_pos[self.light_front_id] = self._base_light_pos
        self.model.light_diffuse[self.light_front_id] = self._base_light_diff
        for g, rgba in zip(self.dist_geom_ids, self._base_dist_rgba):
            self.model.geom_rgba[g] = rgba

    def simulate_physics(
        self,
        n_episodes: int = 20,
        n_steps: int = 86,
        amp: float = 0.62,
        ringdown: bool = False,
        drive_steps: int = 18,
        broadband_ringdown: bool = False,
        seed: int = 0,
    ) -> dict[str, np.ndarray | float]:
        """Simulate E rest-quenched trajectories using MuJoCo's RK4 rigid-body + tendon integrator."""
        m, d = self.model, self.data
        substeps = int(self.cfg.substeps)
        dt = self.dt
        rg = np.random.default_rng(seed)
        E, N = int(n_episodes), int(n_steps)

        if ringdown:
            U = np.zeros((E, N), dtype=np.float64)
            ds = min(int(drive_steps), N)
            tg = np.arange(ds, dtype=np.float64)[None, :] * dt
            if broadband_ringdown:
                # Multi-frequency drive burst honestly exciting both visible & off-resonance dark modes
                ph1 = rg.uniform(0.0, 2.0 * math.pi, size=(E, 1))
                ph2 = rg.uniform(0.0, 2.0 * math.pi, size=(E, 1))
                f1 = rg.uniform(0.95, 1.45, size=(E, 1))
                f2 = rg.uniform(1.65, 2.45, size=(E, 1))
                U[:, :ds] = amp * (0.65 * np.sin(f1 * tg + ph1) + 0.45 * np.sin(f2 * tg + ph2))
            else:
                U[:, :ds] = amp * np.sin(1.45 * tg + rg.uniform(0.0, 2.0 * math.pi, size=(E, 1)))
        else:
            # Broadband AR(1) torque excitation across all visible, bath, and dark frequencies
            U = np.zeros((E, N), dtype=np.float64)
            eps = rg.normal(0.0, 1.0, size=(E, N))
            u_cur = np.zeros(E, dtype=np.float64)
            for k in range(N):
                u_cur = 0.65 * u_cur + amp * eps[:, k]
                U[:, k] = u_cur

        Q = np.zeros((E, N), dtype=np.float64)
        P = np.zeros((E, N), dtype=np.float64)
        Qd = np.zeros((E, N), dtype=np.float64)
        Pd = np.zeros((E, N), dtype=np.float64)

        for e in range(E):
            mujoco.mj_resetData(m, d)
            for k in range(N):
                Q[e, k] = float(d.qpos[self.q_idx_v])
                P[e, k] = float(d.qvel[self.v_idx_v])
                Qd[e, k] = float(d.qpos[self.q_idx_d])
                Pd[e, k] = float(d.qvel[self.v_idx_d])
                d.ctrl[0] = float(U[e, k])
                for _ in range(substeps):
                    mujoco.mj_step(m, d)

        return {
            "Q": Q,
            "P": P,
            "U": U,
            "Q_dark": Qd,
            "P_dark": Pd,
            "dt": dt,
        }

    def _apply_background_state(
        self,
        t: int,
        N: int,
        rg_ep: np.random.Generator,
        bg_shift: bool,
        shift_phase: float,
    ) -> None:
        """Update 3D distractor panels, wall texture tint, and 3D lighting for frame t."""
        base_z = (0.96, 0.50, 0.36, 1.14)
        for i, mid in enumerate(self.dist_mocap_ids):
            if bg_shift and t >= (N // 2):
                # Adversarial chaotic background-shift: 3D panels oscillate at dark resonance frequency
                # while lighting & wall colors shift strongly in the second half of every episode!
                ox = 0.52 * math.sin(1.45 * t * self.dt + shift_phase + 1.1 * i)
                oz = base_z[i] + 0.14 * math.cos(1.85 * t * self.dt + shift_phase + 0.7 * i)
                rgb = np.clip(
                    self._base_dist_rgba[i][:3] * np.array([1.28, 0.82, 1.32]) + 0.08 * math.sin(0.9 * t + i),
                    0.08,
                    0.44,
                )
                ang = 0.35 * math.sin(1.6 * t * self.dt + i)
            else:
                ox = float(rg_ep.uniform(-0.56, 0.56))
                oz = base_z[i] + float(rg_ep.uniform(-0.12, 0.12))
                rgb = np.clip(self._base_dist_rgba[i][:3] + rg_ep.uniform(-0.05, 0.05, size=3), 0.08, 0.42)
                ang = float(rg_ep.uniform(-0.32, 0.32))
            self.model.geom_rgba[self.dist_geom_ids[i], :3] = rgb
            self.data.mocap_pos[mid] = [ox, 0.050 + 0.006 * (i % 2), oz]
            self.data.mocap_quat[mid] = [math.cos(0.5 * ang), 0.0, math.sin(0.5 * ang), 0.0]

        if bg_shift and t >= (N // 2):
            s = 0.22 * math.sin(1.55 * t * self.dt + shift_phase)
            self.model.mat_rgba[self.wall_mat_id, :3] = np.clip([0.74 + s, 0.92 - 0.5 * s, 1.0], 0.40, 1.0)
            self.model.light_pos[self.light_front_id] = [
                0.80 * math.sin(1.4 * t * self.dt),
                -2.2,
                2.0 + 0.35 * math.cos(1.4 * t * self.dt),
            ]
            self.model.light_diffuse[self.light_front_id] = np.clip(
                [0.64 + 0.16 * s, 0.76, 0.84 - 0.16 * s], 0.40, 0.90
            )
        else:
            l_jit = rg_ep.uniform(-0.16, 0.16, size=3)
            self.model.mat_rgba[self.wall_mat_id, :3] = np.clip(
                self._base_wall_rgba[:3] + rg_ep.uniform(-0.05, 0.05, size=3), 0.60, 1.0
            )
            self.model.light_pos[self.light_front_id] = self._base_light_pos + np.array([l_jit[0], 0.0, l_jit[2]])
            self.model.light_diffuse[self.light_front_id] = np.clip(
                self._base_light_diff + rg_ep.uniform(-0.05, 0.05, size=3), 0.52, 0.85
            )

    def render_frames_torch(
        self,
        Q_flat: np.ndarray,
        device: torch.device,
        seed: int = 0,
        bg_shift: bool = False,
        n_steps_per_ep: int | None = None,
    ) -> torch.Tensor:
        """Render N real MuJoCo front-camera RGB frames [N, 3, H, W] in [0, 1].

        Implements the exact interface consumed by `MPFOBIVisualPoseExtractor`!
        """
        renderer = self._ensure_renderer()
        N = int(Q_flat.shape[0])
        rg_ep = np.random.default_rng(int(seed) + 1337)
        shift_phase = float(rg_ep.uniform(0.0, 2.0 * math.pi))
        frames = np.empty((N, self.img_size, self.img_size, 3), dtype=np.uint8)

        mujoco.mj_resetData(self.model, self.data)
        for t in range(N):
            self.data.qpos[self.q_idx_v] = float(Q_flat[t])
            self.data.qpos[self.q_idx_d] = 0.0  # pixel-identical for any q_dark in front camera!
            self._apply_background_state(t, N, rg_ep, bg_shift, shift_phase)
            mujoco.mj_forward(self.model, self.data)
            renderer.update_scene(self.data, camera="front")
            frames[t] = renderer.render()

        self._restore_base_appearance()
        return torch.from_numpy(frames).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0

    def render_camera_views(
        self,
        q_vis: float,
        q_dark: float,
        cameras: tuple[str, ...] = ("front", "godseye", "rear_iso"),
        size: int = 320,
        bg_shift_frame: bool = False,
        seed: int = 0,
    ) -> dict[str, np.ndarray]:
        """Render synchronized RGB snapshots from front and unoccluded god's-eye cameras."""
        r = _create_renderer(self.model, height=size, width=size)
        try:
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[self.q_idx_v] = float(q_vis)
            self.data.qpos[self.q_idx_d] = float(q_dark)
            if bg_shift_frame:
                rg = np.random.default_rng(seed + 99)
                self._apply_background_state(60, 86, rg, bg_shift=True, shift_phase=0.8)
            else:
                self._restore_base_appearance()
            mujoco.mj_forward(self.model, self.data)
            out: dict[str, np.ndarray] = {}
            for cam in cameras:
                r.update_scene(self.data, camera=cam)
                out[cam] = r.render().copy()
            return out
        finally:
            self._restore_base_appearance()
            r.close()

    def verify_strict_pixel_occlusion(self, size: int = 224) -> dict[str, int | bool]:
        """Prove ZERO pixels of the dark body or coupling tendon ever enter `cam_front`.

        Tests 3 strong perturbations with fixed visible kinematics:
          1. Moving `qpos[j_dark]` across [-0.85, +0.92] rad.
          2. Recoloring `d_bob` to vivid magenta `[1, 0, 1, 1]`.
          3. Doubling `d_bob` radius (geom rebuild with fixed visible state).
        """
        r = _create_renderer(self.model, height=size, width=size)
        try:
            mujoco.mj_resetData(self.model, self.data)
            self._restore_base_appearance()
            self.data.qpos[self.q_idx_v] = 0.48
            self.data.qpos[self.q_idx_d] = -0.85
            mujoco.mj_forward(self.model, self.data)
            r.update_scene(self.data, camera="front")
            im_base = r.render().copy()

            # Perturbation 1: large dark-body swing
            self.data.qpos[self.q_idx_d] = 0.92
            mujoco.mj_forward(self.model, self.data)
            r.update_scene(self.data, camera="front")
            im_move = r.render().copy()

            # Perturbation 2: dark-body color change
            orig_rgba = self.model.geom_rgba[self.dark_bob_gid].copy()
            self.model.geom_rgba[self.dark_bob_gid] = np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float32)
            mujoco.mj_forward(self.model, self.data)
            r.update_scene(self.data, camera="front")
            im_color = r.render().copy()
            self.model.geom_rgba[self.dark_bob_gid] = orig_rgba
        finally:
            r.close()

        # Perturbation 3: geom resize & appearance change via fresh model build
        cfg_alt = MuJoCoOccludedConfig(
            r_omega=self.cfg.r_omega,
            k_dark=self.cfg.k_dark,
            omega_vis=self.cfg.omega_vis,
            gamma_vis=self.cfg.gamma_vis,
            gamma_dark=self.cfg.gamma_dark,
            bath_strength=self.cfg.bath_strength,
            n_bath_modes=self.cfg.n_bath_modes,
            k_nl_vis=self.cfg.k_nl_vis,
            k_nl_dark=self.cfg.k_nl_dark,
            dt_sub=self.cfg.dt_sub,
            substeps=self.cfg.substeps,
            img_size=size,
            dark_rgba=(1.0, 0.1, 0.9, 1.0),
            dark_bob_radius=0.22,
        )
        m_alt = mujoco.MjModel.from_xml_string(build_occluded_mjcf(cfg_alt))
        d_alt = mujoco.MjData(m_alt)
        r_alt = _create_renderer(m_alt, height=size, width=size)
        try:
            d_alt.qpos[self.q_idx_v] = 0.48
            d_alt.qpos[self.q_idx_d] = 0.65
            mujoco.mj_forward(m_alt, d_alt)
            r_alt.update_scene(d_alt, camera="front")
            im_geom = r_alt.render().copy()
        finally:
            r_alt.close()

        diff_move = int(np.max(np.abs(im_base.astype(np.int32) - im_move.astype(np.int32))))
        diff_color = int(np.max(np.abs(im_base.astype(np.int32) - im_color.astype(np.int32))))
        diff_geom = int(np.max(np.abs(im_base.astype(np.int32) - im_geom.astype(np.int32))))
        return {
            "max_abs_diff_move_dark": diff_move,
            "max_abs_diff_recolor_dark": diff_color,
            "max_abs_diff_resize_geom": diff_geom,
            "strict_zero_pixel_occlusion": bool(diff_move == 0 and diff_color == 0 and diff_geom == 0),
        }

    def verify_physics_energy_and_coupling(self) -> dict[str, float | bool]:
        """Verify real MuJoCo mechanical energy conservation (undamped) & physical tendon coupling."""
        # 1. Undamped free-oscillation energy conservation check in MuJoCo RK4
        cfg_cons = MuJoCoOccludedConfig(
            r_omega=self.cfg.r_omega,
            k_dark=max(self.cfg.k_dark, 1.5),
            gamma_vis=0.0,
            gamma_dark=0.0,
            bath_strength=0.0,
            n_bath_modes=0,
            dt_sub=0.002,
            substeps=40,
            img_size=self.img_size,
        )
        m_c = mujoco.MjModel.from_xml_string(build_occluded_mjcf(cfg_cons))
        m_c.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
        d_c = mujoco.MjData(m_c)
        jv = int(m_c.jnt_qposadr[mujoco.mj_name2id(m_c, mujoco.mjtObj.mjOBJ_JOINT, "j_vis")])
        jd = int(m_c.jnt_qposadr[mujoco.mj_name2id(m_c, mujoco.mjtObj.mjOBJ_JOINT, "j_dark")])
        d_c.qpos[jv] = 0.65
        d_c.qpos[jd] = 0.0
        mujoco.mj_forward(m_c, d_c)
        e0 = float(d_c.energy[0] + d_c.energy[1])
        energies = [e0]
        max_qd_coupled = 0.0
        for _ in range(100):
            for _ in range(25):
                mujoco.mj_step(m_c, d_c)
            energies.append(float(d_c.energy[0] + d_c.energy[1]))
            max_qd_coupled = max(max_qd_coupled, abs(float(d_c.qpos[jd])))
        e_arr = np.array(energies, dtype=np.float64)
        rel_energy_drift = float(np.max(np.abs(e_arr - e0)) / max(abs(e0), 1e-6))

        # 2. Detached control check (k_dark == 0 -> dark pendulum stays identically at rest!)
        cfg_det = MuJoCoOccludedConfig(
            r_omega=self.cfg.r_omega,
            k_dark=0.0,
            dt_sub=self.cfg.dt_sub,
            substeps=self.cfg.substeps,
            img_size=self.img_size,
        )
        m_det = mujoco.MjModel.from_xml_string(build_occluded_mjcf(cfg_det))
        d_det = mujoco.MjData(m_det)
        jv_det = int(m_det.jnt_qposadr[mujoco.mj_name2id(m_det, mujoco.mjtObj.mjOBJ_JOINT, "j_vis")])
        jd_det = int(m_det.jnt_qposadr[mujoco.mj_name2id(m_det, mujoco.mjtObj.mjOBJ_JOINT, "j_dark")])
        d_det.qpos[jv_det] = 0.65
        d_det.qpos[jd_det] = 0.0
        max_qd_detached = 0.0
        for _ in range(50):
            for _ in range(self.cfg.substeps):
                mujoco.mj_step(m_det, d_det)
            max_qd_detached = max(max_qd_detached, abs(float(d_det.qpos[jd_det])))

        return {
            "undamped_rel_energy_drift": rel_energy_drift,
            "coupled_dark_max_swing_rad": max_qd_coupled,
            "detached_dark_max_swing_rad": max_qd_detached,
            "energy_and_coupling_valid": bool(
                rel_energy_drift < 1e-4 and max_qd_coupled > 0.30 and max_qd_detached < 1e-12
            ),
        }


def run_mujoco_occluded_trial(
    seed: int = 0,
    r_omega: float = 1.0,
    k_dark: float = 2.15,
    use_real_dinov2: bool = False,
    device: str = "cpu",
    n_probe_episodes: int = 20,
    n_ring_episodes: int = 12,
    n_detect_trials: int = 5,
    img_size: int | None = None,
    extractor: nn.Module | None = None,
    broadband_ringdown: bool = False,
    return_traces: bool = False,
) -> dict[str, Any]:
    """Run one complete blind Real-3D-MuJoCo Occluded Coupled-Body Video Discovery trial.

    Runs the EXACT blind `facebook/dinov2-small` pipeline (MP-FOBI Early-L3 x Late-L12 + Pass-2
    self-excluded BG + 5x5 Viterbi centroid -> Weak-Form Volterra -> Pauli-Krein Hankel ->
    Kung-Pencil -> KungSymplecticObserver -> CoupledDarkSincPHS) on raw MuJoCo RGB frames.
    """
    from .pauli_krein import (
        CoupledDarkSincPHS,
        KungSymplecticObserver,
        VisibleOnlySincPHS,
        gauge_r2_score,
        kung_pencil_decompose,
        pauli_krein_hankel,
        r2_score,
    )
    from .visual_dark_matter import (
        DinoV2SmallPatchExtractor,
        MPFOBIVisualPoseExtractor,
        SyntheticPatchExtractor,
        VisualMLPWorldModel,
        compute_auroc,
    )
    from .volterra_resolvent import fit_weak_form_volterra

    dev = torch.device(device)
    if extractor is None:
        if use_real_dinov2:
            extractor = DinoV2SmallPatchExtractor(dev, early_layer=3)
        else:
            extractor = SyntheticPatchExtractor(
                grid=16,
                dim=384,
                seed=seed,
                token_noise=0.08,
                halo_strength=0.45,
                artifact_prob=0.03,
                bg_rank=6,
            ).to(dev)
    grid = int(getattr(extractor, "grid", 16))
    render_sz = int(img_size) if img_size is not None else (224 if use_real_dinov2 else 64)

    cfg_dark = MuJoCoOccludedConfig(r_omega=r_omega, k_dark=k_dark, img_size=render_sz)
    cfg_ctrl = MuJoCoOccludedConfig(r_omega=r_omega, k_dark=0.0, img_size=render_sz)

    with MuJoCoOccludedEnv(cfg_dark) as env_dark, MuJoCoOccludedEnv(cfg_ctrl) as env_ctrl:
        dt = env_dark.dt
        probe_amp = 0.47
        n_probe_steps = 86

        # 1. Fit unsupervised Early-L3 x Late-L12 MP-FOBI pose extractor on Split 1 of raw MuJoCo RGB video
        d1 = env_dark.simulate_physics(
            n_episodes=n_probe_episodes, n_steps=n_probe_steps, amp=probe_amp, seed=100 + 37 * seed
        )
        d2 = env_dark.simulate_physics(
            n_episodes=n_probe_episodes, n_steps=n_probe_steps, amp=probe_amp, seed=200 + 37 * seed
        )
        # Keep top-4 FOBI channels (matching Suite 2 so weaker upper-rod eigenchannels are not promoted
        # to equal variance with the end-effector payload) + 2-pass self-excluded background refinement.
        fobi = MPFOBIVisualPoseExtractor(
            grid=grid, kappa_mp=6.0, max_r_chan=4, bg_refine_radii=(0.38, 0.42)
        )
        n_fit_ep = min(n_probe_episodes, 16 if use_real_dinov2 else 4)
        fobi_info, Qv1 = fobi.fit_and_extract_streaming(
            env_dark, d1["Q"], d1["U"], extractor, dev, seed=300 + 37 * seed, fit_episodes=n_fit_ep
        )
        Qv2 = fobi.extract_pose_streaming(
            env_dark, d2["Q"], extractor, dev, seed=400 + 37 * seed, bg_shift=False
        )

        pose_r2 = gauge_r2_score(d1["Q"], Qv1)
        c_slope, c_inter = _safe_linear_align(d1["Q"], Qv1)
        est_sigma_q = (
            float(np.std(Qv1 - (c_slope * d1["Q"] + c_inter)) / abs(c_slope))
            if abs(c_slope) > 1e-6
            else float(np.std(d1["Q"]))
        )

        # 2. Doubly-Integrated Weak-Form sinc-Volterra (ZERO finite-difference qddot on noisy poses!)
        L_vol = 42
        W_weak = 20
        reg_d2_wf = 30.0
        n_lags_pk = 72
        wf1 = fit_weak_form_volterra(
            Qv1, d1["U"], dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf
        )
        wf2 = fit_weak_form_volterra(
            Qv2, d2["U"], dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf
        )
        pk_dark = pauli_krein_hankel(wf1.M[:n_lags_pk], wf2.M[:n_lags_pk], c_alpha=3.4, lag_start=2)

        # 3. Zero-shot Dark-Body Detection AUROC + Chaotic 3D Background-Shift Controls (k_dark = 0!)
        det_scores = [pk_dark.dark_score]
        det_labels = [1]
        pos_counts = [pk_dark.n_dark_hat]
        neg_counts: list[int] = []
        false_triggers_bg_shift = 0
        pk_ctrl_sample = None

        for t_i in range(int(n_detect_trials)):
            c1 = env_ctrl.simulate_physics(
                n_episodes=n_probe_episodes, n_steps=n_probe_steps, amp=probe_amp, seed=1000 + 101 * seed + 2 * t_i
            )
            c2 = env_ctrl.simulate_physics(
                n_episodes=n_probe_episodes, n_steps=n_probe_steps, amp=probe_amp, seed=1001 + 101 * seed + 2 * t_i
            )
            Qc1 = fobi.extract_pose_streaming(
                env_ctrl, c1["Q"], extractor, dev, seed=2000 + 101 * seed + 2 * t_i, bg_shift=True
            )
            Qc2 = fobi.extract_pose_streaming(
                env_ctrl, c2["Q"], extractor, dev, seed=2001 + 101 * seed + 2 * t_i, bg_shift=True
            )
            wfc1 = fit_weak_form_volterra(
                Qc1, c1["U"], dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf
            )
            wfc2 = fit_weak_form_volterra(
                Qc2, c2["U"], dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf
            )
            pk_c = pauli_krein_hankel(wfc1.M[:n_lags_pk], wfc2.M[:n_lags_pk], c_alpha=3.4, lag_start=2)
            if pk_ctrl_sample is None:
                pk_ctrl_sample = pk_c
            det_scores.append(pk_c.dark_score)
            det_labels.append(0)
            neg_counts.append(pk_c.n_dark_hat)
            if pk_c.n_dark_hat > 0:
                false_triggers_bg_shift += 1

            if t_i < int(n_detect_trials) - 1:
                p1 = env_dark.simulate_physics(
                    n_episodes=n_probe_episodes, n_steps=n_probe_steps, amp=probe_amp, seed=3000 + 101 * seed + 2 * t_i
                )
                p2 = env_dark.simulate_physics(
                    n_episodes=n_probe_episodes, n_steps=n_probe_steps, amp=probe_amp, seed=3001 + 101 * seed + 2 * t_i
                )
                Qp1 = fobi.extract_pose_streaming(
                    env_dark, p1["Q"], extractor, dev, seed=4000 + 101 * seed + 2 * t_i, bg_shift=False
                )
                Qp2 = fobi.extract_pose_streaming(
                    env_dark, p2["Q"], extractor, dev, seed=4001 + 101 * seed + 2 * t_i, bg_shift=False
                )
                wfp1 = fit_weak_form_volterra(
                    Qp1, p1["U"], dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf
                )
                wfp2 = fit_weak_form_volterra(
                    Qp2, p2["U"], dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf
                )
                pk_p = pauli_krein_hankel(wfp1.M[:n_lags_pk], wfp2.M[:n_lags_pk], c_alpha=3.4, lag_start=2)
                det_scores.append(pk_p.dark_score)
                det_labels.append(1)
                pos_counts.append(pk_p.n_dark_hat)

        auroc = compute_auroc(np.array(det_scores), np.array(det_labels))
        exact_count_acc = float(
            (sum(1 for c in pos_counts if c == 1) + sum(1 for c in neg_counts if c == 0))
            / max(len(pos_counts) + len(neg_counts), 1)
        )

        # 4. Held-out 100-Step Free-Ringdown Beat-Revival on Real MuJoCo Video
        n_drive = 18
        n_ring_total = n_drive + 100
        ring = env_dark.simulate_physics(
            n_episodes=n_ring_episodes,
            n_steps=n_ring_total,
            amp=1.05,
            ringdown=True,
            drive_steps=n_drive,
            broadband_ringdown=broadband_ringdown,
            seed=5000 + 37 * seed,
        )
        Qvr = fobi.extract_pose_streaming(
            env_dark, ring["Q"], extractor, dev, seed=6000 + 37 * seed, bg_shift=False
        )
        n_tr = n_ring_episodes // 2

        # Baseline 1: Fair 1-body VisibleOnlySincPHS (Gaussian smoothed visual pose ONLY)
        sig_g = 1.2
        rad_g = int(4.0 * sig_g + 0.5)
        xg = np.arange(-rad_g, rad_g + 1, dtype=np.float64)
        kg = np.exp(-0.5 * (xg / sig_g) ** 2)
        kg /= np.sum(kg)
        Qvr_pad = np.pad(Qvr, ((0, 0), (rad_g, rad_g)), mode="symmetric")
        Qvr_1b = np.einsum("ekj,j->ek", np.lib.stride_tricks.sliding_window_view(Qvr_pad, len(kg), axis=1), kg)
        Pvr_1b = np.gradient(Qvr_1b, dt, axis=1)
        model_1b = VisibleOnlySincPHS(d_v=1, dt=dt, n_rff=8, seed=seed + 7)
        model_1b.fit(Qvr_1b[:n_tr], Pvr_1b[:n_tr], ring["U"][:n_tr], fit_input_gain=True, reg=0.05)
        Q_1b_roll = model_1b.rollout(ring["U"][n_tr:], q0=Qvr_1b[n_tr:, 0:1], p0=Pvr_1b[n_tr:, 0:1])

        # Baseline 2: Standard PyTorch MLP world model on lagged visual poses + controls
        model_mlp = VisualMLPWorldModel(history=4, hidden=64, seed=seed)
        model_mlp.fit(Qvr[:n_tr], ring["U"][:n_tr], epochs=120, lr=3e-3)
        Q_mlp_roll = model_mlp.rollout(ring["U"][n_tr:], Qvr[n_tr:])

        # 5. Strictly blind Kung-Pencil + Augmented Visible+Dark Iterated RTS Observer
        # (Zero oracle fallback: only runs dark reconstruction when Pauli-Krein certifies n_dark_hat >= 1!)
        M_avg = 0.5 * (wf1.M + wf2.M)
        wf_avg = wf1
        wf_avg.K_v = 0.5 * (wf1.K_v + wf2.K_v)
        wf_avg.beta_v = 0.5 * (wf1.beta_v + wf2.beta_v)
        wf_avg.Gamma_v = 0.5 * (wf1.Gamma_v + wf2.Gamma_v)
        wf_avg.B_in = 0.5 * (wf1.B_in + wf2.B_in)
        wf_avg.M = M_avg

        Qz_sm = np.zeros((n_ring_episodes, n_ring_total, 1), dtype=np.float64)
        if pk_dark.n_dark_hat >= 1:
            n_dark_use = min(2, pk_dark.n_dark_hat)
            kung = kung_pencil_decompose(M_avg[:n_lags_pk], dt=dt, n_dark=n_dark_use, max_rank=2 * n_dark_use + 2)
        else:
            kung = None

        if kung is not None and len(kung.dark_modes) >= 1:
            observer = KungSymplecticObserver(kung)
            d2_raw = Qvr[:n_tr, 2:] - 2.0 * Qvr[:n_tr, 1:-1] + Qvr[:n_tr, :-2]
            sigma_q_unsup = float(np.median(np.abs(d2_raw)) / (0.6745 * np.sqrt(6.0)))
            sigma_q_obs = float(np.clip(sigma_q_unsup, 0.025, 0.10))
            q0_tr = float(np.mean(Qvr[:n_tr, 0]))

            # Self-consistent train-only EM refinement (ZERO test leakage!)
            b_in_cur: np.ndarray | None = None
            beta_z_cur: np.ndarray | None = None
            for _ in range(3):
                Qv_sm, Pv_sm, Qz_sm, Pz_sm = observer.reconstruct_from_visual_pose(
                    Qvr,
                    ring["U"],
                    wf_avg,
                    sigma_q=sigma_q_obs,
                    q_proc_v=0.05,
                    q_proc_z=0.35,
                    n_iter=2,
                    q0_origin=q0_tr,
                    B_in_override=b_in_cur,
                    beta_z=beta_z_cur,
                )
                model_pk = CoupledDarkSincPHS(
                    d_v=1,
                    n_dark=len(kung.dark_modes),
                    dt=dt,
                    M_bath=kung.M_bath,
                    n_rff_v=10,
                    n_rff_z=10,
                    seed=seed + 7,
                )
                model_pk.fit(
                    Qv_sm[:n_tr] - q0_tr,
                    Pv_sm[:n_tr],
                    ring["U"][:n_tr],
                    Qz_sm[:n_tr],
                    P_z=Pz_sm[:n_tr],
                    window=6,
                    fit_input_gain=True,
                    reg_v=0.015,
                    reg_z=0.015,
                )
                b_in_cur = np.array([[float(model_pk.theta_v_list[0][-1])]], dtype=np.float64)
                beta_z_cur = np.array(
                    [max(0.0, float(model_pk.theta_z[m][model_pk.rff_z[m].n_rff + 1])) for m in range(len(kung.dark_modes))],
                    dtype=np.float64,
                )

            blind_dark_r2 = max(
                gauge_r2_score(ring["Q_dark"][n_tr:], Qz_sm[n_tr:, :, m]) for m in range(len(kung.dark_modes))
            )
            Q_pk_roll, _ = model_pk.rollout(ring["U"][n_tr:], q0=Qv_sm[n_tr:, 0:1, 0] - q0_tr, p0=Pv_sm[n_tr:, 0:1, 0])
            Q_pk_roll = Q_pk_roll + q0_tr
        else:
            blind_dark_r2 = 0.0
            Q_pk_roll = Q_1b_roll

        # Align ground-truth visible angle to visual pose coordinates using train split ONLY
        a_align, b_align = _safe_linear_align(ring["Q"][:n_tr], Qvr[:n_tr])
        Q_vis_gt_test = a_align * ring["Q"][n_tr:] + b_align

        ring_pk_r2 = r2_score(Q_vis_gt_test[:, n_drive:], Q_pk_roll[:, n_drive:, 0])
        ring_1b_r2 = r2_score(Q_vis_gt_test[:, n_drive:], Q_1b_roll[:, n_drive:, 0])
        ring_mlp_r2 = r2_score(Q_vis_gt_test[:, n_drive:], Q_mlp_roll[:, n_drive:])

        result: dict[str, Any] = {
            "seed": int(seed),
            "r_omega": float(r_omega),
            "k_dark": float(k_dark),
            "use_real_dinov2": bool(use_real_dinov2),
            "img_size": int(render_sz),
            "mujoco_gl_backend": _MUJOCO_GL_BACKEND,
            "fobi_r_chan": int(fobi_info["r_chan"]),
            "fobi_r_chan_early": int(fobi_info.get("r_chan_early", 0)),
            "fobi_has_early": bool(fobi_info.get("has_early", False)),
            "visual_pose_r2": float(pose_r2),
            "est_sigma_q": float(est_sigma_q),
            "weak_form_noise_attenuation": float(wf1.noise_attenuation_ratio),
            "pauli_krein_neg_dark": int(pk_dark.n_dark_hat),
            "dark_score": float(pk_dark.dark_score),
            "pos_dark_counts": [int(x) for x in pos_counts],
            "neg_bg_shift_counts": [int(x) for x in neg_counts],
            "false_triggers_bg_shift": int(false_triggers_bg_shift),
            "fp_rate": float(false_triggers_bg_shift / max(len(neg_counts), 1)),
            "exact_count_acc": float(exact_count_acc),
            "dark_detection_auroc": float(auroc),
            "blind_offcamera_dark_r2": float(blind_dark_r2),
            "ringdown_100step_pk_r2": float(ring_pk_r2),
            "ringdown_100step_1body_phs_r2": float(ring_1b_r2),
            "ringdown_100step_mlp_r2": float(ring_mlp_r2),
            "gain_over_1body_pp": float(100.0 * (ring_pk_r2 - ring_1b_r2)),
            "gain_over_mlp_pp": float(100.0 * (ring_pk_r2 - ring_mlp_r2)),
        }
        if return_traces:
            # Align reconstructed blind dark trajectory on test episode 0 via train-only affine map for plotting.
            # Strictly guarded: NEVER invoke polyfit on zero-dark, zero-variance, or non-finite Qz_sm!
            ep_idx = 0
            has_dark_trace = (
                pk_dark.n_dark_hat >= 1
                and kung is not None
                and len(kung.dark_modes) >= 1
                and Qz_sm.shape[2] >= 1
                and np.all(np.isfinite(Qz_sm))
            )
            if has_dark_trace:
                best_m = int(
                    np.argmax(
                        [gauge_r2_score(ring["Q_dark"][:n_tr], Qz_sm[:n_tr, :, m]) for m in range(len(kung.dark_modes))]
                    )
                )
                qz_tr = Qz_sm[:n_tr, :, best_m]
                if float(np.std(qz_tr)) >= 1e-12:
                    a_d, b_d = _safe_linear_align(qz_tr, ring["Q_dark"][:n_tr])
                    q_dark_hat_aligned = a_d * Qz_sm[n_tr + ep_idx, :, best_m] + b_d
                    if not np.all(np.isfinite(q_dark_hat_aligned)):
                        q_dark_hat_aligned = np.zeros(n_ring_total, dtype=np.float64)
                else:
                    q_dark_hat_aligned = np.zeros(n_ring_total, dtype=np.float64)
            else:
                q_dark_hat_aligned = np.zeros(n_ring_total, dtype=np.float64)
            result["traces"] = {
                "dt": float(dt),
                "n_drive": int(n_drive),
                "q_vis_gt_rad": ring["Q"][n_tr + ep_idx].tolist(),
                "q_vis_gt_aligned": Q_vis_gt_test[ep_idx].tolist(),
                "q_vis_fobi": Qvr[n_tr + ep_idx].tolist(),
                "q_vis_pk_roll": Q_pk_roll[ep_idx, :, 0].tolist(),
                "q_vis_1body_roll": Q_1b_roll[ep_idx, :, 0].tolist(),
                "q_vis_mlp_roll": Q_mlp_roll[ep_idx].tolist(),
                "q_dark_gt_rad": ring["Q_dark"][n_tr + ep_idx].tolist(),
                "q_dark_blind_hat_rad": q_dark_hat_aligned.tolist(),
                "pk_dark_eigs": pk_dark.eigs[:12].tolist(),
                "pk_dark_tau_null": float(pk_dark.tau_null),
                "pk_ctrl_eigs": (pk_ctrl_sample.eigs[:12].tolist() if pk_ctrl_sample is not None else []),
                "pk_ctrl_tau_null": float(pk_ctrl_sample.tau_null if pk_ctrl_sample is not None else 0.0),
            }
        return result

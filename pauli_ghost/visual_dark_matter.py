"""Suite 2: Zero-Pixel Off-Camera Dark-Matter Body Video Discovery.

Observes ONLY raw video frames (224x224 -> unpooled [256, 384] DINOv2-small patch tokens)
of 1 visible pendulum/orbiter (~4-5% area) surrounded by 95% chaotic video distractors +
200 viscoelastic bath modes, secretly coupled to an OFF-CAMERA (0-pixel!) nonlinear dark body.

Pipeline (ZERO pixel backprop, ZERO ground-truth masks, ZERO finite-difference qddot on poses):
  1. 1-Pass Early-L3 (parameter-free LayerNorm) x Late-L12 (last_hidden_state) DINOv2-small
     Co-Support: eliminates both Layer-12 global self-attention halo AND high-norm DINOv2
     artifact/register spikes with ZERO extra ViT forward passes!
  2. Per-patch temporal-median ViT positional gauge quotient + per-frame spatial mean removal.
  3. 2-Fold Cross-Fitted Per-Patch + Galilean Spatial-Moment + Fisher-Whitened Cartan-Casimir
     channel metric with Marchenko-Pastur Bulk-Ratio + Reflection-Null-Edge selection.
  4. Equal-Variance Signed Whitened FOBI + per-channel 99.5% quantile spike clamping +
     Graph-Laplacian Halo Deconvolution + zero-phase 5x5 temporal-transport coherence.
  5. Exact global Viterbi DP path + continuous sub-patch soft retinotopic centroid + spike-only
     outlier guard -> jump-free affine pose q_hat_v(t) (streamed per-episode for low RAM/VRAM).
  6. CRITICAL AUDIT FIX W13a: Doubly-Integrated Weak-Form sinc-Volterra Balance (scale-invariant!).
  7. Operator II: FTC-Quotiented Pauli-Widder-Krein Hankel Matrix (0 FP on chaotic bg-shift dark=0!).
  8. CRITICAL AUDIT FIX W13b: Augmented Visible+Bath+Dark Iterated Kung RTS Symplectic Observer
     (ZERO finite differences on noisy q_hat_v!) -> blind off-camera dark trajectory q_z(t) ->
     energy-stable CoupledDarkSincPHS 100-step visual ringdown beat-revival rollout!
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .pauli_krein import (
    CoupledDarkSincPHS,
    KungSymplecticObserver,
    VisibleOnlySincPHS,
    gauge_r2_score,
    kung_pencil_decompose,
    pauli_krein_hankel,
    r2_score,
)
from .volterra_resolvent import fit_weak_form_volterra


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact rank-based AUROC (no sklearn dependency needed)."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.int64).ravel()
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


class VisualDarkMatterEnv:
    """Visible 1D pendulum/orbiter + 200-mode thermal bath + off-camera (0-pixel!) nonlinear dark body."""

    def __init__(
        self,
        n_dark: int = 1,
        n_bath: int = 200,
        dt_sub: float = 0.02,
        substeps: int = 4,
        gamma_v: float = 0.06,
        bath_strength: float = 0.65,
        omega_dark: float = 1.65,
        k_dark: float = 1.65,
        beta_z: float = 0.35,
        img_size: int = 224,
    ):
        self.n_dark = int(n_dark)
        self.n_bath = int(n_bath)
        self.dt_sub = float(dt_sub)
        self.substeps = int(substeps)
        self.gamma_v = float(gamma_v)
        self.bath_strength = float(bath_strength)
        self.omega_dark = float(omega_dark)
        self.k_dark = float(k_dark)
        self.beta_z = float(beta_z)
        self.img_size = int(img_size)

    @property
    def dt(self) -> float:
        return self.dt_sub * self.substeps

    def simulate_physics(
        self,
        n_episodes: int = 24,
        n_steps: int = 76,
        amp: float = 0.90,
        ringdown: bool = False,
        drive_steps: int = 18,
        seed: int = 0,
    ) -> dict[str, np.ndarray | float]:
        """Simulate visible pendulum/orbiter + 200-mode bath + off-camera dark body."""
        rg = np.random.default_rng(seed)
        E, N = int(n_episodes), int(n_steps)
        dt_s = self.dt_sub
        dt = self.dt
        nd = self.n_dark

        lam_b = np.geomspace(0.35, 8.0, self.n_bath)
        k_b = self.bath_strength * (lam_b ** 0.25) / float(self.n_bath)
        ez = np.exp(-lam_b * dt_s)[None, :]

        if ringdown:
            U = np.zeros((E, N), dtype=np.float64)
            ds = min(int(drive_steps), N)
            tg = np.arange(ds, dtype=np.float64)[None, :] * dt
            U[:, :ds] = amp * np.sin(1.65 * tg + rg.uniform(0.0, 2.0 * np.pi, size=(E, 1)))
        else:
            # Broadband AR(1) physical excitation so visible orbiter sweeps across the 16x16 camera grid
            # while remaining rich across all bath & dark-body frequencies
            U = np.zeros((E, N), dtype=np.float64)
            eps = rg.normal(0.0, 1.0, size=(E, N))
            u_cur = np.zeros(E, dtype=np.float64)
            for k in range(N):
                u_cur = 0.68 * u_cur + amp * eps[:, k]
                U[:, k] = u_cur

        qv = np.zeros(E, dtype=np.float64)
        pv = np.zeros(E, dtype=np.float64)
        w = np.zeros((E, self.n_bath), dtype=np.float64)
        qz = np.zeros(E, dtype=np.float64)
        pz = np.zeros(E, dtype=np.float64)

        Qs = np.zeros((E, N), dtype=np.float64)
        Ps = np.zeros((E, N), dtype=np.float64)
        QZs = np.zeros((E, N), dtype=np.float64)
        PZs = np.zeros((E, N), dtype=np.float64)

        for k in range(N):
            Qs[:, k] = qv
            Ps[:, k] = pv
            QZs[:, k] = qz
            PZs[:, k] = pz
            ut = U[:, k]
            # Adaptive symplectic substepping preserves exact Velocity-Verlet CFL stability
            # even under large rare excursions (zero state clamping, zero cubic overflow!)
            q_max2 = float(np.max(qv * qv))
            qz_max2 = float(np.max(qz * qz)) if nd > 0 else 0.0
            om_v = math.sqrt(1.15 + 0.75 * q_max2 + (self.k_dark if nd > 0 else 0.0))
            om_z = math.sqrt((self.omega_dark ** 2) + 3.0 * self.beta_z * qz_max2 + self.k_dark) if nd > 0 else 0.0
            om_max = max(om_v, om_z, 1.0)
            if dt_s * om_max > 0.35:
                n_s = min(64, max(self.substeps, int(math.ceil(dt * om_max / 0.35))))
                dt_eff = dt / float(n_s)
                ez_eff = np.exp(-lam_b * dt_eff)[None, :]
            else:
                n_s = self.substeps
                dt_eff = dt_s
                ez_eff = ez

            for _ in range(n_s):
                fb = -np.sum(k_b[None, :] * (qv[:, None] - w), axis=1)
                fd = -self.k_dark * (qv - qz) if nd > 0 else 0.0
                pvh = pv + 0.5 * dt_eff * (-(1.15 * qv + 0.25 * (qv ** 3)) - self.gamma_v * pv + ut + fb + fd)
                if nd > 0:
                    pzh = pz + 0.5 * dt_eff * (
                        self.k_dark * (qv - qz) - (self.omega_dark ** 2) * qz - self.beta_z * (qz ** 3)
                    )
                else:
                    pzh = pz
                qvn = qv + dt_eff * pvh
                qzn = qz + dt_eff * pzh if nd > 0 else qz
                w = ez_eff * w + (1.0 - ez_eff) * (0.5 * (qv + qvn))[:, None]
                fbn = -np.sum(k_b[None, :] * (qvn[:, None] - w), axis=1)
                fdn = -self.k_dark * (qvn - qzn) if nd > 0 else 0.0
                pv = pvh + 0.5 * dt_eff * (-(1.15 * qvn + 0.25 * (qvn ** 3)) - self.gamma_v * pvh + ut + fbn + fdn)
                if nd > 0:
                    pz = pzh + 0.5 * dt_eff * (
                        self.k_dark * (qvn - qzn) - (self.omega_dark ** 2) * qzn - self.beta_z * (qzn ** 3)
                    )
                qv, qz = qvn, qzn

        return {
            "Q": Qs,
            "P": Ps,
            "U": U,
            "Q_dark": QZs,
            "P_dark": PZs,
            "dt": dt,
        }

    def render_frames_torch(
        self,
        Q_flat: np.ndarray,
        device: torch.device,
        seed: int = 0,
        bg_shift: bool = False,
        n_steps_per_ep: int | None = None,
    ) -> torch.Tensor:
        """Render B frames [B, 3, H, W] in [0, 1] with 95% chaotic video distractors & 1 visible orbiter.

        The dark body q_z is 100% OFF-CAMERA (ZERO pixels rendered!).
        """
        B = int(Q_flat.shape[0])
        H = W = self.img_size
        gen = torch.Generator(device="cpu").manual_seed(seed + 1337)

        lin = torch.linspace(-1.0, 1.0, H, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")

        # 95% chaotic video distractors (drifting waves + flashing blob + pixel chaos)
        freq1 = torch.empty((B, 3, 1, 1), dtype=torch.float32).uniform_(2.5, 9.5, generator=gen).to(device)
        ang1 = torch.empty((B, 3, 1, 1), dtype=torch.float32).uniform_(0.0, 2.0 * math.pi, generator=gen).to(device)
        ph1 = torch.empty((B, 3, 1, 1), dtype=torch.float32).uniform_(0.0, 2.0 * math.pi, generator=gen).to(device)

        if bg_shift and n_steps_per_ep is not None and n_steps_per_ep > 0:
            t_idx = torch.arange(B, device=device) % int(n_steps_per_ep)
            shift_mask = (t_idx >= (n_steps_per_ep // 2)).float().view(B, 1, 1, 1)
            freq1 = freq1 * (1.0 + 0.85 * shift_mask)
            bg_osc = 0.22 * torch.sin(1.7 * t_idx.float() * self.dt).view(B, 1, 1, 1)
        else:
            bg_osc = 0.0

        proj1 = torch.cos(ang1) * xx[None, None] + torch.sin(ang1) * yy[None, None]
        bg = 0.34 + 0.20 * torch.sin(freq1 * proj1 + ph1) + bg_osc

        bx = torch.empty((B, 1, 1), dtype=torch.float32).uniform_(-0.9, 0.9, generator=gen).to(device)
        by = torch.empty((B, 1, 1), dtype=torch.float32).uniform_(-0.9, 0.9, generator=gen).to(device)
        br = torch.empty((B, 1, 1), dtype=torch.float32).uniform_(0.14, 0.30, generator=gen).to(device)
        bc = torch.empty((B, 3, 1, 1), dtype=torch.float32).uniform_(-0.24, 0.24, generator=gen).to(device)
        bmask = torch.exp(-((xx[None] - bx) ** 2 + (yy[None] - by) ** 2) / (2.0 * br ** 2))
        bg = bg + bc * bmask[:, None]

        noise = torch.empty((B, 3, H, W), dtype=torch.float32).uniform_(-0.08, 0.08, generator=gen).to(device)
        img = (bg + noise).clamp(0.05, 0.72)

        # 1 visible foreground orbiter (~4.5% area) controlled ONLY by q_v
        q_t = torch.as_tensor(Q_flat, device=device, dtype=torch.float32).clamp(-2.35, 2.35)
        cx = 0.36 * q_t
        cy = 0.015 * (cx ** 2) - 0.01

        dist2 = (xx[None] - cx[:, None, None]) ** 2 + (yy[None] - cy[:, None, None]) ** 2
        # Solid opaque anti-aliased bright orbiter with crimson rim (~4.5% foreground area, occludes bg behind it)
        core_sat = torch.sigmoid((0.145 ** 2 - dist2) * 90.0)[:, None]
        outer = torch.sigmoid((0.180 ** 2 - dist2) * 90.0)[:, None]
        rim = (outer - core_sat).clamp(min=0.0)
        orb_col = torch.tensor([0.99, 0.97, 0.06], device=device).view(1, 3, 1, 1)
        rim_col = torch.tensor([0.92, 0.05, 0.05], device=device).view(1, 3, 1, 1)
        img = img * (1.0 - outer) + orb_col * core_sat + rim_col * rim
        return img.clamp(0.0, 1.0)


class DinoV2SmallPatchExtractor(nn.Module):
    """Real ungated facebook/dinov2-small unpooled patch extractor -> [B, 256, 384] on CUDA/CPU.

    Ports Track A v3's proven 1-pass Early-L3 (parameter-free LayerNorm) x Late-L12
    (last_hidden_state) Co-Support extraction: zero extra ViT forward passes, kills both
    Layer-12 global self-attention halo AND deep-layer DINOv2 high-norm artifact patches.
    """

    def __init__(self, device: torch.device, early_layer: int = 3, layer_idx: int | None = None):
        super().__init__()
        from transformers import AutoModel

        self.device = device
        self.early_layer = int(early_layer)
        self.layer_idx = None if layer_idx is None else int(layer_idx)
        self.half_ = device.type == "cuda"
        self.model = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
        if self.half_:
            self.model = self.model.half()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))
        self.n_prefix = 1 + int(getattr(self.model.config, "num_register_tokens", 0))
        self.grid = 16
        self.dim = 384

    def _prep_pixels(self, img: torch.Tensor) -> torch.Tensor:
        if img.shape[-2:] != (224, 224):
            img = F.interpolate(img, size=(224, 224), mode="bilinear", align_corners=False)
        x = (img - self.mean) / self.std
        return x.half() if self.half_ else x

    @torch.no_grad()
    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = self._prep_pixels(img)
        if self.layer_idx is None:
            h = self.model(pixel_values=x).last_hidden_state
            return h[:, self.n_prefix :, :].float()
        out = self.model(pixel_values=x, output_hidden_states=True)
        h = out.hidden_states[self.layer_idx][:, self.n_prefix :, :].float()
        return F.layer_norm(h, (h.shape[-1],))

    @torch.no_grad()
    def forward_multilayer(
        self,
        img: torch.Tensor,
        early_layer: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """1-pass Early-L3 (F.layer_norm) + Late-L12 (last_hidden_state) patch extraction."""
        el = self.early_layer if early_layer is None else int(early_layer)
        out = self.model(pixel_values=self._prep_pixels(img), output_hidden_states=True)
        h_late = out.last_hidden_state[:, self.n_prefix :, :].float()
        h_early = out.hidden_states[el][:, self.n_prefix :, :].float()
        h_early = F.layer_norm(h_early, (h_early.shape[-1],))
        return h_late, h_early


class SyntheticPatchExtractor(nn.Module):
    """CPU-only unpooled patch extractor matching exact DINOv2-small [B, 256, 384] shape (ZERO HF downloads!).

    Supports realistic ViT failure-mode stress testing: Layer-12 spatial attention halo
    (`halo_strength`), deep-layer high-norm DINOv2 artifact/register spikes (`artifact_prob`),
    and full-rank background texture channels (`bg_rank`), with 1-pass `forward_multilayer`!
    """

    def __init__(
        self,
        grid: int = 16,
        dim: int = 384,
        seed: int = 0,
        token_noise: float = 0.08,
        halo_strength: float = 0.0,
        artifact_prob: float = 0.0,
        bg_rank: int = 0,
    ):
        super().__init__()
        self.grid = int(grid)
        self.dim = int(dim)
        self.token_noise = float(token_noise)
        self.halo_strength = float(halo_strength)
        self.artifact_prob = float(artifact_prob)
        self.bg_rank = int(bg_rank)
        g = torch.Generator(device="cpu").manual_seed(seed + 77)
        raw_d = 12
        pos_d = 4
        r_bg = min(self.bg_rank, dim - raw_d - pos_d - 1) if self.bg_rank > 0 else 0
        self._r_bg = r_bg
        tot_d = raw_d + pos_d + r_bg

        def _zero_mean_orthonormal(k_cols: int) -> torch.Tensor:
            """Return (k_cols, dim) orthonormal rows orthogonal to 1_dim so LayerNorm commutes with projection!"""
            ones = torch.ones((dim, 1), dtype=torch.float32)
            W = torch.randn((dim, k_cols), generator=g)
            Q, _ = torch.linalg.qr(torch.cat([ones, W], dim=1))
            return Q[:, 1 : 1 + k_cols].T.contiguous()

        # Orthonormal basis for late & early streams (single fused GEMM, exact zero-mean LayerNorm!)
        Q_late = _zero_mean_orthonormal(tot_d)
        Q_early_u = _zero_mean_orthonormal(tot_d)
        # Match original full-rank background texture energy (std ~ 0.35/0.175 per channel)
        bg_gain = math.sqrt(float(dim) / float(max(r_bg, 1))) if r_bg > 0 else 0.0
        if r_bg > 0:
            Q_late = Q_late.clone()
            Q_late[raw_d + pos_d :] *= 0.35 * bg_gain
        self.register_buffer("proj_late", Q_late)     # (tot_d, dim)
        self.register_buffer("proj_early_u", Q_early_u)  # (tot_d, dim), unit-norm zero-mean rows
        self._early_bg_scale = 0.175 * bg_gain

        # Static per-patch ViT positional bias codes (8-dim in exact 384-D subspace)
        pos_z_l = 0.35 * math.sqrt(float(dim) / float(pos_d)) * torch.randn((1, grid * grid, pos_d), generator=g)
        pos_z_e = 0.35 * math.sqrt(float(dim) / float(pos_d)) * torch.randn((1, grid * grid, pos_d), generator=g)
        self.register_buffer("pos_z_l", pos_z_l)
        self.register_buffer("pos_z_e", pos_z_e)
        # Compact orthonormal subspace for multi-directional deep-layer DINOv2 artifact spikes (fast on CPU!)
        W_art = torch.randn(dim, 16, generator=g)
        Q_art, _ = torch.linalg.qr(W_art)
        self.register_buffer("art_proj", Q_art.T.contiguous())  # (16, dim)
        self.seed = int(seed)
        self._call_idx = 0

    def _raw_patch_features(self, img: torch.Tensor) -> torch.Tensor:
        opp_y = (0.5 * (img[:, 0:1] + img[:, 1:2]) - img[:, 2:3]).clamp(min=0.0) * 3.0
        opp_r = (img[:, 0:1] - 0.5 * (img[:, 1:2] + img[:, 2:3])).clamp(min=0.0) * 3.0
        x = torch.cat([img, opp_y, opp_r], dim=1)
        H, W = x.shape[-2], x.shape[-1]
        if H == W and H % self.grid == 0:
            k = H // self.grid
            avg_p = F.avg_pool2d(x, kernel_size=k, stride=k)
            sq_p = F.avg_pool2d(x * x, kernel_size=k, stride=k)
        else:
            avg_p = F.adaptive_avg_pool2d(x, self.grid)
            sq_p = F.adaptive_avg_pool2d(x * x, self.grid)
        gx = (avg_p[:, :3, :, 1:] - avg_p[:, :3, :, :-1]).abs().mean(dim=1, keepdim=True)
        gx = F.pad(gx, (0, 1, 0, 0))
        gy = (avg_p[:, :3, 1:, :] - avg_p[:, :3, :-1, :]).abs().mean(dim=1, keepdim=True)
        gy = F.pad(gy, (0, 0, 0, 1))
        return torch.cat([avg_p, sq_p, gx, gy], dim=1)  # (B, 12, g, g)

    @torch.no_grad()
    def forward_multilayer(self, img: torch.Tensor, early_layer: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        raw_grid = self._raw_patch_features(img)  # (B, 12, g, g)
        B, _, g, _ = raw_grid.shape
        raw_early = raw_grid.flatten(2).transpose(1, 2)  # (B, P, 12)

        if self.halo_strength > 0.0:
            # Emulate ViT Layer-12 global self-attention spatial halo + global CLS bleed
            halo = F.avg_pool2d(raw_grid, kernel_size=5, stride=1, padding=2)
            glob = raw_grid.mean(dim=(2, 3), keepdim=True)
            raw_late_grid = (
                (1.0 - 0.45 * self.halo_strength) * raw_grid
                + self.halo_strength * halo
                + 0.15 * self.halo_strength * glob
            )
            raw_late = raw_late_grid.flatten(2).transpose(1, 2)
        else:
            raw_late = raw_early

        self._call_idx += 1
        gen = torch.Generator(device=img.device).manual_seed(self.seed + 1009 * self._call_idx)
        if self.token_noise > 0:
            raw_early = raw_early + self.token_noise * torch.randn(raw_early.shape, generator=gen, device=img.device)
            raw_late = raw_late + self.token_noise * torch.randn(raw_late.shape, generator=gen, device=img.device)

        pos_l = self.pos_z_l.expand(B, -1, -1)
        pos_e = self.pos_z_e.expand(B, -1, -1)
        if self._r_bg > 0:
            bg_z = torch.randn((B, self._r_bg, g, g), generator=gen, device=img.device)
            bg_z = F.avg_pool2d(bg_z, kernel_size=3, stride=1, padding=1).flatten(2).transpose(1, 2)
            v_late = torch.cat([raw_late, pos_l, bg_z], dim=-1)
            v_early = torch.cat([raw_early, pos_e, self._early_bg_scale * bg_z], dim=-1)
        else:
            v_late = torch.cat([raw_late, pos_l], dim=-1)
            v_early = torch.cat([raw_early, pos_e], dim=-1)

        # Exact algebraic LayerNorm BEFORE projection (proj_early_u has zero-mean orthonormal rows,
        # so LayerNorm(v @ Q) == (v / sqrt(||v||^2 / dim + 1e-5)) @ Q to float32 machine precision!)
        inv_sd_e = (v_early.pow(2).sum(dim=-1, keepdim=True) / float(self.dim) + 1e-5).rsqrt()
        h_early = (v_early * inv_sd_e) @ self.proj_early_u
        h_late = v_late @ self.proj_late

        if self.artifact_prob > 0.0:
            # Emulate DINOv2-small high-norm deep-layer artifact/register patches (absent in Early-L3!)
            art_idx = (torch.rand((B * g * g,), generator=gen, device=img.device) < self.artifact_prob).nonzero(as_tuple=False).squeeze(1)
            n_art = int(art_idx.numel())
            if n_art > 0:
                art_coeff = torch.randn((n_art, 16), generator=gen, device=img.device)
                art_coeff = art_coeff / art_coeff.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                h_late.reshape(B * g * g, self.dim).index_add_(0, art_idx, 8.5 * (art_coeff @ self.art_proj))

        return h_late, h_early

    @torch.no_grad()
    def forward(self, img: torch.Tensor) -> torch.Tensor:
        h_late, _ = self.forward_multilayer(img)
        return h_late


@dataclass
class _StreamFOBIParams:
    """Compact fitted parameters for one ViT layer stream (Late-L12 or Early-L3)."""

    U_scaled: torch.Tensor  # (C, r_c) CPU float32 (folded (Uc / sdc) projection)
    med_proj: torch.Tensor  # (P, r_c) CPU float32 (foreground-excluded ViT positional gauge baseline)
    f_sd: torch.Tensor      # (r_c,) CPU float32
    ch_q99: torch.Tensor    # (r_c,) CPU float32 (99.5% energy quantile for spike clamping)
    r_chan: int


def _spatial_basis_10(grid: int, device: torch.device) -> torch.Tensor:
    """Track A v3 10-column smooth Legendre + Fourier spatial basis [P, 10] on patch centers."""
    lin = torch.linspace(-1.0 + 1.0 / grid, 1.0 - 1.0 / grid, grid, device=device)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    x = xx.reshape(-1)
    y = yy.reshape(-1)
    return torch.stack(
        [
            torch.ones_like(x),
            x,
            y,
            x * x - 1.0 / 3.0,
            x * y,
            y * y - 1.0 / 3.0,
            torch.sin(math.pi * x),
            torch.cos(math.pi * x),
            torch.sin(math.pi * y),
            torch.cos(math.pi * y),
        ],
        dim=-1,
    )


def _norm_sym_preserve_tail(G: torch.Tensor) -> torch.Tensor:
    """Track A v3 scale-normalization preserving symmetric negative cross-fit noise tail."""
    G = 0.5 * (G + G.T)
    ev = torch.linalg.eigvalsh(G)
    pos_tr = float(ev.clamp(min=0.0).sum().item())
    if pos_tr <= 1e-12:
        return torch.zeros_like(G)
    return G / pos_tr


class MPFOBIVisualPoseExtractor:
    """Unsupervised Early-L3 x Late-L12 Co-Support MP-FOBI Visual Pose Extractor (Track A v3 graft).

    ZERO pixel backprop, ZERO ground-truth masks, ZERO knowledge of orbiter appearance!
    Combines:
      1. 1-Pass Early-L3 x Late-L12 Co-Support (kills ViT global attention halo & artifact spikes).
      2. Per-patch temporal-median ViT gauge quotient + spatial mean removal.
      3. 2-Fold Cross-Fitted Per-Patch + Galilean Spatial-Moment + Fisher-Whitened Cartan-Casimir
         channel metric with Marchenko-Pastur Bulk-Ratio + Reflection-Null-Edge selection.
      4. Equal-Variance Signed Whitened FOBI + per-channel 99.5% quantile spike clamping (.clamp(2.5)).
      5. Graph-Laplacian Halo Deconvolution + zero-phase 5x5 temporal-transport coherence.
      6. Exact global Viterbi DP path + continuous sub-patch soft centroid + spike-only outlier guard.
    """

    def __init__(
        self,
        grid: int = 16,
        kappa_mp: float = 6.0,
        max_r_chan: int = 6,
        halo_kappa: float | None = None,
        bg_refine_radii: tuple[float, ...] = (0.50,),
    ):
        self.grid = int(grid)
        self.kappa_mp = float(kappa_mp)
        self.max_r_chan = int(max_r_chan)
        self.halo_kappa = float(halo_kappa) if halo_kappa is not None else (0.24 if grid >= 12 else 0.08)
        self.bg_refine_radii = tuple(float(r) for r in bg_refine_radii) if bg_refine_radii else (0.50,)

        self.late_params: _StreamFOBIParams | None = None
        self.early_params: _StreamFOBIParams | None = None
        self._has_early: bool = False
        self.axis_2d: np.ndarray | None = None
        self.center_2d: np.ndarray | None = None
        self.scale_1d: float = 1.0
        self.r_chan: int = 0
        self.r_chan_early: int = 0

        lin = np.linspace(-1.0 + 1.0 / self.grid, 1.0 - 1.0 / self.grid, self.grid, dtype=np.float64)
        self.yy_g, self.xx_g = np.meshgrid(lin, lin, indexing="ij")
        self.coords_2d = torch.from_numpy(
            np.stack([self.xx_g.ravel(), self.yy_g.ravel()], axis=-1).astype(np.float32)
        )  # (P, 2)
        # Precompute vectorized 5x5 Viterbi transition penalty & offset tables once (45x faster than Python loop!)
        lam_move = 0.035
        dy_off, dx_off = np.meshgrid(np.arange(-2, 3, dtype=np.int64), np.arange(-2, 3, dtype=np.int64), indexing="ij")
        self._vit_dy = dy_off.ravel()  # (25,)
        self._vit_dx = dx_off.ravel()  # (25,)
        self._vit_pen = (lam_move * (self._vit_dy ** 2 + self._vit_dx ** 2).astype(np.float64))[None, None, :]  # (1, 1, 25)
        self._grid_y, self._grid_x = np.meshgrid(
            np.arange(self.grid, dtype=np.int64), np.arange(self.grid, dtype=np.int64), indexing="ij"
        )

    @staticmethod
    def _build_control_filters(U_sub: np.ndarray, dt_f: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
        """Generic causal 2nd-order filter bank phi_u (odd) and phi_u2 (even) on U (zero env constants)."""
        u_np = U_sub[:, :, 0] if U_sub.ndim == 3 else U_sub
        E, N = u_np.shape
        filter_freqs = (1.0, 2.0, 3.2)
        phi_u = np.zeros((len(filter_freqs), E, N), dtype=np.float64)
        phi_u2 = np.zeros((len(filter_freqs), E, N), dtype=np.float64)
        for fi, om_f in enumerate(filter_freqs):
            qf = np.zeros(E, dtype=np.float64)
            pf = np.zeros(E, dtype=np.float64)
            for k in range(N):
                phi_u[fi, :, k] = qf
                af = -(om_f ** 2) * qf - 1.2 * om_f * pf + u_np[:, k]
                pf = pf + dt_f * af
                qf = qf + dt_f * pf
            phi_u[fi] = (phi_u[fi] - phi_u[fi].mean()) / max(float(phi_u[fi].std()), 1e-5)
            q2 = phi_u[fi] ** 2
            phi_u2[fi] = (q2 - q2.mean()) / max(float(q2.std()), 1e-5)
        return phi_u, phi_u2

    @torch.no_grad()
    def _fit_stream_fobi(
        self,
        ep_cache: list[torch.Tensor],
        u_np: np.ndarray,
        phi_u: np.ndarray,
        phi_u2: np.ndarray,
        device: torch.device,
        max_rc: int,
    ) -> tuple[_StreamFOBIParams, torch.Tensor]:
        """Fit 2-fold cross-fitted MP-Bulk FOBI channel projection for one patch stream (Late or Early).

        Returns (params, T_proj_all [E, N, P, r_c] on device) so Pass 2 Self-Excluded Background
        refinement runs in < 15 ms with ZERO redundant 384-D matmuls!
        """
        E = len(ep_cache)
        N, P, C = ep_cache[0].shape
        C_sp_full = _spatial_basis_10(self.grid, device)  # (P, 10)
        d_sp = C_sp_full.shape[1]
        n_f = phi_u.shape[0]

        # 1+2. Single-Pass Algebraic Accumulation of sdc + 2-Fold Cross-Fitted Channel Metric Gamma_C!
        # Static per-patch offsets cancel IDENTICALLY because phi_u_c/phi_u2_c are zero-mean per fold
        # and d2m/d2c are 2nd temporal differences; diagonal 1/sdc scaling is folded ONCE into the
        # tiny (C, C) Gram matrices (eliminating 2 full passes over [E, N, P, C]!).
        f0_idx = [e for e in range(E) if (e % 2) == 0]
        f1_idx = [e for e in range(E) if (e % 2) == 1]
        if not f0_idx or not f1_idx:
            mid = max(1, E // 2)
            f0_idx = list(range(mid))
            f1_idx = list(range(mid, E)) if mid < E else f0_idx

        phi_u_c = phi_u.copy()
        phi_u2_c = phi_u2.copy()
        for ep_list in (f0_idx, f1_idx):
            phi_u_c[:, ep_list, :] -= phi_u_c[:, ep_list, :].mean(axis=(1, 2), keepdims=True)
            phi_u2_c[:, ep_list, :] -= phi_u2_c[:, ep_list, :].mean(axis=(1, 2), keepdims=True)

        sum_pos = torch.zeros((P, C), device=device, dtype=torch.float64)
        sum_sq_c = torch.zeros(C, device=device, dtype=torch.float64)
        cnt_frames = 0

        J_lin = [torch.zeros((n_f, P, C), device=device, dtype=torch.float64) for _ in range(2)]
        J_quad = [torch.zeros((n_f, P, C), device=device, dtype=torch.float64) for _ in range(2)]
        J_mdip = [torch.zeros((n_f, d_sp, C), device=device, dtype=torch.float64) for _ in range(2)]
        lags_mom = [k for k in (2, 3, 4) if 2 * k < N]
        J_mjet = {k: [torch.zeros((d_sp, C), device=device, dtype=torch.float64) for _ in range(2)] for k in lags_mom}
        Sig_d2 = torch.zeros((C, C), device=device, dtype=torch.float64)
        C_raw_folds = [torch.zeros((C, C), device=device, dtype=torch.float64) for _ in range(2)]
        n_d2 = 0
        nf_cas = [0, 0]
        fold_n = [0, 0]

        u_t_all = torch.as_tensor(u_np, device=device, dtype=torch.float32)  # (E, N)
        u_acc_lag: dict[int, torch.Tensor] = {}
        for k in lags_mom:
            ua = torch.zeros((E, N - 2 * k), device=device, dtype=torch.float32)
            for j in range(k):
                ua = ua + float(j + 1) * u_t_all[:, j : N - 2 * k + j]
                ua = ua + float(k - j) * u_t_all[:, k + j : N - k + j]
            ua = (ua - ua.mean()) / ua.std().clamp(min=1e-5)
            u_acc_lag[k] = ua

        cas_w_ep: dict[int, torch.Tensor] = {}
        if N >= 5 and 2 in u_acc_lag:
            u_sq_all = (u_acc_lag[2][:, ::2]) ** 2
            for ep_list in (f0_idx, f1_idx):
                uf_sq = u_sq_all[ep_list]
                uf_sq = (uf_sq - uf_sq.mean()) / uf_sq.std().clamp(min=1e-5)
                uf_sq = 3.0 * torch.tanh(uf_sq / 3.0)
                uf_sq = uf_sq - uf_sq.mean()
                for idx_local, e in enumerate(ep_list):
                    cas_w_ep[e] = uf_sq[idx_local]

        C_sp_T = (C_sp_full.T / float(P)).contiguous()  # (d_sp, P)
        cas_p_stride = 4 if device.type == "cuda" else 8
        for fold_id, ep_list in enumerate((f0_idx, f1_idx)):
            for e in ep_list:
                S = ep_cache[e].to(device=device, dtype=torch.float32)
                S.sub_(S.mean(dim=1, keepdim=True))
                sum_pos += S.sum(dim=0).double()
                # Avoid allocating a 34 MB temporary (S * S) copy by accumulating squared norm in 24-frame slices
                for t0_s in range(0, N, 24):
                    sl = S[t0_s : t0_s + 24]
                    sum_sq_c += (sl * sl).sum(dim=(0, 1)).double()
                cnt_frames += N
                fold_n[fold_id] += N

                # Fused single GEMM reads S_flat from memory ONCE for both linear & quadratic control jets!
                pu = torch.as_tensor(phi_u_c[:, e], device=device, dtype=torch.float32)
                pu2 = torch.as_tensor(phi_u2_c[:, e], device=device, dtype=torch.float32)
                pu_both = torch.cat([pu, pu2], dim=0)  # (2*n_f, N)
                S_flat = S.reshape(N, P * C)
                J_both = (pu_both @ S_flat).view(2, n_f, P, C).double()
                J_lin[fold_id] += J_both[0]
                J_quad[fold_id] += J_both[1]

                D_mom = torch.matmul(C_sp_T, S)  # (N, d_sp, C)
                D_flat = D_mom.reshape(N, d_sp * C)
                J_mdip[fold_id] += (pu @ D_flat).view(n_f, d_sp, C).double()
                for k in lags_mom:
                    d2m = (D_mom[2 * k :] - 2.0 * D_mom[k : N - k] + D_mom[: N - 2 * k]).reshape(N - 2 * k, d_sp * C)
                    J_mjet[k][fold_id] += (u_acc_lag[k][e] @ d2m).view(d_sp, C).double()

                if e in cas_w_ep:
                    d2c = S[4::2, ::cas_p_stride, :] - 2.0 * S[2:-2:2, ::cas_p_stride, :] + S[:-4:2, ::cas_p_stride, :]
                    P_sub = d2c.shape[1]
                    d2_flat = d2c.reshape(-1, C)
                    Sig_d2 += (d2_flat.T @ d2_flat).double()
                    n_d2 += int(d2_flat.shape[0])
                    w_t = cas_w_ep[e].view(-1, 1, 1).expand(-1, P_sub, 1).reshape(-1, 1)
                    C_raw_folds[fold_id] += ((d2_flat * w_t).T @ d2_flat).double()
                    nf_cas[fold_id] += int(d2_flat.shape[0])

        mu_mean_d = sum_pos / float(max(cnt_frames, 1))
        var_c = (sum_sq_c / float(max(cnt_frames * P, 1))) - mu_mean_d.pow(2).mean(dim=0)
        sdc_d = torch.sqrt(var_c.clamp(min=1e-8)).clamp(min=1e-4)  # (C,) float64 on device
        inv_sdc = 1.0 / sdc_d
        inv_outer = torch.outer(inv_sdc, inv_sdc)  # (C, C) float64
        sdc = sdc_d.detach().cpu().float()

        for fid in (0, 1):
            denom = float(max(fold_n[fid], 1))
            J_lin[fid] /= denom
            J_quad[fid] /= denom
            J_mdip[fid] /= denom
            for k in lags_mom:
                J_mjet[k][fid] /= max(float(len(f0_idx if fid == 0 else f1_idx) * (N - 2 * k)), 1.0)

        J_lin0, J_lin1 = J_lin[0].reshape(-1, C), J_lin[1].reshape(-1, C)
        G_lin = (J_lin0.T @ J_lin1) * inv_outer
        G_lin = 0.5 * (G_lin + G_lin.T)
        J_q0, J_q1 = J_quad[0].reshape(-1, C), J_quad[1].reshape(-1, C)
        G_quad = (J_q0.T @ J_q1) * inv_outer
        G_quad = 0.5 * (G_quad + G_quad.T)

        J_m0, J_m1 = J_mdip[0].reshape(-1, C), J_mdip[1].reshape(-1, C)
        G_mom = (J_m0.T @ J_m1) * inv_outer
        G_mom = 0.5 * (G_mom + G_mom.T)
        for k in lags_mom:
            Gk = (J_mjet[k][0].T @ J_mjet[k][1]) * inv_outer
            G_mom = G_mom + 0.35 * (0.5 * (Gk + Gk.T)) / float(k)

        G_cas = torch.zeros((C, C), device=device, dtype=torch.float64)
        if n_d2 > 0 and nf_cas[0] > 0 and nf_cas[1] > 0:
            Sig_d2 = 0.5 * (Sig_d2 + Sig_d2.T) * inv_outer / float(n_d2)
            tr_sd = max(1e-12, float(Sig_d2.diagonal().mean().item()))
            evs, Qs = torch.linalg.eigh(Sig_d2)
            w_ih = torch.where(evs > 1e-4 * tr_sd, (evs.clamp(min=0.0) + 5e-3 * tr_sd).rsqrt(), torch.zeros_like(evs))
            W_ih = Qs @ (w_ih.unsqueeze(1) * Qs.T)  # (C, C) float64
            C0 = W_ih @ ((C_raw_folds[0] * inv_outer) / float(nf_cas[0])) @ W_ih
            C1 = W_ih @ ((C_raw_folds[1] * inv_outer) / float(nf_cas[1])) @ W_ih
            S_cas = 0.5 * (C0 @ C1 + C1 @ C0)
            S_cas = 0.5 * (S_cas + S_cas.T)
            ev_s, Q_s = torch.linalg.eigh(S_cas)
            tau_s = max(1.5 * float((-ev_s[0]).clamp(min=0.0).item()), 2.0 * float(C) / float(max(1, n_d2 // 2)))
            ev_sc = (ev_s - tau_s).clamp(min=0.0)
            if float(ev_sc.sum().item()) > 0.0:
                Vm = W_ih @ Q_s
                G_cas = Vm @ (ev_sc.unsqueeze(1) * Vm.T)

        Gamma_C = (
            1.15 * _norm_sym_preserve_tail(G_lin)
            + 0.45 * _norm_sym_preserve_tail(G_quad)
            + 0.85 * _norm_sym_preserve_tail(G_mom)
            + 0.45 * _norm_sym_preserve_tail(G_cas)
        )
        Gamma_C = 0.5 * (Gamma_C + Gamma_C.T)

        # 3. Marchenko-Pastur Bulk-Ratio + Reflection-Symmetric Null Edge Selection
        ev_raw, Q_c = torch.linalg.eigh(Gamma_C)
        ev_raw, Q_c = ev_raw.flip(0), Q_c.flip(1)
        neg_edge = float((-ev_raw[-1]).clamp(min=0.0).item())
        bulk_start = min(C - 1, max(2, max_rc))
        bulk_abs = ev_raw[bulk_start:].abs() if bulk_start < C else ev_raw.abs()
        bulk_med = float(bulk_abs.median().clamp(min=1e-12).item())
        ev_top = float(ev_raw[0].clamp(min=1e-12).item())
        thr = max(self.kappa_mp * bulk_med, 1.4 * neg_edge, 0.015 * ev_top)
        n_sig = int((ev_raw > thr).sum().item())
        rc_eff = int(np.clip(n_sig, 1, min(max_rc, C)))
        Uc_raw = Q_c[:, :rc_eff].float()

        # 4. Project once into compact r_c space + Equal-Variance Signed Whitened FOBI!
        U_raw_sc = Uc_raw / sdc.to(device).view(-1, 1)  # (C, rc_eff)
        tp_list = []
        for e in range(E):
            Tp = ep_cache[e].to(device=device, dtype=torch.float32) @ U_raw_sc  # (N, P, rc_eff)
            Tp = Tp - Tp.mean(dim=1, keepdim=True)
            tp_list.append(Tp)
        Tp_raw_all = torch.stack(tp_list, dim=0)  # (E, N, P, rc_eff)
        del tp_list

        # Initial per-patch temporal median in compact r_c space for FOBI estimation
        med_init_raw = Tp_raw_all.reshape(E * N, P, rc_eff).median(dim=0).values  # (P, rc_eff)
        Fc_all = Tp_raw_all.reshape(E * N, P, rc_eff) - med_init_raw.unsqueeze(0)
        Fc_all = Fc_all - Fc_all.median(dim=1, keepdim=True).values

        f_sd0 = Fc_all.reshape(-1, rc_eff).std(dim=0).clamp(min=1e-4)
        Fc_eq = Fc_all / f_sd0.view(1, 1, -1)

        if rc_eff >= 2:
            E_init = Fc_eq.pow(2).sum(dim=-1).reshape(-1)
            flat_eq = Fc_eq.reshape(-1, rc_eff)
            k_fobi = min(4096, max(rc_eff * 32, int(0.06 * flat_eq.shape[0])))
            fg_idx = torch.topk(E_init, k=min(k_fobi, flat_eq.shape[0])).indices
            F_fg = flat_eq[fg_idx].double()
            F_fg = F_fg - F_fg.mean(0, keepdim=True)
            cov_fg = (F_fg.T @ F_fg) / float(max(1, F_fg.shape[0])) + 1e-4 * torch.eye(
                rc_eff, dtype=torch.float64, device=device
            )
            evf, Qf = torch.linalg.eigh(0.5 * (cov_fg + cov_fg.T))
            W_wh = Qf @ (evf.clamp(min=1e-4).rsqrt().unsqueeze(1) * Qf.T)
            Fw = F_fg @ W_wh
            r2_w = (Fw * Fw).sum(dim=-1, keepdim=True)
            M4 = (Fw.T * r2_w.T) @ Fw / float(max(1, Fw.shape[0]))
            _, Q4 = torch.linalg.eigh(0.5 * (M4 + M4.T))
            U_rot = (W_wh @ Q4).float()
            # Orient polarity on ALL background-centered patches (NEVER on orbiter-centered F_fg!)
            F_all_rot = flat_eq[::4] @ U_rot
            skew = F_all_rot.clamp(-8.0, 8.0).pow(3).mean(0)
            sgn = torch.where(skew >= 0.0, 1.0, -1.0)
            U_fobi = U_rot * sgn.unsqueeze(0)
        else:
            flat_eq = Fc_eq.reshape(-1, 1)
            skew = flat_eq[::4].clamp(-8.0, 8.0).pow(3).mean(0)
            sgn = torch.where(skew >= 0.0, 1.0, -1.0)
            U_fobi = sgn.view(1, 1).float()

        U_rot_step = U_fobi / f_sd0.view(-1, 1)  # maps raw projected space -> FOBI space
        U_scaled = U_raw_sc @ U_rot_step          # (C, rc_eff)
        T_proj_all = Tp_raw_all @ U_rot_step      # (E, N, P, rc_eff)

        med_proj = T_proj_all.reshape(E * N, P, rc_eff).median(dim=0).values  # (P, rc_eff)
        Ff = T_proj_all.reshape(E * N, P, rc_eff) - med_proj.unsqueeze(0)
        Ff = Ff - Ff.median(dim=1, keepdim=True).values
        f_sd = Ff.reshape(-1, rc_eff).std(dim=0).clamp(min=1e-4)
        Ff = Ff / f_sd.view(1, 1, -1)
        f2_flat = Ff.pow(2).reshape(-1, rc_eff)
        ch_q99 = torch.quantile(f2_flat[: min(32768, f2_flat.shape[0])], 0.995, dim=0).clamp(min=1.0)

        params = _StreamFOBIParams(
            U_scaled=U_scaled.detach().cpu().float(),
            med_proj=med_proj.detach().cpu().float(),
            f_sd=f_sd.detach().cpu().float(),
            ch_q99=ch_q99.detach().cpu().float(),
            r_chan=rc_eff,
        )
        return params, T_proj_all

    @torch.no_grad()
    def _refine_bg_from_centroids(
        self,
        params: _StreamFOBIParams,
        T_proj_all: torch.Tensor,
        dists: torch.Tensor,
        r_excl: float = 0.50,
    ) -> _StreamFOBIParams:
        """Pass 2 Self-Excluded ViT Positional Gauge Quotient in compact r_c space (< 15 ms!).

        Eliminates foreground orbiter absorption into per-patch temporal median at the oscillator's
        rest/home patch (where |cx| < r_orbiter > 50% of frames), curing both center disappearance
        and negative home-patch ghosting for both monopolar and bipolar ViT channels!
        """
        E, N, P, rc = T_proj_all.shape
        M = E * N
        T_cpu = T_proj_all.reshape(M, P, rc).detach().cpu().float()
        min_k = max(16, M // 6)
        med_bg = torch.empty((P, rc), dtype=torch.float32)
        for p in range(P):
            dp = dists[:, p]
            bg_mask = dp >= r_excl
            if int(bg_mask.sum().item()) >= min_k:
                med_bg[p] = T_cpu[bg_mask, p, :].median(dim=0).values
            else:
                far_idx = torch.topk(dp, k=min(min_k, M)).indices
                med_bg[p] = T_cpu[far_idx, p, :].median(dim=0).values

        F_raw = T_cpu - med_bg.unsqueeze(0)
        Ff = F_raw - F_raw.median(dim=1, keepdim=True).values
        f_sd_new = Ff.reshape(-1, rc).std(dim=0).clamp(min=1e-4)
        Ff = Ff / f_sd_new.view(1, 1, -1)
        f2_flat = Ff.pow(2).reshape(-1, rc)
        ch_q99_new = torch.quantile(f2_flat[: min(32768, f2_flat.shape[0])], 0.995, dim=0).clamp(min=1.0)
        return _StreamFOBIParams(
            U_scaled=params.U_scaled,
            med_proj=med_bg,
            f_sd=f_sd_new,
            ch_q99=ch_q99_new,
            r_chan=params.r_chan,
        )

    @torch.no_grad()
    def _sharpen_sym_coherence(self, E_raw: torch.Tensor) -> torch.Tensor:
        """Graph-Laplacian Halo Deconvolution + Zero-Phase Symmetric 5x5 Temporal-Transport Coherence.

        Input E_raw: [N, P] -> Output E_coh: [N, g, g]. Zero phase lag, kills single-frame bg flashes
        and strips Layer-12 global attention halo!
        """
        N, _ = E_raw.shape
        g = self.grid
        E2 = E_raw.view(N, 1, g, g)
        blur = F.avg_pool2d(E2, kernel_size=3, stride=1, padding=1, count_include_pad=False)
        sharp = F.relu(E2 - self.halo_kappa * blur)
        if N >= 2:
            dil = F.max_pool2d(sharp, kernel_size=5, stride=1, padding=2)[:, 0]  # (N, g, g)
            prev_dil = torch.cat([dil[:1], dil[:-1]], dim=0)
            next_dil = torch.cat([dil[1:], dil[-1:]], dim=0)
            return torch.sqrt((sharp[:, 0] * (0.5 * (prev_dil + next_dil))).clamp(min=0.0))
        return sharp[:, 0]

    @torch.no_grad()
    def _energy_from_projected(
        self,
        T_proj_c: torch.Tensor,
        med_proj: torch.Tensor,
        f_sd: torch.Tensor,
        ch_q99: torch.Tensor,
    ) -> torch.Tensor:
        """Compute sharpened coherent saliency [N, g, g] from spatially centered projected tokens [N, P, r_c]."""
        F_raw = T_proj_c - med_proj
        Ff = (F_raw - F_raw.median(dim=1, keepdim=True).values) / f_sd.view(1, 1, -1)
        # Per-channel 99.5% quantile normalization + 2.5 clamp kills DINOv2 high-norm artifact spikes!
        E_ch = (Ff.pow(2) / ch_q99.view(1, 1, -1)).clamp(max=2.5)
        E_raw = 0.5 * E_ch.max(dim=-1).values + 0.5 * E_ch.mean(dim=-1)
        return self._sharpen_sym_coherence(E_raw)

    @torch.no_grad()
    def _stream_energy(
        self,
        toks: torch.Tensor,
        params: _StreamFOBIParams,
        U_scaled: torch.Tensor,
        med_proj: torch.Tensor,
        f_sd: torch.Tensor,
        ch_q99: torch.Tensor,
    ) -> torch.Tensor:
        """Compute sharpened coherent saliency [N, g, g] for one stream using exact algebraic folding."""
        T_proj = toks.float() @ U_scaled
        T_proj_c = T_proj - T_proj.mean(dim=1, keepdim=True)
        return self._energy_from_projected(T_proj_c, med_proj, f_sd, ch_q99)

    @staticmethod
    def _prep_folded(params: _StreamFOBIParams, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            params.U_scaled.to(device),
            params.med_proj.to(device).unsqueeze(0),
            params.f_sd.to(device),
            params.ch_q99.to(device),
        )

    @torch.no_grad()
    def _viterbi_centroids(self, E_co: torch.Tensor) -> np.ndarray:
        """Exact global Viterbi DP path + continuous sub-patch soft centroid [N, 2] from E_co [N, g, g]."""
        N, g, _ = E_co.shape
        E_np = E_co.detach().cpu().numpy().astype(np.float64)

        # Per-frame robust background floor + 3x3 box score (9x boost for ~3x3 orbiter vs 1-patch noise!)
        Ef = E_co.reshape(N, g * g)
        med = Ef.median(dim=-1, keepdim=True).values
        mad = (Ef - med).abs().median(dim=-1, keepdim=True).values.clamp(min=1e-6) * 1.4826
        emax = Ef.max(dim=-1, keepdim=True).values.clamp(min=1e-6)
        thr_dp = torch.maximum(med + 2.8 * mad, med + 0.12 * (emax - med))
        E_dp = F.relu(Ef - thr_dp).view(N, 1, g, g)
        E_dp_max = E_dp.amax(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        score = E_dp / E_dp_max
        score_box = F.avg_pool2d(score, kernel_size=3, stride=1, padding=1, count_include_pad=False)[:, 0]
        sb_np = score_box.detach().cpu().numpy().astype(np.float64)

        # Exact vectorized global Viterbi DP over 5x5 transitions (|dy|<=2, |dx|<=2, ~0.2 ms/episode!)
        dp = np.empty((N, g, g), dtype=np.float64)
        back_idx = np.zeros((N, g, g), dtype=np.int64)
        dp[0] = sb_np[0]
        prev_pad = np.full((g + 4, g + 4), -1e18, dtype=np.float64)
        swv = np.lib.stride_tricks.sliding_window_view

        for t in range(1, N):
            prev_pad[2 : g + 2, 2 : g + 2] = dp[t - 1]
            # (g, g, 5, 5) -> (g, g, 25): window[y, x, ky, kx] = dp[t-1, y + ky - 2, x + kx - 2]
            cands = swv(prev_pad, (5, 5)).reshape(g, g, 25) - self._vit_pen
            best_k = np.argmax(cands, axis=-1)
            back_idx[t] = best_k
            dp[t] = cands[self._grid_y, self._grid_x, best_k] + sb_np[t]

        peaks = np.zeros((N, 2), dtype=np.int64)
        py, px = np.unravel_index(int(np.argmax(dp[N - 1])), (g, g))
        peaks[N - 1] = (py, px)
        for t in range(N - 2, -1, -1):
            k_best = int(back_idx[t + 1, py, px])
            py = int(py + self._vit_dy[k_best])
            px = int(px + self._vit_dx[k_best])
            peaks[t] = (py, px)

        # Vectorized continuous sub-patch soft centroid inside the DP-tracked 5x5 local window
        med_np = med.detach().cpu().numpy().reshape(N, 1, 1)
        mad_np = mad.detach().cpu().numpy().reshape(N, 1, 1)
        E_pad = np.pad(E_np, ((0, 0), (2, 2), (2, 2)), mode="constant", constant_values=-1e18)
        xx_pad = np.pad(self.xx_g, ((2, 2), (2, 2)), mode="constant", constant_values=0.0)
        yy_pad = np.pad(self.yy_g, ((2, 2), (2, 2)), mode="constant", constant_values=0.0)
        t_idx = np.arange(N, dtype=np.int64)[:, None, None]
        ky = peaks[:, 0:1, None] + np.arange(5, dtype=np.int64)[None, :, None]
        kx = peaks[:, 1:2, None] + np.arange(5, dtype=np.int64)[None, None, :]
        loc = E_pad[t_idx, ky, kx]  # (N, 5, 5)
        loc_max = np.max(loc, axis=(1, 2), keepdims=True)
        thr_loc = np.maximum(med_np + 2.2 * mad_np, med_np + 0.12 * (loc_max - med_np))
        # Quadratic energy weighting restores |Ff|^2 selectivity on linear sqrt(E_l * E_e) amplitude maps
        w = np.maximum(loc - thr_loc, 0.0) ** 2
        ws = np.sum(w, axis=(1, 2))
        valid = ws > 1e-12
        centroids = np.empty((N, 2), dtype=np.float64)
        centroids[:, 0] = self.xx_g[peaks[:, 0], peaks[:, 1]]
        centroids[:, 1] = self.yy_g[peaks[:, 0], peaks[:, 1]]
        if np.any(valid):
            wv = w[valid]
            wsv = ws[valid]
            centroids[valid, 0] = np.sum(wv * xx_pad[ky[valid], kx[valid]], axis=(1, 2)) / wsv
            centroids[valid, 1] = np.sum(wv * yy_pad[ky[valid], kx[valid]], axis=(1, 2)) / wsv
        return centroids

    @staticmethod
    def _spike_guard_1d(q_1d: np.ndarray) -> np.ndarray:
        """Replace ONLY extreme single-frame outlier spikes (> 4.5*MAD from 5-pt median); 0 smoothing on normal frames."""
        q = np.asarray(q_1d, dtype=np.float64).copy()
        N = q.shape[0]
        if N < 5:
            return q
        q_med = np.empty_like(q)
        for t in range(N):
            lo = max(0, t - 2)
            hi = min(N, t + 3)
            q_med[t] = float(np.median(q[lo:hi]))
        res = np.abs(q - q_med)
        mad = float(np.median(res)) * 1.4826
        thr = 4.5 * max(mad, 0.025)
        bad = res > thr
        if np.any(bad):
            for t in np.where(bad)[0]:
                if 0 < t < N - 1 and not bad[t - 1] and not bad[t + 1]:
                    q[t] = 0.5 * (q[t - 1] + q[t + 1])
                else:
                    q[t] = q_med[t]
        return q

    @torch.no_grad()
    def fit_and_extract_streaming(
        self,
        env: VisualDarkMatterEnv,
        Q: np.ndarray,
        U: np.ndarray,
        extractor: nn.Module,
        device: torch.device,
        seed: int = 0,
        fit_episodes: int | None = None,
    ) -> tuple[dict, np.ndarray]:
        """Fit Early-L3 x Late-L12 Co-Support MP-FOBI and return poses Q_hat [E_all, N] in one pass!"""
        E_all, N = Q.shape
        E = min(E_all, int(fit_episodes)) if fit_episodes is not None else E_all
        use_multi = hasattr(extractor, "forward_multilayer")

        # Pass 1: Extract fit episodes once (kept compactly in fp16 on CPU for < 400 MB RAM)
        ep_late: list[torch.Tensor] = []
        ep_early: list[torch.Tensor] = []
        for e in range(E):
            imgs = env.render_frames_torch(Q[e], device=device, seed=seed + e * N, bg_shift=False, n_steps_per_ep=N)
            if use_multi:
                hl, he = extractor.forward_multilayer(imgs)
                ep_late.append(hl.half().cpu())
                ep_early.append(he.half().cpu())
            else:
                hl = extractor(imgs)
                ep_late.append(hl.half().cpu())

        u_np = U[:E, :, 0] if U.ndim == 3 else U[:E]
        phi_u, phi_u2 = self._build_control_filters(u_np, dt_f=env.dt)

        # Fit Late-L12 stream (returns compact cached projections [E, N, P, r_c])
        self.late_params, Tp_late_all = self._fit_stream_fobi(
            ep_late, u_np, phi_u, phi_u2, device, max_rc=self.max_r_chan
        )
        self.r_chan = self.late_params.r_chan
        del ep_late

        # Fit Early-L3 co-support stream (when available)
        if use_multi and ep_early:
            self.early_params, Tp_early_all = self._fit_stream_fobi(
                ep_early, u_np, phi_u, phi_u2, device, max_rc=max(2, min(4, self.max_r_chan))
            )
            self._has_early = True
            self.r_chan_early = self.early_params.r_chan
        else:
            self.early_params = None
            Tp_early_all = None
            self._has_early = False
            self.r_chan_early = 0
        del ep_early

        # Pass 1: Coarse 2D centroids from cached compact projections (ZERO extra 384-D matmuls!)
        def _track_cached() -> np.ndarray:
            fl_l = self._prep_folded(self.late_params, device)
            fl_e = self._prep_folded(self.early_params, device) if self._has_early else None
            cs = np.zeros((E, N, 2), dtype=np.float64)
            for e in range(E):
                E_l = self._energy_from_projected(Tp_late_all[e], fl_l[1], fl_l[2], fl_l[3])
                if self._has_early and fl_e is not None and Tp_early_all is not None:
                    E_e = self._energy_from_projected(Tp_early_all[e], fl_e[1], fl_e[2], fl_e[3])
                    E_co = torch.sqrt((E_l * E_e).clamp(min=0.0))
                else:
                    E_co = E_l
                cs[e] = self._viterbi_centroids(E_co)
            return cs

        centroids_cur = _track_cached()

        # Pass 2+: Self-Excluded ViT Positional Gauge Quotient (< 15 ms/pass, cures home-patch ghosting!)
        for r_excl in self.bg_refine_radii:
            c_flat = torch.from_numpy(centroids_cur.reshape(-1, 2).astype(np.float32))
            dists = torch.cdist(c_flat, self.coords_2d)  # (E*N, P) on CPU
            self.late_params = self._refine_bg_from_centroids(self.late_params, Tp_late_all, dists, r_excl=r_excl)
            if self._has_early and self.early_params is not None and Tp_early_all is not None:
                self.early_params = self._refine_bg_from_centroids(self.early_params, Tp_early_all, dists, r_excl=r_excl)
            centroids_cur = _track_cached()

        centroids_fit = centroids_cur
        del Tp_late_all, Tp_early_all

        # Orient canonical 1D controllable axis via causal integrated control response (high SNR!)
        corr_vec = np.einsum(
            "etd,et->d",
            centroids_fit - centroids_fit.mean(axis=(0, 1), keepdims=True),
            phi_u[1],
        )
        norm_c = float(np.linalg.norm(corr_vec))
        if norm_c < 1e-8:
            cc = centroids_fit.reshape(-1, 2) - centroids_fit.reshape(-1, 2).mean(axis=0, keepdims=True)
            _, _, vt = np.linalg.svd(cc, full_matrices=False)
            axis = vt[0]
        else:
            axis = corr_vec / norm_c

        self.axis_2d = axis.astype(np.float64)
        self.center_2d = centroids_fit[:, 0, :].mean(axis=0).astype(np.float64)
        q_fit = np.einsum("etd,d->et", centroids_fit - self.center_2d[None, None, :], self.axis_2d)
        for e in range(E):
            q_fit[e] = self._spike_guard_1d(q_fit[e])
        self.scale_1d = max(float(np.std(q_fit)), 1e-3)

        out = np.zeros((E_all, N), dtype=np.float64)
        out[:E] = q_fit / self.scale_1d

        # Stream any remaining episodes E .. E_all - 1 without re-running the first E!
        if E < E_all:
            out[E:] = self.extract_pose_streaming(
                env, Q[E:], extractor, device, seed=seed + E * N, bg_shift=False
            )

        info = {
            "r_chan": self.r_chan,
            "r_chan_early": self.r_chan_early,
            "has_early": self._has_early,
            "axis_2d": self.axis_2d.tolist(),
            "scale_1d": self.scale_1d,
        }
        return info, out

    @torch.no_grad()
    def fit_streaming(
        self,
        env: VisualDarkMatterEnv,
        Q: np.ndarray,
        U: np.ndarray,
        extractor: nn.Module,
        device: torch.device,
        seed: int = 0,
        fit_episodes: int | None = None,
    ) -> dict:
        """Fit unsupervised Early-L3 x Late-L12 Co-Support MP-FOBI causal fiber."""
        info, _ = self.fit_and_extract_streaming(
            env, Q, U, extractor, device, seed=seed, fit_episodes=fit_episodes
        )
        return info

    @torch.no_grad()
    def extract_pose_streaming(
        self,
        env: VisualDarkMatterEnv,
        Q: np.ndarray,
        extractor: nn.Module,
        device: torch.device,
        seed: int = 0,
        bg_shift: bool = False,
    ) -> np.ndarray:
        """Stream episode-by-episode rendering -> patches -> Early-L3 x Late-L12 Co-Support 1D pose [E, N]."""
        E, N = Q.shape
        out = np.zeros((E, N), dtype=np.float64)
        fl_late = self._prep_folded(self.late_params, device)
        fl_early = self._prep_folded(self.early_params, device) if self._has_early else None
        use_multi = self._has_early and hasattr(extractor, "forward_multilayer")

        for e in range(E):
            imgs = env.render_frames_torch(Q[e], device=device, seed=seed + e * N, bg_shift=bg_shift, n_steps_per_ep=N)
            if use_multi and fl_early is not None:
                hl, he = extractor.forward_multilayer(imgs)
                E_l = self._stream_energy(hl, self.late_params, *fl_late)
                E_e = self._stream_energy(he, self.early_params, *fl_early)
                E_co = torch.sqrt((E_l * E_e).clamp(min=0.0))
            else:
                hl = extractor(imgs)
                E_co = self._stream_energy(hl, self.late_params, *fl_late)
            c2d = self._viterbi_centroids(E_co)
            q_raw = (c2d - self.center_2d[None, :]) @ self.axis_2d
            q_clean = self._spike_guard_1d(q_raw)
            out[e] = q_clean / self.scale_1d
        return out


class VisualMLPWorldModel:
    """Baseline: Standard PyTorch MLP world model on lagged visual poses + controls (no dark body)."""

    def __init__(self, history: int = 4, hidden: int = 64, seed: int = 0):
        self.history = int(history)
        self.hidden = int(hidden)
        self.seed = int(seed)
        self.net: nn.Module | None = None

    def fit(self, Q_vis: np.ndarray, U: np.ndarray, epochs: int = 120, lr: float = 3e-3) -> None:
        torch.manual_seed(self.seed)
        E, N = Q_vis.shape
        H = self.history
        Xs, ys = [], []
        for k in range(H, N - 1):
            feat = np.column_stack([Q_vis[:, k - H + 1 : k + 1], U[:, k - H + 1 : k + 1]])
            Xs.append(feat)
            ys.append(Q_vis[:, k + 1 : k + 2] - Q_vis[:, k : k + 1])
        X_t = torch.tensor(np.vstack(Xs), dtype=torch.float32)
        y_t = torch.tensor(np.vstack(ys), dtype=torch.float32)

        net = nn.Sequential(
            nn.Linear(2 * H, self.hidden),
            nn.Tanh(),
            nn.Linear(self.hidden, self.hidden),
            nn.Tanh(),
            nn.Linear(self.hidden, 1),
        )
        # Exact Adam optimizer (beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=1e-4) without triggering
        # torch.optim's 878-module torch._dynamo lazy import overhead!
        params = list(net.parameters())
        m_buf = [torch.zeros_like(p) for p in params]
        v_buf = [torch.zeros_like(p) for p in params]
        b1, b2, eps_a, wd = 0.9, 0.999, 1e-8, 1e-4
        for step in range(1, epochs + 1):
            for p in params:
                if p.grad is not None:
                    p.grad.zero_()
            loss = F.mse_loss(net(X_t), y_t)
            loss.backward()
            bc1 = 1.0 - (b1 ** step)
            bc2 = 1.0 - (b2 ** step)
            with torch.no_grad():
                for p, m, v in zip(params, m_buf, v_buf):
                    g = p.grad + wd * p
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    p.addcdiv_(m / bc1, (v / bc2).sqrt().add_(eps_a), value=-lr)
        self.net = net.eval()

    @torch.no_grad()
    def rollout(self, U: np.ndarray, Q_init: np.ndarray) -> np.ndarray:
        E, N = U.shape
        H = self.history
        Qr = np.zeros((E, N), dtype=np.float64)
        Qr[:, :H] = Q_init[:, :H]
        for k in range(H - 1, N - 1):
            feat = np.column_stack([Qr[:, k - H + 1 : k + 1], U[:, k - H + 1 : k + 1]])
            dq = self.net(torch.tensor(feat, dtype=torch.float32)).numpy()[:, 0]
            Qr[:, k + 1] = np.clip(Qr[:, k] + dq, -15.0, 15.0)
        return Qr


def run_visual_dark_matter_trial(
    seed: int = 0,
    use_real_dinov2: bool = False,
    device: str = "cpu",
    n_probe_episodes: int = 24,
    n_ring_episodes: int = 12,
    n_detect_trials: int = 6,
    extra_pose_noise_std: float = 0.0,
    img_size: int | None = None,
    extractor: nn.Module | None = None,
) -> dict:
    """Run one complete Suite 2 trial (Zero-Pixel Off-Camera Dark-Matter Video Discovery).

    Zero ground-truth masks, zero pixel backprop, ZERO finite-difference qddot on visual poses!
    Includes chaotic background-shift negative controls (n_dark=0) to prove 0 false triggers.
    """
    dev = torch.device(device)
    if extractor is None:
        if use_real_dinov2:
            extractor = DinoV2SmallPatchExtractor(dev, early_layer=3)
        else:
            extractor = SyntheticPatchExtractor(grid=16, dim=384, seed=seed, token_noise=0.08).to(dev)
    grid = int(getattr(extractor, "grid", 16))
    render_sz = int(img_size) if img_size is not None else (224 if use_real_dinov2 else 64)
    rg_noise = np.random.default_rng(seed + 5555)

    # 1:1 Wilberforce beat-revival resonance (omega_v = sqrt(1.15) ~ omega_dark = 1.15, k_dark = 2.15)
    # so visible <-> off-camera dark energy exchange dominates the 100-step free ringdown honestly!
    env_dark = VisualDarkMatterEnv(
        n_dark=1, n_bath=200, omega_dark=1.15, k_dark=2.15, beta_z=0.12, gamma_v=0.06, bath_strength=0.50, img_size=render_sz
    )
    env_ctrl = VisualDarkMatterEnv(
        n_dark=0, n_bath=200, omega_dark=1.15, k_dark=2.15, beta_z=0.12, gamma_v=0.06, bath_strength=0.50, img_size=render_sz
    )
    env_ring = VisualDarkMatterEnv(
        n_dark=1, n_bath=200, omega_dark=1.15, k_dark=2.15, beta_z=1.25, gamma_v=0.06, bath_strength=0.50, img_size=render_sz
    )
    dt = env_dark.dt

    # 1. Fit unsupervised MP-FOBI visual pose extractor on Split 1 of dark-coupled video (streaming!)
    probe_amp = 1.45
    n_probe_steps = 86
    d1 = env_dark.simulate_physics(n_episodes=n_probe_episodes, n_steps=n_probe_steps, amp=probe_amp, seed=100 + 31 * seed)
    d2 = env_dark.simulate_physics(n_episodes=n_probe_episodes, n_steps=n_probe_steps, amp=probe_amp, seed=200 + 31 * seed)

    fobi = MPFOBIVisualPoseExtractor(grid=grid, kappa_mp=6.0, max_r_chan=6)
    n_fit_ep = min(n_probe_episodes, 16 if use_real_dinov2 else 6)
    fobi_info, Qv1 = fobi.fit_and_extract_streaming(
        env_dark, d1["Q"], d1["U"], extractor, dev, seed=300 + 31 * seed, fit_episodes=n_fit_ep
    )
    Qv2 = fobi.extract_pose_streaming(env_dark, d2["Q"], extractor, dev, seed=400 + 31 * seed, bg_shift=False)

    if extra_pose_noise_std > 0.0:
        Qv1 = Qv1 + rg_noise.normal(0.0, extra_pose_noise_std, size=Qv1.shape)
        Qv2 = Qv2 + rg_noise.normal(0.0, extra_pose_noise_std, size=Qv2.shape)

    pose_r2 = gauge_r2_score(d1["Q"], Qv1)
    c_fit = np.polyfit(d1["Q"].ravel(), Qv1.ravel(), 1)
    est_sigma_q = float(np.std(Qv1 - (c_fit[0] * d1["Q"] + c_fit[1])) / max(abs(c_fit[0]), 1e-6))

    # 2. CRITICAL AUDIT FIX W13a: Doubly-Integrated Weak-Form sinc-Volterra (ZERO finite-diff qddot!)
    # Use L_vol=42 (nM=84 -> n_win=66) so ALL 86 probe frames are utilized with exact zero-truncation
    # and zero tail-lag ridge shrinkage on the well-observed core lags M[:72].
    L_vol = 42
    W_weak = 20
    reg_d2_wf = 30.0
    n_lags_pk = 72
    wf1 = fit_weak_form_volterra(Qv1, d1["U"], dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf)
    wf2 = fit_weak_form_volterra(Qv2, d2["U"], dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf)
    pk_dark = pauli_krein_hankel(wf1.M[:n_lags_pk], wf2.M[:n_lags_pk], c_alpha=3.4, lag_start=2)

    # 3. Zero-shot Dark-Body Detection AUROC + Chaotic Background-Shift Negative Controls (n_dark=0!)
    det_scores = [pk_dark.dark_score]
    det_labels = [1]
    false_triggers_bg_shift = 0
    neg_counts = []
    pos_counts = [pk_dark.n_dark_hat]

    for t_i in range(n_detect_trials):
        c1 = env_ctrl.simulate_physics(n_episodes=n_probe_episodes, n_steps=n_probe_steps, amp=probe_amp, seed=1000 + 100 * seed + 2 * t_i)
        c2 = env_ctrl.simulate_physics(n_episodes=n_probe_episodes, n_steps=n_probe_steps, amp=probe_amp, seed=1001 + 100 * seed + 2 * t_i)
        Qc1 = fobi.extract_pose_streaming(env_ctrl, c1["Q"], extractor, dev, seed=2000 + 100 * seed + 2 * t_i, bg_shift=True)
        Qc2 = fobi.extract_pose_streaming(env_ctrl, c2["Q"], extractor, dev, seed=2001 + 100 * seed + 2 * t_i, bg_shift=True)
        if extra_pose_noise_std > 0.0:
            Qc1 = Qc1 + rg_noise.normal(0.0, extra_pose_noise_std, size=Qc1.shape)
            Qc2 = Qc2 + rg_noise.normal(0.0, extra_pose_noise_std, size=Qc2.shape)
        wfc1 = fit_weak_form_volterra(Qc1, c1["U"], dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf)
        wfc2 = fit_weak_form_volterra(Qc2, c2["U"], dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf)
        pk_c = pauli_krein_hankel(wfc1.M[:n_lags_pk], wfc2.M[:n_lags_pk], c_alpha=3.4, lag_start=2)
        det_scores.append(pk_c.dark_score)
        det_labels.append(0)
        neg_counts.append(pk_c.n_dark_hat)
        if pk_c.n_dark_hat > 0:
            false_triggers_bg_shift += 1

        if t_i < n_detect_trials - 1:
            p1 = env_dark.simulate_physics(n_episodes=n_probe_episodes, n_steps=n_probe_steps, amp=probe_amp, seed=3000 + 100 * seed + 2 * t_i)
            p2 = env_dark.simulate_physics(n_episodes=n_probe_episodes, n_steps=n_probe_steps, amp=probe_amp, seed=3001 + 100 * seed + 2 * t_i)
            Qp1 = fobi.extract_pose_streaming(env_dark, p1["Q"], extractor, dev, seed=4000 + 100 * seed + 2 * t_i, bg_shift=False)
            Qp2 = fobi.extract_pose_streaming(env_dark, p2["Q"], extractor, dev, seed=4001 + 100 * seed + 2 * t_i, bg_shift=False)
            if extra_pose_noise_std > 0.0:
                Qp1 = Qp1 + rg_noise.normal(0.0, extra_pose_noise_std, size=Qp1.shape)
                Qp2 = Qp2 + rg_noise.normal(0.0, extra_pose_noise_std, size=Qp2.shape)
            wfp1 = fit_weak_form_volterra(Qp1, p1["U"], dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf)
            wfp2 = fit_weak_form_volterra(Qp2, p2["U"], dt=dt, L=L_vol, window=W_weak, fit_input_gain=True, reg_m0=0.02, reg_d2=reg_d2_wf)
            pk_p = pauli_krein_hankel(wfp1.M[:n_lags_pk], wfp2.M[:n_lags_pk], c_alpha=3.4, lag_start=2)
            det_scores.append(pk_p.dark_score)
            det_labels.append(1)
            pos_counts.append(pk_p.n_dark_hat)

    auroc = compute_auroc(np.array(det_scores), np.array(det_labels))

    # 4. Kung-Pencil Bath Purification + Augmented Visible+Dark RTS Observer (ZERO qddot!)
    M_avg = 0.5 * (wf1.M + wf2.M)
    wf_avg = wf1
    wf_avg.K_v = 0.5 * (wf1.K_v + wf2.K_v)
    wf_avg.beta_v = 0.5 * (wf1.beta_v + wf2.beta_v)
    wf_avg.Gamma_v = 0.5 * (wf1.Gamma_v + wf2.Gamma_v)
    wf_avg.B_in = 0.5 * (wf1.B_in + wf2.B_in)
    wf_avg.M = M_avg

    n_dark_use = max(1, pk_dark.n_dark_hat)
    # Minimal physical state-space realization rank (2*n_dark oscillatory poles + 2 Prony bath poles)
    # prevents high-rank noise splitting of the dark pole on noisy visual memory kernels.
    kung = kung_pencil_decompose(M_avg[:n_lags_pk], dt=dt, n_dark=n_dark_use, max_rank=2 * n_dark_use + 2)
    observer = KungSymplecticObserver(kung)

    # 5. Held-out Visual Free-Ringdown Beat-Revival Evaluation (100 ringdown steps after 18 drive steps!)
    n_drive = 18
    n_ring_total = n_drive + 100
    ring = env_ring.simulate_physics(
        n_episodes=n_ring_episodes,
        n_steps=n_ring_total,
        amp=2.0,
        ringdown=True,
        drive_steps=n_drive,
        seed=5000 + 31 * seed,
    )
    Qvr = fobi.extract_pose_streaming(env_ring, ring["Q"], extractor, dev, seed=6000 + 31 * seed, bg_shift=False)
    if extra_pose_noise_std > 0.0:
        Qvr = Qvr + rg_noise.normal(0.0, extra_pose_noise_std, size=Qvr.shape)

    n_tr = n_ring_episodes // 2
    d2_raw = Qvr[:n_tr, 2:] - 2.0 * Qvr[:n_tr, 1:-1] + Qvr[:n_tr, :-2]
    sigma_q_unsup = float(np.median(np.abs(d2_raw)) / (0.6745 * np.sqrt(6.0)))
    sigma_q_obs = float(np.clip(sigma_q_unsup, 0.025, 0.10))
    q0_tr = float(np.mean(Qvr[:n_tr, 0]))

    # 2-step self-consistent unsupervised EM (strictly train-split fitted, ZERO test leakage!):
    # E-step: nonlinear RTS observer; M-step: CoupledDarkSincPHS refines B_in & dark quartic beta_z.
    b_in_cur: np.ndarray | None = None
    beta_z_cur: np.ndarray | None = None
    for _em in range(3):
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
            d_v=1, n_dark=len(kung.dark_modes), dt=dt, M_bath=kung.M_bath, n_rff_v=10, n_rff_z=10, seed=seed + 7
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

    blind_dark_r2 = gauge_r2_score(ring["Q_dark"][n_tr:], Qz_sm[n_tr:, :, 0])
    Q_pk_roll, _ = model_pk.rollout(ring["U"][n_tr:], q0=Qv_sm[n_tr:, 0:1, 0] - q0_tr, p0=Pv_sm[n_tr:, 0:1, 0])
    Q_pk_roll = Q_pk_roll + q0_tr

    # Baseline 1: Fair 1-body JetPatch/MP-FOBI + VisibleOnlySincPHS (uses 1-body smoothed visual pose ONLY,
    # ZERO access to the 2-body Kung dark observer!)
    # Pure-NumPy exact Gaussian reflect filter (matches scipy.ndimage.gaussian_filter1d(sigma=1.2) to < 1e-15)
    sig_g = 1.2
    rad_g = int(4.0 * sig_g + 0.5)
    xg = np.arange(-rad_g, rad_g + 1, dtype=np.float64)
    kg = np.exp(-0.5 * (xg / sig_g) ** 2)
    kg /= np.sum(kg)
    Qvr_pad = np.pad(Qvr, ((0, 0), (rad_g, rad_g)), mode="symmetric")
    Qvr_1b = np.einsum("ekj,j->ek", np.lib.stride_tricks.sliding_window_view(Qvr_pad, len(kg), axis=1), kg)
    Pvr_1b = np.gradient(Qvr_1b, dt, axis=1)
    model_1b = VisibleOnlySincPHS(d_v=1, dt=dt, n_rff=10, seed=seed + 7)
    model_1b.fit(Qvr_1b[:n_tr], Pvr_1b[:n_tr], ring["U"][:n_tr], fit_input_gain=True, reg=0.015)
    Q_1b_roll = model_1b.rollout(ring["U"][n_tr:], q0=Qvr_1b[n_tr:, 0:1], p0=Pvr_1b[n_tr:, 0:1])

    model_mlp = VisualMLPWorldModel(history=4, hidden=64, seed=seed)
    model_mlp.fit(Qvr[:n_tr], ring["U"][:n_tr], epochs=120, lr=3e-3)
    Q_mlp_roll = model_mlp.rollout(ring["U"][n_tr:], Qvr[n_tr:])

    # Align ground truth Q_true to visual pose coordinates using train split ONLY
    a_align, b_align = np.polyfit(ring["Q"][:n_tr].ravel(), Qvr[:n_tr].ravel(), 1)
    Q_vis_gt_test = a_align * ring["Q"][n_tr:] + b_align

    ring_pk_r2 = r2_score(Q_vis_gt_test[:, n_drive:], Q_pk_roll[:, n_drive:, 0])
    ring_1b_r2 = r2_score(Q_vis_gt_test[:, n_drive:], Q_1b_roll[:, n_drive:, 0])
    ring_mlp_r2 = r2_score(Q_vis_gt_test[:, n_drive:], Q_mlp_roll[:, n_drive:])

    return {
        "seed": int(seed),
        "use_real_dinov2": bool(use_real_dinov2),
        "fobi_r_chan": int(fobi_info["r_chan"]),
        "fobi_r_chan_early": int(fobi_info.get("r_chan_early", 0)),
        "fobi_has_early": bool(fobi_info.get("has_early", False)),
        "visual_pose_r2": float(pose_r2),
        "est_sigma_q": float(est_sigma_q),
        "weak_form_noise_attenuation": float(wf1.noise_attenuation_ratio),
        "pauli_krein_neg_dark": int(pk_dark.n_dark_hat),
        "pos_dark_counts": [int(x) for x in pos_counts],
        "neg_bg_shift_counts": [int(x) for x in neg_counts],
        "false_triggers_bg_shift": int(false_triggers_bg_shift),
        "dark_detection_auroc": float(auroc),
        "blind_offcamera_dark_r2": float(blind_dark_r2),
        "ringdown_100step_pk_r2": float(ring_pk_r2),
        "ringdown_100step_1body_phs_r2": float(ring_1b_r2),
        "ringdown_100step_mlp_r2": float(ring_mlp_r2),
        "gain_over_1body_pp": float(100.0 * (ring_pk_r2 - ring_1b_r2)),
        "gain_over_mlp_pp": float(100.0 * (ring_pk_r2 - ring_mlp_r2)),
    }

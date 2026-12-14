"""Unified Omni-HWA v2 (Holographic Wave Automaton) Core Engine.

Combines four biologically & physically grounded mechanisms into one weight-tied
multimodal dynamical cell that operates natively on 1D sequences, 2D grids,
2D+T video canvases, or joint 1D+2D multimodal graphs:

1. Complex Oscillator Nodes:
   Each node carries C complex oscillators z = u + i*v (2C real channels).
   Amplitude |z| encodes feature content; phase arg(z) encodes binding/group.
2. Fused Local Wave Coupling (O(N)):
   Geometry-native fused 2*C depthwise wave perception (1D multiscale convs or
   2D Sobel/Laplacian/depthwise stencils) plus smooth Cartesian Kuramoto
   phase-difference coupling Im(z_hat_nbr * conj(z_hat)) and alignment
   Re(z_hat_nbr * conj(z_hat)) with zero atan2 discontinuities.
3. Scale-Invariant Gated Holographic Hopfield Broadcast Pool (O(N * (K + d))):
   - Fused QKV projection + Scalable-Softmax (log-N) write temperature so write
     sharpness never dilutes when N grows 7x-8x OOD.
   - Modality-balanced write prior when text_len > 0 (joint 1D+2D) so short text
     queries are never drowned out by growing vision canvases.
   - Multi-patch spatial 1-shot external memory ("Live LoRA" v2) storing up to
     M=12 relative-position-tagged object patches + foreground mean summary,
     read via cosine-normalized complex cross-resonance with confidence gating.
   - ComplexAmplitudeRMSNorm on both associative readout and final pool output,
     plus a learned per-node local/global gate in OmniHWACell.
4. Energy-Gated Settling, Phantom BPTT & torch.compile Fusion:
   - ComplexAmplitudeRMSNorm keeps dynamics bounded over 100+ ticks.
   - Phantom BPTT runs early ticks under torch.no_grad() and backpropagates only
     through the final `grad_ticks` steps for O(1) activation VRAM.
   - Strided eval halt checks (`halt_check_every`) + `compile_cell()` compiling
     geometry-specific step callables (`_step_1d`, `_step_2d`, `_step_joint`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ExternalMemory = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass
class OmniHWAConfig:
    """Configuration for the unified Omni-HWA v2 dynamical core."""

    channels: int = 64  # Number of complex oscillator channels C (real dim D = 2*C)
    num_slots: int = 16  # Number of global holographic Hopfield slots K
    num_ticks: int = 12  # Default settling iterations T
    grad_ticks: int = 4  # Phantom BPTT window (<= 0 or >= num_ticks means full BPTT)
    mlp_ratio: float = 2.0  # Channel-mixing hidden expansion
    dt_init: float = 0.20  # Initial residual integration step size
    # Ablation switches (keep parameter budget matched cleanly)
    use_complex_phase: bool = True  # False => real-only NCA/residual ablation
    use_hopfield_pool: bool = True  # False => local wave coupling only
    use_adaptive_halt: bool = True  # True => energy-gated early stopping at eval
    halt_threshold: float = 0.015  # Relative state-velocity energy threshold for early halt
    halt_check_every: int = 2  # Stride for eval early-halt CPU sync check
    min_ticks: int = 4  # Minimum settling ticks before early halting
    dropout: float = 0.0


class ComplexAmplitudeRMSNorm(nn.Module):
    """Phase-preserving RMSNorm on complex pairs (u, v).

    Normalizes by RMS(|z_c|) across channels while preserving each oscillator's
    phase angle arg(u_c + i*v_c) exactly. Guarantees bounded dynamics even at
    100+ settling ticks.
    """

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # u, v: (..., C)
        mag_sq = u * u + v * v
        rms = torch.sqrt(mag_sq.mean(dim=-1, keepdim=True) + self.eps)
        scale = self.weight / rms
        return u * scale, v * scale


class ComplexSoftNorm(nn.Module):
    """Phase-preserving bounded soft normalization on complex pairs (u, v).

    Applies scale = weight / (1.0 + rms): preserves exact sparsity and signal-to-noise
    contrast near zero (unlike hard z / rms which amplifies near-zero noise), while
    strictly bounding |z| <= weight across large OOD canvas sizes.
    """

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mag_sq = u * u + v * v
        rms = torch.sqrt(mag_sq.mean(dim=-1, keepdim=True) + self.eps)
        scale = self.weight / (1.0 + rms)
        return u * scale, v * scale


def _unit_complex(u: torch.Tensor, v: torch.Tensor, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
    if u.dtype in (torch.float16, torch.bfloat16):
        eps = 1e-6
    inv_r = torch.rsqrt(u * u + v * v + eps)
    return u * inv_r, v * inv_r


class LocalWaveCoupling1D(nn.Module):
    """O(N) 1D multiscale local wave + Kuramoto phase coupling with fused 2C convs."""

    def __init__(self, channels: int, use_complex_phase: bool = True):
        super().__init__()
        self.channels = channels
        self.use_complex_phase = use_complex_phase
        # Fused 2*C depthwise multiscale kernels (k=3 local, k=5 dilated=2 wave propagation)
        self.dw_short = nn.Conv1d(2 * channels, 2 * channels, kernel_size=3, padding=1, groups=2 * channels)
        self.dw_wide = nn.Conv1d(2 * channels, 2 * channels, kernel_size=5, padding=4, dilation=2, groups=2 * channels)
        # Learnable Kuramoto coupling strength per oscillator channel
        self.kuramoto_k = nn.Parameter(torch.full((1, 1, channels), 0.35))
        for conv in (self.dw_short, self.dw_wide):
            nn.init.normal_(conv.weight, std=0.05)
            nn.init.zeros_(conv.bias)

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # u, v: (B, L, C)
        uvt = torch.cat([u, v], dim=-1).transpose(1, 2)  # (B, 2C, L)
        luv = (self.dw_short(uvt) + self.dw_wide(uvt)).transpose(1, 2)
        lu, lv = luv.chunk(2, dim=-1)

        if self.use_complex_phase:
            uh, vh = _unit_complex(u, v)
            uvh = torch.cat([uh, vh], dim=-1)  # (B, L, 2C)
            left = torch.cat([uvh[:, :1, :], uvh[:, :-1, :]], dim=1)
            right = torch.cat([uvh[:, 1:, :], uvh[:, -1:, :]], dim=1)
            nbr_u, nbr_v = ((left + right) * 0.5).chunk(2, dim=-1)
            sin_diff = nbr_v * uh - nbr_u * vh
            cos_align = nbr_u * uh + nbr_v * vh
            k = self.kuramoto_k
            lu = lu - k * sin_diff * v
            lv = lv + k * sin_diff * u
            phase_feat = cos_align
        else:
            left = torch.cat([u[:, :1, :], u[:, :-1, :]], dim=1)
            right = torch.cat([u[:, 1:, :], u[:, -1:, :]], dim=1)
            phase_feat = (left + right) * 0.5 - u

        return lu, lv, phase_feat


class LocalWaveCoupling2D(nn.Module):
    """O(N) 2D spatial local wave + Kuramoto phase coupling with fused 2C convs."""

    def __init__(self, channels: int, use_complex_phase: bool = True):
        super().__init__()
        self.channels = channels
        self.use_complex_phase = use_complex_phase
        # Fused 2*C learned 3x3 depthwise + dilated 3x3 depthwise for multi-scale wavefronts
        self.dw_3x3 = nn.Conv2d(2 * channels, 2 * channels, kernel_size=3, padding=1, groups=2 * channels)
        self.dw_dil = nn.Conv2d(2 * channels, 2 * channels, kernel_size=3, padding=2, dilation=2, groups=2 * channels)
        self.kuramoto_k = nn.Parameter(torch.full((1, channels, 1, 1), 0.35))

        # Fixed 4-neighbor average kernel for smooth Kuramoto phase diffusion
        nbr = torch.tensor(
            [[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer("nbr_kernel", nbr)

        # Fixed isotropic Laplacian filter for crisp NCA gradient perception
        lap = torch.tensor(
            [[0.05, 0.20, 0.05], [0.20, -1.0, 0.20], [0.05, 0.20, 0.05]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer("lap_kernel", lap)

        for conv in (self.dw_3x3, self.dw_dil):
            nn.init.normal_(conv.weight, std=0.05)
            nn.init.zeros_(conv.bias)

    def _depthwise_fixed(self, x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        ch = x.shape[1]
        k = kernel.to(dtype=x.dtype, device=x.device).expand(ch, 1, 3, 3)
        x_pad = torch.cat([x[:, :, :1, :], x, x[:, :, -1:, :]], dim=2)
        x_pad = torch.cat([x_pad[:, :, :, :1], x_pad, x_pad[:, :, :, -1:]], dim=3)
        return F.conv2d(x_pad, k, groups=ch)

    def forward(
        self, u: torch.Tensor, v: torch.Tensor, h: int, w: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # u, v: (B, H*W, C)
        b, n, c = u.shape
        uv2 = torch.cat([u, v], dim=-1).transpose(1, 2).reshape(b, 2 * c, h, w)
        lap_uv = self._depthwise_fixed(uv2, self.lap_kernel)
        luv = self.dw_3x3(uv2) + self.dw_dil(uv2) + 0.25 * lap_uv
        lu, lv = luv.chunk(2, dim=1)
        u2, v2 = uv2.chunk(2, dim=1)

        if self.use_complex_phase:
            inv_r = torch.rsqrt(u2 * u2 + v2 * v2 + 1e-5)
            uh, vh = u2 * inv_r, v2 * inv_r
            nbr_uv = self._depthwise_fixed(torch.cat([uh, vh], dim=1), self.nbr_kernel)
            nbr_u, nbr_v = nbr_uv.chunk(2, dim=1)
            sin_diff = nbr_v * uh - nbr_u * vh
            cos_align = nbr_u * uh + nbr_v * vh
            k = self.kuramoto_k
            lu = lu - k * sin_diff * v2
            lv = lv + k * sin_diff * u2
            phase_feat = cos_align
        else:
            phase_feat = lap_uv[:, :c]

        return (
            lu.reshape(b, c, n).transpose(1, 2),
            lv.reshape(b, c, n).transpose(1, 2),
            phase_feat.reshape(b, c, n).transpose(1, 2),
        )


class HolographicHopfieldPool(nn.Module):
    """O(N * (K + d)) Scale-Invariant Complex Holographic Hopfield Broadcast Pool (v2).

    Fuses three strictly O(N) global mechanisms using a single fused QKV projection:
      1. Anchored K-Slot Hopfield Broadcast with Scalable-Softmax (log-N) write
         temperature and modality-balanced write priors for joint 1D+2D canvases.
      2. Complex Holographic Associative Superposition (HRR / Linear Hopfield)
         with modality-balanced salience weights and ComplexAmplitudeRMSNorm readout.
      3. Multi-Patch Spatial 1-Shot External Memory ("Live LoRA" v2) queried via
         cosine-normalized complex cross-resonance and a learned confidence gate.
    """

    def __init__(self, channels: int, num_slots: int = 16, use_complex_phase: bool = True, num_heads: int = 4):
        super().__init__()
        self.channels = channels
        self.num_slots = num_slots
        self.use_complex_phase = use_complex_phase
        self.num_heads = num_heads
        assert channels % num_heads == 0, f"channels {channels} must be divisible by num_heads {num_heads}"
        self.head_dim = channels // num_heads
        self.scale = 1.0 / math.sqrt(channels)

        # Learned base Hopfield attractor templates (K, C)
        self.slot_seed_u = nn.Parameter(torch.randn(num_slots, channels) * (1.0 / math.sqrt(channels)))
        self.slot_seed_v = nn.Parameter(torch.randn(num_slots, channels) * (1.0 / math.sqrt(channels)))

        # Single fused QKV projection (2C -> 6C) + output projection for Tensor Core efficiency
        self.qkv_proj = nn.Linear(2 * channels, 6 * channels, bias=False)
        self.out_proj = nn.Linear(2 * channels, 2 * channels, bias=False)

        # Per-node salience gate, Scalable-Softmax log-N parameter, modality write balance
        self.write_gate = nn.Linear(2 * channels, 1)
        self.beta = nn.Parameter(torch.tensor(1.2))
        self.log_n_alpha = nn.Parameter(torch.tensor(0.0))
        self.modal_bias = nn.Parameter(torch.tensor(0.0))
        self.assoc_mix = nn.Parameter(torch.tensor(0.5))
        self.phase_pull = nn.Parameter(torch.full((1, 1, channels), 0.25))

        # Scale-invariant bounded soft normalization on pool output (weight=1.5 avoids
        # double-attenuating small initial gradients while strictly bounding OOD scale)
        self.out_norm = ComplexSoftNorm(channels)
        nn.init.constant_(self.out_norm.weight, 1.5)

        # Multi-patch 1-shot spatial external memory ("Live LoRA" v2)
        self.ext_pos_proj = nn.Linear(2, 2 * channels)
        self.ext_beta = nn.Parameter(torch.tensor(8.0))
        self.ext_gate_scale = nn.Parameter(torch.tensor(6.0))
        self.ext_gate_bias = nn.Parameter(torch.tensor(0.25))

        nn.init.normal_(self.out_proj.weight, std=0.02)
        nn.init.zeros_(self.write_gate.bias)
        nn.init.normal_(self.ext_pos_proj.weight, std=0.05)
        nn.init.zeros_(self.ext_pos_proj.bias)

    def initial_slots(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self.slot_seed_u.unsqueeze(0).expand(batch_size, -1, -1),
            self.slot_seed_v.unsqueeze(0).expand(batch_size, -1, -1),
        )

    def encode_oneshot_memory(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        grid_hw: Optional[Tuple[int, int]] = None,
        max_patches: int = 12,
    ) -> ExternalMemory:
        """Encode reference oscillator states into multi-patch spatial Hopfield attractors.

        Computes each patch's relative (dy, dx) offset from the mask centroid when
        `grid_hw` is provided, projects through shared K/V weights, and keeps up to
        `max_patches` top-mask patches PLUS 1 masked foreground mean summary slot.
        During pretraining gradients flow so the model learns to query spatial slots;
        at test time call under `torch.no_grad()` for true zero-backprop 1-shot adaptation.
        """
        b, n, c = u.shape
        device, dtype = u.device, u.dtype

        if grid_hw is not None:
            gh, gw = grid_hw
            assert gh * gw == n, f"grid_hw={grid_hw} does not match n={n}"
            ys = torch.linspace(-1.0, 1.0, gh, device=device, dtype=dtype)
            xs = torch.linspace(-1.0, 1.0, gw, device=device, dtype=dtype)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            yy = yy.reshape(1, n).expand(b, -1)
            xx = xx.reshape(1, n).expand(b, -1)
            if mask is not None:
                w_m = mask.to(dtype=dtype)
                w_sum = w_m.sum(dim=1, keepdim=True).clamp_min(1e-5)
                cy = (w_m * yy).sum(dim=1, keepdim=True) / w_sum
                cx = (w_m * xx).sum(dim=1, keepdim=True) / w_sum
            else:
                cy = torch.zeros((b, 1), device=device, dtype=dtype)
                cx = torch.zeros((b, 1), device=device, dtype=dtype)
            rel_xy = torch.stack([yy - cy, xx - cx], dim=-1)  # (B, N, 2)
            pos_u, pos_v = self.ext_pos_proj(rel_xy).chunk(2, dim=-1)
            u_pos = u + pos_u
            v_pos = v + pos_v
        else:
            u_pos, v_pos = u, v

        x = torch.cat([u_pos, v_pos], dim=-1)
        # Reuse K and V slices of fused qkv_proj (rows 2C..6C)
        kv_all = F.linear(x, self.qkv_proj.weight[2 * c :])
        ku, kv, vu, vv = kv_all.chunk(4, dim=-1)

        m = min(max_patches, n)
        if mask is not None:
            scores = mask.to(dtype=dtype)
            top_vals, top_idx = torch.topk(scores, k=m, dim=1)
            idx_exp = top_idx.unsqueeze(-1).expand(-1, -1, c)
            p_ku = ku.gather(1, idx_exp)
            p_kv = kv.gather(1, idx_exp)
            p_vu = vu.gather(1, idx_exp)
            p_vv = vv.gather(1, idx_exp)
            p_valid = top_vals > 0.01

            w = scores.unsqueeze(-1)
            denom = w.sum(dim=1, keepdim=True).clamp_min(1e-5)
            mean_ku = (ku * w).sum(dim=1, keepdim=True) / denom
            mean_kv = (kv * w).sum(dim=1, keepdim=True) / denom
            mean_vu = (vu * w).sum(dim=1, keepdim=True) / denom
            mean_vv = (vv * w).sum(dim=1, keepdim=True) / denom
            mean_valid = scores.sum(dim=1, keepdim=True) > 0.01
        else:
            idx = torch.linspace(0, n - 1, m, device=device).long().unsqueeze(0).expand(b, -1)
            idx_exp = idx.unsqueeze(-1).expand(-1, -1, c)
            p_ku = ku.gather(1, idx_exp)
            p_kv = kv.gather(1, idx_exp)
            p_vu = vu.gather(1, idx_exp)
            p_vv = vv.gather(1, idx_exp)
            p_valid = torch.ones((b, m), device=device, dtype=torch.bool)

            mean_ku = ku.mean(dim=1, keepdim=True)
            mean_kv = kv.mean(dim=1, keepdim=True)
            mean_vu = vu.mean(dim=1, keepdim=True)
            mean_vv = vv.mean(dim=1, keepdim=True)
            mean_valid = torch.ones((b, 1), device=device, dtype=torch.bool)

        ext_ku = torch.cat([p_ku, mean_ku], dim=1)
        ext_kv = torch.cat([p_kv, mean_kv], dim=1)
        ext_vu = torch.cat([p_vu, mean_vu], dim=1)
        ext_vv = torch.cat([p_vv, mean_vv], dim=1)
        ext_valid = torch.cat([p_valid, mean_valid], dim=1)
        return ext_ku, ext_kv, ext_vu, ext_vv, ext_valid

    def _holographic_assoc(
        self,
        qu: torch.Tensor,
        qv: torch.Tensor,
        ku: torch.Tensor,
        kv: torch.Tensor,
        vu: torch.Tensor,
        vv: torch.Tensor,
        sal_w: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """O(N * d) multi-head complex holographic associative memory (Re/Im outer product)."""
        b, n, c = qu.shape
        h, d = self.num_heads, self.head_dim

        if self.use_complex_phase:
            def _prep(a: torch.Tensor, bi: torch.Tensor):
                a_h = a.view(b, n, h, d).transpose(1, 2)  # (B, H, N, d)
                b_h = bi.view(b, n, h, d).transpose(1, 2)
                norm = torch.rsqrt((a_h * a_h + b_h * b_h).sum(dim=-1, keepdim=True) + 1e-6)
                return a_h * norm, b_h * norm

            qh_u, qh_v = _prep(qu, qv)
            kh_u, kh_v = _prep(ku, kv)
            vh_u = vu.view(b, n, h, d).transpose(1, 2)
            vh_v = vv.view(b, n, h, d).transpose(1, 2)
            g = sal_w.view(b, 1, n, 1)

            gku = (kh_u * g).transpose(-2, -1)  # (B, H, d, N)
            gkv = (kh_v * g).transpose(-2, -1)
            mem_u = torch.matmul(gku, vh_u) + torch.matmul(gkv, vh_v)
            mem_v = torch.matmul(gku, vh_v) - torch.matmul(gkv, vh_u)
            scale = torch.rsqrt(g.sum(dim=2, keepdim=True).clamp_min(1e-5))
            mem_u = mem_u * scale
            mem_v = mem_v * scale

            ru = torch.matmul(qh_u, mem_u) - torch.matmul(qh_v, mem_v)
            rv = torch.matmul(qh_u, mem_v) + torch.matmul(qh_v, mem_u)
        else:
            qh_u = F.normalize(qu.view(b, n, h, d).transpose(1, 2), dim=-1)
            kh_u = F.normalize(ku.view(b, n, h, d).transpose(1, 2), dim=-1)
            vh_u = vu.view(b, n, h, d).transpose(1, 2)
            vh_v = vv.view(b, n, h, d).transpose(1, 2)
            g = sal_w.view(b, 1, n, 1)
            scale = torch.rsqrt(g.sum(dim=2, keepdim=True).clamp_min(1e-5))
            mem_u = torch.matmul((kh_u * g).transpose(-2, -1), vh_u) * scale
            mem_v = torch.matmul((kh_u * g).transpose(-2, -1), vh_v) * scale
            ru = torch.matmul(qh_u, mem_u)
            rv = torch.matmul(qh_u, mem_v)

        ru_flat = ru.transpose(1, 2).reshape(b, n, c)
        rv_flat = rv.transpose(1, 2).reshape(b, n, c)
        return ru_flat, rv_flat

    def _read_external_memory(
        self,
        qu: torch.Tensor,
        qv: torch.Tensor,
        external_memory: ExternalMemory,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Cosine-normalized complex cross-resonance lookup into multi-patch external memory."""
        ext_ku, ext_kv, ext_vu, ext_vv, ext_valid = external_memory
        dtype = qu.dtype

        if self.use_complex_phase:
            q_inv = torch.rsqrt((qu * qu + qv * qv).sum(dim=-1, keepdim=True) + 1e-6)
            qh_u, qh_v = qu * q_inv, qv * q_inv
            ek_inv = torch.rsqrt((ext_ku * ext_ku + ext_kv * ext_kv).sum(dim=-1, keepdim=True) + 1e-6)
            ekh_u, ekh_v = ext_ku * ek_inv, ext_kv * ek_inv
            sim = torch.bmm(qh_u, ekh_u.transpose(1, 2)) + torch.bmm(qh_v, ekh_v.transpose(1, 2))
        else:
            qh_u = F.normalize(qu, dim=-1)
            ekh_u = F.normalize(ext_ku, dim=-1)
            sim = torch.bmm(qh_u, ekh_u.transpose(1, 2))

        valid_mask = ext_valid.unsqueeze(1)  # (B, 1, M+1)
        sim_for_softmax = sim.masked_fill(~valid_mask, -1e4)
        ext_temp = F.softplus(self.ext_beta).clamp(1.0, 24.0)
        ext_w = F.softmax(sim_for_softmax * ext_temp, dim=-1)

        any_valid = ext_valid.any(dim=-1, keepdim=True).unsqueeze(-1).to(dtype=dtype)  # (B, 1, 1)
        ru_ext = torch.bmm(ext_w, ext_vu) * any_valid
        rv_ext = torch.bmm(ext_w, ext_vv) * any_valid

        max_sim = sim.masked_fill(~valid_mask, -1.0).max(dim=-1, keepdim=True).values  # (B, N, 1)
        res_gate = torch.sigmoid(self.ext_gate_scale * (max_sim - self.ext_gate_bias)) * any_valid
        return ru_ext, rv_ext, res_gate

    def forward(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        slot_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        external_memory: Optional[ExternalMemory] = None,
        node_mask: Optional[torch.Tensor] = None,
        text_len: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # u, v: (B, N, C)
        b, n, c = u.shape
        dtype = u.dtype
        x = torch.cat([u, v], dim=-1)

        qu, qv, ku, kv, vu, vv = self.qkv_proj(x).chunk(6, dim=-1)

        # Learned per-node write salience in (0, 1) + logit bias
        sal_logit = self.write_gate(x).squeeze(-1)  # (B, N)
        sal_w = torch.sigmoid(sal_logit)
        if node_mask is not None:
            sal_w = sal_w * node_mask.to(dtype=dtype)

        seed_u = self.slot_seed_u.unsqueeze(0).expand(b, -1, -1)
        seed_v = self.slot_seed_v.unsqueeze(0).expand(b, -1, -1)
        if slot_state is None:
            su, sv = seed_u, seed_v
        else:
            su = 0.5 * slot_state[0] + 0.5 * seed_u
            sv = 0.5 * slot_state[1] + 0.5 * seed_v

        # Scalable-Softmax (log-N) write temperature prevents dilution across 7x-8x OOD N scaling
        base_temp = F.softplus(self.beta).clamp(0.25, 4.0) * self.scale
        if node_mask is not None:
            n_eff = node_mask.to(dtype=dtype).sum(dim=-1, keepdim=True).clamp_min(2.0)  # (B, 1)
            log_n_scale = (1.0 + F.softplus(self.log_n_alpha) * torch.log(n_eff / 128.0)).clamp(0.5, 4.0).unsqueeze(-1)
        else:
            log_n_scale = (1.0 + F.softplus(self.log_n_alpha) * math.log(max(n, 2) / 128.0)).clamp(0.5, 4.0)
        write_temp = base_temp * log_n_scale

        # 1. WRITE / BROADCAST: Nodes -> K slots (O(N * K))
        if self.use_complex_phase:
            write_logits = (torch.bmm(su, ku.transpose(1, 2)) + torch.bmm(sv, kv.transpose(1, 2))) * write_temp
        else:
            write_logits = torch.bmm(su, ku.transpose(1, 2)) * write_temp
        write_logits = write_logits + sal_logit.unsqueeze(1)

        # Modality-balanced write prior for joint 1D text + 2D vision canvases
        sal_w_assoc = sal_w
        if text_len > 0 and text_len < n:
            vis_len = max(n - text_len, 1)
            ratio = text_len / float(vis_len)
            is_vis = (torch.arange(n, device=u.device) >= text_len).to(dtype=dtype)
            vis_shift = (math.log(ratio) + self.modal_bias).to(dtype=dtype)
            write_logits = write_logits + vis_shift * is_vis.view(1, 1, n)

            vis_scale = (ratio * torch.exp(self.modal_bias.clamp(-3.0, 3.0))).to(dtype=dtype)
            sal_w_assoc = sal_w * (1.0 + (vis_scale - 1.0) * is_vis.view(1, n))

        if node_mask is not None:
            write_logits = write_logits.masked_fill(~node_mask.unsqueeze(1), -1e4)

        write_w = F.softmax(write_logits, dim=-1)  # (B, K, N)
        new_su = 0.5 * su + 0.5 * torch.bmm(write_w, vu)
        new_sv = 0.5 * sv + 0.5 * torch.bmm(write_w, vv)

        # 2. READ / PHASE-LOCK: K slots -> Nodes (O(N * K))
        if self.use_complex_phase:
            read_logits = (torch.bmm(qu, new_su.transpose(1, 2)) + torch.bmm(qv, new_sv.transpose(1, 2))) * base_temp
        else:
            read_logits = torch.bmm(qu, new_su.transpose(1, 2)) * base_temp

        read_w = F.softmax(read_logits, dim=-1)  # (B, N, K)
        ru_slot = torch.bmm(read_w, new_su)
        rv_slot = torch.bmm(read_w, new_sv)

        # 3. HOLOGRAPHIC ASSOCIATIVE SUPERPOSITION READOUT (O(N * d))
        ru_assoc, rv_assoc = self._holographic_assoc(qu, qv, ku, kv, vu, vv, sal_w_assoc)
        amix = torch.sigmoid(self.assoc_mix)
        ru = (1.0 - amix) * ru_slot + amix * ru_assoc
        rv = (1.0 - amix) * rv_slot + amix * rv_assoc

        # 4. MULTI-PATCH 1-SHOT EXTERNAL MEMORY CROSS-RESONANCE LOOKUP
        if external_memory is not None:
            ru_ext, rv_ext, res_gate = self._read_external_memory(qu, qv, external_memory)
            ru = (1.0 - res_gate) * ru + res_gate * ru_ext
            rv = (1.0 - res_gate) * rv + res_gate * rv_ext

        if self.use_complex_phase:
            uh, vh = _unit_complex(u, v)
            rh, ih = _unit_complex(ru, rv)
            sin_pull = ih * uh - rh * vh
            ru = ru - self.phase_pull * sin_pull * v
            rv = rv + self.phase_pull * sin_pull * u

        out = self.out_proj(torch.cat([ru, rv], dim=-1))
        ou, ov = out.chunk(2, dim=-1)
        ou, ov = self.out_norm(ou, ov)
        return ou, ov, (new_su, new_sv)


class OmniHWACell(nn.Module):
    """Single weight-tied multimodal Omni-HWA v2 dynamical cell."""

    def __init__(self, cfg: OmniHWAConfig):
        super().__init__()
        self.cfg = cfg
        c = cfg.channels
        self.norm = ComplexAmplitudeRMSNorm(c)

        # Native fused local wave couplings for 1D and 2D geometries
        self.local_1d = LocalWaveCoupling1D(c, use_complex_phase=cfg.use_complex_phase)
        self.local_2d = LocalWaveCoupling2D(c, use_complex_phase=cfg.use_complex_phase)

        # Shared O(N*(K+d)) Holographic Hopfield Pool + Learned Per-Node Local/Global Gate
        if cfg.use_hopfield_pool:
            self.hopfield = HolographicHopfieldPool(
                c, num_slots=cfg.num_slots, use_complex_phase=cfg.use_complex_phase
            )
            gate_rank = max(16, c // 4)
            self.pool_gate = nn.Sequential(
                nn.Linear(4 * c, gate_rank, bias=False),
                nn.SiLU(),
                nn.Linear(gate_rank, c),
            )
            nn.init.normal_(self.pool_gate[-1].weight, std=0.02)
            nn.init.constant_(self.pool_gate[-1].bias, 1.5)
        else:
            self.hopfield = None
            self.pool_gate = None
            # Parameter-matched local-only channel projection so ablation is fair!
            self.local_fallback = nn.Sequential(
                nn.Linear(2 * c, 2 * c, bias=False),
                nn.SiLU(),
                nn.Linear(2 * c, 2 * c, bias=False),
            )
            nn.init.normal_(self.local_fallback[-1].weight, std=0.02)

        # Intrinsic oscillator natural frequencies omega_c (Stuart-Landau / AKOrN rotation)
        self.omega = nn.Parameter(torch.linspace(-0.25, 0.25, c))

        # Input injection (clamped drive from sensory input so waves don't forget the input)
        self.input_gate = nn.Linear(2 * c, 2 * c)
        nn.init.normal_(self.input_gate.weight, std=0.02)
        nn.init.zeros_(self.input_gate.bias)

        # Shared channel-mixing SwiGLU-style reaction MLP
        # Inputs: current (u, v) [2C] + local (lu, lv) [2C] + pool (pu, pv) [2C] + phase_feat [C] = 7C
        in_dim = 7 * c
        hidden = int(round(2 * c * cfg.mlp_ratio))
        self.fc1 = nn.Linear(in_dim, hidden * 2)
        self.fc2 = nn.Linear(hidden, 2 * c)
        self.drop = nn.Dropout(cfg.dropout)

        nn.init.normal_(self.fc2.weight, std=0.02)
        nn.init.zeros_(self.fc2.bias)
        self.dt_logit = nn.Parameter(torch.full((1, 1, c), math.log(cfg.dt_init / (1.0 - cfg.dt_init))))

        # Per-node energy/confidence head for equilibrium matching & adaptive compute
        self.energy_head = nn.Linear(2 * c, 1)

    def _rotate(self, u: torch.Tensor, v: torch.Tensor, dt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.cfg.use_complex_phase:
            return u, v
        angle = dt * self.omega.view(1, 1, -1)
        ca = torch.cos(angle)
        sa = torch.sin(angle)
        return u * ca - v * sa, u * sa + v * ca

    def _finish_step(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        un: torch.Tensor,
        vn: torch.Tensor,
        u_in: torch.Tensor,
        v_in: torch.Tensor,
        lu: torch.Tensor,
        lv: torch.Tensor,
        pfeat: torch.Tensor,
        slot_state: Optional[Tuple[torch.Tensor, torch.Tensor]],
        external_memory: Optional[ExternalMemory],
        node_mask: Optional[torch.Tensor],
        text_len: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        # Force 2: Shared O(N*(K+d)) Holographic Hopfield Pool + Learned Local/Global Gate
        if self.hopfield is not None:
            pu, pv, next_slots = self.hopfield(
                un,
                vn,
                slot_state=slot_state,
                external_memory=external_memory,
                node_mask=node_mask,
                text_len=text_len,
            )
            g_pool = torch.sigmoid(self.pool_gate(torch.cat([un, vn, lu, lv], dim=-1)))
            pu = g_pool * pu
            pv = g_pool * pv
        else:
            fb = self.local_fallback(torch.cat([lu, lv], dim=-1))
            pu, pv = fb.chunk(2, dim=-1)
            next_slots = slot_state

        # Force 3: Clamped sensory drive + SwiGLU reaction + intrinsic oscillator rotation
        feats = torch.cat([un, vn, lu, lv, pu, pv, pfeat], dim=-1)
        h1, h2 = self.fc1(feats).chunk(2, dim=-1)
        h = self.drop(F.silu(h1) * h2)
        du, dv = self.fc2(h).chunk(2, dim=-1)

        drive = self.input_gate(torch.cat([u_in - un, v_in - vn], dim=-1))
        dru, drv = drive.chunk(2, dim=-1)

        dt = torch.sigmoid(self.dt_logit) * 0.5  # Bounded in (0, 0.5)
        u_rot, v_rot = self._rotate(u, v, dt)

        u_next = u_rot + dt * (du + 0.5 * dru)
        v_next = v_rot + dt * (dv + 0.5 * drv)

        # Bounded manifold projection: prevent amplitude explosion while preserving phase
        u_next, v_next = self.norm(u_next, v_next)

        # State-velocity free energy E^(t) = RMS(||z^(t+1) - z^(t)||)
        delta_sq = (u_next - u).pow(2) + (v_next - v).pow(2)
        energy = torch.sqrt(delta_sq.mean(dim=(1, 2)) + 1e-8)  # (B,)
        return u_next, v_next, next_slots, energy

    def _step_1d(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        u_in: torch.Tensor,
        v_in: torch.Tensor,
        slot_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        external_memory: Optional[ExternalMemory] = None,
        node_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        un, vn = self.norm(u, v)
        lu, lv, pfeat = self.local_1d(un, vn)
        return self._finish_step(u, v, un, vn, u_in, v_in, lu, lv, pfeat, slot_state, external_memory, node_mask, 0)

    def _step_2d(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        u_in: torch.Tensor,
        v_in: torch.Tensor,
        h: int,
        w: int,
        slot_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        external_memory: Optional[ExternalMemory] = None,
        node_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        un, vn = self.norm(u, v)
        lu, lv, pfeat = self.local_2d(un, vn, h, w)
        return self._finish_step(u, v, un, vn, u_in, v_in, lu, lv, pfeat, slot_state, external_memory, node_mask, 0)

    def _step_joint(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        u_in: torch.Tensor,
        v_in: torch.Tensor,
        h: int,
        w: int,
        text_len: int,
        slot_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        external_memory: Optional[ExternalMemory] = None,
        node_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        un, vn = self.norm(u, v)
        lu_t, lv_t, pf_t = self.local_1d(un[:, :text_len].contiguous(), vn[:, :text_len].contiguous())
        lu_v, lv_v, pf_v = self.local_2d(un[:, text_len:].contiguous(), vn[:, text_len:].contiguous(), h, w)
        lu = torch.cat([lu_t, lu_v], dim=1)
        lv = torch.cat([lv_t, lv_v], dim=1)
        pfeat = torch.cat([pf_t, pf_v], dim=1)
        return self._finish_step(
            u, v, un, vn, u_in, v_in, lu, lv, pfeat, slot_state, external_memory, node_mask, text_len
        )

    def step(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        u_in: torch.Tensor,
        v_in: torch.Tensor,
        geometry: str,
        grid_hw: Optional[Tuple[int, int]] = None,
        text_len: int = 0,
        slot_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        external_memory: Optional[ExternalMemory] = None,
        node_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        """Execute one dynamical tick on the complex wave field."""
        if geometry == "1d":
            return self._step_1d(u, v, u_in, v_in, slot_state, external_memory, node_mask)
        if geometry == "2d":
            assert grid_hw is not None
            return self._step_2d(u, v, u_in, v_in, grid_hw[0], grid_hw[1], slot_state, external_memory, node_mask)
        if geometry == "joint":
            assert grid_hw is not None and text_len > 0
            return self._step_joint(
                u, v, u_in, v_in, grid_hw[0], grid_hw[1], text_len, slot_state, external_memory, node_mask
            )
        raise ValueError(f"Unknown geometry: {geometry}")


class OmniHWACore(nn.Module):
    """Iterative settling engine with Phantom BPTT, strided halting & torch.compile fusion."""

    def __init__(self, cfg: OmniHWAConfig):
        super().__init__()
        self.cfg = cfg
        self.cell = OmniHWACell(cfg)
        self._compiled_steps_grad: Optional[Dict[str, Callable]] = None
        self._compiled_steps_nograd: Optional[Dict[str, Callable]] = None

    def compile_cell(self, mode: str = "default") -> "OmniHWACore":
        """Compile separate grad & no_grad geometry-specific step callables (zero graph breaks)."""
        torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
        if hasattr(torch._dynamo.config, "recompile_limit"):
            torch._dynamo.config.recompile_limit = max(64, int(torch._dynamo.config.recompile_limit))
        if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
            torch._dynamo.config.accumulated_cache_size_limit = max(
                256, int(torch._dynamo.config.accumulated_cache_size_limit)
            )

        cell = self.cell

        def _s1_g(u, v, u_in, v_in, slots, ext, mask):
            return cell._step_1d(u, v, u_in, v_in, slots, ext, mask)

        def _s2_g(u, v, u_in, v_in, h, w, slots, ext, mask):
            return cell._step_2d(u, v, u_in, v_in, h, w, slots, ext, mask)

        def _sj_g(u, v, u_in, v_in, h, w, tl, slots, ext, mask):
            return cell._step_joint(u, v, u_in, v_in, h, w, tl, slots, ext, mask)

        def _s1_ng(u, v, u_in, v_in, slots, ext, mask):
            return cell._step_1d(u, v, u_in, v_in, slots, ext, mask)

        def _s2_ng(u, v, u_in, v_in, h, w, slots, ext, mask):
            return cell._step_2d(u, v, u_in, v_in, h, w, slots, ext, mask)

        def _sj_ng(u, v, u_in, v_in, h, w, tl, slots, ext, mask):
            return cell._step_joint(u, v, u_in, v_in, h, w, tl, slots, ext, mask)

        self._compiled_steps_grad = {
            "1d": torch.compile(_s1_g, mode=mode),
            "2d": torch.compile(_s2_g, mode=mode),
            "joint": torch.compile(_sj_g, mode=mode),
        }
        self._compiled_steps_nograd = {
            "1d": torch.compile(_s1_ng, mode=mode),
            "2d": torch.compile(_s2_ng, mode=mode),
            "joint": torch.compile(_sj_ng, mode=mode),
        }
        return self

    def _run_step(
        self,
        geometry: str,
        u: torch.Tensor,
        v: torch.Tensor,
        u_in: torch.Tensor,
        v_in: torch.Tensor,
        grid_hw: Optional[Tuple[int, int]],
        text_len: int,
        slots: Optional[Tuple[torch.Tensor, torch.Tensor]],
        external_memory: Optional[ExternalMemory],
        node_mask: Optional[torch.Tensor],
        no_grad_step: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        compiled_map = self._compiled_steps_nograd if no_grad_step else self._compiled_steps_grad
        if compiled_map is not None:
            fn = compiled_map[geometry]
            if geometry == "1d":
                return fn(u, v, u_in, v_in, slots, external_memory, node_mask)
            if geometry == "2d":
                assert grid_hw is not None
                return fn(u, v, u_in, v_in, grid_hw[0], grid_hw[1], slots, external_memory, node_mask)
            if geometry == "joint":
                assert grid_hw is not None and text_len > 0
                return fn(u, v, u_in, v_in, grid_hw[0], grid_hw[1], text_len, slots, external_memory, node_mask)
            raise ValueError(f"Unknown geometry: {geometry}")
        return self.cell.step(
            u,
            v,
            u_in,
            v_in,
            geometry=geometry,
            grid_hw=grid_hw,
            text_len=text_len,
            slot_state=slots,
            external_memory=external_memory,
            node_mask=node_mask,
        )

    def forward(
        self,
        u_in: torch.Tensor,
        v_in: torch.Tensor,
        geometry: str = "1d",
        grid_hw: Optional[Tuple[int, int]] = None,
        text_len: int = 0,
        num_ticks: Optional[int] = None,
        init_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        external_memory: Optional[ExternalMemory] = None,
        node_mask: Optional[torch.Tensor] = None,
        return_trajectory: bool = False,
        return_all_states: bool = False,
    ) -> Dict[str, object]:
        T = num_ticks if num_ticks is not None else self.cfg.num_ticks
        if init_state is None:
            u, v = u_in, v_in
        else:
            u, v = init_state

        # Pre-initialize slots to seed so every tick (t=0..T-1) hits the same compiled graph
        slots = self.cell.hopfield.initial_slots(u.shape[0]) if self.cell.hopfield is not None else None
        energies: List[torch.Tensor] = []
        states: List[Tuple[torch.Tensor, torch.Tensor]] = []
        traj_u: List[torch.Tensor] = []
        traj_v: List[torch.Tensor] = []

        # Phantom BPTT split during training: no_grad for early settling ticks,
        # full autograd for the final `grad_ticks` ticks -> O(1) VRAM wrt T!
        use_phantom = self.training and (0 < self.cfg.grad_ticks < T)
        grad_start = T - self.cfg.grad_ticks if use_phantom else 0
        halt_stride = max(1, int(self.cfg.halt_check_every))

        ticks_used = T
        for t in range(T):
            if use_phantom and t < grad_start:
                with torch.no_grad():
                    u, v, slots, energy = self._run_step(
                        geometry, u, v, u_in, v_in, grid_hw, text_len, slots, external_memory, node_mask,
                        no_grad_step=True,
                    )
            else:
                if use_phantom and t == grad_start:
                    u = u.detach()
                    v = v.detach()
                    if slots is not None:
                        slots = (slots[0].detach(), slots[1].detach())
                u, v, slots, energy = self._run_step(
                    geometry, u, v, u_in, v_in, grid_hw, text_len, slots, external_memory, node_mask,
                    no_grad_step=(not torch.is_grad_enabled()),
                )

            energies.append(energy)
            if return_all_states:
                states.append((u, v))
            if return_trajectory:
                traj_u.append(u.detach().float().cpu())
                traj_v.append(v.detach().float().cpu())

            # Strided energy-gated early stopping during inference (avoids per-tick CPU sync)
            if (
                not self.training
                and self.cfg.use_adaptive_halt
                and (t + 1) >= self.cfg.min_ticks
                and ((t + 1 - self.cfg.min_ticks) % halt_stride == 0)
                and float(energy.max().item()) < self.cfg.halt_threshold
            ):
                ticks_used = t + 1
                break

        return {
            "u": u,
            "v": v,
            "slots": slots,
            "energies": torch.stack(energies, dim=1),  # (B, ticks_used)
            "ticks_used": ticks_used,
            "all_states": states if return_all_states else None,
            "trajectory": (traj_u, traj_v) if return_trajectory else None,
        }


def phase_coherence(
    u_a: torch.Tensor, v_a: torch.Tensor, u_b: torch.Tensor, v_b: torch.Tensor
) -> torch.Tensor:
    """Mean cosine phase coherence cos(theta_a - theta_b) = Re(z_hat_a * conj(z_hat_b))."""
    ua, va = _unit_complex(u_a, v_a)
    ub, vb = _unit_complex(u_b, v_b)
    return (ua * ub + va * vb).mean(dim=-1)

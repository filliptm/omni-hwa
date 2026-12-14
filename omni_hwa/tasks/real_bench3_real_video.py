"""Real Benchmark 3: Natural RGB Video Streaming World Model (UCF-101 Subset).

Evaluates Omni-HWA v2.1 (2D Complex Wave Automaton + Holographic Hopfield Pool)
against parameter-matched Real-Only HWA (complex phase ablated) and a modern
Causal Recurrent/Window Flash-SDPA Spatiotemporal Transformer on real human
action RGB videos (64x64x3, stride-2 24-frame clips, strict clip-level split).

Evaluations on 105 strictly held-out unseen UCF-101 (val + test) clips:
  1. Clean Next-Frame & 6-Frame Autoregressive Future Rollout (PSNR, SSIM, FPS)
  2. 4-Frame Total Blackout Recovery (frames 10..13 zeroed -> during & recovery)
  3. 50% Spatial Occlusion Recovery (moving 46x46 block over frames 10..15)
  4. Zero-Backprop Online Scene Adaptation via HolographicHopfieldPool
     (`encode_oneshot_memory` on first 4 anchor frames with ZERO grad steps):
     frames 12..23 clean & post-blackout recovery WITH vs WITHOUT memory,
     comparing Omni-HWA's memory gain vs Real-Only HWA's memory gain.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import av
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from omni_hwa.baselines import ModernTransformerBlock, RMSNorm, count_parameters, sincos_2d_pos_embed
from omni_hwa.model import ExternalMemory, OmniHWAConfig, OmniHWACore


# =============================================================================
# 1. UCF-101 PyAV Decoder & Strict Clip-Level Cache
# =============================================================================

def _decode_video_clips(
    video_path: str,
    size: int = 64,
    num_frames: int = 24,
    stride: int = 2,
    max_clips: int = 1,
    center_only: bool = False,
) -> List[np.ndarray]:
    """Decode an .avi file with PyAV into center-cropped RGB uint8 clips (T, 3, H, W)."""
    span = (num_frames - 1) * stride + 1
    frames_rgb: List[np.ndarray] = []
    try:
        container = av.open(video_path)
        for frame in container.decode(video=0):
            frames_rgb.append(frame.to_ndarray(format="rgb24"))
        container.close()
    except Exception:
        return []

    total = len(frames_rgb)
    if total < span:
        return []

    if center_only or max_clips <= 1:
        starts = [max(0, (total - span) // 2)]
    else:
        n_possible = min(max_clips, max(1, (total - span) // 32 + 1))
        if n_possible == 1:
            starts = [max(0, (total - span) // 2)]
        else:
            starts = np.linspace(0, total - span, n_possible).round().astype(int).tolist()

    clips: List[np.ndarray] = []
    for s in starts:
        sub = frames_rgb[s : s + span : stride]
        if len(sub) != num_frames:
            continue
        arr = np.stack(sub, axis=0)  # (T, H, W, 3) uint8
        h, w = arr.shape[1], arr.shape[2]
        side = min(h, w)
        y0 = (h - side) // 2
        x0 = (w - side) // 2
        cropped = arr[:, y0 : y0 + side, x0 : x0 + side, :]
        # Resize cleanly with PyTorch bilinear + antialias
        t_img = torch.from_numpy(cropped).permute(0, 3, 1, 2).float()  # (T, 3, side, side)
        resized = F.interpolate(t_img, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
        clips.append(resized.clamp(0.0, 255.0).round().to(torch.uint8).numpy())
    return clips


def load_or_build_ucf101_cache(
    data_root: str,
    cache_path: str,
    size: int = 64,
    num_frames: int = 24,
    stride: int = 2,
    train_max_clips_per_video: int = 3,
) -> Dict[str, object]:
    """Strict clip-level split: train/ -> train only; val/ + test/ -> held-out eval only."""
    cache = Path(cache_path)
    if cache.exists():
        payload = torch.load(cache, map_location="cpu", weights_only=False)
        print(
            f"[data] Loaded cache {cache}: train={tuple(payload['train_clips'].shape)} "
            f"eval={tuple(payload['eval_clips'].shape)}",
            flush=True,
        )
        return payload

    root = Path(data_root)
    train_files = sorted(glob.glob(str(root / "train" / "**" / "*.avi"), recursive=True))
    val_files = sorted(glob.glob(str(root / "val" / "**" / "*.avi"), recursive=True))
    test_files = sorted(glob.glob(str(root / "test" / "**" / "*.avi"), recursive=True))
    eval_files = val_files + test_files

    assert len(train_files) > 0 and len(eval_files) > 0, f"No UCF-101 .avi files found under {root}"
    # Verify strict zero overlap between train and eval clip paths
    assert set(train_files).isdisjoint(set(eval_files)), "Leakage detected between train and eval!"

    t0 = time.perf_counter()
    train_clips: List[np.ndarray] = []
    train_classes: List[str] = []

    def _dec_train(p: str):
        cls = Path(p).parent.name
        return cls, _decode_video_clips(p, size=size, num_frames=num_frames, stride=stride, max_clips=train_max_clips_per_video)

    def _dec_eval(p: str):
        cls = Path(p).parent.name
        return cls, Path(p).name, _decode_video_clips(p, size=size, num_frames=num_frames, stride=stride, max_clips=1, center_only=True)

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        for cls, clips in pool.map(_dec_train, train_files):
            for c in clips:
                train_clips.append(c)
                train_classes.append(cls)

    eval_clips: List[np.ndarray] = []
    eval_classes: List[str] = []
    eval_names: List[str] = []
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        for cls, name, clips in pool.map(_dec_eval, eval_files):
            if clips:
                eval_clips.append(clips[0])
                eval_classes.append(cls)
                eval_names.append(name)

    payload = {
        "train_clips": torch.from_numpy(np.stack(train_clips, axis=0)),  # (N_tr, T, 3, H, W) uint8
        "train_classes": train_classes,
        "train_video_count": len(train_files),
        "eval_clips": torch.from_numpy(np.stack(eval_clips, axis=0)),  # (N_ev, T, 3, H, W) uint8
        "eval_classes": eval_classes,
        "eval_names": eval_names,
        "eval_video_count": len(eval_files),
        "size": size,
        "num_frames": num_frames,
        "stride": stride,
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache)
    print(
        f"[data] Decoded & cached UCF-101 in {time.perf_counter() - t0:.1f}s: "
        f"train={tuple(payload['train_clips'].shape)} ({len(train_files)} vids), "
        f"eval={tuple(payload['eval_clips'].shape)} ({len(val_files)} val + {len(test_files)} test vids)",
        flush=True,
    )
    return payload


# =============================================================================
# 2. Shared Anti-Blocking Head & Spatial Occlusion Generator
# =============================================================================

class AntiBlockRefineHead(nn.Module):
    """Lightweight 900-param 3x3 residual refinement to eliminate 4x4 patch seams."""

    def __init__(self, img_channels: int = 3, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(img_channels, hidden, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, img_channels, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, raw_img: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(raw_img + self.net(raw_img))


def make_moving_occlusion_mask(
    batch_size: int,
    h: int,
    w: int,
    step_idx: int,
    box: int = 46,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create a 50%-area (46x46 / 64x64 = 51.66%) drifting central occluder mask (1 = occluded)."""
    max_y = h - box
    max_x = w - box
    # Smooth deterministic drift across center during occlusion window
    cy = int(round(max_y * 0.5 + math.sin(step_idx * 0.7) * (max_y * 0.35)))
    cx = int(round(max_x * 0.5 + math.cos(step_idx * 0.7) * (max_x * 0.35)))
    cy = max(0, min(max_y, cy))
    cx = max(0, min(max_x, cx))
    mask = torch.zeros((batch_size, 1, h, w), device=device, dtype=dtype)
    mask[:, :, cy : cy + box, cx : cx + box] = 1.0
    return mask


# =============================================================================
# 3. Models (~1.8M-2.5M Params, Strict Omni-HWA <= Transformer Parity)
# =============================================================================

class OmniHWARealVideoModel(nn.Module):
    """Streaming causal 2D Complex Wave World Model on 64x64 RGB video.

    - Carries persistent (u, v) complex wave field frame-to-frame via a learned
      per-patch gated state update (naturally coasts across blackouts/occlusions).
    - Supports zero-backprop online scene adaptation via HolographicHopfieldPool
      `encode_oneshot_memory(...)` over the first 4 anchor frames of any unseen clip.
    """

    def __init__(self, cfg: OmniHWAConfig, img_channels: int = 3, patch_size: int = 4, grid_size: int = 64):
        super().__init__()
        self.cfg = cfg
        self.img_channels = img_channels
        self.patch_size = patch_size
        self.grid_hw = (grid_size // patch_size, grid_size // patch_size)
        c = cfg.channels
        n_tok = self.grid_hw[0] * self.grid_hw[1]

        self.patch_in = nn.Conv2d(2 * img_channels, 2 * c, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, n_tok, 2 * c) * 0.02)

        # Learned per-patch gated state injection: preserves persistent wave state on blacked-out patches
        gate_h = max(32, c // 2)
        self.state_gate = nn.Sequential(
            nn.Linear(4 * c, gate_h, bias=False),
            nn.SiLU(),
            nn.Linear(gate_h, c),
        )
        nn.init.normal_(self.state_gate[-1].weight, std=0.02)
        nn.init.zeros_(self.state_gate[-1].bias)

        self.core = OmniHWACore(cfg)
        self.patch_out = nn.Linear(2 * c, patch_size * patch_size * img_channels)
        self.refine = AntiBlockRefineHead(img_channels=img_channels)

        # Build 4 staggered spatial masks covering 128 distinct patches across the 16x16 grid
        gh, gw = self.grid_hw
        masks = []
        for k in range(4):
            m = torch.zeros((gh, gw), dtype=torch.float32)
            # Every 2x2 cell picks 1 staggered patch per anchor frame -> full spatial coverage
            oy, ox = k // 2, k % 2
            m[oy::2, ox::2] = 1.0
            # Keep every other selected patch so each frame selects 32 well-spread patches
            # (4 frames x 32 = 128 patches + 4 global summaries = 132 slots)
            idx_2d = m.nonzero(as_tuple=False)
            m2 = torch.zeros((gh, gw), dtype=torch.float32)
            for j in range(0, len(idx_2d), 2):
                m2[idx_2d[j, 0], idx_2d[j, 1]] = 1.0
            masks.append(m2.reshape(-1))
        self.register_buffer("anchor_grid_masks", torch.stack(masks, dim=0))  # (4, 256)

    def compile_core(self, mode: str = "default") -> "OmniHWARealVideoModel":
        self.core.compile_cell(mode=mode)
        return self

    def _encode_pair(self, f_prev: torch.Tensor, f_curr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c_img, h, w = f_curr.shape
        x = self.patch_in(torch.cat([f_prev, f_curr], dim=1))  # (B, 2C, gh, gw)
        gh, gw = x.shape[2], x.shape[3]
        x = x.reshape(b, 2 * self.cfg.channels, gh * gw).transpose(1, 2) + self.pos_embed
        u_in, v_in = x.chunk(2, dim=-1)
        return u_in, v_in

    def empty_anchor_memory(
        self, batch_size: int, device: torch.device, dtype: torch.dtype, patches_per_frame: int = 32
    ) -> Optional[ExternalMemory]:
        """All-invalid ExternalMemory with identical tensor shapes to encode_anchor_memory.

        Bit-exact to external_memory=None inside HolographicHopfieldPool (any_valid=0 => res_gate=0),
        while keeping constant 5-tuple structure for zero torch.compile recompilations.
        """
        if self.core.cell.hopfield is None:
            return None
        m_total = 4 * (patches_per_frame + 1)
        c = self.cfg.channels
        z = torch.zeros((batch_size, m_total, c), device=device, dtype=dtype)
        valid = torch.zeros((batch_size, m_total), device=device, dtype=torch.bool)
        return (z, z, z, z, valid)

    def encode_anchor_memory(self, anchor_frames: torch.Tensor, patches_per_frame: int = 32) -> Optional[ExternalMemory]:
        """Encode first 4 anchor frames (B, 4, 3, H, W) into HolographicHopfieldPool external memory.

        Call under torch.no_grad() at test time for true zero-backprop online scene adaptation.
        """
        if self.core.cell.hopfield is None:
            return None
        b, n_anc, _, _, _ = anchor_frames.shape
        assert n_anc == 4
        pairs = [
            (anchor_frames[:, 0], anchor_frames[:, 0]),
            (anchor_frames[:, 0], anchor_frames[:, 1]),
            (anchor_frames[:, 1], anchor_frames[:, 2]),
            (anchor_frames[:, 2], anchor_frames[:, 3]),
        ]
        ku_l, kv_l, vu_l, vv_l, val_l = [], [], [], [], []
        for k, (fp, fc) in enumerate(pairs):
            u_ref, v_ref = self._encode_pair(fp, fc)
            # Align to the exact ComplexAmplitudeRMSNorm manifold of OmniHWACell
            u_ref, v_ref = self.core.cell.norm(u_ref, v_ref)
            mask_k = self.anchor_grid_masks[k].unsqueeze(0).expand(b, -1)
            eku, ekv, evu, evv, eval_ = self.core.cell.hopfield.encode_oneshot_memory(
                u_ref,
                v_ref,
                mask=mask_k,
                grid_hw=self.grid_hw,
                max_patches=patches_per_frame,
            )
            ku_l.append(eku)
            kv_l.append(ekv)
            vu_l.append(evu)
            vv_l.append(evv)
            val_l.append(eval_)
        return (
            torch.cat(ku_l, dim=1),
            torch.cat(kv_l, dim=1),
            torch.cat(vu_l, dim=1),
            torch.cat(vv_l, dim=1),
            torch.cat(val_l, dim=1),
        )

    def forward_step(
        self,
        f_prev: torch.Tensor,
        f_curr: torch.Tensor,
        prev_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        external_memory: Optional[ExternalMemory] = None,
        num_ticks: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Dict[str, object]]:
        b, c_img, h, w = f_curr.shape
        gh, gw = self.grid_hw
        u_in, v_in = self._encode_pair(f_prev, f_curr)

        if prev_state is not None:
            pu, pv = prev_state
            g = torch.sigmoid(self.state_gate(torch.cat([pu, pv, u_in, v_in], dim=-1)))
            init_state = ((1.0 - g) * pu + g * u_in, (1.0 - g) * pv + g * v_in)
        else:
            init_state = (u_in, v_in)

        out = self.core(
            u_in,
            v_in,
            geometry="2d",
            grid_hw=(gh, gw),
            num_ticks=num_ticks,
            init_state=init_state,
            external_memory=external_memory,
        )
        u_out, v_out = out["u"], out["v"]
        raw = self.patch_out(torch.cat([u_out, v_out], dim=-1))
        p = self.patch_size
        raw_img = raw.reshape(b, gh, gw, c_img, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, c_img, h, w)
        img = self.refine(raw_img)
        return img, (u_out, v_out), out


class CausalSpatioTemporalTransformer(nn.Module):
    """Parameter-matched Modern Causal Recurrent + 4-Frame Window Flash-SDPA Transformer.

    - Uses Pre-RMSNorm + SwiGLU + Flash SDPA (`F.scaled_dot_product_attention`).
    - Maintains BOTH a gated recurrent spatial hidden state AND a 4-frame causal
      sliding window of compressed spatial tokens (4 x 16 = 64 causal tokens)
      attended jointly with the current frame's 256 patch tokens.
    """

    def __init__(
        self,
        img_channels: int = 3,
        patch_size: int = 4,
        grid_size: int = 64,
        dim: int = 240,
        num_layers: int = 3,
        num_heads: int = 8,
        mlp_ratio: float = 2.5,
        window_frames: int = 4,
    ):
        super().__init__()
        self.img_channels = img_channels
        self.patch_size = patch_size
        self.dim = dim
        self.grid_hw = (grid_size // patch_size, grid_size // patch_size)
        self.window_frames = window_frames
        n_tok = self.grid_hw[0] * self.grid_hw[1]

        self.patch_in = nn.Conv2d(2 * img_channels, dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, n_tok, dim) * 0.02)
        self.time_embed = nn.Parameter(torch.randn(window_frames, 1, dim) * 0.02)

        # Identical gated recurrent state mechanism to HWA for fair blackout/occlusion coasting
        gate_h = max(32, dim // 4)
        self.state_gate = nn.Sequential(
            nn.Linear(2 * dim, gate_h, bias=False),
            nn.SiLU(),
            nn.Linear(gate_h, dim),
        )
        nn.init.normal_(self.state_gate[-1].weight, std=0.02)
        nn.init.zeros_(self.state_gate[-1].bias)

        # Compress 16x16 frame tokens -> 4x4 = 16 summary tokens for 4-frame causal window
        self.window_pool = nn.Conv2d(dim, dim, kernel_size=4, stride=4, groups=dim)
        self.window_norm = RMSNorm(dim)

        self.blocks = nn.ModuleList(
            [ModernTransformerBlock(dim, num_heads=num_heads, mlp_ratio=mlp_ratio, use_rope=False) for _ in range(num_layers)]
        )
        self.norm = RMSNorm(dim)
        self.patch_out = nn.Linear(dim, patch_size * patch_size * img_channels)
        self.refine = AntiBlockRefineHead(img_channels=img_channels)

    def forward_step(
        self,
        f_prev: torch.Tensor,
        f_curr: torch.Tensor,
        prev_state: Optional[Tuple[torch.Tensor, List[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        b, c_img, h, w = f_curr.shape
        gh, gw = self.grid_hw
        tok = self.patch_in(torch.cat([f_prev, f_curr], dim=1))  # (B, D, 16, 16)
        tok = tok.reshape(b, self.dim, gh * gw).transpose(1, 2) + self.pos_embed

        if prev_state is not None:
            prev_h, win_list = prev_state
            g = torch.sigmoid(self.state_gate(torch.cat([prev_h, tok], dim=-1)))
            cur_h = (1.0 - g) * prev_h + g * tok
        else:
            cur_h = tok
            win_list = []

        # Build fixed-length 4-frame causal window (64 tokens, zero-padded before t=4) for 1 static compiled graph
        past_chunks = []
        n_w = len(win_list)
        pad_n = self.window_frames - n_w
        if pad_n > 0:
            z_pad = torch.zeros((b, pad_n * 16, self.dim), device=cur_h.device, dtype=cur_h.dtype)
            past_chunks.append(z_pad)
        for idx, wtok in enumerate(win_list):
            age = n_w - 1 - idx  # 0 = most recent, up to window_frames-1
            past_chunks.append(wtok + self.time_embed[min(age, self.window_frames - 1)])
        past = torch.cat(past_chunks, dim=1)  # (B, 64, D)
        seq = torch.cat([past, cur_h], dim=1)  # (B, 320, D)
        for blk in self.blocks:
            seq = blk(seq)
        out_h = seq[:, past.shape[1] :]

        out_norm = self.norm(out_h)
        raw = self.patch_out(out_norm)
        p = self.patch_size
        raw_img = raw.reshape(b, gh, gw, c_img, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, c_img, h, w)
        img = self.refine(raw_img)

        # Push compressed 16 spatial tokens of this step into causal FIFO window
        w_tok = self.window_pool(out_norm.transpose(1, 2).reshape(b, self.dim, gh, gw))
        w_tok = self.window_norm(w_tok.reshape(b, self.dim, -1).transpose(1, 2))  # (B, 16, D)
        new_win = (win_list + [w_tok])[-self.window_frames :]
        return img, (out_h, new_win)


# =============================================================================
# 4. Losses & Exact GPU Metrics (PSNR, Gaussian SSIM, Masked PSNR)
# =============================================================================

def video_frame_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    focus_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """L1 + MSE + Gradient-Difference Sharpness Loss (GDL)."""
    if focus_mask is not None:
        w = 1.0 + 1.0 * focus_mask  # 2x weight inside occluded/blacked-out areas
        l_l1 = (w * (pred - target).abs()).mean()
        l_mse = (w * (pred - target).pow(2)).mean()
    else:
        l_l1 = F.l1_loss(pred, target)
        l_mse = F.mse_loss(pred, target)

    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    l_gdl = F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t)
    return l_l1 + l_mse + 0.5 * l_gdl


def compute_psnr_batch(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Per-sample PSNR in dB: returns (B,) tensor."""
    p = pred.float().clamp(0.0, 1.0)
    t = target.float().clamp(0.0, 1.0)
    diff_sq = (p - t).pow(2)
    if mask is not None:
        m = mask.float().expand_as(diff_sq)
        mse = (diff_sq * m).sum(dim=(1, 2, 3)) / m.sum(dim=(1, 2, 3)).clamp_min(1.0)
    else:
        mse = diff_sq.mean(dim=(1, 2, 3))
    return -10.0 * torch.log10(mse.clamp_min(1e-8))


_SSIM_KERNEL_CACHE: Dict[Tuple[str, int], torch.Tensor] = {}


def compute_ssim_batch(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Standard 11x11 Gaussian SSIM per sample: returns (B,) tensor."""
    p = pred.float().clamp(0.0, 1.0)
    t = target.float().clamp(0.0, 1.0)
    c = p.shape[1]
    key = (str(p.device), c)
    if key not in _SSIM_KERNEL_CACHE:
        coords = torch.arange(window_size, dtype=torch.float32, device=p.device) - window_size // 2
        g1 = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
        g1 = g1 / g1.sum()
        g2 = torch.outer(g1, g1).view(1, 1, window_size, window_size).expand(c, 1, window_size, window_size).contiguous()
        _SSIM_KERNEL_CACHE[key] = g2
    kernel = _SSIM_KERNEL_CACHE[key]
    pad = window_size // 2

    mu1 = F.conv2d(p, kernel, padding=pad, groups=c)
    mu2 = F.conv2d(t, kernel, padding=pad, groups=c)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    s1_sq = (F.conv2d(p * p, kernel, padding=pad, groups=c) - mu1_sq).clamp_min(0.0)
    s2_sq = (F.conv2d(t * t, kernel, padding=pad, groups=c) - mu2_sq).clamp_min(0.0)
    s12 = F.conv2d(p * t, kernel, padding=pad, groups=c) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1_sq + s2_sq + c2))
    return ssim_map.mean(dim=(1, 2, 3))


# =============================================================================
# 5. Training Loop (BF16, Identical Schedule for All 3 Models)
# =============================================================================

def train_model(
    name: str,
    model: nn.Module,
    is_hwa: bool,
    train_clips_u8: torch.Tensor,
    device: torch.device,
    steps: int = 1200,
    batch_size: int = 16,
    unroll_len: int = 6,
    lr: float = 8e-4,
    seed: int = 42,
    use_compile: bool = True,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = model.to(device)
    n_params = count_parameters(model)

    if use_compile and device.type == "cuda":
        if is_hwa:
            model.compile_core("default")
        else:
            # Compile Transformer blocks cleanly for fair BF16 kernel fusion
            for i in range(len(model.blocks)):
                model.blocks[i] = torch.compile(model.blocks[i], mode="default")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.9, 0.95))
    warmup_steps = max(20, int(0.05 * steps))

    def _lr_lambda(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(warmup_steps)
        prog = float(st - warmup_steps) / float(max(1, steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    n_clips, n_frames, _, h, w = train_clips_u8.shape
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    t_start = time.perf_counter()
    loss_hist: List[Dict[str, float]] = []
    model.train()

    for step in range(1, steps + 1):
        idx = torch.randint(0, n_clips, (batch_size,))
        clips = train_clips_u8[idx].to(device=device, dtype=torch.float32, non_blocking=True) / 255.0
        # Random horizontal flip augmentation
        if rng.random() < 0.5:
            clips = clips.flip(-1)

        # Anchor frames strictly in [0..3], rollout window starts at t0 in [4 .. n_frames - unroll_len - 1]
        max_t0 = n_frames - unroll_len - 1
        t0 = int(rng.integers(4, max_t0 + 1))

        # Choose identical corruption regime for this step across all 3 models (seeded RNG!)
        mode_r = rng.random()
        is_blackout = mode_r < 0.35
        is_occlude = (0.35 <= mode_r < 0.70)
        bo_len = int(rng.integers(2, 5)) if is_blackout else 0  # 2-4 consecutive blackout frames
        bo_start = 1
        occ_start, occ_end = 1, 5
        use_mem = bool(rng.random() < 0.65)
        sched_ar = (step > steps // 4)

        opt.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if is_hwa:
                ext_mem = (
                    model.encode_anchor_memory(clips[:, 0:4])
                    if use_mem
                    else model.empty_anchor_memory(batch_size, device, torch.bfloat16 if device.type == "cuda" else torch.float32)
                )
            else:
                ext_mem = None

            f_prev = clips[:, t0 - 1]
            f_curr = clips[:, t0]
            state = None
            total_loss = torch.tensor(0.0, device=device)

            for k in range(unroll_len):
                cur_obs = f_curr
                focus_mask = None

                if is_blackout and (bo_start <= k < bo_start + bo_len):
                    cur_obs = torch.zeros_like(f_curr)
                    focus_mask = torch.ones((batch_size, 1, h, w), device=device, dtype=cur_obs.dtype)
                elif is_occlude and (occ_start <= k < occ_end):
                    m = make_moving_occlusion_mask(batch_size, h, w, step_idx=k, box=46, device=device, dtype=cur_obs.dtype)
                    cur_obs = f_curr * (1.0 - m)
                    focus_mask = m

                if is_hwa:
                    pred, state, _ = model.forward_step(f_prev, cur_obs, prev_state=state, external_memory=ext_mem)
                else:
                    pred, state = model.forward_step(f_prev, cur_obs, prev_state=state)

                target = clips[:, t0 + 1 + k]
                total_loss = total_loss + video_frame_loss(pred, target, focus_mask=focus_mask) / unroll_len

                # Feed own prediction as prev stream context; during clean AR tail also close loop on f_curr
                f_prev = pred
                if (not is_blackout) and (not is_occlude) and sched_ar and k >= 2:
                    f_curr = pred
                elif k + 1 < unroll_len:
                    f_curr = clips[:, t0 + 1 + k]

        total_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 100 == 0 or step in (1, 5) or step == steps:
            loss_val = float(total_loss.item())
            if step % 100 == 0 or step == 1 or step == steps:
                loss_hist.append({"step": step, "loss": round(loss_val, 5)})
            if step % 200 == 0 or step in (1, 5) or step == steps:
                elapsed = time.perf_counter() - t_start
                print(f"[{name}] step {step}/{steps} loss={loss_val:.5f} ({elapsed:.1f}s)", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t_start
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )
    return {
        "name": name,
        "params": n_params,
        "train_seconds": round(train_s, 2),
        "peak_train_vram_mb": round(peak_vram_mb, 2),
        "loss_history": loss_hist,
    }


# =============================================================================
# 6. Full Evaluation Suite on 105 Unseen Held-Out UCF-101 Clips
# =============================================================================

def _iter_fixed_batches(clips_u8: torch.Tensor, batch_size: int):
    """Yield fixed-size batches (padding the tail if needed) so torch.compile never recompiles."""
    n = clips_u8.shape[0]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        valid = end - start
        chunk = clips_u8[start:end]
        if valid < batch_size:
            pad = chunk[-1:].expand(batch_size - valid, -1, -1, -1, -1)
            chunk = torch.cat([chunk, pad], dim=0)
        yield start, valid, chunk


@torch.no_grad()
def evaluate_all(
    name: str,
    model: nn.Module,
    is_hwa: bool,
    eval_clips_u8: torch.Tensor,
    device: torch.device,
    eval_bs: int = 16,
    viz_indices: Optional[List[int]] = None,
) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    model.eval()
    n_eval, n_frames, _, h, w = eval_clips_u8.shape
    amp_ctx = lambda: torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda"))

    # --- Eval 1: Clean Next-Frame (t=4..11) + 6-Frame Future AR Rollout (t=12..17) ---
    nf_psnr, nf_ssim = [], []
    ar_psnr, ar_ssim, ar6_psnr = [], [], []

    for _, valid, chunk_u8 in _iter_fixed_batches(eval_clips_u8, eval_bs):
        clips = chunk_u8.to(device=device, dtype=torch.float32) / 255.0
        with amp_ctx():
            ext_mem = model.encode_anchor_memory(clips[:, 0:4]) if is_hwa else None
            state = None
            f_prev = clips[:, 0]
            # Warmup + clean next-frame streaming t=1..11 (predicting t+1 = 2..12)
            for t in range(1, 12):
                f_curr = clips[:, t]
                if is_hwa:
                    pred, state, _ = model.forward_step(f_prev, f_curr, prev_state=state, external_memory=ext_mem)
                else:
                    pred, state = model.forward_step(f_prev, f_curr, prev_state=state)
                if t >= 4:
                    nf_psnr.append(compute_psnr_batch(pred[:valid], clips[:valid, t + 1]).cpu())
                    nf_ssim.append(compute_ssim_batch(pred[:valid], clips[:valid, t + 1]).cpu())
                f_prev = pred
            # 6-frame closed-loop autoregressive future rollout: predict gt[13..18] using own preds
            ar_cur = pred  # prediction of frame 12
            ar_prev = clips[:, 11]
            for k in range(6):
                if is_hwa:
                    pred, state, _ = model.forward_step(ar_prev, ar_cur, prev_state=state, external_memory=ext_mem)
                else:
                    pred, state = model.forward_step(ar_prev, ar_cur, prev_state=state)
                gt_t = clips[:valid, 13 + k]
                p_b = compute_psnr_batch(pred[:valid], gt_t).cpu()
                s_b = compute_ssim_batch(pred[:valid], gt_t).cpu()
                ar_psnr.append(p_b)
                ar_ssim.append(s_b)
                if k == 5:
                    ar6_psnr.append(p_b)
                ar_prev, ar_cur = ar_cur, pred

    # --- Eval 2 & Eval 4 helper: 4-Frame Total Blackout (obs[10..13] = 0) & Clean Stream (12..23) ---
    def _run_blackout_stream(use_mem: bool, collect_viz: bool = False):
        bo_psnr, bo_ssim = [], []
        rec_imm_psnr, rec_imm_ssim = [], []
        post12_psnr, post12_ssim = [], []
        viz_preds = {}
        viz_phases = {}

        for start, valid, chunk_u8 in _iter_fixed_batches(eval_clips_u8, eval_bs):
            clips = chunk_u8.to(device=device, dtype=torch.float32) / 255.0
            with amp_ctx():
                ext_mem = (
                    model.encode_anchor_memory(clips[:, 0:4])
                    if (is_hwa and use_mem)
                    else (model.empty_anchor_memory(clips.shape[0], device, torch.bfloat16 if device.type == "cuda" else torch.float32) if is_hwa else None)
                )
                state = None
                f_prev = clips[:, 0]
                batch_preds = [] if collect_viz else None
                batch_phases = [] if (collect_viz and is_hwa) else None

                for t in range(1, n_frames - 1):  # t=1..22 predicting frames 2..23
                    in_f = torch.zeros_like(clips[:, t]) if (10 <= t <= 13) else clips[:, t]
                    if is_hwa:
                        pred, state, out = model.forward_step(f_prev, in_f, prev_state=state, external_memory=ext_mem)
                        if collect_viz:
                            u0 = out["u"].float().cpu()
                            v0 = out["v"].float().cpu()
                            ph = torch.atan2(v0.mean(dim=-1), u0.mean(dim=-1)).reshape(-1, 16, 16)
                            batch_phases.append(ph)
                    else:
                        pred, state = model.forward_step(f_prev, in_f, prev_state=state)
                    if collect_viz:
                        batch_preds.append(pred.float().cpu())

                    gt_next = clips[:valid, t + 1]
                    p_b = compute_psnr_batch(pred[:valid], gt_next).cpu()
                    s_b = compute_ssim_batch(pred[:valid], gt_next).cpu()

                    if 10 <= t <= 13:
                        bo_psnr.append(p_b)
                        bo_ssim.append(s_b)
                    elif t in (14, 15):
                        rec_imm_psnr.append(p_b)
                        rec_imm_ssim.append(s_b)
                    if t >= 11:  # predicted frames 12..23
                        post12_psnr.append(p_b)
                        post12_ssim.append(s_b)
                    f_prev = pred

            if collect_viz and viz_indices:
                stacked_p = torch.stack(batch_preds, dim=1)  # (B, 23, 3, H, W)
                stacked_ph = torch.stack(batch_phases, dim=1) if is_hwa else None
                for vi in viz_indices:
                    if start <= vi < start + valid:
                        li = vi - start
                        viz_preds[vi] = stacked_p[li].clamp(0.0, 1.0).numpy()
                        if is_hwa:
                            viz_phases[vi] = stacked_ph[li].numpy()

        metrics = {
            "blackout_psnr": round(float(torch.cat(bo_psnr).mean()), 3),
            "blackout_ssim": round(float(torch.cat(bo_ssim).mean()), 4),
            "recovery_imm_psnr": round(float(torch.cat(rec_imm_psnr).mean()), 3),
            "recovery_imm_ssim": round(float(torch.cat(rec_imm_ssim).mean()), 4),
            "frames_12_23_post_bo_psnr": round(float(torch.cat(post12_psnr).mean()), 3),
            "frames_12_23_post_bo_ssim": round(float(torch.cat(post12_ssim).mean()), 4),
        }
        return metrics, viz_preds, viz_phases

    bo_with_mem, viz_bo_preds, viz_bo_phases = _run_blackout_stream(use_mem=True, collect_viz=True)
    bo_no_mem, _, _ = _run_blackout_stream(use_mem=False, collect_viz=False) if is_hwa else (bo_with_mem, {}, {})

    # --- Eval 3: 50% Spatial Occlusion Recovery (moving 46x46 block over frames 10..15) ---
    def _run_occlusion_stream(use_mem: bool, collect_viz: bool = False):
        occ_in_psnr, occ_full_psnr, occ_full_ssim = [], [], []
        viz_occ_preds = {}

        for start, valid, chunk_u8 in _iter_fixed_batches(eval_clips_u8, eval_bs):
            clips = chunk_u8.to(device=device, dtype=torch.float32) / 255.0
            with amp_ctx():
                ext_mem = (
                    model.encode_anchor_memory(clips[:, 0:4])
                    if (is_hwa and use_mem)
                    else (model.empty_anchor_memory(clips.shape[0], device, torch.bfloat16 if device.type == "cuda" else torch.float32) if is_hwa else None)
                )
                state = None
                f_prev = clips[:, 0]
                batch_preds = [] if collect_viz else None

                for t in range(1, n_frames - 1):
                    in_f = clips[:, t]
                    mask = None
                    if 10 <= t <= 15:
                        mask = make_moving_occlusion_mask(clips.shape[0], h, w, step_idx=t - 10, box=46, device=device, dtype=in_f.dtype)
                        in_f = in_f * (1.0 - mask)
                    if is_hwa:
                        pred, state, _ = model.forward_step(f_prev, in_f, prev_state=state, external_memory=ext_mem)
                    else:
                        pred, state = model.forward_step(f_prev, in_f, prev_state=state)
                    if collect_viz:
                        batch_preds.append(pred.float().cpu())

                    if 10 <= t <= 15:
                        gt_next = clips[:valid, t + 1]
                        occ_in_psnr.append(compute_psnr_batch(pred[:valid], gt_next, mask=mask[:valid]).cpu())
                        occ_full_psnr.append(compute_psnr_batch(pred[:valid], gt_next).cpu())
                        occ_full_ssim.append(compute_ssim_batch(pred[:valid], gt_next).cpu())
                    f_prev = pred

            if collect_viz and viz_indices:
                stacked_p = torch.stack(batch_preds, dim=1)
                for vi in viz_indices:
                    if start <= vi < start + valid:
                        viz_occ_preds[vi] = stacked_p[vi - start].clamp(0.0, 1.0).numpy()

        return {
            "occluded_region_psnr": round(float(torch.cat(occ_in_psnr).mean()), 3),
            "full_frame_psnr": round(float(torch.cat(occ_full_psnr).mean()), 3),
            "full_frame_ssim": round(float(torch.cat(occ_full_ssim).mean()), 4),
        }, viz_occ_preds

    occ_with_mem, viz_occ_preds = _run_occlusion_stream(use_mem=True, collect_viz=True)
    occ_no_mem, _ = _run_occlusion_stream(use_mem=False, collect_viz=False) if is_hwa else (occ_with_mem, {})

    # --- Eval 4: Clean frames 12..23 WITH vs WITHOUT Zero-Backprop Anchor Memory ---
    def _run_clean_12_23(use_mem: bool):
        c_psnr, c_ssim = [], []
        for _, valid, chunk_u8 in _iter_fixed_batches(eval_clips_u8, eval_bs):
            clips = chunk_u8.to(device=device, dtype=torch.float32) / 255.0
            with amp_ctx():
                ext_mem = (
                    model.encode_anchor_memory(clips[:, 0:4])
                    if (is_hwa and use_mem)
                    else (model.empty_anchor_memory(clips.shape[0], device, torch.bfloat16 if device.type == "cuda" else torch.float32) if is_hwa else None)
                )
                state = None
                f_prev = clips[:, 0]
                for t in range(1, n_frames - 1):
                    if is_hwa:
                        pred, state, _ = model.forward_step(f_prev, clips[:, t], prev_state=state, external_memory=ext_mem)
                    else:
                        pred, state = model.forward_step(f_prev, clips[:, t], prev_state=state)
                    if t >= 11:  # predicted frames 12..23
                        c_psnr.append(compute_psnr_batch(pred[:valid], clips[:valid, t + 1]).cpu())
                        c_ssim.append(compute_ssim_batch(pred[:valid], clips[:valid, t + 1]).cpu())
                    f_prev = pred
        return {
            "clean_12_23_psnr": round(float(torch.cat(c_psnr).mean()), 3),
            "clean_12_23_ssim": round(float(torch.cat(c_ssim).mean()), 4),
        }

    clean12_with_mem = _run_clean_12_23(use_mem=True)
    clean12_no_mem = _run_clean_12_23(use_mem=False) if is_hwa else clean12_with_mem

    # --- Inference FPS (single-stream BS=1 AND batched BS=eval_bs) ---
    def _bench_fps(bs: int) -> float:
        sample = eval_clips_u8[:bs].to(device=device, dtype=torch.float32) / 255.0
        with amp_ctx():
            ext_mem = model.encode_anchor_memory(sample[:, 0:4]) if is_hwa else None
            # Warmup 4 frames
            st = None
            fp = sample[:, 0]
            for t in range(1, 5):
                if is_hwa:
                    fp, st, _ = model.forward_step(fp, sample[:, t], prev_state=st, external_memory=ext_mem)
                else:
                    fp, st = model.forward_step(fp, sample[:, t], prev_state=st)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_run = 18
            for t in range(5, 5 + n_run):
                if is_hwa:
                    fp, st, _ = model.forward_step(fp, sample[:, t], prev_state=st, external_memory=ext_mem)
                else:
                    fp, st = model.forward_step(fp, sample[:, t], prev_state=st)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = max(1e-6, time.perf_counter() - t0)
        return round((n_run * bs) / dt, 1)

    fps_bs1 = _bench_fps(1)
    fps_batched = _bench_fps(eval_bs)

    eval_out = {
        "clean_next_frame": {
            "psnr": round(float(torch.cat(nf_psnr).mean()), 3),
            "ssim": round(float(torch.cat(nf_ssim).mean()), 4),
        },
        "clean_6frame_ar_rollout": {
            "psnr": round(float(torch.cat(ar_psnr).mean()), 3),
            "ssim": round(float(torch.cat(ar_ssim).mean()), 4),
            "frame_plus6_psnr": round(float(torch.cat(ar6_psnr).mean()), 3),
        },
        "inference_fps": {
            "stream_bs1_fps": fps_bs1,
            f"batched_bs{eval_bs}_fps": fps_batched,
        },
        "blackout_4frame": {
            "with_mem": bo_with_mem,
            "no_mem": bo_no_mem,
        },
        "occlusion_50pct": {
            "with_mem": occ_with_mem,
            "no_mem": occ_no_mem,
        },
        "zero_backprop_online_adaptation": {
            "clean_12_23_with_mem_psnr": clean12_with_mem["clean_12_23_psnr"],
            "clean_12_23_no_mem_psnr": clean12_no_mem["clean_12_23_psnr"],
            "clean_12_23_mem_gain_db": round(clean12_with_mem["clean_12_23_psnr"] - clean12_no_mem["clean_12_23_psnr"], 3),
            "clean_12_23_with_mem_ssim": clean12_with_mem["clean_12_23_ssim"],
            "clean_12_23_no_mem_ssim": clean12_no_mem["clean_12_23_ssim"],
            "clean_12_23_mem_gain_ssim": round(clean12_with_mem["clean_12_23_ssim"] - clean12_no_mem["clean_12_23_ssim"], 4),
            "blackout_with_mem_psnr": bo_with_mem["blackout_psnr"],
            "blackout_no_mem_psnr": bo_no_mem["blackout_psnr"],
            "blackout_mem_gain_db": round(bo_with_mem["blackout_psnr"] - bo_no_mem["blackout_psnr"], 3),
            "post_bo_12_23_with_mem_psnr": bo_with_mem["frames_12_23_post_bo_psnr"],
            "post_bo_12_23_no_mem_psnr": bo_no_mem["frames_12_23_post_bo_psnr"],
            "post_bo_12_23_mem_gain_db": round(
                bo_with_mem["frames_12_23_post_bo_psnr"] - bo_no_mem["frames_12_23_post_bo_psnr"], 3
            ),
            "occ_region_with_mem_psnr": occ_with_mem["occluded_region_psnr"],
            "occ_region_no_mem_psnr": occ_no_mem["occluded_region_psnr"],
            "occ_region_mem_gain_db": round(
                occ_with_mem["occluded_region_psnr"] - occ_no_mem["occluded_region_psnr"], 3
            ),
        },
    }

    viz_bundle = {}
    if viz_indices:
        viz_bundle["bo_preds"] = np.stack([viz_bo_preds[i] for i in viz_indices], axis=0)
        viz_bundle["occ_preds"] = np.stack([viz_occ_preds[i] for i in viz_indices], axis=0)
        if is_hwa:
            viz_bundle["bo_phases"] = np.stack([viz_bo_phases[i] for i in viz_indices], axis=0)
    return eval_out, viz_bundle


def pick_diverse_viz_indices(eval_clips_u8: torch.Tensor, eval_classes: List[str], k: int = 4) -> List[int]:
    """Pick k distinct-class high-motion held-out UCF-101 clips for visual rollout export."""
    f = eval_clips_u8.float() / 255.0
    motion = (f[:, 1:] - f[:, :-1]).abs().mean(dim=(1, 2, 3, 4)).numpy()
    preferred = ["BasketballDunk", "BaseballPitch", "BalanceBeam", "Archery", "BandMarching", "Basketball"]
    chosen: List[int] = []
    used_cls = set()
    for target_cls in preferred:
        cands = [i for i, c in enumerate(eval_classes) if c == target_cls]
        if cands:
            best = max(cands, key=lambda i: float(motion[i]))
            chosen.append(best)
            used_cls.add(target_cls)
        if len(chosen) == k:
            break
    if len(chosen) < k:
        for i in np.argsort(-motion):
            if eval_classes[int(i)] not in used_cls:
                chosen.append(int(i))
                used_cls.add(eval_classes[int(i)])
            if len(chosen) == k:
                break
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data/ucf101/UCF101_subset")
    parser.add_argument("--cache", type=str, default="data/ucf101/ucf101_64x64_s2_f24.pt")
    parser.add_argument("--steps", type=int, default=1400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--out", type=str, default="results/real_bench3_real_video.json")
    parser.add_argument("--viz-out", type=str, default="results/real_video_rollout.npz")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Real Benchmark 3 (UCF-101 Natural RGB Video) on {device}", flush=True)

    data = load_or_build_ucf101_cache(args.data_root, args.cache, size=64, num_frames=24, stride=2)
    train_clips = data["train_clips"]
    eval_clips = data["eval_clips"]
    eval_classes = data["eval_classes"]
    eval_names = data["eval_names"]

    hwa_cfg = OmniHWAConfig(
        channels=160,
        num_slots=24,
        num_ticks=8,
        grad_ticks=4,
        mlp_ratio=2.0,
        use_complex_phase=True,
        use_hopfield_pool=True,
        use_adaptive_halt=False,
    )
    hwa_full = OmniHWARealVideoModel(hwa_cfg, img_channels=3, patch_size=4, grid_size=64)
    real_cfg = OmniHWAConfig(**{**hwa_cfg.__dict__, "use_complex_phase": False})
    hwa_real = OmniHWARealVideoModel(real_cfg, img_channels=3, patch_size=4, grid_size=64)
    tf_model = CausalSpatioTemporalTransformer(
        img_channels=3, patch_size=4, grid_size=64, dim=256, num_layers=3, num_heads=8, mlp_ratio=2.5, window_frames=4
    )

    p_hwa = count_parameters(hwa_full)
    p_real = count_parameters(hwa_real)
    p_tf = count_parameters(tf_model)
    print(f"Param parity: Omni-HWA={p_hwa:,} | Real-Only HWA={p_real:,} | Causal ST-Transformer={p_tf:,}", flush=True)
    assert p_hwa == p_real, f"Omni-HWA ({p_hwa}) != Real-Only ({p_real})"
    assert p_hwa <= p_tf, f"Omni-HWA ({p_hwa}) must be <= Transformer ({p_tf})"

    viz_indices = pick_diverse_viz_indices(eval_clips, eval_classes, k=4)
    print(
        f"Selected 4 held-out viz clips: {[(i, eval_classes[i], eval_names[i]) for i in viz_indices]}",
        flush=True,
    )

    results = {
        "benchmark": "real_bench3_real_video",
        "dataset": "UCF101_subset (sayakpaul/ucf101-subset, real RGB 64x64 stride-2 24-frame clips)",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "steps": args.steps,
        "batch_size": args.batch_size,
        "train_clips": int(train_clips.shape[0]),
        "train_videos": int(data["train_video_count"]),
        "eval_clips": int(eval_clips.shape[0]),
        "eval_videos": int(data["eval_video_count"]),
        "viz_clips": [{"index": int(i), "class": eval_classes[i], "file": eval_names[i]} for i in viz_indices],
        "runs": {},
    }

    viz_save: Dict[str, np.ndarray] = {}
    gt_viz = eval_clips[viz_indices].float().numpy() / 255.0  # (4, 24, 3, 64, 64)
    # Build 1-to-1 frame-aligned visualization arrays for target frames 2..23 (T=22 steps, t_in=1..22 -> target=2..23)
    # In this 0..21 index space: blackout input is indices 9..12 (t_in=10..13), occlusion input is 9..14 (t_in=10..15).
    bo_in = gt_viz[:, 1:23].copy()
    bo_in[:, 9:13] = 0.0
    occ_in = gt_viz[:, 1:23].copy()
    for t in range(10, 16):
        m = make_moving_occlusion_mask(4, 64, 64, step_idx=t - 10, box=46).numpy()
        occ_in[:, t - 1] = occ_in[:, t - 1] * (1.0 - m)
    viz_save["gt"] = gt_viz[:, 2:24].astype(np.float32)  # (4, 22, 3, 64, 64) exact targets for pred[0..21]
    viz_save["gt_full"] = gt_viz.astype(np.float32)  # (4, 24, 3, 64, 64) full 24-frame clip incl. anchors 0..3
    viz_save["blackout_input"] = bo_in.astype(np.float32)  # (4, 22, 3, 64, 64)
    viz_save["occlusion_input"] = occ_in.astype(np.float32)  # (4, 22, 3, 64, 64)
    viz_save["blackout_indices"] = np.array([9, 10, 11, 12], dtype=np.int32)
    viz_save["occlusion_indices"] = np.array([9, 10, 11, 12, 13, 14], dtype=np.int32)
    viz_save["clip_classes"] = np.array([eval_classes[i] for i in viz_indices])
    viz_save["clip_files"] = np.array([eval_names[i] for i in viz_indices])

    specs = [
        ("omni_hwa", hwa_full, True),
        ("real_only_hwa", hwa_real, True),
        ("transformer_st", tf_model, False),
    ]

    for key, mod, is_hwa in specs:
        run_info = train_model(
            key,
            mod,
            is_hwa=is_hwa,
            train_clips_u8=train_clips,
            device=device,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            use_compile=(not args.no_compile),
        )
        ev, v_bundle = evaluate_all(
            key, mod, is_hwa=is_hwa, eval_clips_u8=eval_clips, device=device, eval_bs=args.batch_size, viz_indices=viz_indices
        )
        run_info["eval"] = ev
        results["runs"][key] = run_info
        print(f"[{key}] EVAL SUMMARY: {json.dumps(ev)}", flush=True)

        viz_save[f"{key}_blackout_pred"] = v_bundle["bo_preds"].astype(np.float32)
        viz_save[f"{key}_occlusion_pred"] = v_bundle["occ_preds"].astype(np.float32)
        if is_hwa and "bo_phases" in v_bundle:
            viz_save[f"{key}_blackout_phase"] = v_bundle["bo_phases"].astype(np.float32)

        # Free GPU memory cleanly between models
        mod.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_path}", flush=True)

    viz_path = Path(args.viz_out)
    viz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(viz_path, **viz_save)
    print(f"Saved {viz_path} ({viz_path.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()

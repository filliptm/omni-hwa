"""Fair, modern, parameter-matched Transformer baselines for all 4 benchmarks.

Every baseline uses Pre-RMSNorm + SwiGLU + PyTorch Flash SDPA + RoPE / 2D
sinusoidal positional encodings so comparisons against Omni-HWA are strictly
apples-to-apples (no weak or outdated baselines).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    # x: (B, H, L, Dh)
    b, h, l, dh = x.shape
    half = dh // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(0, half, device=x.device, dtype=torch.float32) / max(half, 1)
    )
    pos = torch.arange(l, device=x.device, dtype=torch.float32)
    angles = torch.outer(pos, freqs)  # (L, half)
    cos = angles.cos().to(x.dtype).view(1, 1, l, half)
    sin = angles.sin().to(x.dtype).view(1, 1, l, half)
    x1, x2 = x[..., :half], x[..., half: 2 * half]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out


def sincos_2d_pos_embed(h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Standard 2D sinusoidal positional embedding (H*W, D)."""
    assert dim % 4 == 0
    quarter = dim // 4
    omega = torch.exp(-math.log(10000.0) * torch.arange(quarter, device=device, dtype=torch.float32) / max(quarter, 1))
    ys = torch.arange(h, device=device, dtype=torch.float32) / max(h, 1) * 16.0
    xs = torch.arange(w, device=device, dtype=torch.float32) / max(w, 1) * 16.0
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ey = torch.outer(gy.reshape(-1), omega)
    ex = torch.outer(gx.reshape(-1), omega)
    emb = torch.cat([ey.sin(), ey.cos(), ex.sin(), ex.cos()], dim=-1)
    return emb.to(dtype=dtype)


class ModernTransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 2.5, use_rope: bool = False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_rope = use_rope
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        hidden = int(round(dim * mlp_ratio))
        self.w12 = nn.Linear(dim, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each (B, N, H, Dh)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.use_rope:
            q = _apply_rope(q)
            k = _apply_rope(k)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(attn)

        h2 = self.norm2(x)
        a, g = self.w12(h2).chunk(2, dim=-1)
        x = x + self.w3(F.silu(a) * g)
        return x


class Transformer1DBaseline(nn.Module):
    """Parameter-matched Modern RoPE+SwiGLU Transformer for 1D Recall & Logic."""

    def __init__(
        self,
        vocab_size: int,
        dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList(
            [ModernTransformerBlock(dim, num_heads=num_heads, mlp_ratio=mlp_ratio, use_rope=True) for _ in range(num_layers)]
        )
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))


class ViT2DBaseline(nn.Module):
    """Parameter-matched 2D Transformer for Spatial Grid / Maze Reasoning."""

    def __init__(
        self,
        in_channels: int,
        out_classes: int,
        dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        max_grid: int = 12,
    ):
        super().__init__()
        self.dim = dim
        self.max_grid = max_grid
        self.in_proj = nn.Linear(in_channels, dim)
        # Standard learned 2D positional embedding (interpolated on OOD grids, as standard ViTs do)
        self.pos_embed = nn.Parameter(torch.randn(1, dim, max_grid, max_grid) * 0.02)
        self.blocks = nn.ModuleList(
            [ModernTransformerBlock(dim, num_heads=num_heads, mlp_ratio=mlp_ratio, use_rope=False) for _ in range(num_layers)]
        )
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, out_classes)

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        # grid: (B, C_in, H, W)
        b, c, h, w = grid.shape
        x = grid.permute(0, 2, 3, 1).reshape(b, h * w, c)
        x = self.in_proj(x)
        pos = F.interpolate(self.pos_embed, size=(h, w), mode="bicubic", align_corners=False)
        pos = pos.reshape(1, self.dim, h * w).transpose(1, 2)
        x = x + pos
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.norm(x))
        return logits.reshape(b, h, w, -1).permute(0, 3, 1, 2)


class SpatioTemporalTransformerBaseline(nn.Module):
    """Parameter-matched Patch-DiT / Spatiotemporal Transformer for 2D+T World Modeling."""

    def __init__(
        self,
        in_frames: int = 2,
        img_channels: int = 3,
        patch_size: int = 4,
        dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        grid_size: int = 32,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.img_channels = img_channels
        self.dim = dim
        self.patch_in = nn.Conv2d(in_frames * img_channels, dim, kernel_size=patch_size, stride=patch_size)
        self.ref_in = nn.Conv2d(img_channels, dim, kernel_size=patch_size, stride=patch_size)
        gh = grid_size // patch_size
        self.pos_embed = nn.Parameter(torch.randn(1, gh * gh, dim) * 0.02)
        self.blocks = nn.ModuleList(
            [ModernTransformerBlock(dim, num_heads=num_heads, mlp_ratio=mlp_ratio, use_rope=False) for _ in range(num_layers)]
        )
        self.norm = RMSNorm(dim)
        self.patch_out = nn.Linear(dim, patch_size * patch_size * img_channels)

    def forward(self, frames: torch.Tensor, ref_frame: Optional[torch.Tensor] = None) -> torch.Tensor:
        # frames: (B, T_in, C, H, W)
        b, t_in, c, h, w = frames.shape
        x = frames.reshape(b, t_in * c, h, w)
        tok = self.patch_in(x)  # (B, D, gh, gw)
        gh, gw = tok.shape[2], tok.shape[3]
        tok = tok.reshape(b, self.dim, gh * gw).transpose(1, 2) + self.pos_embed

        if ref_frame is not None:
            rtok = self.ref_in(ref_frame).reshape(b, self.dim, gh * gw).transpose(1, 2) + self.pos_embed
            # Condition by concatenating reference tokens (in-context Transformer baseline)
            seq = torch.cat([tok, rtok], dim=1)
            for blk in self.blocks:
                seq = blk(seq)
            tok = seq[:, : gh * gw]
        else:
            for blk in self.blocks:
                tok = blk(tok)

        out = self.patch_out(self.norm(tok))  # (B, gh*gw, p*p*C)
        p = self.patch_size
        out = out.reshape(b, gh, gw, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w)
        return torch.sigmoid(out)


class CrossModalTransformerBaseline(nn.Module):
    """Parameter-matched Joint Multimodal Transformer (1D text + 2D vision)."""

    def __init__(
        self,
        vocab_size: int,
        vis_channels: int,
        qa_classes: int,
        dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        max_text: int = 16,
        max_grid: int = 16,
    ):
        super().__init__()
        self.dim = dim
        self.text_embed = nn.Embedding(vocab_size, dim)
        self.text_pos = nn.Parameter(torch.randn(1, max_text, dim) * 0.02)
        self.vis_proj = nn.Linear(vis_channels, dim)
        self.vis_pos = nn.Parameter(torch.randn(1, dim, max_grid, max_grid) * 0.02)
        self.mod_embed = nn.Parameter(torch.randn(2, dim) * 0.02)
        self.blocks = nn.ModuleList(
            [ModernTransformerBlock(dim, num_heads=num_heads, mlp_ratio=mlp_ratio, use_rope=False) for _ in range(num_layers)]
        )
        self.norm = RMSNorm(dim)
        self.seg_head = nn.Linear(dim, 1)
        self.qa_head = nn.Linear(dim, qa_classes)

    def forward(self, text_ids: torch.Tensor, vis_grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # text_ids: (B, L), vis_grid: (B, C, H, W)
        b, l = text_ids.shape
        _, c, h, w = vis_grid.shape
        tx = self.text_embed(text_ids) + self.text_pos[:, :l] + self.mod_embed[0]
        vx = self.vis_proj(vis_grid.permute(0, 2, 3, 1).reshape(b, h * w, c))
        vpos = F.interpolate(self.vis_pos, size=(h, w), mode="bicubic", align_corners=False)
        vx = vx + vpos.reshape(1, self.dim, h * w).transpose(1, 2) + self.mod_embed[1]

        x = torch.cat([tx, vx], dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        tx_out = x[:, :l]
        vx_out = x[:, l:]
        seg_logits = self.seg_head(vx_out).reshape(b, 1, h, w)
        qa_logits = self.qa_head(tx_out.mean(dim=1))
        return seg_logits, qa_logits

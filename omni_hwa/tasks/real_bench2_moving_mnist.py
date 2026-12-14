"""Real Benchmark 2: Official Moving MNIST (64x64 Multi-Digit Video Prediction + OOD + Blackout).

Strict zero-leakage protocol:
  - Train: On-the-fly 2-digit 64x64 bouncing sequences (20 frames) synthesized strictly
    from the official torchvision MNIST training split (60,000 digits), matching Toronto
    Moving MNIST physics (velocity [2..5] px/frame, elastic wall bounce, additive clamp).
  - Eval 1 (Canonical): First 512 held-out official Toronto `mnist_test_seq.npy` sequences
    (10 input -> 10 future frames autoregressive rollout).
  - Eval 2 (OOD 2x Horizon): 256 held-out sequences (10 input -> 20 future frames)
    synthesized strictly from the official MNIST test split (10,000 digits).
  - Eval 3 (OOD 3-Digit Composition): 256 held-out sequences with 3 overlapping digits
    (models trained strictly on 2 digits!) from the official MNIST test split.
  - Eval 4 (5-Frame Total Blackout): First 256 official `mnist_test_seq.npy` sequences
    where frames 6..10 (0-based 5..9) are completely blanked to 0.0, evaluating blackout
    recovery on frames 11..15 (0-based 10..14) and full post-blackout frames 11..20.

Models (strict parameter parity: Omni-HWA == Real-Only HWA <= Transformer):
  1. Omni-HWA v2.1 (streaming complex oscillator wave field + Hopfield pool + compiled cell)
  2. Real-Only HWA (identical params & state carry, use_complex_phase=False)
  3. Spatiotemporal Flash-SDPA Transformer (cross-frame Flash-SDPA + persistent latent carry)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from omni_hwa.baselines import ModernTransformerBlock, RMSNorm, count_parameters
from omni_hwa.model import OmniHWAConfig, OmniHWACore


# ---------------------------------------------------------------------------
# Fast Vectorized Moving MNIST Generator (matches Toronto Moving MNIST physics)
# ---------------------------------------------------------------------------

class MovingMNISTGenerator:
    """GPU-accelerated exact integer-placement Moving MNIST synthesizer.

    Matches Srivastava et al. Toronto Moving MNIST physics:
      - 64x64 canvas, 28x28 handwritten MNIST digits
      - Speed uniform in [2.0, 5.0] px/frame, angle uniform in [0, 2*pi)
      - Elastic bounce at boundaries [0, 36]
      - Additive overlap clamped to [0, 1]
    """

    def __init__(self, digits_uint8: torch.Tensor, device: torch.device):
        # digits_uint8: (N_digits, 28, 28) uint8
        self.digits = (digits_uint8.to(device=device, dtype=torch.float32) / 255.0).contiguous()
        self.n_digits_pool = int(self.digits.shape[0])
        self.device = device
        dr = torch.arange(28, device=device, dtype=torch.long)
        dc = torch.arange(28, device=device, dtype=torch.long)
        gr, gc = torch.meshgrid(dr, dc, indexing="ij")
        self.patch_offsets = (gr * 64 + gc).reshape(1, 784)  # (1, 784)

    @torch.no_grad()
    def sample_batch(
        self,
        batch_size: int,
        num_frames: int = 20,
        num_digits: int = 2,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Generate (B, T, 1, 64, 64) float32 sequences in [0, 1]."""
        dev = self.device
        b, t, k = batch_size, num_frames, num_digits
        max_pos = 36.0  # 64 - 28

        # Sample random digit indices strictly from this split's pool
        idx = torch.randint(0, self.n_digits_pool, (b, k), device=dev, generator=generator)
        imgs = self.digits[idx].reshape(b * k, 784)  # (B*K, 784)

        # Initial positions in [0, 36] and velocities in [2.0, 5.0] px/frame
        pos_y = torch.rand((b, k), device=dev, generator=generator) * max_pos
        pos_x = torch.rand((b, k), device=dev, generator=generator) * max_pos
        angles = torch.rand((b, k), device=dev, generator=generator) * (2.0 * math.pi)
        speeds = 2.0 + torch.rand((b, k), device=dev, generator=generator) * 3.0
        vel_y = torch.sin(angles) * speeds
        vel_x = torch.cos(angles) * speeds

        ys = torch.empty((t, b, k), device=dev, dtype=torch.long)
        xs = torch.empty((t, b, k), device=dev, dtype=torch.long)

        for step in range(t):
            ys[step] = torch.round(pos_y).clamp(0, 36).long()
            xs[step] = torch.round(pos_x).clamp(0, 36).long()
            pos_y = pos_y + vel_y
            pos_x = pos_x + vel_x

            # Elastic wall bounces
            hit_lo_y = pos_y < 0.0
            pos_y = torch.where(hit_lo_y, -pos_y, pos_y)
            vel_y = torch.where(hit_lo_y, -vel_y, vel_y)
            hit_hi_y = pos_y > max_pos
            pos_y = torch.where(hit_hi_y, 2.0 * max_pos - pos_y, pos_y)
            vel_y = torch.where(hit_hi_y, -vel_y, vel_y)

            hit_lo_x = pos_x < 0.0
            pos_x = torch.where(hit_lo_x, -pos_x, pos_x)
            vel_x = torch.where(hit_lo_x, -vel_x, vel_x)
            hit_hi_x = pos_x > max_pos
            pos_x = torch.where(hit_hi_x, 2.0 * max_pos - pos_x, pos_x)
            vel_x = torch.where(hit_hi_x, -vel_x, vel_x)

        # Vectorized scatter_add onto (B*T, 64*64)
        canvas = torch.zeros((b * t, 4096), device=dev, dtype=torch.float32)
        # Reorder ys, xs to (B, T, K)
        ys_btk = ys.permute(1, 0, 2).reshape(b * t, k)
        xs_btk = xs.permute(1, 0, 2).reshape(b * t, k)

        # Broadcast imgs (B, K, 784) -> (B, T, K, 784)
        imgs_bk = imgs.reshape(b, k, 784)
        for d in range(k):
            base = (ys_btk[:, d] * 64 + xs_btk[:, d]).unsqueeze(1)  # (B*T, 1)
            flat_idx = base + self.patch_offsets  # (B*T, 784)
            src = imgs_bk[:, d, :].unsqueeze(1).expand(b, t, 784).reshape(b * t, 784)
            canvas.scatter_add_(1, flat_idx, src)

        return canvas.clamp_(0.0, 1.0).reshape(b, t, 1, 64, 64)


# ---------------------------------------------------------------------------
# Standard Moving MNIST Metrics (MSE/frame sum, PSNR dB, 11x11 Gaussian SSIM)
# ---------------------------------------------------------------------------

def _gaussian_window(window_size: int = 11, sigma: float = 1.5, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    w2d = torch.outer(g, g)
    return w2d.view(1, 1, window_size, window_size)


@torch.no_grad()
def compute_video_metrics(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    """Compute standard Moving MNIST metrics over (N, T, 1, 64, 64) in [0, 1]."""
    p = pred.float().clamp(0.0, 1.0)
    y = target.float().clamp(0.0, 1.0)
    n, t, c, h, w = p.shape

    # Standard Moving MNIST metric: per-frame sum of squared error over 64x64 pixels
    sq_err = (p - y).pow(2)
    mse_per_frame = float(sq_err.sum(dim=(-1, -2, -3)).mean().item())
    mse_per_pixel = float(sq_err.mean().item())
    psnr_db = float(-10.0 * math.log10(max(mse_per_pixel, 1e-7)))

    # Standard 11x11 Gaussian SSIM (Wang et al. 2004, C1=0.01^2, C2=0.03^2)
    win = _gaussian_window(11, 1.5, device=p.device)
    pf = p.reshape(n * t, c, h, w)
    yf = y.reshape(n * t, c, h, w)
    mu_p = F.conv2d(pf, win, padding=5, groups=c)
    mu_y = F.conv2d(yf, win, padding=5, groups=c)
    mu_p2 = mu_p * mu_p
    mu_y2 = mu_y * mu_y
    mu_py = mu_p * mu_y
    sig_p2 = (F.conv2d(pf * pf, win, padding=5, groups=c) - mu_p2).clamp_min(0.0)
    sig_y2 = (F.conv2d(yf * yf, win, padding=5, groups=c) - mu_y2).clamp_min(0.0)
    sig_py = F.conv2d(pf * yf, win, padding=5, groups=c) - mu_py
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2.0 * mu_py + c1) * (2.0 * sig_py + c2)) / (
        (mu_p2 + mu_y2 + c1) * (sig_p2 + sig_y2 + c2) + 1e-12
    )
    ssim_val = float(ssim_map.mean().item())

    return {
        "mse_frame": round(mse_per_frame, 3),
        "psnr_db": round(psnr_db, 3),
        "ssim": round(ssim_val, 4),
    }


# ---------------------------------------------------------------------------
# Shared Conv Stem & Decoder (16x16 = 256 tokens, zero checkerboard artifacts)
# ---------------------------------------------------------------------------

class SharedFrameEncoder(nn.Module):
    """64x64x1 -> 16x16xD (256 spatial tokens)."""

    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, out_dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(16, out_dim),
            nn.SiLU(),
            nn.Conv2d(out_dim, out_dim, kernel_size=1),
        )

    def forward(self, frame: torch.Tensor) -> torch.Tensor:
        # frame: (B, 1, 64, 64) -> (B, 256, D)
        x = self.net(frame)
        b, d, gh, gw = x.shape
        return x.reshape(b, d, gh * gw).transpose(1, 2).contiguous()


class SharedFrameDecoder(nn.Module):
    """16x16xD -> 64x64x1 logits."""

    def __init__(self, in_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(in_dim, 64, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
        )

    def forward(self, tokens: torch.Tensor, gh: int = 16, gw: int = 16) -> torch.Tensor:
        # tokens: (B, gh*gw, D) -> (B, 1, 64, 64) logits
        b, _, d = tokens.shape
        x = tokens.transpose(1, 2).reshape(b, d, gh, gw).contiguous()
        return self.net(x)


# ---------------------------------------------------------------------------
# Model 1 & 2: Streaming Causal Omni-HWA v2.1 (Complex & Real-Only Ablation)
# ---------------------------------------------------------------------------

class OmniHWAMovingMNIST(nn.Module):
    """Streaming causal 2D complex wave model carrying persistent (u, v) frame-to-frame."""

    def __init__(self, cfg: OmniHWAConfig, compile_mode: Optional[str] = "default"):
        super().__init__()
        self.cfg = cfg
        c = cfg.channels
        self.encoder = SharedFrameEncoder(out_dim=2 * c)
        # Learned phase-preserving carry gate fusing previous wave state & incoming sensory frame
        self.carry_gate = nn.Linear(4 * c, c)
        nn.init.normal_(self.carry_gate.weight, std=0.02)
        nn.init.constant_(self.carry_gate.bias, 0.5)
        self.core = OmniHWACore(cfg)
        if compile_mode is not None:
            self.core.compile_cell(mode=compile_mode)
        self.decoder = SharedFrameDecoder(in_dim=2 * c)

    def forward_step(
        self,
        frame: torch.Tensor,
        prev_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        num_ticks: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Predict next-frame logits and updated persistent complex state (u, v)."""
        x = self.encoder(frame)  # (B, 256, 2C)
        u_in, v_in = x.chunk(2, dim=-1)

        if prev_state is not None:
            pu, pv = prev_state
            g = torch.sigmoid(self.carry_gate(torch.cat([pu, pv, u_in, v_in], dim=-1)))
            # Feed fused drive into clamped input so Phantom BPTT backprops cleanly across frames!
            u_drive = g * pu + (1.0 - g) * u_in
            v_drive = g * pv + (1.0 - g) * v_in
            init_state = (pu, pv)
        else:
            u_drive, v_drive = u_in, v_in
            init_state = (u_in, v_in)

        out = self.core(
            u_drive,
            v_drive,
            geometry="2d",
            grid_hw=(16, 16),
            num_ticks=num_ticks,
            init_state=init_state,
        )
        u_out, v_out = out["u"], out["v"]
        logits = self.decoder(torch.cat([u_out, v_out], dim=-1), 16, 16)
        return logits, (u_out, v_out)

    @staticmethod
    def detach_state(state: Optional[Tuple[torch.Tensor, torch.Tensor]]):
        if state is None:
            return None
        return (state[0].detach(), state[1].detach())

    @staticmethod
    def state_to_phase_amp(state: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract dominant 16x16 oscillator phase angle & mean amplitude for visualization."""
        u, v = state[0].float(), state[1].float()  # (B, 256, C)
        amp = torch.sqrt(u * u + v * v + 1e-8)
        mean_amp = amp.mean(dim=-1).reshape(-1, 16, 16)
        # Circular amplitude-weighted mean phase across channels
        phase = torch.atan2(v.mean(dim=-1), u.mean(dim=-1)).reshape(-1, 16, 16)
        return phase, mean_amp


# ---------------------------------------------------------------------------
# Model 3: Parameter-Matched Spatiotemporal Flash-SDPA Transformer Baseline
# ---------------------------------------------------------------------------

class SpatioTemporalTransformerMovingMNIST(nn.Module):
    """Causal streaming Flash-SDPA Transformer with persistent latent frame carry.

    At every frame t, fuses current encoded frame x_t with persistent latent state h_{t-1}
    via a learned gate, then applies Flash-SDPA across the concatenated 512-token
    [current_frame, prev_latent_state] sequence so self-attention computes exact cross-frame
    motion and carries trajectory momentum across multi-frame blackouts.
    """

    def __init__(
        self,
        dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 2.2,
        compile_mode: Optional[str] = "default",
    ):
        super().__init__()
        self.dim = dim
        self.encoder = SharedFrameEncoder(out_dim=dim)
        self.carry_gate = nn.Linear(2 * dim, dim)
        nn.init.normal_(self.carry_gate.weight, std=0.02)
        nn.init.constant_(self.carry_gate.bias, 0.5)
        self.pos_embed = nn.Parameter(torch.randn(1, 256, dim) * 0.02)
        self.time_embed = nn.Parameter(torch.randn(2, 1, 1, dim) * 0.02)
        self.blocks = nn.ModuleList(
            [ModernTransformerBlock(dim, num_heads=num_heads, mlp_ratio=mlp_ratio, use_rope=False) for _ in range(num_layers)]
        )
        self.norm = RMSNorm(dim)
        self.decoder = SharedFrameDecoder(in_dim=dim)
        self._compiled_blocks = None
        if compile_mode is not None:
            self._compiled_blocks = torch.compile(self._run_blocks, mode=compile_mode)

    def _run_blocks(self, seq: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            seq = blk(seq)
        return self.norm(seq[:, :256])

    def forward_step(
        self,
        frame: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
        num_ticks: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.encoder(frame)  # (B, 256, D)
        if prev_state is not None:
            g = torch.sigmoid(self.carry_gate(torch.cat([prev_state, x], dim=-1)))
            cur = g * prev_state + (1.0 - g) * x
            prev_tok = prev_state
        else:
            cur = x
            prev_tok = x

        seq = torch.cat(
            [cur + self.pos_embed + self.time_embed[0], prev_tok + self.pos_embed + self.time_embed[1]],
            dim=1,
        )  # (B, 512, D)
        if self._compiled_blocks is not None:
            h_next = self._compiled_blocks(seq)
        else:
            h_next = self._run_blocks(seq)
        logits = self.decoder(h_next, 16, 16)
        return logits, h_next

    @staticmethod
    def detach_state(state: Optional[torch.Tensor]):
        return None if state is None else state.detach()


# ---------------------------------------------------------------------------
# Unified Training & Evaluation Harness
# ---------------------------------------------------------------------------

def rollout_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BCEWithLogits (sharp digits) + 2*MSE (canonical metric) + 0.5*L1 (crisp strokes)."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    mse = F.mse_loss(probs, target)
    l1 = F.l1_loss(probs, target)
    return bce + 2.0 * mse + 0.5 * l1


def train_model(
    name: str,
    model: nn.Module,
    train_gen: MovingMNISTGenerator,
    device: torch.device,
    steps: int = 800,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 100)

    model.to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    warmup = min(50, max(10, steps // 15))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    torch.cuda.reset_peak_memory_stats(device)
    loss_history: List[Dict[str, float]] = []
    step_times_ms: List[float] = []

    t_start = time.perf_counter()
    for step in range(1, steps + 1):
        # Scheduled sampling on future frames (t=10..18):
        # 0..15% steps: tf=0.8 -> anneal linearly to 0.0 by 55% steps -> 0.0 pure AR thereafter
        frac = step / float(steps)
        if frac < 0.15:
            tf_prob = 0.8
        elif frac < 0.55:
            tf_prob = 0.8 * (1.0 - (frac - 0.15) / 0.40)
        else:
            tf_prob = 0.0

        seq = train_gen.sample_batch(batch_size, num_frames=20, num_digits=2, generator=gen)  # (B, 20, 1, 64, 64)

        torch.cuda.synchronize(device)
        ts0 = time.perf_counter()

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            state = None
            total_loss = torch.zeros((), device=device, dtype=torch.float32)
            total_weight = 0.0
            prev_pred = None

            for t in range(19):
                # Truncated BPTT boundary halfway through conditioning to keep graph lean
                if t == 5 and state is not None:
                    state = model.detach_state(state)

                if t < 10:
                    inp = seq[:, t]
                else:
                    if tf_prob > 0.0 and torch.rand((), device=device, generator=gen).item() < tf_prob:
                        inp = seq[:, t]
                    else:
                        inp = prev_pred

                logits, state = model.forward_step(inp, state)
                prev_pred = torch.sigmoid(logits)

                # Supervise all transitions, with 2.0x weight on the 10 rollout target frames
                w = 2.0 if t >= 9 else 0.5
                total_loss = total_loss + w * rollout_loss(logits, seq[:, t + 1])
                total_weight += w

            loss = total_loss / total_weight

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - ts0) * 1000.0
        # Skip initial compile warmup steps from steady-state step timing
        if step > 5:
            step_times_ms.append(dt_ms)

        if step == 1 or step % 50 == 0 or step == steps:
            lval = float(loss.item())
            loss_history.append({"step": step, "loss": round(lval, 4), "tf_prob": round(tf_prob, 3)})
        if step % 100 == 0 or step == steps:
            med_ms = float(np.median(step_times_ms[-50:])) if step_times_ms else dt_ms
            print(
                f"[{name}] step {step:4d}/{steps} loss={loss.item():.4f} tf={tf_prob:.2f} step_ms={med_ms:.1f}",
                flush=True,
            )

    torch.cuda.synchronize(device)
    train_seconds = time.perf_counter() - t_start
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    median_step_ms = float(np.median(step_times_ms)) if step_times_ms else 0.0

    return {
        "name": name,
        "params": count_parameters(model),
        "train_seconds": round(train_seconds, 2),
        "train_step_ms": round(median_step_ms, 2),
        "peak_train_vram_mb": round(peak_vram_mb, 2),
        "loss_history": loss_history,
    }


@torch.no_grad()
def run_eval_rollout(
    model: nn.Module,
    seqs: torch.Tensor,
    context_len: int,
    device: torch.device,
    batch_size: int = 32,
    blackout_range: Optional[Tuple[int, int]] = None,
    capture_viz_n: int = 0,
    is_hwa: bool = False,
) -> Tuple[torch.Tensor, float, Optional[np.ndarray], Optional[np.ndarray]]:
    """Run autoregressive streaming rollout on (N, T, 1, 64, 64) tensor.

    If `blackout_range=(start, end)` is given (inclusive-exclusive, e.g. (5, 10) for 1-based frames 6..10),
    those input frames are zeroed to 0.0 while the model relies on its persistent recurrent state.
    Returns:
      preds: (N, T, 1, 64, 64) float32 on CPU (frames 0..context_len-1 store model's 1-step preds or inputs;
             specifically preds[:, t] for t >= 1 is the prediction produced at step t-1; preds[:, 0] = input[:, 0])
      ms_per_seq: average inference ms per sequence
      viz_phase: (capture_viz_n, T, 16, 16) float32 or None
      viz_amp: (capture_viz_n, T, 16, 16) float32 or None
    """
    model.eval()
    n, t_total, c, h, w = seqs.shape
    preds_all = torch.empty((n, t_total, c, h, w), dtype=torch.float32)
    viz_phase = np.zeros((capture_viz_n, t_total, 16, 16), dtype=np.float32) if (capture_viz_n > 0 and is_hwa) else None
    viz_amp = np.zeros((capture_viz_n, t_total, 16, 16), dtype=np.float32) if (capture_viz_n > 0 and is_hwa) else None

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        batch = seqs[start:end].to(device=device, dtype=torch.float32)
        b = batch.shape[0]
        preds_b = torch.empty_like(batch)
        preds_b[:, 0] = batch[:, 0]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            state = None
            prev_pred = None
            for t in range(t_total - 1):
                if t < context_len:
                    if blackout_range is not None and blackout_range[0] <= t < blackout_range[1]:
                        inp = torch.zeros_like(batch[:, t])
                    else:
                        inp = batch[:, t]
                else:
                    inp = prev_pred

                logits, state = model.forward_step(inp, state)
                prev_pred = torch.sigmoid(logits)
                preds_b[:, t + 1] = prev_pred.float()

                if viz_phase is not None and start < capture_viz_n:
                    k_take = min(capture_viz_n - start, b)
                    ph, am = model.state_to_phase_amp(state)
                    viz_phase[start : start + k_take, t + 1] = ph[:k_take].cpu().numpy()
                    viz_amp[start : start + k_take, t + 1] = am[:k_take].cpu().numpy()

        preds_all[start:end] = preds_b.cpu()

    torch.cuda.synchronize(device)
    ms_per_seq = (time.perf_counter() - t0) * 1000.0 / float(n)
    return preds_all, ms_per_seq, viz_phase, viz_amp


def evaluate_all_benchmarks(
    name: str,
    model: nn.Module,
    official_512: torch.Tensor,
    ood_2x_256: torch.Tensor,
    ood_3digit_256: torch.Tensor,
    device: torch.device,
    is_hwa: bool,
    eval_batch_size: int = 32,
) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    """Run all 4 strict evaluations and return metrics dict + visualization arrays."""
    # Eval 1: Canonical Official Moving MNIST (512 seqs, 10 -> 10)
    pred_off, ms_off, ph_clean, amp_clean = run_eval_rollout(
        model, official_512, context_len=10, device=device, batch_size=eval_batch_size,
        capture_viz_n=4, is_hwa=is_hwa,
    )
    m_off = compute_video_metrics(pred_off[:, 10:20].to(device), official_512[:, 10:20].to(device))
    m_off_t1 = compute_video_metrics(pred_off[:, 10:11].to(device), official_512[:, 10:11].to(device))
    m_off_t10 = compute_video_metrics(pred_off[:, 19:20].to(device), official_512[:, 19:20].to(device))
    m_off["mse_t1"] = m_off_t1["mse_frame"]
    m_off["mse_t10"] = m_off_t10["mse_frame"]
    m_off["ms_per_seq"] = round(ms_off, 2)

    # Eval 2: OOD 2x Horizon (256 seqs, 10 -> 20 future frames, held-out MNIST test digits)
    pred_2x, ms_2x, _, _ = run_eval_rollout(
        model, ood_2x_256, context_len=10, device=device, batch_size=eval_batch_size,
    )
    m_2x_all = compute_video_metrics(pred_2x[:, 10:30].to(device), ood_2x_256[:, 10:30].to(device))
    m_2x_first10 = compute_video_metrics(pred_2x[:, 10:20].to(device), ood_2x_256[:, 10:20].to(device))
    m_2x_extra10 = compute_video_metrics(pred_2x[:, 20:30].to(device), ood_2x_256[:, 20:30].to(device))
    m_2x = {
        **m_2x_all,
        "first10_mse_frame": m_2x_first10["mse_frame"],
        "extra10_mse_frame": m_2x_extra10["mse_frame"],
        "extra10_psnr_db": m_2x_extra10["psnr_db"],
        "extra10_ssim": m_2x_extra10["ssim"],
        "ms_per_seq": round(ms_2x, 2),
    }

    # Eval 3: OOD 3-Digit Composition (256 seqs, 3 overlapping digits, held-out MNIST test digits)
    pred_3d, ms_3d, _, _ = run_eval_rollout(
        model, ood_3digit_256, context_len=10, device=device, batch_size=eval_batch_size,
    )
    m_3d = compute_video_metrics(pred_3d[:, 10:20].to(device), ood_3digit_256[:, 10:20].to(device))
    m_3d["ms_per_seq"] = round(ms_3d, 2)

    # Eval 4: 5-Frame Total Blackout on official mnist_test_seq (first 256 seqs)
    # 1-based frames 6..10 => 0-based indices 5..9 blanked to 0.0; measure recovery on 11..15 (0-based 10..14)
    official_256 = official_512[:256]
    pred_blk, ms_blk, ph_blk, amp_blk = run_eval_rollout(
        model, official_256, context_len=10, device=device, batch_size=eval_batch_size,
        blackout_range=(5, 10), capture_viz_n=2, is_hwa=is_hwa,
    )
    m_blk_rec = compute_video_metrics(pred_blk[:, 10:15].to(device), official_256[:, 10:15].to(device))
    m_blk_full = compute_video_metrics(pred_blk[:, 10:20].to(device), official_256[:, 10:20].to(device))
    m_blk_during = compute_video_metrics(pred_blk[:, 6:10].to(device), official_256[:, 6:10].to(device))
    m_blk = {
        **m_blk_rec,
        "post11_20_mse_frame": m_blk_full["mse_frame"],
        "post11_20_psnr_db": m_blk_full["psnr_db"],
        "post11_20_ssim": m_blk_full["ssim"],
        "during_blk_psnr_db": m_blk_during["psnr_db"],
        "during_blk_ssim": m_blk_during["ssim"],
        "ms_per_seq": round(ms_blk, 2),
    }

    print(
        f"[{name}] EVAL | Official10->10 MSE={m_off['mse_frame']:.2f} PSNR={m_off['psnr_db']:.2f}dB SSIM={m_off['ssim']:.4f} | "
        f"OOD2x MSE={m_2x['mse_frame']:.2f} (extra10={m_2x['extra10_mse_frame']:.2f}) | "
        f"OOD3D MSE={m_3d['mse_frame']:.2f} PSNR={m_3d['psnr_db']:.2f}dB | "
        f"Blackout11-15 MSE={m_blk['mse_frame']:.2f} PSNR={m_blk['psnr_db']:.2f}dB SSIM={m_blk['ssim']:.4f}",
        flush=True,
    )

    # Visualization slices: frames 0..9 = ground truth input (or blanked for blackout), 10..19 = rollout prediction
    clean_vis = official_512[:4].numpy().copy()
    clean_vis[:, 10:20] = pred_off[:4, 10:20].numpy()
    blk_vis = official_256[:2].numpy().copy()
    blk_vis[:, 5:10] = 0.0
    blk_vis[:, 10:20] = pred_blk[:2, 10:20].numpy()

    viz = {
        "clean_pred": clean_vis[:, :, 0],  # (4, 20, 64, 64)
        "blackout_pred": blk_vis[:, :, 0],  # (2, 20, 64, 64)
    }
    if ph_clean is not None:
        viz["clean_phase"] = ph_clean
        viz["clean_amp"] = amp_clean
    if ph_blk is not None:
        viz["blackout_phase"] = ph_blk
        viz["blackout_amp"] = amp_blk

    return {
        "official_10to10": m_off,
        "ood_2x_horizon_10to20": m_2x,
        "ood_3digit_10to10": m_3d,
        "blackout_5frame_rec11_15": m_blk,
    }, viz


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data/moving_mnist")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--out", type=str, default="results/real_bench2_moving_mnist.json")
    parser.add_argument("--viz-out", type=str, default="results/real_moving_mnist_rollout.npz")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    data_dir = Path(args.data_dir)
    official_path = data_dir / "mnist_test_seq.npy"
    assert official_path.exists(), f"Missing official Moving MNIST file: {official_path}"

    print(f"Running Real Benchmark 2 (Official Moving MNIST 64x64) on {torch.cuda.get_device_name(0)}", flush=True)

    # Load STRICT train-only MNIST (60,000 digits) and held-out test MNIST (10,000 digits)
    mnist_train = torchvision.datasets.MNIST(str(data_dir), train=True, download=False)
    mnist_test = torchvision.datasets.MNIST(str(data_dir), train=False, download=False)
    train_gen = MovingMNISTGenerator(mnist_train.data, device=device)
    test_gen = MovingMNISTGenerator(mnist_test.data, device=device)

    # Load first 512 official Toronto Moving MNIST test sequences: raw shape (20, 10000, 64, 64)
    raw_mm = np.load(str(official_path), mmap_mode="r")
    assert raw_mm.shape[0] == 20 and raw_mm.shape[2] == 64 and raw_mm.shape[3] == 64, f"Unexpected shape {raw_mm.shape}"
    official_512 = torch.from_numpy(
        np.transpose(np.array(raw_mm[:, :512, :, :], dtype=np.float32), (1, 0, 2, 3)) / 255.0
    ).unsqueeze(2)  # (512, 20, 1, 64, 64)

    # Synthesize deterministic held-out OOD eval sets strictly from official MNIST TEST split
    g_ood2x = torch.Generator(device=device).manual_seed(1001)
    ood_2x_256 = test_gen.sample_batch(256, num_frames=30, num_digits=2, generator=g_ood2x).cpu()
    g_ood3d = torch.Generator(device=device).manual_seed(1002)
    ood_3digit_256 = test_gen.sample_batch(256, num_frames=20, num_digits=3, generator=g_ood3d).cpu()

    print(
        f"Data ready | Train pool: {len(mnist_train.data)} MNIST train digits | "
        f"Eval1 official: {tuple(official_512.shape)} | Eval2 OOD-2x: {tuple(ood_2x_256.shape)} | "
        f"Eval3 OOD-3digit: {tuple(ood_3digit_256.shape)}",
        flush=True,
    )

    compile_mode = None if args.no_compile else "default"

    cfg_omni = OmniHWAConfig(
        channels=128,
        num_slots=16,
        num_ticks=8,
        grad_ticks=4,
        mlp_ratio=2.0,
        use_complex_phase=True,
        use_hopfield_pool=True,
        use_adaptive_halt=False,
    )
    cfg_real = OmniHWAConfig(
        channels=128,
        num_slots=16,
        num_ticks=8,
        grad_ticks=4,
        mlp_ratio=2.0,
        use_complex_phase=False,
        use_hopfield_pool=True,
        use_adaptive_halt=False,
    )

    # Verify strict parameter parity BEFORE training
    m_omni = OmniHWAMovingMNIST(cfg_omni, compile_mode=compile_mode)
    m_real = OmniHWAMovingMNIST(cfg_real, compile_mode=compile_mode)
    m_trans = SpatioTemporalTransformerMovingMNIST(
        dim=256, num_layers=2, num_heads=8, mlp_ratio=2.2, compile_mode=compile_mode
    )

    p_omni = count_parameters(m_omni)
    p_real = count_parameters(m_real)
    p_trans = count_parameters(m_trans)
    print(
        f"Param parity check | Omni-HWA v2.1: {p_omni:,} | Real-Only HWA: {p_real:,} | Transformer: {p_trans:,}",
        flush=True,
    )
    assert p_omni == p_real, f"Omni-HWA ({p_omni}) != Real-Only ({p_real})"
    assert p_omni <= p_trans, f"Omni-HWA ({p_omni}) > Transformer ({p_trans})!"

    runs_spec = [
        ("omni_hwa_v2_1", m_omni, True),
        ("real_only_hwa", m_real, False),
        ("spatiotemporal_transformer", m_trans, False),
    ]

    results: Dict[str, object] = {
        "benchmark": "real_bench2_moving_mnist",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "compiled": compile_mode is not None,
        "patch_grid": "16x16 (256 tokens, 4x4 conv stem/decoder)",
        "runs": {},
    }

    viz_bundle: Dict[str, np.ndarray] = {
        "clean_gt": official_512[:4, :, 0].numpy(),  # (4, 20, 64, 64)
        "blackout_gt": official_512[:2, :, 0].numpy(),  # (2, 20, 64, 64)
    }
    blk_in = official_512[:2, :, 0].numpy().copy()
    blk_in[:, 5:10] = 0.0
    viz_bundle["blackout_input"] = blk_in

    for run_name, model, is_hwa in runs_spec:
        train_info = train_model(
            run_name,
            model,
            train_gen=train_gen,
            device=device,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
        )
        eval_info, viz = evaluate_all_benchmarks(
            run_name,
            model,
            official_512=official_512,
            ood_2x_256=ood_2x_256,
            ood_3digit_256=ood_3digit_256,
            device=device,
            is_hwa=is_hwa,
            eval_batch_size=32,
        )
        train_info["eval"] = eval_info
        results["runs"][run_name] = train_info

        if run_name == "omni_hwa_v2_1":
            viz_bundle["clean_omni_pred"] = viz["clean_pred"]
            viz_bundle["blackout_omni_pred"] = viz["blackout_pred"]
            viz_bundle["clean_omni_phase"] = viz["clean_phase"]
            viz_bundle["clean_omni_amp"] = viz["clean_amp"]
            viz_bundle["blackout_omni_phase"] = viz["blackout_phase"]
            viz_bundle["blackout_omni_amp"] = viz["blackout_amp"]
        elif run_name == "real_only_hwa":
            viz_bundle["clean_real_only_pred"] = viz["clean_pred"]
            viz_bundle["blackout_real_only_pred"] = viz["blackout_pred"]
        elif run_name == "spatiotemporal_transformer":
            viz_bundle["clean_transformer_pred"] = viz["clean_pred"]
            viz_bundle["blackout_transformer_pred"] = viz["blackout_pred"]

        # Free VRAM before next model
        del model
        torch.cuda.empty_cache()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved metrics to {out_path}", flush=True)

    viz_path = Path(args.viz_out)
    viz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(viz_path), **viz_bundle)
    print(f"Saved rollouts & phase maps to {viz_path}", flush=True)


if __name__ == "__main__":
    main()

"""Real Benchmark 4: High-Resolution 128x128 (N=4,096 Tokens) Real UCF-101 Video Scaling
& Zero-Shot 64x64 -> 128x128 (2x Spatial / 4x Token) Generalization.

Runs two real-world experiments on official UCF-101 natural RGB video clips
(strict clip-level split: train/ vs val+test/) with matched compiled BF16 models
(Omni-HWA v2.1 <= 2D Flash-SDPA Transformer-6L, patch=2x2):

  Experiment A (Native 128x128, N=4,096 tokens/frame):
    - Real training ms/step, peak training VRAM (MB), and inference FPS (B=1 & B=4)
    - Held-out clean next-frame, 3-step AR rollout, and 3-frame blackout PSNR/SSIM
  Experiment B (Zero-Shot 64x64 N=1,024 -> 128x128 N=4,096):
    - Train strictly at 64x64, then evaluate ZERO-SHOT (0 grad steps) at 128x128!
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import av
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from omni_hwa.baselines import ModernTransformerBlock, RMSNorm, count_parameters, sincos_2d_pos_embed
from omni_hwa.model import OmniHWAConfig, OmniHWACore


# =============================================================================
# 1. Real UCF-101 PyAV Video Loader (128x128 cached + exact 64x64 area downsample)
# =============================================================================

def _decode_video_clips(
    video_path: str,
    num_frames: int = 12,
    stride: int = 2,
    size: int = 128,
    max_clips_per_video: int = 2,
) -> List[np.ndarray]:
    """Decode square center-cropped RGB clips (T, 3, size, size) uint8 using PyAV."""
    frames: List[np.ndarray] = []
    try:
        container = av.open(video_path)
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for idx, frame in enumerate(container.decode(video=0)):
            if idx % stride == 0:
                img = frame.to_image()  # PIL RGB
                w, h = img.size
                side = min(w, h)
                left = (w - side) // 2
                top = (h - side) // 2
                img = img.crop((left, top, left + side, top + side)).resize((size, size), Image.BICUBIC)
                frames.append(np.asarray(img, dtype=np.uint8).transpose(2, 0, 1))
            if len(frames) >= num_frames * max_clips_per_video + 4:
                break
        container.close()
    except Exception:
        return []

    clips = []
    if len(frames) >= num_frames:
        clips.append(np.stack(frames[:num_frames], axis=0))
        if max_clips_per_video >= 2 and len(frames) >= num_frames * 2:
            mid = len(frames) - num_frames
            clips.append(np.stack(frames[mid : mid + num_frames], axis=0))
    return clips


def load_ucf101_highres(data_dir: Path, num_frames: int = 12, size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load or build cached strict train/eval split of real UCF-101 RGB clips at 128x128."""
    cache_path = data_dir / f"cache_ucf101_{size}_f{num_frames}.pt"
    if cache_path.exists():
        blob = torch.load(cache_path, weights_only=True)
        return blob["train"], blob["eval"]

    root = data_dir / "UCF101_subset"
    train_vids = sorted(glob.glob(str(root / "train" / "*" / "*.avi")))
    eval_vids = sorted(
        glob.glob(str(root / "val" / "*" / "*.avi")) + glob.glob(str(root / "test" / "*" / "*.avi"))
    )
    print(f"Decoding UCF-101 at {size}x{size} via PyAV: {len(train_vids)} train vids, {len(eval_vids)} eval vids...", flush=True)

    train_clips, eval_clips = [], []
    for vp in train_vids:
        train_clips.extend(_decode_video_clips(vp, num_frames=num_frames, stride=2, size=size, max_clips_per_video=2))
    for vp in eval_vids:
        eval_clips.extend(_decode_video_clips(vp, num_frames=num_frames, stride=2, size=size, max_clips_per_video=1))

    train_t = torch.from_numpy(np.stack(train_clips, axis=0))  # (N_tr, T, 3, 128, 128) uint8
    eval_t = torch.from_numpy(np.stack(eval_clips, axis=0))    # (N_ev, T, 3, 128, 128) uint8
    torch.save({"train": train_t, "eval": eval_t}, cache_path)
    print(f"Cached {cache_path}: train={tuple(train_t.shape)}, eval={tuple(eval_t.shape)}", flush=True)
    return train_t, eval_t


def downsample_clips(clips_u8: torch.Tensor, size: int = 64) -> torch.Tensor:
    """Area-downsample (N, T, 3, H, W) uint8 clips cleanly to (N, T, 3, size, size) uint8."""
    n, t, c, h, w = clips_u8.shape
    x = clips_u8.reshape(n * t, c, h, w).float()
    y = F.interpolate(x, size=(size, size), mode="area").round().clamp(0, 255).to(torch.uint8)
    return y.reshape(n, t, c, size, size)


# =============================================================================
# 2. Parameter-Matched High-Res Video Models (patch=2 -> 64->1024, 128->4096)
# =============================================================================

class OmniHWAHighResVideo(nn.Module):
    """Omni-HWA v2.1 streaming video model operating natively at any 2D resolution (patch=2)."""

    def __init__(self, cfg: OmniHWAConfig, patch_size: int = 2, img_channels: int = 3):
        super().__init__()
        self.cfg = cfg
        self.patch_size = patch_size
        self.img_channels = img_channels
        c = cfg.channels
        self.patch_in = nn.Conv2d(2 * img_channels, 2 * c, kernel_size=patch_size, stride=patch_size)
        self.core = OmniHWACore(cfg)
        self.patch_out = nn.Linear(2 * c, patch_size * patch_size * img_channels)

    def forward_step(
        self,
        f_prev: torch.Tensor,
        f_curr: torch.Tensor,
        prev_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        num_ticks: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Dict[str, object]]:
        b, c_img, h, w = f_curr.shape
        x = self.patch_in(torch.cat([f_prev, f_curr], dim=1))  # (B, 2C, gh, gw)
        gh, gw = x.shape[2], x.shape[3]
        x = x.reshape(b, 2 * self.cfg.channels, gh * gw).transpose(1, 2)
        u_in, v_in = x.chunk(2, dim=-1)

        if prev_state is not None:
            init_state = (0.5 * prev_state[0] + 0.5 * u_in, 0.5 * prev_state[1] + 0.5 * v_in)
        else:
            init_state = (u_in, v_in)

        out = self.core(
            u_in,
            v_in,
            geometry="2d",
            grid_hw=(gh, gw),
            num_ticks=num_ticks,
            init_state=init_state,
        )
        u_out, v_out = out["u"], out["v"]
        raw = self.patch_out(torch.cat([u_out, v_out], dim=-1))
        p = self.patch_size
        pred = torch.sigmoid(
            raw.reshape(b, gh, gw, c_img, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, c_img, h, w)
        )
        return pred, (u_out, v_out), out


class TransformerHighResVideo(nn.Module):
    """Parameter-matched 6-layer 2D Flash-SDPA Transformer with resolution-agnostic 2D sin-cos pos emb."""

    def __init__(
        self,
        dim: int = 160,
        num_layers: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        patch_size: int = 2,
        img_channels: int = 3,
    ):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.img_channels = img_channels
        self.patch_in = nn.Conv2d(2 * img_channels, dim, kernel_size=patch_size, stride=patch_size)
        self.blocks = nn.ModuleList(
            [ModernTransformerBlock(dim, num_heads=num_heads, mlp_ratio=mlp_ratio, use_rope=False) for _ in range(num_layers)]
        )
        self.norm = RMSNorm(dim)
        self.patch_out = nn.Linear(dim, patch_size * patch_size * img_channels)

    def forward_step(self, f_prev: torch.Tensor, f_curr: torch.Tensor) -> torch.Tensor:
        b, c_img, h, w = f_curr.shape
        tok = self.patch_in(torch.cat([f_prev, f_curr], dim=1))  # (B, D, gh, gw)
        gh, gw = tok.shape[2], tok.shape[3]
        tok = tok.reshape(b, self.dim, gh * gw).transpose(1, 2)
        pos = sincos_2d_pos_embed(gh, gw, self.dim, tok.device, tok.dtype).unsqueeze(0)
        x = tok + pos
        for blk in self.blocks:
            x = blk(x)
        raw = self.patch_out(self.norm(x))
        p = self.patch_size
        return torch.sigmoid(
            raw.reshape(b, gh, gw, c_img, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, c_img, h, w)
        )

    def forward(self, f_prev: torch.Tensor, f_curr: torch.Tensor) -> torch.Tensor:
        return self.forward_step(f_prev, f_curr)


# =============================================================================
# 3. Metrics: PSNR & Windowed SSIM (exact standard 7x7 Gaussian/Avg window)
# =============================================================================

def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(pred.float(), target.float()).clamp_min(1e-7)
    return float(-10.0 * torch.log10(mse).item())


def compute_ssim(pred: torch.Tensor, target: torch.Tensor, win: int = 7) -> float:
    x = pred.float()
    y = target.float()
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    pad = win // 2
    mu_x = F.avg_pool2d(x, win, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, win, stride=1, padding=pad)
    sig_x = F.avg_pool2d(x * x, win, stride=1, padding=pad) - mu_x * mu_x
    sig_y = F.avg_pool2d(y * y, win, stride=1, padding=pad) - mu_y * mu_y
    sig_xy = F.avg_pool2d(x * y, win, stride=1, padding=pad) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x.clamp_min(0) + sig_y.clamp_min(0) + c2)
    return float((num / den.clamp_min(1e-7)).mean().item())


# =============================================================================
# 4. Training, Real Throughput/VRAM Profiling & Evaluation
# =============================================================================

def train_video_model(
    name: str,
    model: nn.Module,
    is_hwa: bool,
    train_clips_u8: torch.Tensor,
    device: torch.device,
    steps: int = 450,
    batch_size: int = 4,
    lr: float = 1.2e-3,
    seed: int = 42,
    unroll: int = 3,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = model.to(device)
    n_params = count_parameters(model)

    if device.type == "cuda":
        if is_hwa:
            model.core.compile_cell(mode="default")
            model_run = model
        else:
            model_run = torch.compile(model, mode="default")
    else:
        model_run = model

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    warmup = min(40, steps // 10)

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / max(warmup, 1)
        prog = float(s - warmup) / max(steps - warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    n_clips, n_frames = train_clips_u8.shape[0], train_clips_u8.shape[1]
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    step_times_ms: List[float] = []
    loss_hist = []
    t_start = time.perf_counter()
    model.train()

    for step in range(1, steps + 1):
        idx = rng.integers(0, n_clips, size=batch_size)
        vids = train_clips_u8[idx].to(device, non_blocking=True).float() / 255.0
        # Random horizontal flip for real video generalization
        if rng.random() < 0.5:
            vids = torch.flip(vids, dims=[-1])
        t0 = int(rng.integers(0, n_frames - (unroll + 2)))
        do_blackout = rng.random() < 0.35

        if device.type == "cuda" and step > 10:
            torch.cuda.synchronize()
        ts0 = time.perf_counter()

        opt.zero_grad(set_to_none=True)
        fp, fc = vids[:, t0], vids[:, t0 + 1]
        state = None
        total_loss = torch.tensor(0.0, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            for k in range(unroll):
                cur = fc
                if do_blackout and k >= 1:
                    cur = torch.zeros_like(cur)
                if is_hwa:
                    pred, state, _ = model_run.forward_step(fp, cur, prev_state=state)
                else:
                    pred = model_run(fp, cur)
                target = vids[:, t0 + 2 + k]
                step_loss = F.mse_loss(pred, target) + 0.2 * F.l1_loss(pred, target)
                total_loss = total_loss + step_loss / unroll
                fp = cur
                fc = pred if (step > steps // 3) else target

        total_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if device.type == "cuda" and step > 10:
            torch.cuda.synchronize()
            step_times_ms.append((time.perf_counter() - ts0) * 1000.0)

        if step == 1 or step % 50 == 0:
            loss_hist.append({"step": step, "loss": round(float(total_loss.item()), 5)})
        if step % 150 == 0 or step == steps:
            med_ms = float(np.median(step_times_ms[-50:])) if step_times_ms else 0.0
            print(f"[{name}] step {step}/{steps} loss={total_loss.item():.5f} med_step={med_ms:.1f}ms", flush=True)

    train_s = time.perf_counter() - t_start
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    med_step_ms = float(np.median(step_times_ms)) if step_times_ms else 0.0

    return {
        "name": name,
        "params": n_params,
        "train_seconds": round(train_s, 2),
        "median_train_step_ms": round(med_step_ms, 2),
        "peak_train_vram_mb": round(peak_vram_mb, 2),
        "loss_history": loss_hist,
        "_model_run": model_run,
    }


@torch.no_grad()
def measure_inference_fps(
    model_run: nn.Module,
    is_hwa: bool,
    size: int,
    device: torch.device,
    batch_sizes: Tuple[int, ...] = (1, 4),
    warmup: int = 6,
    iters: int = 24,
) -> Dict[str, float]:
    """Measure real compiled BF16 inference FPS (frames/sec) at resolution `size x size`."""
    model_run.eval()
    out = {}
    for bs in batch_sizes:
        fp = torch.rand(bs, 3, size, size, device=device)
        fc = torch.rand(bs, 3, size, size, device=device)
        st = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            for _ in range(warmup):
                if is_hwa:
                    _, st, _ = model_run.forward_step(fp, fc, prev_state=st)
                else:
                    _ = model_run(fp, fc)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                if is_hwa:
                    _, st, _ = model_run.forward_step(fp, fc, prev_state=st)
                else:
                    _ = model_run(fp, fc)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        fps = (iters * bs) / max(dt, 1e-6)
        ms_per_frame = (dt * 1000.0) / (iters * bs)
        out[f"fps_b{bs}"] = round(fps, 2)
        out[f"ms_per_frame_b{bs}"] = round(ms_per_frame, 2)
    return out


@torch.no_grad()
def evaluate_video_model(
    model: nn.Module,
    is_hwa: bool,
    eval_clips_u8: torch.Tensor,
    device: torch.device,
    batch_size: int = 4,
    capture_samples: int = 0,
) -> Tuple[Dict[str, float], Optional[Dict[str, np.ndarray]]]:
    """Evaluate strictly held-out UCF-101 clips: clean 1-step, 3-step AR rollout, and 3-frame blackout."""
    model.eval()
    n_clips = eval_clips_u8.shape[0]

    clean_psnr, clean_ssim = [], []
    roll3_psnr, roll3_ssim = [], []
    blk_psnr, blk_ssim = [], []
    blk_end_psnr = []

    saved_gt, saved_blk_in, saved_blk_pred, saved_blk_phase, saved_clean_pred = [], [], [], [], []

    for i in range(0, n_clips, batch_size):
        vids = eval_clips_u8[i : i + batch_size].to(device).float() / 255.0  # (B, 12, 3, H, W)
        b, T, _, h, w = vids.shape

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            # 1. Clean next-frame (teacher-forced across t=2..8) + warm recurrent state
            st = None
            for t in range(2, 9):
                fp, fc = vids[:, t - 2], vids[:, t - 1]
                if is_hwa:
                    pred, st, _ = model.forward_step(fp, fc, prev_state=st)
                else:
                    pred = model.forward_step(fp, fc)
                if t >= 4:
                    clean_psnr.append(compute_psnr(pred, vids[:, t]))
                    clean_ssim.append(compute_ssim(pred, vids[:, t]))
                if capture_samples > 0 and i == 0 and t == 5:
                    saved_clean_pred.append(pred[:capture_samples].float().cpu().numpy())

            # 2. Clean 3-step autoregressive rollout (warm up frames 0..4, then AR predict 5, 6, 7)
            st = None
            fp, fc = vids[:, 0], vids[:, 1]
            for t in range(2, 5):
                if is_hwa:
                    _, st, _ = model.forward_step(vids[:, t - 2], vids[:, t - 1], prev_state=st)
            fp, fc = vids[:, 3], vids[:, 4]
            for k in range(3):
                if is_hwa:
                    pred, st, _ = model.forward_step(fp, fc, prev_state=st)
                else:
                    pred = model.forward_step(fp, fc)
                tgt = vids[:, 5 + k]
                roll3_psnr.append(compute_psnr(pred, tgt))
                roll3_ssim.append(compute_ssim(pred, tgt))
                fp, fc = fc, pred

            # 3. 3-Frame Total Blackout (warm up t=2,3,4; then zero inputs at t=5,6,7; recover t=8,9)
            st = None
            clip_gt, clip_in, clip_pr, clip_ph = [], [], [], []
            fp, fc = vids[:, 0], vids[:, 1]
            for t in range(2, 10):
                if t <= 4:
                    in_p, in_c = vids[:, t - 2], vids[:, t - 1]
                elif t == 5:
                    in_p, in_c = vids[:, 3], torch.zeros_like(vids[:, 4])
                elif t in (6, 7):
                    in_p, in_c = torch.zeros_like(vids[:, 4]), torch.zeros_like(vids[:, 4])
                elif t == 8:
                    in_p, in_c = torch.zeros_like(vids[:, 4]), vids[:, 7]
                else:
                    in_p, in_c = vids[:, 7], vids[:, 8]

                if is_hwa:
                    pred, st, out_d = model.forward_step(in_p, in_c, prev_state=st)
                else:
                    pred = model.forward_step(in_p, in_c)

                tgt = vids[:, t]
                if t in (5, 6, 7):
                    blk_psnr.append(compute_psnr(pred, tgt))
                    blk_ssim.append(compute_ssim(pred, tgt))
                if t == 7:
                    blk_end_psnr.append(compute_psnr(pred, tgt))

                if capture_samples > 0 and i == 0:
                    k_cap = min(capture_samples, b)
                    clip_gt.append(tgt[:k_cap].float().cpu().numpy())
                    clip_in.append(in_c[:k_cap].float().cpu().numpy())
                    clip_pr.append(pred[:k_cap].float().cpu().numpy())
                    if is_hwa:
                        gh, gw = h // 2, w // 2
                        u0 = out_d["u"][:k_cap].float().cpu().numpy()
                        v0 = out_d["v"][:k_cap].float().cpu().numpy()
                        ph = np.arctan2(v0.mean(axis=-1), u0.mean(axis=-1)).reshape(k_cap, gh, gw)
                        clip_ph.append(ph.astype(np.float32))

            if capture_samples > 0 and i == 0:
                saved_gt = np.stack(clip_gt, axis=1)      # (K, 8, 3, H, W)
                saved_blk_in = np.stack(clip_in, axis=1)
                saved_blk_pred = np.stack(clip_pr, axis=1)
                if clip_ph:
                    saved_blk_phase = np.stack(clip_ph, axis=1)

    metrics = {
        "clean_next_psnr": round(float(np.mean(clean_psnr)), 2),
        "clean_next_ssim": round(float(np.mean(clean_ssim)), 4),
        "rollout3_psnr": round(float(np.mean(roll3_psnr)), 2),
        "rollout3_ssim": round(float(np.mean(roll3_ssim)), 4),
        "blackout3_psnr": round(float(np.mean(blk_psnr)), 2),
        "blackout3_ssim": round(float(np.mean(blk_ssim)), 4),
        "blackout3_end_psnr": round(float(np.mean(blk_end_psnr)), 2),
    }
    samples = None
    if capture_samples > 0:
        samples = {
            "gt": saved_gt,
            "blackout_in": saved_blk_in,
            "blackout_pred": saved_blk_pred,
            "clean_pred_t5": saved_clean_pred[0] if saved_clean_pred else None,
        }
        if isinstance(saved_blk_phase, np.ndarray):
            samples["blackout_phase"] = saved_blk_phase
    return metrics, samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data/ucf101")
    parser.add_argument("--steps-a", type=int, default=450)
    parser.add_argument("--steps-b", type=int, default=450)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="results/real_bench4_highres_scale.json")
    parser.add_argument("--samples-out", type=str, default="results/real_highres_samples.npz")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch._dynamo.config.cache_size_limit = 64
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = 64

    train_128, eval_128 = load_ucf101_highres(Path(args.data_dir), num_frames=12, size=128)
    train_64 = downsample_clips(train_128, size=64)
    eval_64 = downsample_clips(eval_128, size=64)
    print(f"Loaded UCF-101: train_128={tuple(train_128.shape)} eval_128={tuple(eval_128.shape)}", flush=True)

    hwa_cfg = OmniHWAConfig(
        channels=128, num_slots=16, num_ticks=8, grad_ticks=4,
        mlp_ratio=2.0, use_complex_phase=True, use_hopfield_pool=True, use_adaptive_halt=False,
    )
    real_cfg = OmniHWAConfig(**{**hwa_cfg.__dict__, "use_complex_phase": False})

    def _make_models():
        m_o = OmniHWAHighResVideo(hwa_cfg, patch_size=2)
        m_r = OmniHWAHighResVideo(real_cfg, patch_size=2)
        m_t = TransformerHighResVideo(dim=160, num_layers=6, num_heads=8, mlp_ratio=2.0, patch_size=2)
        return m_o, m_r, m_t

    m_o0, m_r0, m_t0 = _make_models()
    po, pr, pt = count_parameters(m_o0), count_parameters(m_r0), count_parameters(m_t0)
    print(f"Param parity (patch=2): Omni-HWA={po:,} | Real-Only={pr:,} | Transformer-6L={pt:,}", flush=True)
    assert po <= pt, f"Omni-HWA ({po:,}) must be <= Transformer ({pt:,})!"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_data: Dict[str, object] = {
        "benchmark": "real_bench4_highres_scale",
        "dataset": "UCF-101 Subset (real RGB video, strict train/ vs val+test/ split)",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "train_clips": int(train_128.shape[0]),
        "eval_clips": int(eval_128.shape[0]),
        "patch_size": 2,
        "tokens_64": 1024,
        "tokens_128": 4096,
        "experiment_a_128x128_n4096": {},
        "experiment_b_zeroshot_64_to_128": {},
    }

    npz_payload: Dict[str, np.ndarray] = {}

    # =========================================================================
    # EXPERIMENT A: Native 128x128 (N = 4,096 tokens/frame) Head-to-Head
    # =========================================================================
    print("\n=== EXPERIMENT A: Native 128x128 (N=4,096 tokens/frame) ===", flush=True)
    for key, model, is_hwa in [
        ("omni_hwa_v21", m_o0, True),
        ("real_only_hwa", m_r0, True),
        ("transformer_2d_6l", m_t0, False),
    ]:
        info = train_video_model(
            f"expA_{key}", model, is_hwa, train_128, device,
            steps=args.steps_a, batch_size=4, lr=1.2e-3, seed=args.seed, unroll=3,
        )
        m_run = info.pop("_model_run")
        fps = measure_inference_fps(m_run, is_hwa, size=128, device=device, batch_sizes=(1, 4))
        ev, samps = evaluate_video_model(model, is_hwa, eval_128, device, batch_size=4, capture_samples=3)
        info["inference_128_n4096"] = fps
        info["eval_128_n4096"] = ev
        out_data["experiment_a_128x128_n4096"][key] = info
        out_path.write_text(json.dumps(out_data, indent=2))
        print(f"[ExpA {key}] step={info['median_train_step_ms']}ms vram={info['peak_train_vram_mb']}MB fps={fps} eval={ev}", flush=True)

        if samps is not None:
            if "gt_128" not in npz_payload:
                npz_payload["gt_128"] = samps["gt"]
                npz_payload["blackout_in_128"] = samps["blackout_in"]
            npz_payload[f"{key}_blackout_128"] = samps["blackout_pred"]
            if "blackout_phase" in samps:
                npz_payload[f"{key}_phase_128"] = samps["blackout_phase"]

        del model, m_run
        torch.cuda.empty_cache()

    # =========================================================================
    # EXPERIMENT B: Zero-Shot 64x64 (N=1,024) -> 128x128 (N=4,096, 4x tokens!)
    # =========================================================================
    print("\n=== EXPERIMENT B: Zero-Shot 64x64 (N=1,024) -> 128x128 (N=4,096) ===", flush=True)
    m_o1, m_r1, m_t1 = _make_models()
    for key, model, is_hwa in [
        ("omni_hwa_v21", m_o1, True),
        ("real_only_hwa", m_r1, True),
        ("transformer_2d_6l", m_t1, False),
    ]:
        info = train_video_model(
            f"expB_{key}", model, is_hwa, train_64, device,
            steps=args.steps_b, batch_size=8, lr=1.5e-3, seed=args.seed, unroll=3,
        )
        info.pop("_model_run")
        # Evaluate in-distribution at 64x64 (N=1,024) AND zero-shot OOD at 128x128 (N=4,096)!
        ev_64, _ = evaluate_video_model(model, is_hwa, eval_64, device, batch_size=8, capture_samples=0)
        # Note: use eager uncompiled cell for 128x128 eval if needed? compile_cell has cache_size=64 so 128x128 compiles cleanly too!
        ev_128, samps_zs = evaluate_video_model(model, is_hwa, eval_128, device, batch_size=4, capture_samples=3)
        info["eval_64_id"] = ev_64
        info["eval_128_zeroshot_ood"] = ev_128
        info["zeroshot_delta_clean_psnr"] = round(ev_128["clean_next_psnr"] - ev_64["clean_next_psnr"], 2)
        info["zeroshot_delta_clean_ssim"] = round(ev_128["clean_next_ssim"] - ev_64["clean_next_ssim"], 4)
        info["zeroshot_delta_rollout3_psnr"] = round(ev_128["rollout3_psnr"] - ev_64["rollout3_psnr"], 2)
        out_data["experiment_b_zeroshot_64_to_128"][key] = info
        out_path.write_text(json.dumps(out_data, indent=2))
        print(
            f"[ExpB {key}] 64 ID={ev_64['clean_next_psnr']}dB/{ev_64['clean_next_ssim']} | "
            f"128 Zero-Shot={ev_128['clean_next_psnr']}dB/{ev_128['clean_next_ssim']} "
            f"(delta={info['zeroshot_delta_clean_psnr']:+.2f} dB)",
            flush=True,
        )
        if samps_zs is not None:
            if "zs_gt_128" not in npz_payload:
                npz_payload["zs_gt_128"] = samps_zs["gt"][:, 3]  # t=5 frame
            if samps_zs["clean_pred_t5"] is not None:
                npz_payload[f"zs_{key}_128"] = samps_zs["clean_pred_t5"]
        del model
        torch.cuda.empty_cache()

    samples_path = Path(args.samples_out)
    samples_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(samples_path, **npz_payload)
    print(f"Saved {samples_path} and {out_path}", flush=True)


if __name__ == "__main__":
    main()

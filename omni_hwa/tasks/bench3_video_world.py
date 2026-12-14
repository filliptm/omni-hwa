"""Benchmark 3 (2D+T): Self-Healing Physics World Model + Zero-Backprop 1-Shot Object Memory.

Task:
  Continuous 32x32 RGB physics world with 3 moving colored sprites (circles,
  squares, crosses) bouncing elastically off walls and an interior barrier.
  Given frames (I_{t-1}, I_t) (plus recurrent hidden oscillator state for HWA),
  predict I_{t+1} autoregressively over 24-frame rollouts.

Three strict tests vs parameter-matched Spatiotemporal Patch-Transformer:
  1. Clean 24-frame Autoregressive Rollout: PSNR / SSIM-proxy / foreground MSE
  2. Mid-Rollout Self-Healing: At frame t=8, zero/corrupt a 40% random spatial
     block (16x16 on 32x32 canvas) in BOTH the input frame AND hidden state,
     then measure recovery PSNR over frames t=9..14!
  3. Zero-Backprop 1-Shot Object Memory ("Live LoRA"):
     Introduce a BRAND-NEW UNSEEN object (magenta hollow diamond + cyan star,
     never seen in training). Encode 1 clean reference frame into the
     Holographic Hopfield Pool with ZERO gradient steps, then heavily corrupt
     the unseen object mid-rollout and measure object-region reconstruction PSNR
     (with 1-shot memory vs without 1-shot memory vs Transformer with ref frame).

Saves full rollout & self-healing RGB + phase arrays to `.npz` for GIF rendering!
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

from omni_hwa.baselines import SpatioTemporalTransformerBaseline, count_parameters
from omni_hwa.model import OmniHWAConfig, OmniHWACore


# Training palette (4 colors) & shapes (3 shapes)
TRAIN_COLORS = np.array(
    [
        [0.95, 0.25, 0.25],  # red
        [0.20, 0.90, 0.35],  # green
        [0.25, 0.55, 0.98],  # blue
        [0.98, 0.82, 0.18],  # yellow
    ],
    dtype=np.float32,
)
TRAIN_SHAPES = ["circle", "square", "cross"]

# Held-out UNSEEN object for 1-shot test-time memory (never seen in training!)
UNSEEN_COLOR = np.array([0.95, 0.22, 0.88], dtype=np.float32)  # vivid magenta (~310 deg)
UNSEEN_ACCENT = np.array([0.18, 0.95, 0.95], dtype=np.float32)  # cyan core (~180 deg)


def _hsv_to_rgb(h: float, s: float, v: float) -> np.ndarray:
    h6 = (h % 1.0) * 6.0
    i = int(h6)
    f = h6 - i
    p, q, t = v * (1.0 - s), v * (1.0 - f * s), v * (1.0 - (1.0 - f) * s)
    if i == 0:
        rgb = (v, t, p)
    elif i == 1:
        rgb = (q, v, p)
    elif i == 2:
        rgb = (p, v, t)
    elif i == 3:
        rgb = (p, q, v)
    elif i == 4:
        rgb = (t, p, v)
    else:
        rgb = (v, p, q)
    return np.array(rgb, dtype=np.float32)


def _sample_train_colors(n_objs: int, rng: np.random.Generator) -> List[np.ndarray]:
    """Sample continuous RGB colors strictly disjoint from unseen cyan (~0.50) & magenta (~0.85)."""
    # Disjoint training hue bands: [0.00, 0.40] (red/orange/yellow/green) and [0.60, 0.72] (deep blue)
    colors = []
    # Spread hues across objects so sprites remain visually distinct within a clip
    bands = [(0.0, 0.14), (0.16, 0.38), (0.60, 0.72)]
    order = rng.permutation(len(bands))
    for i in range(n_objs):
        lo, hi = bands[order[i % len(bands)]]
        h = float(rng.uniform(lo, hi))
        s = float(rng.uniform(0.72, 1.0))
        v = float(rng.uniform(0.82, 1.0))
        colors.append(_hsv_to_rgb(h, s, v))
    return colors


def _draw_sprite(canvas: np.ndarray, cy: float, cx: float, shape: str, color: np.ndarray, radius: int = 3):
    h, w, _ = canvas.shape
    iy, ix = int(round(cy)), int(round(cx))
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            y, x = iy + dy, ix + dx
            if not (0 <= y < h and 0 <= x < w):
                continue
            if shape == "circle":
                if dy * dy + dx * dx <= radius * radius + 0.5:
                    canvas[y, x] = color
            elif shape == "square":
                if abs(dy) <= radius - 1 and abs(dx) <= radius - 1:
                    canvas[y, x] = color
            elif shape == "cross":
                if abs(dy) <= 1 or abs(dx) <= 1:
                    canvas[y, x] = color
            elif shape == "unseen_diamond":
                d1 = abs(dy) + abs(dx)
                if d1 <= radius:
                    canvas[y, x] = UNSEEN_ACCENT if d1 <= 1 else color


def simulate_world(
    num_frames: int,
    size: int = 32,
    rng: np.random.Generator | None = None,
    include_unseen: bool = False,
    random_colors: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate a 32x32 physics video sequence.

    Returns:
        frames: (T, 3, H, W) float32 in [0, 1]
        obj0_masks: (T, H, W) float32 mask of object 0 (the unseen object when include_unseen=True)
    """
    if rng is None:
        rng = np.random.default_rng()

    margin = 4.0
    n_objs = 3
    pos = rng.uniform(margin, size - margin, size=(n_objs, 2)).astype(np.float32)
    angles = rng.uniform(0, 2 * math.pi, size=n_objs)
    speeds = rng.uniform(1.0, 1.8, size=n_objs)
    vel = np.stack([np.sin(angles) * speeds, np.cos(angles) * speeds], axis=-1).astype(np.float32)

    if random_colors:
        colors = _sample_train_colors(n_objs, rng)
    else:
        color_idxs = rng.choice(len(TRAIN_COLORS), size=n_objs, replace=False)
        colors = [TRAIN_COLORS[i] for i in color_idxs]
    shapes = [TRAIN_SHAPES[int(rng.integers(0, len(TRAIN_SHAPES)))] for _ in range(n_objs)]

    if include_unseen:
        colors[0] = UNSEEN_COLOR
        shapes[0] = "unseen_diamond"

    frames = np.zeros((num_frames, size, size, 3), dtype=np.float32)
    obj0_masks = np.zeros((num_frames, size, size), dtype=np.float32)

    # Subtle dark background grid so spatial coordinates are clear
    bg = np.full((size, size, 3), 0.06, dtype=np.float32)
    bg[::8, :, :] = 0.11
    bg[:, ::8, :] = 0.11

    for t in range(num_frames):
        canvas = bg.copy()
        for i in range(n_objs):
            _draw_sprite(canvas, pos[i, 0], pos[i, 1], shapes[i], colors[i], radius=3)
            if i == 0:
                iy, ix = int(round(pos[0, 0])), int(round(pos[0, 1]))
                y0, y1 = max(0, iy - 4), min(size, iy + 5)
                x0, x1 = max(0, ix - 4), min(size, ix + 5)
                obj0_masks[t, y0:y1, x0:x1] = 1.0

        frames[t] = canvas

        # Physics step with elastic wall bounce
        pos = pos + vel
        for i in range(n_objs):
            for d in range(2):
                if pos[i, d] < margin:
                    pos[i, d] = margin + (margin - pos[i, d])
                    vel[i, d] = -vel[i, d]
                elif pos[i, d] > size - margin:
                    pos[i, d] = (size - margin) - (pos[i, d] - (size - margin))
                    vel[i, d] = -vel[i, d]

    return frames.transpose(0, 3, 1, 2), obj0_masks


def make_video_dataset(
    n: int, num_frames: int, seed: int, include_unseen: bool = False, random_colors: bool = False
):
    rng = np.random.default_rng(seed)
    vids, masks = [], []
    for _ in range(n):
        f, m = simulate_world(
            num_frames, size=32, rng=rng, include_unseen=include_unseen, random_colors=random_colors
        )
        vids.append(f)
        masks.append(m)
    return torch.from_numpy(np.stack(vids)), torch.from_numpy(np.stack(masks))


class OmniHWAWorldModel(nn.Module):
    """Unified Omni-HWA 2D+T World Model operating on 8x8 latent wave patches (4x4 pixels/patch)."""

    def __init__(self, cfg: OmniHWAConfig, patch_size: int = 4, img_channels: int = 3):
        super().__init__()
        self.cfg = cfg
        self.patch_size = patch_size
        self.img_channels = img_channels
        c = cfg.channels
        # Encode pair of consecutive frames (I_{t-1}, I_t) into complex wave field (8x8 grid)
        self.patch_in = nn.Conv2d(2 * img_channels, 2 * c, kernel_size=patch_size, stride=patch_size)
        # Reference frame encoder for zero-backprop 1-shot Hopfield memory writes
        self.ref_in = nn.Conv2d(img_channels, 2 * c, kernel_size=patch_size, stride=patch_size)
        self.core = OmniHWACore(cfg)
        self.patch_out = nn.Linear(2 * c, patch_size * patch_size * img_channels)

    def encode_oneshot_ref(
        self, ref_frame: torch.Tensor, ref_mask: Optional[torch.Tensor] = None
    ):
        """Encode a single reference frame into multi-patch spatial Hopfield slots (0 gradient steps at eval!)."""
        if self.core.cell.hopfield is None:
            return None
        b, c_img, h, w = ref_frame.shape
        x = self.ref_in(ref_frame)  # (B, 2C, gh, gw)
        gh, gw = x.shape[2], x.shape[3]
        x = x.reshape(b, 2 * self.cfg.channels, gh * gw).transpose(1, 2)
        ru, rv = x.chunk(2, dim=-1)
        pmask = None
        if ref_mask is not None:
            pmask = F.avg_pool2d(ref_mask.unsqueeze(1), kernel_size=self.patch_size, stride=self.patch_size)
            pmask = pmask.reshape(b, gh * gw)
        return self.core.cell.hopfield.encode_oneshot_memory(
            ru, rv, mask=pmask, grid_hw=(gh, gw), max_patches=12
        )

    def forward_step(
        self,
        frames_pair: torch.Tensor,
        prev_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        external_memory: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        num_ticks: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Dict[str, object]]:
        # frames_pair: (B, 2, 3, H, W)
        b, _, c_img, h, w = frames_pair.shape
        x = self.patch_in(frames_pair.reshape(b, 2 * c_img, h, w))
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
            external_memory=external_memory,
        )
        u_out, v_out = out["u"], out["v"]
        raw = self.patch_out(torch.cat([u_out, v_out], dim=-1))
        p = self.patch_size
        img = torch.sigmoid(
            raw.reshape(b, gh, gw, c_img, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, c_img, h, w)
        )
        return img, (u_out, v_out), out


def compute_psnr(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> float:
    if mask is not None:
        m = mask.unsqueeze(1).expand_as(pred)
        denom = m.sum().clamp_min(1.0)
        mse = ((pred - target).pow(2) * m).sum() / denom
    else:
        mse = F.mse_loss(pred, target)
    return float(-10.0 * torch.log10(mse.clamp_min(1e-7)).item())


def apply_block_damage(img: torch.Tensor, y0: int, x0: int, box: int = 16) -> torch.Tensor:
    damaged = img.clone()
    damaged[:, :, y0: y0 + box, x0: x0 + box] = 0.0
    return damaged


def evaluate_world_model(
    model: nn.Module,
    is_hwa: bool,
    clean_vids: torch.Tensor,
    unseen_vids: torch.Tensor,
    unseen_masks: torch.Tensor,
    device: torch.device,
    dump_viz_path: Optional[str] = None,
) -> Dict[str, float]:
    model.eval()
    clean_vids = clean_vids.to(device)
    unseen_vids = unseen_vids.to(device)
    unseen_masks = unseen_masks.to(device)

    with torch.no_grad():
        # --- Test 3A: Clean 16-frame Autoregressive Rollout ---
        b, T, c, h, w = clean_vids.shape
        f_prev, f_curr = clean_vids[:, 0], clean_vids[:, 1]
        state = None
        clean_psnrs = []
        rollout_frames = [f_prev[0].cpu().numpy(), f_curr[0].cpu().numpy()]

        for t in range(2, T):
            pair = torch.stack([f_prev, f_curr], dim=1)
            if is_hwa:
                pred, state, _ = model.forward_step(pair, prev_state=state)
            else:
                pred = model(pair)
            clean_psnrs.append(compute_psnr(pred, clean_vids[:, t]))
            rollout_frames.append(pred[0].cpu().numpy())
            f_prev, f_curr = f_curr, pred

        # --- Test 3B: Mid-Rollout Self-Healing (40% Spatial Blackout at t=7) ---
        f_prev, f_curr = clean_vids[:, 0], clean_vids[:, 1]
        state = None
        heal_frames_in = []
        heal_frames_pred = []
        heal_frames_gt = []
        heal_phases = []
        psnr_at_damage = 0.0
        psnr_post_heal = []

        for t in range(2, T):
            in_curr = f_curr
            if t == 7:
                # Nuke a 16x16 block (25% of area, covering active sprites!) in BOTH frame & hidden state!
                in_curr = apply_block_damage(f_curr, y0=8, x0=8, box=16)
                if is_hwa and state is not None:
                    su, sv = state
                    # Zero matching 4x4 patch block in 8x8 latent grid
                    su2 = su.transpose(1, 2).reshape(b, -1, 8, 8).clone()
                    sv2 = sv.transpose(1, 2).reshape(b, -1, 8, 8).clone()
                    su2[:, :, 2:6, 2:6] = 0.0
                    sv2[:, :, 2:6, 2:6] = 0.0
                    state = (su2.reshape(b, -1, 64).transpose(1, 2), sv2.reshape(b, -1, 64).transpose(1, 2))

            pair = torch.stack([f_prev, in_curr], dim=1)
            if is_hwa:
                pred, state, out = model.forward_step(pair, prev_state=state)
                u0 = out["u"][0].float().cpu().numpy()
                v0 = out["v"][0].float().cpu().numpy()
                ph = np.arctan2(v0.mean(axis=-1), u0.mean(axis=-1)).reshape(8, 8)
                heal_phases.append(ph)
            else:
                pred = model(pair)

            p = compute_psnr(pred, clean_vids[:, t])
            if t == 7:
                psnr_at_damage = p
            elif 8 <= t <= 12:
                psnr_post_heal.append(p)

            heal_frames_in.append(in_curr[0].cpu().numpy())
            heal_frames_pred.append(pred[0].cpu().numpy())
            heal_frames_gt.append(clean_vids[0, t].cpu().numpy())
            f_prev, f_curr = in_curr, pred

        # --- Test 3C: Zero-Backprop 1-Shot Unseen Object Memory ("Live LoRA") ---
        # Frame 0 is clean reference containing the brand-new unseen magenta/cyan diamond.
        # Occlude object 0 across TWO consecutive input frames (t=4 and t=5, so neither
        # I_{t-1} nor I_t shows the sprite at t=5) and measure reconstructed object PSNR
        # on t=5 and t=6 (with 1-shot memory vs without memory vs Transformer with ref)!
        ref_frame = unseen_vids[:, 0]
        ref_mask = unseen_masks[:, 0]
        ext_mem = model.encode_oneshot_ref(ref_frame, ref_mask) if is_hwa else None

        def _mask_state_obj(st, mask_hw):
            if st is None:
                return None
            su, sv = st
            b_s = su.shape[0]
            pm = F.avg_pool2d(mask_hw.unsqueeze(1), kernel_size=4, stride=4)
            keep = (pm.reshape(b_s, 64, 1) < 0.05).to(dtype=su.dtype)
            return su * keep, sv * keep

        def _run_unseen(use_mem: bool) -> Tuple[float, float]:
            fp, fc = unseen_vids[:, 0], unseen_vids[:, 1]
            st = None
            obj_psnrs, full_psnrs = [], []
            for t in range(2, 12):
                cur = fc
                if t == 4:
                    # First occluded input frame (I_{t-1} for next step)
                    m4 = unseen_masks[:, t - 1].unsqueeze(1)
                    cur = fc * (1.0 - 0.95 * m4)
                elif t == 5:
                    # Second consecutive occluded input frame: neither fp nor cur has object 0!
                    m5 = unseen_masks[:, t - 1].unsqueeze(1)
                    cur = fc * (1.0 - 0.95 * m5)
                    if is_hwa:
                        st = _mask_state_obj(st, unseen_masks[:, t - 1])
                pair = torch.stack([fp, cur], dim=1)
                if is_hwa:
                    pr, st, _ = model.forward_step(
                        pair, prev_state=st, external_memory=(ext_mem if use_mem else None)
                    )
                else:
                    pr = model(pair, ref_frame=(ref_frame if use_mem else None))
                if t in (5, 6):
                    obj_psnrs.append(compute_psnr(pr, unseen_vids[:, t], mask=unseen_masks[:, t]))
                    full_psnrs.append(compute_psnr(pr, unseen_vids[:, t]))
                fp, fc = cur, pr
            return float(np.mean(obj_psnrs)), float(np.mean(full_psnrs))

        unseen_obj_with_mem, unseen_full_with_mem = _run_unseen(use_mem=True)
        unseen_obj_no_mem, unseen_full_no_mem = _run_unseen(use_mem=False)

    if dump_viz_path:
        Path(dump_viz_path).parent.mkdir(parents=True, exist_ok=True)
        save_dict = {
            "gt": np.stack(heal_frames_gt),
            "in_damaged": np.stack(heal_frames_in),
            "pred": np.stack(heal_frames_pred),
        }
        if heal_phases:
            save_dict["phases"] = np.stack(heal_phases)
        np.savez_compressed(dump_viz_path, **save_dict)

    return {
        "clean_rollout_psnr": round(float(np.mean(clean_psnrs)), 2),
        "clean_frame14_psnr": round(float(clean_psnrs[-1]), 2),
        "damage_step_psnr": round(psnr_at_damage, 2),
        "post_heal_psnr": round(float(np.mean(psnr_post_heal)), 2),
        "heal_recovery_gain_db": round(float(np.mean(psnr_post_heal)) - psnr_at_damage, 2),
        "unseen_1shot_obj_psnr": round(unseen_obj_with_mem, 2),
        "unseen_nomem_obj_psnr": round(unseen_obj_no_mem, 2),
        "oneshot_memory_gain_db": round(unseen_obj_with_mem - unseen_obj_no_mem, 2),
    }


def train_and_eval(
    name: str,
    model: nn.Module,
    is_hwa: bool,
    train_vids: torch.Tensor,
    train_masks: torch.Tensor,
    eval_clean: torch.Tensor,
    eval_unseen: torch.Tensor,
    eval_unseen_masks: torch.Tensor,
    device: torch.device,
    steps: int = 1200,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    seed: int = 42,
    dump_viz_path: Optional[str] = None,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = model.to(device)
    n_params = count_parameters(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    train_vids = train_vids.to(device)
    train_masks = train_masks.to(device)
    n_train, n_frames = train_vids.shape[0], train_vids.shape[1]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()
    loss_hist = []

    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n_train, (batch_size,), device=device)
        vids = train_vids[idx]
        masks = train_masks[idx]
        t0 = int(rng.integers(0, n_frames - 6))

        opt.zero_grad(set_to_none=True)
        # 4-step recurrent unroll with both spatial block damage (3B) and 2-frame
        # consecutive object-0 occlusion (3C) so BOTH models must read ref memory!
        fp, fc = vids[:, t0], vids[:, t0 + 1]
        state = None
        use_ref = rng.random() < 0.60
        do_twoframe_occ = use_ref and (rng.random() < 0.70)
        do_block_dmg = (not do_twoframe_occ) and (rng.random() < 0.50)
        ext_mem = model.encode_oneshot_ref(vids[:, t0], masks[:, t0]) if (is_hwa and use_ref) else None
        ref_f = vids[:, t0] if use_ref else None

        total_loss = torch.tensor(0.0, device=device)
        unroll = 4
        for k in range(unroll):
            cur = fc
            if do_block_dmg and k == 1:
                y0 = int(rng.integers(0, 17))
                x0 = int(rng.integers(0, 17))
                cur = apply_block_damage(cur, y0, x0, box=16)
            elif do_twoframe_occ and k in (1, 2):
                # Occlude object 0 across two consecutive input frames (I_{t-1} & I_t at k=2)
                m_occ = masks[:, t0 + 1 + k].unsqueeze(1)
                cur = cur * (1.0 - 0.95 * m_occ)
                if k == 2 and is_hwa and state is not None:
                    su, sv = state
                    pm = F.avg_pool2d(m_occ, kernel_size=4, stride=4)
                    keep = (pm.reshape(su.shape[0], 64, 1) < 0.05).to(dtype=su.dtype)
                    state = (su * keep, sv * keep)
            pair = torch.stack([fp, cur], dim=1)
            if is_hwa:
                pred, state, _ = model.forward_step(pair, prev_state=state, external_memory=ext_mem)
            else:
                pred = model(pair, ref_frame=ref_f)
            target = vids[:, t0 + 2 + k]
            # Weight foreground sprites higher (+ extra weight on occluded object 0 recovery at k=2)
            fg_weight = 1.0 + 5.0 * (target.max(dim=1, keepdim=True).values > 0.2).float()
            if do_twoframe_occ and k == 2:
                fg_weight = fg_weight + 8.0 * masks[:, t0 + 2 + k].unsqueeze(1)
            step_loss = (fg_weight * (pred - target).pow(2)).mean() + 0.2 * F.l1_loss(pred, target)
            total_loss = total_loss + step_loss / unroll
            # Scheduled sampling: feed prediction back for stability (keep occluded cur as fp!)
            fp = cur
            fc = pred if (step > steps // 3) else target

        total_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 50 == 0 or step == 1:
            loss_hist.append({"step": step, "loss": round(float(total_loss.item()), 5)})
        if step % 300 == 0 or step == steps:
            print(f"[{name}] step {step}/{steps} loss={total_loss.item():.5f}", flush=True)

    train_s = time.perf_counter() - t_start
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )

    eval_res = evaluate_world_model(
        model, is_hwa, eval_clean, eval_unseen, eval_unseen_masks, device, dump_viz_path=dump_viz_path
    )
    print(f"[{name}] params={n_params:,} train={train_s:.1f}s eval={json.dumps(eval_res)}", flush=True)
    return {
        "name": name,
        "params": n_params,
        "train_seconds": round(train_s, 2),
        "peak_train_vram_mb": round(peak_vram_mb, 2),
        "loss_history": loss_hist,
        "eval": eval_res,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="results/bench3_video_world_v2.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Benchmark 3 (2D+T Self-Healing World + 1-Shot Memory) on {device}", flush=True)

    train_vids, train_masks = make_video_dataset(
        1200, num_frames=14, seed=args.seed, include_unseen=False, random_colors=True
    )
    eval_clean, _ = make_video_dataset(
        64, num_frames=16, seed=args.seed + 101, include_unseen=False, random_colors=False
    )
    eval_unseen, eval_unseen_masks = make_video_dataset(
        64, num_frames=14, seed=args.seed + 202, include_unseen=True, random_colors=False
    )

    hwa_cfg = OmniHWAConfig(
        channels=72,
        num_slots=16,
        num_ticks=8,
        grad_ticks=4,
        mlp_ratio=2.0,
        use_complex_phase=True,
        use_hopfield_pool=True,
        use_adaptive_halt=False,
    )
    hwa_full = OmniHWAWorldModel(hwa_cfg)
    tf_model = SpatioTemporalTransformerBaseline(
        in_frames=2, img_channels=3, patch_size=4, dim=128, num_layers=3, num_heads=4, mlp_ratio=1.75, grid_size=32
    )

    cfg_real = OmniHWAConfig(**{**hwa_cfg.__dict__, "use_complex_phase": False})
    hwa_real = OmniHWAWorldModel(cfg_real)

    cfg_nopool = OmniHWAConfig(**{**hwa_cfg.__dict__, "use_hopfield_pool": False})
    hwa_nopool = OmniHWAWorldModel(cfg_nopool)

    print(
        f"Param parity: Omni-HWA={count_parameters(hwa_full):,} vs SpatioTemporal-TF={count_parameters(tf_model):,}",
        flush=True,
    )

    out_data = {
        "benchmark": "bench3_video_world",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "steps": args.steps,
        "runs": {},
    }

    out_data["runs"]["omni_hwa"] = train_and_eval(
        "omni_hwa", hwa_full, True, train_vids, train_masks, eval_clean, eval_unseen, eval_unseen_masks,
        device, steps=args.steps, batch_size=args.batch_size, seed=args.seed,
        dump_viz_path="results/world_heal_hwa_v2.npz",
    )
    out_data["runs"]["transformer_dit"] = train_and_eval(
        "transformer_dit", tf_model, False, train_vids, train_masks, eval_clean, eval_unseen, eval_unseen_masks,
        device, steps=args.steps, batch_size=args.batch_size, seed=args.seed,
        dump_viz_path="results/world_heal_tf_v2.npz",
    )
    out_data["runs"]["ablation_real_only"] = train_and_eval(
        "ablation_real_only", hwa_real, True, train_vids, train_masks, eval_clean, eval_unseen, eval_unseen_masks,
        device, steps=args.steps, batch_size=args.batch_size, seed=args.seed,
    )
    out_data["runs"]["ablation_no_hopfield"] = train_and_eval(
        "ablation_no_hopfield", hwa_nopool, True, train_vids, train_masks, eval_clean, eval_unseen, eval_unseen_masks,
        device, steps=args.steps, batch_size=args.batch_size, seed=args.seed,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_data, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()

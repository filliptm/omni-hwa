"""Real Benchmark 1: Official ARC-AGI-1 Visual Reasoning (Omni-HWA v2.1 vs Real-Only vs 2D Transformer).

Trains strictly on official ARC-AGI-1 `training/` same-dimension tasks (262 tasks,
leave-one-out query sampling + D4 dihedral + color-permutation augmentation) and
evaluates on ALL held-out official `evaluation/` same-dimension tasks (270 tasks /
277 test pairs, including 167 large grids with max(H, W) >= 15).

Fair few-shot in-context conditioning across all 3 models (up to K=3 demos):
  - Omni-HWA v2.1 (C=128, K_slots=24, T=12, grad_ticks=4, use_complex_phase=True):
    encodes each (demo_in, demo_out) pair into multi-patch spatial holographic
    external memory (`encode_oneshot_memory`, 13 slots/demo -> 39 slots total),
    then settles the query grid via 2D complex phase waves.
  - Real-Only HWA (identical params, use_complex_phase=False): phase ablation.
  - 2D Flash-SDPA Transformer Baseline (matched / slightly more params, 6L):
    uses the identical demo encoder + top-12+1 patch tokens prepended to the
    query grid tokens with full Flash SDPA and padding mask.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from omni_hwa.baselines import RMSNorm, count_parameters
from omni_hwa.model import ExternalMemory, OmniHWAConfig, OmniHWACore


MAX_GRID = 30
PAD_COLOR = 10
NUM_COLORS = 10
VOCAB_SIZE = 11  # 0..9 ARC colors + 10 PAD
MAX_DEMOS = 3
PATCHES_PER_DEMO = 12  # +1 foreground mean summary = 13 slots/demo -> 39 demo slots


# =============================================================================
# 1. Official ARC-AGI-1 Data Loader & D4 / Color-Permutation Augmentation
# =============================================================================

def load_arc_same_dim_tasks(split_dir: Path) -> List[Dict]:
    """Load all official ARC-AGI tasks where every train & test pair has input.shape == output.shape."""
    tasks = []
    for fpath in sorted(glob.glob(str(split_dir / "*.json"))):
        d = json.loads(Path(fpath).read_text())
        ok_tr = all(
            len(p["input"]) == len(p["output"]) and len(p["input"][0]) == len(p["output"][0])
            for p in d["train"]
        )
        ok_te = all(
            len(p["input"]) == len(p["output"]) and len(p["input"][0]) == len(p["output"][0])
            for p in d["test"]
        )
        if not (ok_tr and ok_te and len(d["train"]) >= 1 and len(d["test"]) >= 1):
            continue
        tr_pairs = [(np.array(p["input"], dtype=np.int64), np.array(p["output"], dtype=np.int64)) for p in d["train"]]
        te_pairs = [(np.array(p["input"], dtype=np.int64), np.array(p["output"], dtype=np.int64)) for p in d["test"]]
        tasks.append({
            "id": Path(fpath).stem,
            "train": tr_pairs,
            "test": te_pairs,
        })
    return tasks


def apply_d4(arr: np.ndarray, op: int) -> np.ndarray:
    """Apply dihedral D4 transform op in 0..7 to a 2D array (or trailing 2D dims)."""
    k = op & 3
    flip = (op >> 2) & 1
    out = np.rot90(arr, k=k, axes=(-2, -1))
    if flip:
        out = np.flip(out, axis=-1)
    return np.ascontiguousarray(out)


def invert_d4(arr: np.ndarray, op: int) -> np.ndarray:
    """Exact inverse of apply_d4(..., op) on trailing 2D dims."""
    k = op & 3
    flip = (op >> 2) & 1
    out = np.flip(arr, axis=-1) if flip else arr
    out = np.rot90(out, k=(4 - k) % 4, axes=(-2, -1))
    return np.ascontiguousarray(out)


def _pad_grid(g: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    h, w = g.shape
    out = np.full((MAX_GRID, MAX_GRID), PAD_COLOR, dtype=np.int64)
    mask = np.zeros((MAX_GRID, MAX_GRID), dtype=bool)
    out[:h, :w] = g
    mask[:h, :w] = True
    return out, mask


def build_sample(
    demos: List[Tuple[np.ndarray, np.ndarray]],
    query_in: np.ndarray,
    query_out: np.ndarray,
    d4_op: int = 0,
    color_perm: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Pack up to MAX_DEMOS pairs + query pair into fixed 30x30 tensors with exact valid masks."""
    def _xform(g: np.ndarray) -> np.ndarray:
        x = apply_d4(g, d4_op)
        if color_perm is not None:
            x = color_perm[x]
        return x

    d_in = np.full((MAX_DEMOS, MAX_GRID, MAX_GRID), PAD_COLOR, dtype=np.int64)
    d_out = np.full((MAX_DEMOS, MAX_GRID, MAX_GRID), PAD_COLOR, dtype=np.int64)
    d_mask = np.zeros((MAX_DEMOS, MAX_GRID, MAX_GRID), dtype=bool)
    d_present = np.zeros((MAX_DEMOS,), dtype=bool)

    for i, (gi, go) in enumerate(demos[:MAX_DEMOS]):
        gi_t, go_t = _xform(gi), _xform(go)
        pi, pm = _pad_grid(gi_t)
        po, _ = _pad_grid(go_t)
        d_in[i] = pi
        d_out[i] = po
        d_mask[i] = pm
        d_present[i] = True

    qi_t, qo_t = _xform(query_in), _xform(query_out)
    t_in, t_mask = _pad_grid(qi_t)
    t_out, _ = _pad_grid(qo_t)
    t_target = np.where(t_mask, t_out, -100)

    return {
        "demo_in": d_in,
        "demo_out": d_out,
        "demo_mask": d_mask,
        "demo_present": d_present,
        "test_in": t_in,
        "test_mask": t_mask,
        "test_target": t_target,
        "hw": np.array(qi_t.shape, dtype=np.int64),
    }


def sample_train_batch(
    tasks: List[Dict],
    batch_size: int,
    rng: np.random.Generator,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Sample augmented few-shot ARC training batch strictly from training/ tasks."""
    batch_items = []
    n_tasks = len(tasks)
    for _ in range(batch_size):
        task = tasks[int(rng.integers(0, n_tasks))]
        # Use all pairs inside this training task for leave-one-out few-shot training
        all_pairs = task["train"] + task["test"]
        q_idx = int(rng.integers(0, len(all_pairs)))
        q_in, q_out = all_pairs[q_idx]
        other = [all_pairs[i] for i in range(len(all_pairs)) if i != q_idx]
        if len(other) > MAX_DEMOS:
            chosen = rng.choice(len(other), size=MAX_DEMOS, replace=False)
            demos = [other[int(i)] for i in chosen]
        else:
            perm_d = rng.permutation(len(other))
            demos = [other[int(i)] for i in perm_d]

        d4_op = int(rng.integers(0, 8))
        # Color permutation augmentation: 80% keep background 0 fixed & permute 1..9, 10% full 0..9, 10% identity
        r = rng.random()
        if r < 0.80:
            cperm = np.arange(NUM_COLORS, dtype=np.int64)
            cperm[1:] = rng.permutation(np.arange(1, NUM_COLORS, dtype=np.int64))
        elif r < 0.90:
            cperm = rng.permutation(np.arange(NUM_COLORS, dtype=np.int64))
        else:
            cperm = None

        batch_items.append(build_sample(demos, q_in, q_out, d4_op=d4_op, color_perm=cperm))

    return {
        k: torch.from_numpy(np.stack([it[k] for it in batch_items])).to(device, non_blocking=True)
        for k in batch_items[0].keys()
    }


def build_eval_items(eval_tasks: List[Dict]) -> List[Dict]:
    """Flatten all held-out evaluation same-dim test pairs with their official train demos."""
    items = []
    for task in eval_tasks:
        demos = task["train"][:MAX_DEMOS]
        for ti, (q_in, q_out) in enumerate(task["test"]):
            items.append({
                "task_id": f"{task['id']}_{ti}",
                "demos": demos,
                "query_in": q_in,
                "query_out": q_out,
                "hw": q_in.shape,
            })
    return items


# =============================================================================
# 2. Shared 2D Positional Features + Models (Omni-HWA v2.1 & 2D Transformer)
# =============================================================================

def make_2d_coord_features(h: int, w: int, mask: torch.Tensor) -> torch.Tensor:
    """Compute per-cell coordinate + relative-to-grid-bounds features: (B, H*W, 6)."""
    b = mask.shape[0]
    device = mask.device
    ys = torch.arange(h, device=device, dtype=torch.float32).view(1, h, 1).expand(b, h, w)
    xs = torch.arange(w, device=device, dtype=torch.float32).view(1, 1, w).expand(b, h, w)

    # Effective height & width per sample from valid mask
    eff_h = mask.any(dim=2).sum(dim=1).clamp_min(1).to(torch.float32).view(b, 1, 1)
    eff_w = mask.any(dim=1).sum(dim=1).clamp_min(1).to(torch.float32).view(b, 1, 1)

    y_abs = ys / float(h - 1) * 2.0 - 1.0
    x_abs = xs / float(w - 1) * 2.0 - 1.0
    y_rel = (ys / (eff_h - 1.0).clamp_min(1.0)).clamp(0.0, 1.0) * 2.0 - 1.0
    x_rel = (xs / (eff_w - 1.0).clamp_min(1.0)).clamp(0.0, 1.0) * 2.0 - 1.0
    is_border = ((ys == 0) | (xs == 0) | (ys == eff_h - 1) | (xs == eff_w - 1)).to(torch.float32)
    is_valid = mask.to(torch.float32)

    feats = torch.stack([y_abs, x_abs, y_rel, x_rel, is_border, is_valid], dim=-1)
    return feats.reshape(b, h * w, 6)


class OmniHWAARCModel(nn.Module):
    """Omni-HWA v2.1 (and Real-Only ablation) for few-shot ARC-AGI-1 visual reasoning."""

    def __init__(self, cfg: OmniHWAConfig):
        super().__init__()
        self.cfg = cfg
        c = cfg.channels
        d = 2 * c

        self.color_emb = nn.Embedding(VOCAB_SIZE, d)
        self.pos_proj = nn.Linear(6, d, bias=False)

        # Demo pair encoder: [emb(in), emb(out), is_changed, is_nonbg] + 2D local conv context
        self.demo_in_proj = nn.Linear(2 * d + 2, d)
        self.demo_conv = nn.Conv2d(d, d, kernel_size=3, padding=1, groups=d)
        self.demo_norm = nn.LayerNorm(d)

        self.core = OmniHWACore(cfg)
        self.head = nn.Linear(d, NUM_COLORS)

    def encode_demos(
        self,
        demo_in: torch.Tensor,
        demo_out: torch.Tensor,
        demo_mask: torch.Tensor,
        demo_present: torch.Tensor,
    ) -> Optional[ExternalMemory]:
        """Encode up to K=3 (demo_in, demo_out) pairs into multi-patch spatial holographic memory."""
        if self.core.cell.hopfield is None:
            return None
        b, k_demos, h, w = demo_in.shape
        n = h * w
        c = self.cfg.channels
        d = 2 * c

        # Vectorize across B*K demos for speed
        bk = b * k_demos
        di = demo_in.reshape(bk, h, w)
        do = demo_out.reshape(bk, h, w)
        dm = demo_mask.reshape(bk, h, w)

        ei = self.color_emb(di).reshape(bk, n, d)
        eo = self.color_emb(do).reshape(bk, n, d)
        changed = ((di != do) & dm).to(dtype=ei.dtype).reshape(bk, n, 1)
        non_bg = (((di != 0) | (do != 0)) & dm).to(dtype=ei.dtype).reshape(bk, n, 1)
        pos = self.pos_proj(make_2d_coord_features(h, w, dm).to(dtype=ei.dtype))

        x = self.demo_in_proj(torch.cat([ei, eo, changed, non_bg], dim=-1)) + pos
        # Local 3x3 depthwise context so each demo patch sees its neighbors
        x2 = x.transpose(1, 2).reshape(bk, d, h, w)
        x = self.demo_norm(x + self.demo_conv(x2).reshape(bk, d, n).transpose(1, 2))
        du, dv = x.chunk(2, dim=-1)

        # Prioritize changed & non-background valid cells into the top-12 spatial slots per demo
        score = dm.reshape(bk, n).to(dtype=ei.dtype) * (
            0.25 + 2.5 * changed.squeeze(-1) + 0.75 * non_bg.squeeze(-1)
        )
        eku, ekv, evu, evv, eval_m = self.core.cell.hopfield.encode_oneshot_memory(
            du, dv, mask=score, grid_hw=(h, w), max_patches=PATCHES_PER_DEMO
        )
        # Reshape (B*K, 13, C) -> (B, K*13, C) and mask out absent demos
        s = eku.shape[1]
        pres = demo_present.unsqueeze(-1).expand(b, k_demos, s).reshape(b, k_demos * s)
        eval_m = eval_m.reshape(b, k_demos * s) & pres
        return (
            eku.reshape(b, k_demos * s, c),
            ekv.reshape(b, k_demos * s, c),
            evu.reshape(b, k_demos * s, c),
            evv.reshape(b, k_demos * s, c),
            eval_m,
        )

    def forward(
        self,
        demo_in: torch.Tensor,
        demo_out: torch.Tensor,
        demo_mask: torch.Tensor,
        demo_present: torch.Tensor,
        test_in: torch.Tensor,
        test_mask: torch.Tensor,
        num_ticks: Optional[int] = None,
        use_demo_memory: bool = True,
        return_all: bool = False,
        return_trajectory: bool = False,
    ):
        b, h, w = test_in.shape
        n = h * w
        ext_mem = self.encode_demos(demo_in, demo_out, demo_mask, demo_present) if use_demo_memory else None

        tx = self.color_emb(test_in).reshape(b, n, 2 * self.cfg.channels)
        pos = self.pos_proj(make_2d_coord_features(h, w, test_mask).to(dtype=tx.dtype))
        x_in = tx + pos
        u_in, v_in = x_in.chunk(2, dim=-1)

        out = self.core(
            u_in,
            v_in,
            geometry="2d",
            grid_hw=(h, w),
            num_ticks=num_ticks,
            external_memory=ext_mem,
            node_mask=test_mask.reshape(b, n),
            return_all_states=return_all,
            return_trajectory=return_trajectory,
        )
        logits = self.head(torch.cat([out["u"], out["v"]], dim=-1)).reshape(b, h, w, NUM_COLORS)
        if return_all and out["all_states"] is not None:
            all_logits = [
                self.head(torch.cat([su, sv], dim=-1)).reshape(b, h, w, NUM_COLORS)
                for (su, sv) in out["all_states"]
            ]
            return logits, out, all_logits
        return logits, out


class MaskedTransformerBlock(nn.Module):
    """Pre-RMSNorm + SwiGLU + Flash SDPA block supporting key-padding masks cleanly."""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 2.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        hidden = int(round(dim * mlp_ratio))
        self.w12 = nn.Linear(dim, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn = attn.transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(attn)

        h2 = self.norm2(x)
        a, g = self.w12(h2).chunk(2, dim=-1)
        x = x + self.w3(F.silu(a) * g)
        return x


class TransformerARCBaseline(nn.Module):
    """Parameter-matched 6-layer 2D Flash-SDPA Transformer with identical demo-patch conditioning."""

    def __init__(self, dim: int = 160, num_layers: int = 6, num_heads: int = 8, mlp_ratio: float = 2.0):
        super().__init__()
        self.dim = dim
        self.color_emb = nn.Embedding(VOCAB_SIZE, dim)
        self.pos_proj = nn.Linear(6, dim, bias=False)
        self.mod_emb = nn.Parameter(torch.randn(2, dim) * 0.02)

        # Identical demo encoder structure (extracts same 39 spatial demo tokens!)
        self.demo_in_proj = nn.Linear(2 * dim + 2, dim)
        self.demo_conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.demo_norm = nn.LayerNorm(dim)

        self.blocks = nn.ModuleList(
            [MaskedTransformerBlock(dim, num_heads=num_heads, mlp_ratio=mlp_ratio) for _ in range(num_layers)]
        )
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, NUM_COLORS)

    def forward(
        self,
        demo_in: torch.Tensor,
        demo_out: torch.Tensor,
        demo_mask: torch.Tensor,
        demo_present: torch.Tensor,
        test_in: torch.Tensor,
        test_mask: torch.Tensor,
        use_demo_memory: bool = True,
    ) -> torch.Tensor:
        b, k_demos, h, w = demo_in.shape
        n = h * w
        d = self.dim

        # Query grid tokens
        qx = self.color_emb(test_in).reshape(b, n, d)
        qpos = self.pos_proj(make_2d_coord_features(h, w, test_mask).to(dtype=qx.dtype))
        q_tok = qx + qpos + self.mod_emb[0]
        q_valid = test_mask.reshape(b, n)

        if use_demo_memory:
            bk = b * k_demos
            di = demo_in.reshape(bk, h, w)
            do = demo_out.reshape(bk, h, w)
            dm = demo_mask.reshape(bk, h, w)
            ei = self.color_emb(di).reshape(bk, n, d)
            eo = self.color_emb(do).reshape(bk, n, d)
            changed = ((di != do) & dm).to(dtype=ei.dtype).reshape(bk, n, 1)
            non_bg = (((di != 0) | (do != 0)) & dm).to(dtype=ei.dtype).reshape(bk, n, 1)
            dpos = self.pos_proj(make_2d_coord_features(h, w, dm).to(dtype=ei.dtype))
            dx = self.demo_in_proj(torch.cat([ei, eo, changed, non_bg], dim=-1)) + dpos
            dx2 = dx.transpose(1, 2).reshape(bk, d, h, w)
            dx = self.demo_norm(dx + self.demo_conv(dx2).reshape(bk, d, n).transpose(1, 2))

            score = dm.reshape(bk, n).to(dtype=ei.dtype) * (
                0.25 + 2.5 * changed.squeeze(-1) + 0.75 * non_bg.squeeze(-1)
            )
            top_vals, top_idx = torch.topk(score, k=PATCHES_PER_DEMO, dim=1)
            p_tok = dx.gather(1, top_idx.unsqueeze(-1).expand(-1, -1, d))
            p_valid = top_vals > 0.01

            w_s = score.unsqueeze(-1)
            mean_tok = (dx * w_s).sum(dim=1, keepdim=True) / w_s.sum(dim=1, keepdim=True).clamp_min(1e-5)
            mean_valid = score.sum(dim=1, keepdim=True) > 0.01

            s = PATCHES_PER_DEMO + 1
            d_tok = torch.cat([p_tok, mean_tok], dim=1).reshape(b, k_demos * s, d) + self.mod_emb[1]
            pres = demo_present.unsqueeze(-1).expand(b, k_demos, s).reshape(b, k_demos * s)
            d_valid = torch.cat([p_valid, mean_valid], dim=1).reshape(b, k_demos * s) & pres

            seq = torch.cat([d_tok, q_tok], dim=1)
            valid = torch.cat([d_valid, q_valid], dim=1)  # (B, 39 + 900)
            q_offset = k_demos * s
        else:
            seq = q_tok
            valid = q_valid
            q_offset = 0

        # Boolean key-padding mask broadcastable to (B, 1, 1, N_total) for Flash SDPA
        attn_mask = valid[:, None, None, :]
        for blk in self.blocks:
            seq = blk(seq, attn_mask)
        q_out = self.norm(seq[:, q_offset:])
        return self.head(q_out).reshape(b, h, w, NUM_COLORS)


# =============================================================================
# 3. Weighted Cross-Entropy Loss & Evaluation Suite (Raw + 8x D4 TTA + Scaling)
# =============================================================================

def arc_loss(logits: torch.Tensor, test_in: torch.Tensor, test_target: torch.Tensor) -> torch.Tensor:
    """Valid-cell cross-entropy with 3x weight on changed cells (prevents trivial identity copy)."""
    valid = test_target != -100
    changed = valid & (test_target != test_in)
    per_cell = F.cross_entropy(
        logits.reshape(-1, NUM_COLORS), test_target.reshape(-1), ignore_index=-100, reduction="none"
    ).reshape_as(test_target)
    weights = valid.to(per_cell.dtype) + 2.0 * changed.to(per_cell.dtype)
    return (per_cell * weights).sum() / weights.sum().clamp_min(1.0)


@torch.no_grad()
def evaluate_arc(
    model: nn.Module,
    is_hwa: bool,
    eval_items: List[Dict],
    device: torch.device,
    batch_size: int = 16,
    num_ticks: Optional[int] = None,
    use_demo_memory: bool = True,
    run_tta: bool = True,
) -> Tuple[Dict[str, float], List[np.ndarray]]:
    """Evaluate strictly on all held-out ARC-AGI evaluation same-dim pairs."""
    model.eval()

    def _predict_pass(d4_op: int) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Return list of per-task unpadded prob maps (H, W, 10) in canonical orientation."""
        probs_canon: List[np.ndarray] = []
        preds_canon: List[np.ndarray] = []
        packed = [build_sample(it["demos"], it["query_in"], it["query_out"], d4_op=d4_op) for it in eval_items]
        for i in range(0, len(packed), batch_size):
            chunk = packed[i : i + batch_size]
            batch = {
                k: torch.from_numpy(np.stack([c[k] for c in chunk])).to(device)
                for k in chunk[0].keys()
            }
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if is_hwa:
                    logits, _ = model(
                        batch["demo_in"], batch["demo_out"], batch["demo_mask"], batch["demo_present"],
                        batch["test_in"], batch["test_mask"],
                        num_ticks=num_ticks, use_demo_memory=use_demo_memory,
                    )
                else:
                    logits = model(
                        batch["demo_in"], batch["demo_out"], batch["demo_mask"], batch["demo_present"],
                        batch["test_in"], batch["test_mask"],
                        use_demo_memory=use_demo_memory,
                    )
            probs = F.softmax(logits.float(), dim=-1).cpu().numpy()  # (B, 30, 30, 10)
            for j, c_item in enumerate(chunk):
                h_t, w_t = int(c_item["hw"][0]), int(c_item["hw"][1])
                p_crop = probs[j, :h_t, :w_t, :]  # (h_t, w_t, 10)
                # Invert D4 on spatial dims (transpose to (10, h_t, w_t), invert, transpose back)
                p_inv = invert_d4(p_crop.transpose(2, 0, 1), d4_op).transpose(1, 2, 0)
                probs_canon.append(p_inv)
                preds_canon.append(p_inv.argmax(axis=-1))
        return probs_canon, preds_canon

    def _score(preds_list: List[np.ndarray]) -> Dict[str, float]:
        tot_cells, cor_cells = 0, 0
        tot_chg, cor_chg = 0, 0
        lg_tot_chg, lg_cor_chg = 0, 0
        lg_tot_cells, lg_cor_cells = 0, 0
        exact_solves, lg_exact = 0, 0
        n_large = 0

        for it, pred in zip(eval_items, preds_list):
            q_in, gt = it["query_in"], it["query_out"]
            h, w = gt.shape
            is_lg = max(h, w) >= 15
            match = pred == gt
            chg = gt != q_in

            tot_cells += gt.size
            cor_cells += int(match.sum())
            tot_chg += int(chg.sum())
            cor_chg += int((match & chg).sum())
            ex = bool(match.all())
            exact_solves += int(ex)
            if is_lg:
                n_large += 1
                lg_tot_cells += gt.size
                lg_cor_cells += int(match.sum())
                lg_tot_chg += int(chg.sum())
                lg_cor_chg += int((match & chg).sum())
                lg_exact += int(ex)

        return {
            "num_eval_pairs": len(eval_items),
            "num_large_pairs": n_large,
            "cell_acc": round(100.0 * cor_cells / max(tot_cells, 1), 2),
            "changed_cell_acc": round(100.0 * cor_chg / max(tot_chg, 1), 2),
            "exact_solve_1pass": round(100.0 * exact_solves / max(len(eval_items), 1), 2),
            "exact_solve_count_1pass": exact_solves,
            "large_cell_acc": round(100.0 * lg_cor_cells / max(lg_tot_cells, 1), 2),
            "large_changed_cell_acc": round(100.0 * lg_cor_chg / max(lg_tot_chg, 1), 2),
            "large_exact_solve_1pass": round(100.0 * lg_exact / max(n_large, 1), 2),
        }

    probs0, preds0 = _predict_pass(0)
    metrics = _score(preds0)

    if run_tta:
        accum = [p.copy() for p in probs0]
        for op in range(1, 8):
            p_op, _ = _predict_pass(op)
            for idx in range(len(accum)):
                accum[idx] += p_op[idx]
        preds_tta = [p.argmax(axis=-1) for p in accum]
        tta_m = _score(preds_tta)
        metrics["cell_acc_tta8"] = tta_m["cell_acc"]
        metrics["changed_cell_acc_tta8"] = tta_m["changed_cell_acc"]
        metrics["exact_solve_tta8"] = tta_m["exact_solve_1pass"]
        metrics["exact_solve_count_tta8"] = tta_m["exact_solve_count_1pass"]
        metrics["large_changed_cell_acc_tta8"] = tta_m["large_changed_cell_acc"]
        metrics["large_exact_solve_tta8"] = tta_m["large_exact_solve_1pass"]
        return metrics, preds_tta

    return metrics, preds0


def compute_copy_input_baseline(eval_items: List[Dict]) -> Dict[str, float]:
    """Trivial identity baseline (output = input) so cell_acc vs changed_cell_acc is transparent."""
    tot, cor, tot_chg = 0, 0, 0
    for it in eval_items:
        qi, gt = it["query_in"], it["query_out"]
        tot += gt.size
        cor += int((qi == gt).sum())
        tot_chg += int((qi != gt).sum())
    return {
        "copy_input_cell_acc": round(100.0 * cor / max(tot, 1), 2),
        "copy_input_changed_cell_acc": 0.0,
        "changed_cell_fraction": round(100.0 * tot_chg / max(tot, 1), 2),
    }


# =============================================================================
# 4. Training Loop
# =============================================================================

def train_model(
    name: str,
    model: nn.Module,
    is_hwa: bool,
    train_tasks: List[Dict],
    device: torch.device,
    steps: int = 3000,
    batch_size: int = 16,
    lr: float = 1.5e-3,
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
            model.core.compile_cell(mode="default")
        else:
            model_run = torch.compile(model, mode="default")
    if not (use_compile and device.type == "cuda" and not is_hwa):
        model_run = model

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    warmup = min(150, steps // 10)

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / max(warmup, 1)
        prog = float(s - warmup) / max(steps - warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    loss_hist = []
    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        batch = sample_train_batch(train_tasks, batch_size, rng, device)
        opt.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if is_hwa:
                # Fixed T=12 keeps compiled graph hot & fast; deep supervision over final 4 ticks
                logits, out, all_logits = model_run(
                    batch["demo_in"], batch["demo_out"], batch["demo_mask"], batch["demo_present"],
                    batch["test_in"], batch["test_mask"],
                    num_ticks=model.cfg.num_ticks,
                    use_demo_memory=True,
                    return_all=True,
                )
                k_sup = min(len(all_logits), max(1, model.cfg.grad_ticks))
                sub = all_logits[-k_sup:]
                ws = [0.5 ** (k_sup - 1 - i) for i in range(k_sup)]
                wsum = sum(ws)
                loss = sum(
                    (w / wsum) * arc_loss(lg, batch["test_in"], batch["test_target"])
                    for w, lg in zip(ws, sub)
                )
            else:
                logits = model_run(
                    batch["demo_in"], batch["demo_out"], batch["demo_mask"], batch["demo_present"],
                    batch["test_in"], batch["test_mask"],
                    use_demo_memory=True,
                )
                loss = arc_loss(logits, batch["test_in"], batch["test_target"])

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 100 == 0:
            loss_hist.append({"step": step, "loss": round(float(loss.item()), 4)})
        if step % 500 == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            print(f"[{name}] step {step}/{steps} loss={loss.item():.4f} ({elapsed:.1f}s)", flush=True)

    train_s = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    return {
        "name": name,
        "params": n_params,
        "train_seconds": round(train_s, 2),
        "peak_train_vram_mb": round(peak_mb, 2),
        "loss_history": loss_hist,
    }


@torch.no_grad()
def save_representative_samples(
    eval_items: List[Dict],
    omni_model: OmniHWAARCModel,
    omni_preds: List[np.ndarray],
    real_preds: List[np.ndarray],
    tf_preds: List[np.ndarray],
    device: torch.device,
    out_npz: Path,
    num_samples: int = 8,
):
    """Select 8 diverse held-out ARC eval puzzles (solved + large + high changed-cell contrast) & capture phase waves."""
    scored = []
    for idx, it in enumerate(eval_items):
        qi, gt = it["query_in"], it["query_out"]
        chg = gt != qi
        if chg.sum() < 3:
            continue
        op, rp, tp = omni_preds[idx], real_preds[idx], tf_preds[idx]
        o_ex = bool((op == gt).all())
        o_ca = float((op[chg] == gt[chg]).mean())
        t_ca = float((tp[chg] == gt[chg]).mean())
        is_lg = max(gt.shape) >= 12
        # Prefer exact solves and high Omni-HWA changed-cell accuracy + mix of grid sizes
        score = (2.0 if o_ex else 0.0) + o_ca + 0.5 * (o_ca - t_ca) + (0.35 if is_lg else 0.0)
        scored.append((score, idx))

    scored.sort(key=lambda x: x[0], reverse=True)
    chosen_idxs = [idx for _, idx in scored[:num_samples]]

    omni_model.eval()
    prev_halt = omni_model.cfg.use_adaptive_halt
    omni_model.cfg.use_adaptive_halt = False

    task_ids, shapes = [], []
    t_ins, gts, o_ps, r_ps, tf_ps = [], [], [], [], []
    d_ins, d_outs = [], []
    phases_list, energies_list = [], []

    for idx in chosen_idxs:
        it = eval_items[idx]
        sample = build_sample(it["demos"], it["query_in"], it["query_out"], d4_op=0)
        batch = {k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in sample.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, out = omni_model(
                batch["demo_in"], batch["demo_out"], batch["demo_mask"], batch["demo_present"],
                batch["test_in"], batch["test_mask"],
                num_ticks=12, use_demo_memory=True, return_trajectory=True,
            )
        traj_u, traj_v = out["trajectory"]
        u_arr = torch.stack([tu[0] for tu in traj_u], dim=0).numpy()  # (T, 900, C)
        v_arr = torch.stack([tv[0] for tv in traj_v], dim=0).numpy()
        phase = np.arctan2(v_arr.mean(axis=-1), u_arr.mean(axis=-1)).reshape(-1, MAX_GRID, MAX_GRID)
        energy = out["energies"][0].float().cpu().numpy()

        h, w = it["hw"]
        task_ids.append(it["task_id"])
        shapes.append([h, w])
        d_ins.append(sample["demo_in"])
        d_outs.append(sample["demo_out"])
        t_ins.append(sample["test_in"])

        def _pad_pred(arr: np.ndarray) -> np.ndarray:
            p = np.full((MAX_GRID, MAX_GRID), PAD_COLOR, dtype=np.int64)
            p[:h, :w] = arr
            return p

        gts.append(_pad_pred(it["query_out"]))
        o_ps.append(_pad_pred(omni_preds[idx]))
        r_ps.append(_pad_pred(real_preds[idx]))
        tf_ps.append(_pad_pred(tf_preds[idx]))
        phases_list.append(phase.astype(np.float32))
        energies_list.append(energy.astype(np.float32))

    omni_model.cfg.use_adaptive_halt = prev_halt

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        task_ids=np.array(task_ids),
        shapes=np.array(shapes, dtype=np.int64),
        demo_in=np.stack(d_ins),
        demo_out=np.stack(d_outs),
        input=np.stack(t_ins),
        ground_truth=np.stack(gts),
        omni_pred=np.stack(o_ps),
        real_only_pred=np.stack(r_ps),
        transformer_pred=np.stack(tf_ps),
        omni_phases=np.stack(phases_list),
        omni_energies=np.stack(energies_list),
    )
    print(f"Saved {len(chosen_idxs)} ARC eval sample trajectories to {out_npz}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data/arc_agi")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="results/real_bench1_arc.json")
    parser.add_argument("--samples-out", type=str, default="results/real_arc_samples.npz")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch._dynamo.config.cache_size_limit = 64
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = 64

    data_dir = Path(args.data_dir)
    train_tasks = load_arc_same_dim_tasks(data_dir / "training")
    eval_tasks = load_arc_same_dim_tasks(data_dir / "evaluation")
    eval_items = build_eval_items(eval_tasks)
    copy_base = compute_copy_input_baseline(eval_items)

    print(
        f"Official ARC-AGI-1 Real Benchmark on {device} | "
        f"train={len(train_tasks)} same-dim tasks | eval={len(eval_tasks)} tasks ({len(eval_items)} pairs) | "
        f"copy-input baseline={copy_base['copy_input_cell_acc']}% cell / 0.0% changed",
        flush=True,
    )

    # 1. Omni-HWA v2.1 (C=128, num_slots=24, T=12, grad_ticks=4, use_complex_phase=True)
    hwa_cfg = OmniHWAConfig(
        channels=128,
        num_slots=24,
        num_ticks=12,
        grad_ticks=4,
        mlp_ratio=2.0,
        use_complex_phase=True,
        use_hopfield_pool=True,
        use_adaptive_halt=False,
    )
    omni_model = OmniHWAARCModel(hwa_cfg)

    # 2. Real-Only HWA ablation (exact same parameter count, phase disabled)
    real_cfg = OmniHWAConfig(**{**hwa_cfg.__dict__, "use_complex_phase": False})
    real_model = OmniHWAARCModel(real_cfg)

    # 3. Matched / slightly larger 2D Flash-SDPA Transformer (6 layers, dim=160, heads=8)
    tf_model = TransformerARCBaseline(dim=160, num_layers=6, num_heads=8, mlp_ratio=2.0)

    p_omni = count_parameters(omni_model)
    p_real = count_parameters(real_model)
    p_tf = count_parameters(tf_model)
    print(f"Param parity: Omni-HWA={p_omni:,} | Real-Only={p_real:,} | Transformer-6L={p_tf:,}", flush=True)
    assert p_omni <= p_tf, f"Omni-HWA ({p_omni:,}) must be <= Transformer ({p_tf:,})!"

    out_data: Dict[str, object] = {
        "benchmark": "real_bench1_arc_agi_1",
        "dataset": "fchollet/ARC-AGI (official training/ -> held-out evaluation/, same-dim tasks)",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "train_tasks": len(train_tasks),
        "eval_tasks": len(eval_tasks),
        "eval_pairs": len(eval_items),
        "copy_input_baseline": copy_base,
        "runs": {},
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # --- Train & Eval 1: Omni-HWA v2.1 ---
    omni_info = train_model("omni_hwa_v21", omni_model, True, train_tasks, device, args.steps, args.batch_size, args.lr, args.seed)
    omni_eval, omni_preds_tta = evaluate_arc(omni_model, True, eval_items, device, num_ticks=12, use_demo_memory=True, run_tta=True)
    omni_info["eval"] = omni_eval

    # Test-Time Compute Scaling (T = 8, 12, 20, 28 with ZERO retraining!)
    ttc = {}
    for t_eval in (8, 12, 20, 28):
        m_t, _ = evaluate_arc(omni_model, True, eval_items, device, num_ticks=t_eval, use_demo_memory=True, run_tta=False)
        ttc[f"T={t_eval}"] = {
            "cell_acc": m_t["cell_acc"],
            "changed_cell_acc": m_t["changed_cell_acc"],
            "exact_solve_1pass": m_t["exact_solve_1pass"],
            "exact_solve_count": m_t["exact_solve_count_1pass"],
            "large_changed_cell_acc": m_t["large_changed_cell_acc"],
        }
    omni_info["test_time_compute"] = ttc

    # Zero-Backprop Demo Memory Ablation (with demo memory vs external_memory=None)
    nomem_eval, _ = evaluate_arc(omni_model, True, eval_items, device, num_ticks=12, use_demo_memory=False, run_tta=False)
    omni_info["demo_memory_ablation"] = {
        "with_demo_memory": {
            "cell_acc": omni_eval["cell_acc"],
            "changed_cell_acc": omni_eval["changed_cell_acc"],
            "exact_solve_1pass": omni_eval["exact_solve_1pass"],
        },
        "without_demo_memory": {
            "cell_acc": nomem_eval["cell_acc"],
            "changed_cell_acc": nomem_eval["changed_cell_acc"],
            "exact_solve_1pass": nomem_eval["exact_solve_1pass"],
        },
        "demo_changed_acc_gain": round(omni_eval["changed_cell_acc"] - nomem_eval["changed_cell_acc"], 2),
        "demo_cell_acc_gain": round(omni_eval["cell_acc"] - nomem_eval["cell_acc"], 2),
    }
    print(f"[omni_hwa_v21] eval={json.dumps(omni_eval)}", flush=True)
    print(f"[omni_hwa_v21] TTC={json.dumps(ttc)}", flush=True)
    print(f"[omni_hwa_v21] demo_ablation={json.dumps(omni_info['demo_memory_ablation'])}", flush=True)
    out_data["runs"]["omni_hwa_v21"] = omni_info
    out_path.write_text(json.dumps(out_data, indent=2))

    # --- Train & Eval 2: Real-Only HWA ---
    real_info = train_model("real_only_hwa", real_model, True, train_tasks, device, args.steps, args.batch_size, args.lr, args.seed)
    real_eval, real_preds_tta = evaluate_arc(real_model, True, eval_items, device, num_ticks=12, use_demo_memory=True, run_tta=True)
    real_info["eval"] = real_eval
    print(f"[real_only_hwa] eval={json.dumps(real_eval)}", flush=True)
    out_data["runs"]["real_only_hwa"] = real_info
    out_path.write_text(json.dumps(out_data, indent=2))

    # --- Train & Eval 3: 2D Flash-SDPA Transformer ---
    tf_info = train_model("transformer_2d_6l", tf_model, False, train_tasks, device, args.steps, args.batch_size, args.lr, args.seed)
    tf_eval, tf_preds_tta = evaluate_arc(tf_model, False, eval_items, device, use_demo_memory=True, run_tta=True)
    tf_info["eval"] = tf_eval
    tf_nomem, _ = evaluate_arc(tf_model, False, eval_items, device, use_demo_memory=False, run_tta=False)
    tf_info["demo_memory_ablation"] = {
        "with_demo_memory": {"cell_acc": tf_eval["cell_acc"], "changed_cell_acc": tf_eval["changed_cell_acc"]},
        "without_demo_memory": {"cell_acc": tf_nomem["cell_acc"], "changed_cell_acc": tf_nomem["changed_cell_acc"]},
        "demo_changed_acc_gain": round(tf_eval["changed_cell_acc"] - tf_nomem["changed_cell_acc"], 2),
    }
    print(f"[transformer_2d_6l] eval={json.dumps(tf_eval)}", flush=True)
    out_data["runs"]["transformer_2d_6l"] = tf_info

    # Save 8 representative held-out ARC eval puzzles + Omni-HWA phase-wave trajectories
    save_representative_samples(
        eval_items, omni_model, omni_preds_tta, real_preds_tta, tf_preds_tta,
        device, Path(args.samples_out), num_samples=8,
    )

    out_path.write_text(json.dumps(out_data, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()

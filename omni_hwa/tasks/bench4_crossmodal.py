"""Benchmark 4 (Joint 1D Text + 2D Vision): Cross-Modal Unified Phase Binding.

Task:
  A 2D RGB canvas (16x16 train; 24x24 OOD!) contains 4 colored shapes placed in
  a 2x2 spatial layout (top-left, top-right, bottom-left, bottom-right).
  A 1D text query (`L=6` tokens):
      [FIND, <COLOR>, <SHAPE>, REL, <DIR>, ANS]
  asks the unified model to SIMULTANEOUSLY:
    1. (2D Vision Output): Segment the referred `<COLOR> <SHAPE>` object!
    2. (1D Language Output): Predict the `<COLOR>` of the neighbor object in
       direction `<DIR>` (left/right/above/below) of the referred object!

  Compositional OOD split:
    4 specific (color, shape) combinations are COMPLETELY HELD OUT from training
    (every individual color and every individual shape IS seen, just never
    paired together!), testing true compositional phase binding!
  Canvas OOD split:
    Trained on 16x16 canvases, evaluated on 24x24 canvases!
  Phase Coherence Proof:
    Measures emergent complex phase alignment cos(theta_text_query - theta_target_pixels)
    vs cos(theta_text_query - theta_distractor_pixels) with NO explicit phase loss!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from omni_hwa.baselines import CrossModalTransformerBaseline, count_parameters
from omni_hwa.model import OmniHWAConfig, OmniHWACore, phase_coherence


COLORS = [
    ("red", np.array([0.95, 0.20, 0.20], dtype=np.float32)),
    ("green", np.array([0.18, 0.90, 0.30], dtype=np.float32)),
    ("blue", np.array([0.22, 0.50, 0.98], dtype=np.float32)),
    ("yellow", np.array([0.98, 0.85, 0.15], dtype=np.float32)),
    ("cyan", np.array([0.15, 0.92, 0.95], dtype=np.float32)),
    ("magenta", np.array([0.95, 0.25, 0.88], dtype=np.float32)),
]
SHAPES = ["circle", "square", "cross", "triangle"]
DIRS = ["horizontal", "vertical"]  # neighbor in same row vs same column (unambiguous in 2x2 layout!)

# Held-out compositional pairs (never seen together in training!)
HELDOUT_PAIRS: Set[Tuple[int, int]] = {(0, 3), (1, 1), (4, 0), (5, 2)}

# Vocab layout:
# 0..5: color tokens
# 6..9: shape tokens
# 10..11: dir tokens (horizontal, vertical)
# 12: FIND, 13: REL, 14: ANS
VOCAB_SIZE = 15
NUM_COLORS = 6


def _draw_shape(canvas: np.ndarray, cy: int, cx: int, shape: str, color: np.ndarray, rad: int):
    h, w, _ = canvas.shape
    mask = np.zeros((h, w), dtype=np.float32)
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            y, x = cy + dy, cx + dx
            if not (0 <= y < h and 0 <= x < w):
                continue
            hit = False
            if shape == "circle":
                hit = (dy * dy + dx * dx) <= rad * rad + 0.5
            elif shape == "square":
                hit = abs(dy) <= rad and abs(dx) <= rad
            elif shape == "cross":
                hit = abs(dy) <= max(1, rad // 2) or abs(dx) <= max(1, rad // 2)
            elif shape == "triangle":
                hit = (dy >= -rad) and (abs(dx) <= (dy + rad) // 2 + 1)
            if hit:
                canvas[y, x] = color
                mask[y, x] = 1.0
    return mask


def generate_scene(
    size: int,
    rng: np.random.Generator,
    ood_compositional: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Generate one (text_ids, rgb_canvas, target_mask, qa_color_label) sample."""
    canvas = np.full((size, size, 3), 0.05, dtype=np.float32)
    rad = max(2, size // 8)
    # 2x2 slot centers with small jitter
    q1 = size // 4
    q3 = (3 * size) // 4
    centers = [
        (q1 + int(rng.integers(-1, 2)), q1 + int(rng.integers(-1, 2))),  # 0: TL
        (q1 + int(rng.integers(-1, 2)), q3 + int(rng.integers(-1, 2))),  # 1: TR
        (q3 + int(rng.integers(-1, 2)), q1 + int(rng.integers(-1, 2))),  # 2: BL
        (q3 + int(rng.integers(-1, 2)), q3 + int(rng.integers(-1, 2))),  # 3: BR
    ]

    all_pairs = [(c, s) for c in range(len(COLORS)) for s in range(len(SHAPES))]
    train_pairs = [p for p in all_pairs if p not in HELDOUT_PAIRS]
    heldout_list = list(HELDOUT_PAIRS)

    # Choose 4 distinct (color, shape) objects with distinct colors so QA is unambiguous
    if ood_compositional:
        ref_pair = heldout_list[int(rng.integers(0, len(heldout_list)))]
        others = [p for p in train_pairs if p[0] != ref_pair[0]]
        chosen = [ref_pair]
        used_colors = {ref_pair[0]}
        rng.shuffle(others)
        for p in others:
            if p[0] not in used_colors:
                chosen.append(p)
                used_colors.add(p[0])
            if len(chosen) == 4:
                break
        perm = rng.permutation(4)
        objs = [chosen[i] for i in perm]
        ref_slot = int(np.where(perm == 0)[0][0])
    else:
        rng.shuffle(train_pairs)
        objs = []
        used_colors = set()
        for p in train_pairs:
            if p[0] not in used_colors:
                objs.append(p)
                used_colors.add(p[0])
            if len(objs) == 4:
                break
        ref_slot = int(rng.integers(0, 4))

    masks = []
    for idx, (ci, si) in enumerate(objs):
        cy, cx = centers[idx]
        m = _draw_shape(canvas, cy, cx, SHAPES[si], COLORS[ci][1], rad)
        masks.append(m)

    rel_dir = int(rng.integers(0, 2))  # 0=horizontal (same row), 1=vertical (same col)
    if rel_dir == 0:
        nbr_slot = ref_slot ^ 1  # 0<->1, 2<->3
    else:
        nbr_slot = ref_slot ^ 2  # 0<->2, 1<->3

    ref_color, ref_shape = objs[ref_slot]
    qa_color = objs[nbr_slot][0]

    text_ids = np.array([12, ref_color, 6 + ref_shape, 13, 10 + rel_dir, 14], dtype=np.int64)
    return text_ids, canvas.transpose(2, 0, 1), masks[ref_slot], qa_color


def make_crossmodal_dataset(n: int, size: int, seed: int, ood_compositional: bool = False):
    rng = np.random.default_rng(seed)
    txts, imgs, masks, labels = [], [], [], []
    for _ in range(n):
        t, im, m, y = generate_scene(size, rng, ood_compositional=ood_compositional)
        txts.append(t)
        imgs.append(im)
        masks.append(m)
        labels.append(y)
    return (
        torch.from_numpy(np.stack(txts)),
        torch.from_numpy(np.stack(imgs)),
        torch.from_numpy(np.stack(masks)).unsqueeze(1),
        torch.tensor(labels, dtype=torch.long),
    )


class OmniHWACrossModalModel(nn.Module):
    """Unified Omni-HWA processing 1D text + 2D vision in ONE shared wave field!"""

    def __init__(self, vocab_size: int, vis_channels: int, qa_classes: int, cfg: OmniHWAConfig):
        super().__init__()
        self.cfg = cfg
        c = cfg.channels
        self.text_embed = nn.Embedding(vocab_size, 2 * c)
        self.vis_proj = nn.Linear(vis_channels, 2 * c)
        self.mod_embed = nn.Parameter(torch.randn(2, 2 * c) * 0.05)
        self.core = OmniHWACore(cfg)
        self.seg_head = nn.Linear(2 * c, 1)
        self.qa_head = nn.Linear(2 * c, qa_classes)

    def forward(
        self,
        text_ids: torch.Tensor,
        vis_grid: torch.Tensor,
        num_ticks: int | None = None,
        return_all: bool = False,
    ):
        b, l = text_ids.shape
        _, ch, h, w = vis_grid.shape
        tx = self.text_embed(text_ids) + self.mod_embed[0]
        vx = self.vis_proj(vis_grid.permute(0, 2, 3, 1).reshape(b, h * w, ch)) + self.mod_embed[1]
        x = torch.cat([tx, vx], dim=1)
        u_in, v_in = x.chunk(2, dim=-1)

        out = self.core(
            u_in,
            v_in,
            geometry="joint",
            grid_hw=(h, w),
            text_len=l,
            num_ticks=num_ticks,
            return_all_states=return_all,
        )
        u, v = out["u"], out["v"]
        feat = torch.cat([u, v], dim=-1)
        tx_out = feat[:, :l]
        vx_out = feat[:, l:]
        seg_logits = self.seg_head(vx_out).reshape(b, 1, h, w)
        qa_logits = self.qa_head(tx_out[:, -1])  # ANS token readout

        if return_all and out["all_states"] is not None:
            all_preds = []
            for su, sv in out["all_states"]:
                sf = torch.cat([su, sv], dim=-1)
                all_preds.append((self.seg_head(sf[:, l:]).reshape(b, 1, h, w), self.qa_head(sf[:, l - 1])))
            return seg_logits, qa_logits, out, all_preds
        return seg_logits, qa_logits, out


def evaluate_crossmodal(
    model: nn.Module,
    is_hwa: bool,
    eval_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    model.eval()
    results = {}
    with torch.no_grad():
        for key, (txts, imgs, masks, labels) in eval_sets.items():
            txts_d = txts.to(device)
            imgs_d = imgs.to(device)
            masks_d = masks.to(device)
            labels_d = labels.to(device)

            seg_list, qa_list = [], []
            coh_target_list, coh_distract_list = [], []
            ticks_used = []

            for i in range(0, len(txts_d), 64):
                tb = txts_d[i: i + 64]
                ib = imgs_d[i: i + 64]
                mb = masks_d[i: i + 64]
                if is_hwa:
                    seg_lg, qa_lg, out = model(tb, ib, num_ticks=14)
                    ticks_used.append(float(out["ticks_used"]))
                    # Measure emergent cross-modal phase coherence between referred text tokens (pos 1,2)
                    # and target object pixels vs non-target foreground distractor pixels!
                    l = tb.shape[1]
                    u_txt = out["u"][:, 1:3].mean(dim=1, keepdim=True)  # (B, 1, C)
                    v_txt = out["v"][:, 1:3].mean(dim=1, keepdim=True)
                    u_vis = out["u"][:, l:]  # (B, H*W, C)
                    v_vis = out["v"][:, l:]
                    coh = phase_coherence(u_txt.expand_as(u_vis), v_txt.expand_as(v_vis), u_vis, v_vis)  # (B, H*W)
                    tgt_flat = mb.reshape(mb.shape[0], -1) > 0.5
                    fg_flat = (ib.max(dim=1).values.reshape(ib.shape[0], -1) > 0.15) & (~tgt_flat)
                    if tgt_flat.any() and fg_flat.any():
                        coh_target_list.append(float(coh[tgt_flat].mean().item()))
                        coh_distract_list.append(float(coh[fg_flat].mean().item()))
                else:
                    seg_lg, qa_lg = model(tb, ib)
                seg_list.append(seg_lg)
                qa_list.append(qa_lg)

            seg_all = torch.cat(seg_list, dim=0)
            qa_all = torch.cat(qa_list, dim=0)
            preds = (torch.sigmoid(seg_all) > 0.5).float()
            tp = (preds * masks_d).sum(dim=(1, 2, 3))
            fp = (preds * (1.0 - masks_d)).sum(dim=(1, 2, 3))
            fn = ((1.0 - preds) * masks_d).sum(dim=(1, 2, 3))
            seg_iou = (tp / (tp + fp + fn + 1e-6)).mean().item() * 100.0
            qa_acc = (qa_all.argmax(dim=-1) == labels_d).float().mean().item() * 100.0

            entry = {
                "seg_iou": round(seg_iou, 2),
                "qa_acc": round(qa_acc, 2),
            }
            if is_hwa and coh_target_list:
                ct = float(np.mean(coh_target_list))
                cd = float(np.mean(coh_distract_list))
                entry["phase_coh_target"] = round(ct, 4)
                entry["phase_coh_distractor"] = round(cd, 4)
                entry["phase_binding_gap"] = round(ct - cd, 4)
                entry["avg_ticks"] = round(float(np.mean(ticks_used)), 2)
            results[key] = entry
    return results


def train_and_eval(
    name: str,
    model: nn.Module,
    is_hwa: bool,
    train_data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    eval_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
    steps: int = 1200,
    batch_size: int = 64,
    lr: float = 2e-3,
    seed: int = 42,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = model.to(device)
    n_params = count_parameters(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    txts, imgs, masks, labels = [x.to(device) for x in train_data]
    n_train = len(txts)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()
    loss_hist = []

    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n_train, (batch_size,), device=device)
        tb, ib, mb, yb = txts[idx], imgs[idx], masks[idx], labels[idx]

        opt.zero_grad(set_to_none=True)
        if is_hwa:
            t_cur = int(rng.integers(10, 15))
            seg_lg, qa_lg, out, all_preds = model(tb, ib, num_ticks=t_cur, return_all=True)
            k_sup = min(len(all_preds), max(1, model.cfg.grad_ticks))
            sub = all_preds[-k_sup:]
            weights = [0.55 ** (k_sup - 1 - i) for i in range(k_sup)]
            wsum = sum(weights)
            loss = torch.tensor(0.0, device=device)
            for w, (sl, ql) in zip(weights, sub):
                l_seg = F.binary_cross_entropy_with_logits(sl, mb, pos_weight=torch.tensor(4.0, device=device))
                l_qa = F.cross_entropy(ql, yb)
                loss = loss + (w / wsum) * (l_seg + l_qa)
        else:
            seg_lg, qa_lg = model(tb, ib)
            l_seg = F.binary_cross_entropy_with_logits(seg_lg, mb, pos_weight=torch.tensor(4.0, device=device))
            l_qa = F.cross_entropy(qa_lg, yb)
            loss = l_seg + l_qa

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 50 == 0 or step == 1:
            loss_hist.append({"step": step, "loss": round(float(loss.item()), 4)})
        if step % 300 == 0 or step == steps:
            print(f"[{name}] step {step}/{steps} loss={loss.item():.4f}", flush=True)

    train_s = time.perf_counter() - t_start
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )
    eval_res = evaluate_crossmodal(model, is_hwa, eval_sets, device)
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
    parser.add_argument("--steps", type=int, default=1400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="results/bench4_crossmodal_v2.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Benchmark 4 (Cross-Modal 1D+2D Phase Binding) on {device}", flush=True)

    train_data = make_crossmodal_dataset(6000, size=16, seed=args.seed, ood_compositional=False)
    eval_sets = {
        "id_16x16": make_crossmodal_dataset(512, size=16, seed=args.seed + 101, ood_compositional=False),
        "ood_comp_16x16": make_crossmodal_dataset(512, size=16, seed=args.seed + 202, ood_compositional=True),
        "ood_canvas_24x24": make_crossmodal_dataset(256, size=24, seed=args.seed + 303, ood_compositional=False),
    }

    hwa_cfg = OmniHWAConfig(
        channels=72,
        num_slots=20,
        num_ticks=12,
        grad_ticks=4,
        mlp_ratio=2.0,
        use_complex_phase=True,
        use_hopfield_pool=True,
        use_adaptive_halt=True,
        halt_threshold=0.015,
        min_ticks=5,
    )
    hwa_full = OmniHWACrossModalModel(VOCAB_SIZE, 3, NUM_COLORS, hwa_cfg)
    tf_model = CrossModalTransformerBaseline(
        vocab_size=VOCAB_SIZE,
        vis_channels=3,
        qa_classes=NUM_COLORS,
        dim=128,
        num_layers=3,
        num_heads=4,
        mlp_ratio=1.75,
        max_text=8,
        max_grid=16,
    )

    cfg_real = OmniHWAConfig(**{**hwa_cfg.__dict__, "use_complex_phase": False})
    hwa_real = OmniHWACrossModalModel(VOCAB_SIZE, 3, NUM_COLORS, cfg_real)

    cfg_nopool = OmniHWAConfig(**{**hwa_cfg.__dict__, "use_hopfield_pool": False})
    hwa_nopool = OmniHWACrossModalModel(VOCAB_SIZE, 3, NUM_COLORS, cfg_nopool)

    print(
        f"Param parity: Omni-HWA={count_parameters(hwa_full):,} vs CrossModal-TF={count_parameters(tf_model):,}",
        flush=True,
    )

    out_data = {
        "benchmark": "bench4_crossmodal",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "steps": args.steps,
        "runs": {},
    }

    out_data["runs"]["omni_hwa"] = train_and_eval(
        "omni_hwa", hwa_full, True, train_data, eval_sets, device, steps=args.steps, batch_size=args.batch_size, seed=args.seed
    )
    out_data["runs"]["transformer_xmodal"] = train_and_eval(
        "transformer_xmodal", tf_model, False, train_data, eval_sets, device, steps=args.steps, batch_size=args.batch_size, seed=args.seed
    )
    out_data["runs"]["ablation_real_only"] = train_and_eval(
        "ablation_real_only", hwa_real, True, train_data, eval_sets, device, steps=args.steps, batch_size=args.batch_size, seed=args.seed
    )
    out_data["runs"]["ablation_no_hopfield"] = train_and_eval(
        "ablation_no_hopfield", hwa_nopool, True, train_data, eval_sets, device, steps=args.steps, batch_size=args.batch_size, seed=args.seed
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_data, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()

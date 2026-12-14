"""Benchmark 2 (2D): Spatial Shortest-Path Maze Reasoning + OOD Grid Scaling + Adaptive Ticks.

Task:
  Given a 2D maze grid with 3 input channels [is_wall, is_start, is_goal],
  predict the exact binary shortest path mask from start to goal.

  Trained STRICTLY on 12x12 mazes.
  Evaluated on:
    - ID:  12x12 (T=20)
    - OOD: 20x20 (2.8x cells; tested at T=20 and T=44 adaptive ticks)
    - OOD: 32x32 (7.1x cells; tested at T=20 and T=72 adaptive ticks)

  Also saves full per-tick complex phase trajectories (u, v, energy, probs) on
  an OOD 20x20 maze so we can render the phase-wave "thinking" GIF!
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from omni_hwa.baselines import ViT2DBaseline, count_parameters
from omni_hwa.model import OmniHWAConfig, OmniHWACore


def generate_maze(size: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a connected 2D maze with guaranteed unique-ish shortest path.

    Returns:
        inp: (3, H, W) float32 [wall, start, goal]
        path: (H, W) float32 binary shortest path (excluding walls, including start & goal)
    """
    # Use recursive backtracker on odd coordinates + mild braiding so mazes have loops & dead ends
    grid = np.ones((size, size), dtype=np.float32)  # 1 = wall, 0 = open
    # Carve cells starting at (1, 1)
    start_r, start_c = 1, 1
    grid[start_r, start_c] = 0.0
    stack = [(start_r, start_c)]
    dirs = [(-2, 0), (2, 0), (0, -2), (0, 2)]

    while stack:
        r, c = stack[-1]
        order = rng.permutation(4)
        carved = False
        for idx in order:
            dr, dc = dirs[idx]
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size and grid[nr, nc] == 1.0:
                grid[r + dr // 2, c + dc // 2] = 0.0
                grid[nr, nc] = 0.0
                stack.append((nr, nc))
                carved = True
                break
        if not carved:
            stack.pop()

    # Open a few extra random walls (8%) to create multiple candidate routes (requires true shortest-path!)
    for r in range(1, size - 1):
        for c in range(1, size - 1):
            if grid[r, c] == 1.0 and rng.random() < 0.08:
                open_nbrs = (
                    (grid[r - 1, c] == 0.0)
                    + (grid[r + 1, c] == 0.0)
                    + (grid[r, c - 1] == 0.0)
                    + (grid[r, c + 1] == 0.0)
                )
                if open_nbrs >= 2:
                    grid[r, c] = 0.0

    open_cells = np.argwhere(grid == 0.0)
    # Pick start randomly, then BFS to pick a far-away goal (top 35% distance quantile)
    s_idx = int(rng.integers(0, len(open_cells)))
    sr, sc = int(open_cells[s_idx, 0]), int(open_cells[s_idx, 1])

    dist = np.full((size, size), -1, dtype=np.int32)
    parent = {}
    q = deque([(sr, sc)])
    dist[sr, sc] = 0
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size and grid[nr, nc] == 0.0 and dist[nr, nc] == -1:
                dist[nr, nc] = dist[r, c] + 1
                parent[(nr, nc)] = (r, c)
                q.append((nr, nc))

    reachable = np.argwhere(dist > 0)
    dists = dist[reachable[:, 0], reachable[:, 1]]
    cutoff = np.percentile(dists, 65)
    far_cells = reachable[dists >= cutoff]
    g_idx = int(rng.integers(0, len(far_cells)))
    gr, gc = int(far_cells[g_idx, 0]), int(far_cells[g_idx, 1])

    # Trace exact shortest path
    path = np.zeros((size, size), dtype=np.float32)
    cur = (gr, gc)
    while cur != (sr, sc):
        path[cur[0], cur[1]] = 1.0
        cur = parent[cur]
    path[sr, sc] = 1.0

    inp = np.zeros((3, size, size), dtype=np.float32)
    inp[0] = grid
    inp[1, sr, sc] = 1.0
    inp[2, gr, gc] = 1.0
    return inp, path


def make_dataset(n: int, size: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for _ in range(n):
        x, y = generate_maze(size, rng)
        xs.append(x)
        ys.append(y)
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


class OmniHWA2DMazeModel(nn.Module):
    """Unified Omni-HWA wrapped for 2D resolution-agnostic spatial reasoning."""

    def __init__(self, in_channels: int, cfg: OmniHWAConfig):
        super().__init__()
        self.cfg = cfg
        c = cfg.channels
        self.in_proj = nn.Linear(in_channels, 2 * c)
        self.core = OmniHWACore(cfg)
        self.head = nn.Linear(2 * c, 1)

    def forward(
        self,
        grid: torch.Tensor,
        num_ticks: int | None = None,
        return_all: bool = False,
        return_trajectory: bool = False,
    ):
        # grid: (B, 3, H, W)
        b, ch, h, w = grid.shape
        x = self.in_proj(grid.permute(0, 2, 3, 1).reshape(b, h * w, ch))
        u_in, v_in = x.chunk(2, dim=-1)
        out = self.core(
            u_in,
            v_in,
            geometry="2d",
            grid_hw=(h, w),
            num_ticks=num_ticks,
            return_all_states=return_all,
            return_trajectory=return_trajectory,
        )
        logits = self.head(torch.cat([out["u"], out["v"]], dim=-1)).reshape(b, h, w)
        if return_all and out["all_states"] is not None:
            all_logits = [
                self.head(torch.cat([su, sv], dim=-1)).reshape(b, h, w)
                for (su, sv) in out["all_states"]
            ]
            return logits, out, all_logits
        return logits, out


def maze_metrics(logits: torch.Tensor, targets: torch.Tensor, walls: torch.Tensor) -> Dict[str, float]:
    """Compute F1, IoU, exact maze solve rate, and open-cell accuracy."""
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float() * (1.0 - walls)  # mask out walls fairly for both models
    tp = (preds * targets).sum(dim=(1, 2))
    fp = (preds * (1.0 - targets)).sum(dim=(1, 2))
    fn = ((1.0 - preds) * targets).sum(dim=(1, 2))
    f1 = (2 * tp / (2 * tp + fp + fn + 1e-6)).mean().item()
    iou = (tp / (tp + fp + fn + 1e-6)).mean().item()
    # Exact solve: every path cell predicted correctly (F1 >= 0.999)
    exact = ((fp == 0) & (fn == 0)).float().mean().item()
    return {
        "path_f1": round(f1 * 100.0, 2),
        "path_iou": round(iou * 100.0, 2),
        "exact_solve": round(exact * 100.0, 2),
    }


def evaluate_maze(
    model: nn.Module,
    is_hwa: bool,
    eval_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    tick_schedule: Dict[str, List[int]],
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    model.eval()
    results = {}
    with torch.no_grad():
        for key, (xs, ys) in eval_sets.items():
            xs_d = xs.to(device)
            ys_d = ys.to(device)
            walls = xs_d[:, 0]

            if is_hwa:
                for t_eval in tick_schedule[key]:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    # Batch evaluate in chunks of 64
                    all_logits = []
                    ticks_used = []
                    for i in range(0, len(xs_d), 64):
                        lg, out = model(xs_d[i: i + 64], num_ticks=t_eval)
                        all_logits.append(lg)
                        ticks_used.append(float(out["ticks_used"]))
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(len(xs_d), 1)
                    logits = torch.cat(all_logits, dim=0)
                    m = maze_metrics(logits, ys_d, walls)
                    m["avg_ticks"] = round(float(np.mean(ticks_used)), 2)
                    m["ms_per_maze"] = round(dt_ms, 3)
                    results[f"{key}_T{t_eval}"] = m
            else:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                all_logits = []
                for i in range(0, len(xs_d), 64):
                    lg = model(xs_d[i: i + 64]).squeeze(1)
                    all_logits.append(lg)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0 / max(len(xs_d), 1)
                logits = torch.cat(all_logits, dim=0)
                m = maze_metrics(logits, ys_d, walls)
                m["avg_ticks"] = 0.0
                m["ms_per_maze"] = round(dt_ms, 3)
                results[key] = m
    return results


def bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=torch.tensor(3.0, device=logits.device))
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2))
    dice = 1.0 - (2.0 * inter + 1.0) / (probs.sum(dim=(1, 2)) + targets.sum(dim=(1, 2)) + 1.0)
    return bce + 0.5 * dice.mean()


def train_and_eval(
    name: str,
    model: nn.Module,
    is_hwa: bool,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    eval_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    steps: int = 1200,
    batch_size: int = 64,
    lr: float = 2e-3,
    seed: int = 42,
    use_deep_sup: bool = True,
    dump_viz_path: str | None = None,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = model.to(device)
    n_params = count_parameters(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    train_x = train_x.to(device)
    train_y = train_y.to(device)
    n_train = len(train_x)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()
    loss_hist = []

    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n_train, (batch_size,), device=device)
        xb = train_x[idx]
        yb = train_y[idx]

        opt.zero_grad(set_to_none=True)
        if is_hwa:
            # Variable settling depth teaches fixed-point convergence for OOD T=44/72 scaling!
            t_cur = int(rng.integers(16, 25))
            if use_deep_sup:
                logits, out, all_logits = model(xb, num_ticks=t_cur, return_all=True)
                k_sup = min(len(all_logits), max(1, model.cfg.grad_ticks))
                sub = all_logits[-k_sup:]
                weights = [0.55 ** (k_sup - 1 - i) for i in range(k_sup)]
                wsum = sum(weights)
                loss = sum((w / wsum) * bce_dice_loss(lg, yb) for w, lg in zip(weights, sub))
            else:
                logits, out = model(xb, num_ticks=t_cur, return_all=False)
                loss = bce_dice_loss(logits, yb)
        else:
            logits = model(xb).squeeze(1)
            loss = bce_dice_loss(logits, yb)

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

    tick_sched = {"12x12": [20], "20x20": [20, 44], "32x32": [20, 72]}
    eval_res = evaluate_maze(model, is_hwa, eval_sets, tick_sched, device)
    print(f"[{name}] params={n_params:,} train={train_s:.1f}s eval={json.dumps(eval_res)}", flush=True)

    # Optionally save full per-tick phase-wave trajectory on an OOD 20x20 maze for GIF rendering!
    if dump_viz_path and is_hwa:
        model.eval()
        with torch.no_grad():
            # Disable early halt temporarily to capture full smooth wave relaxation
            prev_halt = model.cfg.use_adaptive_halt
            model.cfg.use_adaptive_halt = False
            x20, y20 = eval_sets["20x20"]
            # Pick a complex maze with long path
            path_lens = y20.sum(dim=(1, 2))
            best_idx = int(torch.argmax(path_lens).item())
            sample_x = x20[best_idx: best_idx + 1].to(device)
            sample_y = y20[best_idx].numpy()
            logits, out, all_logits = model(sample_x, num_ticks=44, return_all=True, return_trajectory=True)
            model.cfg.use_adaptive_halt = prev_halt

            traj_u, traj_v = out["trajectory"]
            # Stack: (T, H*W, C)
            u_arr = torch.stack([tu[0] for tu in traj_u], dim=0).numpy()
            v_arr = torch.stack([tv[0] for tv in traj_v], dim=0).numpy()
            prob_arr = torch.stack([torch.sigmoid(lg[0]).cpu() for lg in all_logits], dim=0).numpy()
            energies = out["energies"][0].cpu().numpy()

            # Compute dominant phase (first principal oscillator pair) & amplitude maps
            amp = np.sqrt(u_arr ** 2 + v_arr ** 2).mean(axis=-1).reshape(-1, 20, 20)
            # Circular mean phase across top-variance oscillator channels
            phase = np.arctan2(v_arr.mean(axis=-1), u_arr.mean(axis=-1)).reshape(-1, 20, 20)
            # Local phase coherence map (how aligned each cell's phase is across channels)
            inv_r = 1.0 / np.sqrt(u_arr ** 2 + v_arr ** 2 + 1e-6)
            coh = np.sqrt((u_arr * inv_r).mean(axis=-1) ** 2 + (v_arr * inv_r).mean(axis=-1) ** 2).reshape(-1, 20, 20)

            Path(dump_viz_path).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                dump_viz_path,
                maze_inp=x20[best_idx].numpy(),
                maze_gt=sample_y,
                probs=prob_arr,
                phase=phase,
                amp=amp,
                coherence=coh,
                energies=energies,
            )
            print(f"Saved phase-wave trajectory to {dump_viz_path}", flush=True)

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
    parser.add_argument("--out", type=str, default="results/bench2_2d_maze_v2.json")
    parser.add_argument("--viz-out", type=str, default="results/maze_phase_wave_v2.npz")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Benchmark 2 (2D Maze + OOD Grid Scaling) on {device}", flush=True)

    print("Generating mazes (train 12x12, eval 12x12 / 20x20 / 32x32)...", flush=True)
    train_x, train_y = make_dataset(4000, size=12, seed=args.seed)
    eval_sets = {
        "12x12": make_dataset(256, size=12, seed=args.seed + 101),
        "20x20": make_dataset(256, size=20, seed=args.seed + 202),
        "32x32": make_dataset(128, size=32, seed=args.seed + 303),
    }

    # 1. Full Omni-HWA (2D) — ~405K params
    hwa_cfg = OmniHWAConfig(
        channels=72,
        num_slots=16,
        num_ticks=20,
        grad_ticks=6,
        mlp_ratio=2.0,
        use_complex_phase=True,
        use_hopfield_pool=True,
        use_adaptive_halt=True,
        halt_threshold=0.015,
        min_ticks=6,
    )
    hwa_full = OmniHWA2DMazeModel(3, hwa_cfg)

    # 2. Parameter-matched 2D Vision Transformer (ViT, 3 layers)
    vit_model = ViT2DBaseline(
        in_channels=3,
        out_classes=1,
        dim=128,
        num_layers=3,
        num_heads=4,
        mlp_ratio=1.75,
        max_grid=12,
    )

    # 3. Ablations
    cfg_real = OmniHWAConfig(**{**hwa_cfg.__dict__, "use_complex_phase": False})
    hwa_real = OmniHWA2DMazeModel(3, cfg_real)

    cfg_nopool = OmniHWAConfig(**{**hwa_cfg.__dict__, "use_hopfield_pool": False})
    hwa_nopool = OmniHWA2DMazeModel(3, cfg_nopool)

    cfg_fixed = OmniHWAConfig(**{**hwa_cfg.__dict__, "use_adaptive_halt": False})
    hwa_fixed = OmniHWA2DMazeModel(3, cfg_fixed)

    print(
        f"Param parity: Omni-HWA={count_parameters(hwa_full):,} vs ViT-2D={count_parameters(vit_model):,}",
        flush=True,
    )

    out_data = {
        "benchmark": "bench2_2d_maze",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "steps": args.steps,
        "train_grid": "12x12",
        "runs": {},
    }

    out_data["runs"]["omni_hwa"] = train_and_eval(
        "omni_hwa", hwa_full, True, train_x, train_y, eval_sets, device,
        steps=args.steps, batch_size=args.batch_size, lr=2e-3, seed=args.seed,
        use_deep_sup=True, dump_viz_path=args.viz_out,
    )
    out_data["runs"]["vit_2d"] = train_and_eval(
        "vit_2d", vit_model, False, train_x, train_y, eval_sets, device,
        steps=args.steps, batch_size=args.batch_size, lr=2e-3, seed=args.seed,
    )
    out_data["runs"]["ablation_real_only"] = train_and_eval(
        "ablation_real_only", hwa_real, True, train_x, train_y, eval_sets, device,
        steps=args.steps, batch_size=args.batch_size, lr=2e-3, seed=args.seed,
        use_deep_sup=True,
    )
    out_data["runs"]["ablation_no_hopfield"] = train_and_eval(
        "ablation_no_hopfield", hwa_nopool, True, train_x, train_y, eval_sets, device,
        steps=args.steps, batch_size=args.batch_size, lr=2e-3, seed=args.seed,
        use_deep_sup=True,
    )
    out_data["runs"]["ablation_fixed_ticks"] = train_and_eval(
        "ablation_fixed_ticks", hwa_fixed, True, train_x, train_y, eval_sets, device,
        steps=args.steps, batch_size=args.batch_size, lr=2e-3, seed=args.seed,
        use_deep_sup=False,
    )

    # Also save ViT's OOD 20x20 prediction on the exact same maze for side-by-side comparison!
    if Path(args.viz_out).exists():
        viz = dict(np.load(args.viz_out))
        x20, y20 = eval_sets["20x20"]
        best_idx = int(torch.argmax(y20.sum(dim=(1, 2))).item())
        vit_model.eval()
        with torch.no_grad():
            vit_prob = torch.sigmoid(vit_model(x20[best_idx: best_idx + 1].to(device)).squeeze(1)[0]).cpu().numpy()
        viz["vit_prob"] = vit_prob
        np.savez_compressed(args.viz_out, **viz)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_data, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()

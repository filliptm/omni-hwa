"""Render high-DPI dark-mode benchmark charts & animated phase-wave / self-healing GIFs."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image


BG = "#0b0f17"
PANEL = "#121826"
BORDER = "#243047"
TEXT = "#e6edf7"
MUTED = "#8fa3bf"
CYAN = "#38bdf8"
VIOLET = "#a78bfa"
GOLD = "#fbbf24"
EMERALD = "#34d399"
CORAL = "#fb7185"
ORANGE = "#fb923c"


def _style_ax(ax):
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
        spine.set_linewidth(1.0)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    ax.grid(True, color=BORDER, alpha=0.45, linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)


def render_benchmark_hero(results_dir: Path, out_path: Path):
    b1 = json.loads((results_dir / "bench1_1d_recall.json").read_text())
    b2 = json.loads((results_dir / "bench2_2d_maze.json").read_text())
    b3 = json.loads((results_dir / "bench3_video_world.json").read_text())
    b4 = json.loads((results_dir / "bench4_crossmodal.json").read_text())

    fig = plt.figure(figsize=(16, 10.5), dpi=200, facecolor=BG)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.22, left=0.06, right=0.97, top=0.89, bottom=0.07)

    fig.suptitle(
        "Omni-HWA vs Parameter-Matched 3-Layer Transformers — 4-Modality Proof-of-Concept",
        fontsize=15.5, fontweight="bold", color=TEXT, y=0.965,
    )
    fig.text(
        0.5, 0.928,
        "Measured on 4x NVIDIA GB10 (DGX Sparks, PyTorch 2.14+cu130)  |  Unified ~450K-param Weight-Tied Cell vs ~475K-param Modern Transformers",
        ha="center", fontsize=9.8, color=MUTED,
    )

    # --- Panel 1: 1D Long-Range Recall + OOD Length Extrapolation ---
    ax1 = fig.add_subplot(gs[0, 0])
    _style_ax(ax1)
    lens = [128, 256, 512, 1024]
    x_pos = np.arange(len(lens))
    keys = [f"L={l}" for l in lens]

    hwa_1d = [b1["runs"]["omni_hwa"]["eval"][k]["acc_all"] for k in keys]
    tf_1d = [b1["runs"]["transformer_rope"]["eval"][k]["acc_all"] for k in keys]
    real_1d = [b1["runs"]["ablation_real_only"]["eval"][k]["acc_all"] for k in keys]
    nopool_1d = [b1["runs"]["ablation_no_hopfield"]["eval"][k]["acc_all"] for k in keys]

    ax1.plot(x_pos, hwa_1d, "-o", color=CYAN, linewidth=2.6, markersize=7, label="Omni-HWA (Full, O(N*K))")
    ax1.plot(x_pos, tf_1d, "-s", color=CORAL, linewidth=2.4, markersize=6.5, label="RoPE Transformer 3L (O(N^2))")
    ax1.plot(x_pos, real_1d, "--^", color=VIOLET, linewidth=1.7, markersize=5.5, alpha=0.85, label="Ablation: Real-Only (No Phase)")
    ax1.plot(x_pos, nopool_1d, ":d", color=GOLD, linewidth=1.7, markersize=5.5, alpha=0.85, label="Ablation: No Hopfield Pool")

    for xi, (yh, yt) in enumerate(zip(hwa_1d, tf_1d)):
        ax1.annotate(f"{yh:.1f}%", (xi, yh), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color=CYAN, fontweight="bold")
        off = -14 if abs(yh - yt) < 12 else -12
        ax1.annotate(f"{yt:.1f}%", (xi, yt), textcoords="offset points", xytext=(0, off), ha="center", fontsize=8, color=CORAL)

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["128\n(Train ID)", "256\n(2x OOD)", "512\n(4x OOD)", "1024\n(8x OOD)"])
    ax1.set_ylim(-5, 114)
    ax1.set_ylabel("Query Accuracy (%)")
    ax1.set_title("1. 1D Associative Recall & 2-Hop Logic (OOD Length Scaling)", fontsize=11, fontweight="bold", pad=10)
    ax1.legend(loc="lower left", frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=7.8, labelcolor=TEXT)

    # --- Panel 2: 2D Spatial Maze OOD Grid Scaling & Adaptive Ticks ---
    ax2 = fig.add_subplot(gs[0, 1])
    _style_ax(ax2)
    cats = ["12x12\n(Train ID)", "20x20 OOD\n(2.8x cells)", "32x32 OOD\n(7.1x cells)"]
    x2 = np.arange(len(cats))
    w = 0.24

    hwa_base = [
        b2["runs"]["omni_hwa"]["eval"]["12x12_T20"]["path_f1"],
        b2["runs"]["omni_hwa"]["eval"]["20x20_T20"]["path_f1"],
        b2["runs"]["omni_hwa"]["eval"]["32x32_T20"]["path_f1"],
    ]
    hwa_adapt = [
        b2["runs"]["omni_hwa"]["eval"]["12x12_T20"]["path_f1"],
        b2["runs"]["omni_hwa"]["eval"]["20x20_T44"]["path_f1"],
        b2["runs"]["omni_hwa"]["eval"]["32x32_T72"]["path_f1"],
    ]
    vit_f1 = [
        b2["runs"]["vit_2d"]["eval"]["12x12"]["path_f1"],
        b2["runs"]["vit_2d"]["eval"]["20x20"]["path_f1"],
        b2["runs"]["vit_2d"]["eval"]["32x32"]["path_f1"],
    ]

    b_a = ax2.bar(x2 - w, hwa_adapt, width=w, color=CYAN, label="Omni-HWA (Adaptive T=20/44/72)")
    b_b = ax2.bar(x2, hwa_base, width=w, color=VIOLET, label="Omni-HWA (Fixed T=20)")
    b_c = ax2.bar(x2 + w, vit_f1, width=w, color=CORAL, label="ViT-2D 3L (Interpolated Pos)")

    for bars, col in ((b_a, CYAN), (b_b, VIOLET), (b_c, CORAL)):
        for bar in bars:
            val = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.8, color=col, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Shortest-Path F1 (%)")
    ax2.set_title("2. 2D Spatial Maze Solving (OOD Grid Scaling + Test-Time Compute)", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=7.8, labelcolor=TEXT)

    # --- Panel 3: 2D+T World Model Self-Healing & 1-Shot Unseen Memory ---
    ax3 = fig.add_subplot(gs[1, 0])
    _style_ax(ax3)
    m3_labels = ["Clean 16f\nRollout", "Post-Damage\nSelf-Heal", "Unseen Obj\n(1-Shot Mem)", "Unseen Obj\n(No Mem)"]
    x3 = np.arange(len(m3_labels))
    w3 = 0.25

    h3 = b3["runs"]["omni_hwa"]["eval"]
    t3 = b3["runs"]["transformer_dit"]["eval"]
    r3 = b3["runs"]["ablation_real_only"]["eval"]

    v_h3 = [h3["clean_rollout_psnr"], h3["post_heal_psnr"], h3["unseen_1shot_obj_psnr"], h3["unseen_nomem_obj_psnr"]]
    v_t3 = [t3["clean_rollout_psnr"], t3["post_heal_psnr"], t3["unseen_1shot_obj_psnr"], t3["unseen_nomem_obj_psnr"]]
    v_r3 = [r3["clean_rollout_psnr"], r3["post_heal_psnr"], r3["unseen_1shot_obj_psnr"], r3["unseen_nomem_obj_psnr"]]

    bh3 = ax3.bar(x3 - w3, v_h3, width=w3, color=EMERALD, label="Omni-HWA (Full + 1-Shot Hopfield)")
    br3 = ax3.bar(x3, v_r3, width=w3, color=VIOLET, label="Ablation: Real-Only")
    bt3 = ax3.bar(x3 + w3, v_t3, width=w3, color=CORAL, label="SpatioTemporal DiT-3L")

    ymax3 = max(v_h3 + v_t3 + v_r3) + 5.0
    for bars, col in ((bh3, EMERALD), (br3, VIOLET), (bt3, CORAL)):
        for bar in bars:
            val = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7.6, color=col, fontweight="bold")

    ax3.set_xticks(x3)
    ax3.set_xticklabels(m3_labels)
    ax3.set_ylim(0, ymax3)
    ax3.set_ylabel("PSNR (dB, higher is better)")
    ax3.set_title("3. 2D+T World Model: Self-Healing & Zero-Backprop 1-Shot Memory", fontsize=11, fontweight="bold", pad=10)
    ax3.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=7.8, labelcolor=TEXT)

    # --- Panel 4: Cross-Modal Joint 1D+2D Phase Binding ---
    ax4 = fig.add_subplot(gs[1, 1])
    _style_ax(ax4)
    m4_labels = ["ID 16x16\nSeg IoU", "ID 16x16\nQA Acc", "OOD Comp\nSeg IoU", "OOD Comp\nQA Acc", "OOD 24x24\nSeg IoU", "OOD 24x24\nQA Acc"]
    x4 = np.arange(len(m4_labels))
    w4 = 0.26

    h4 = b4["runs"]["omni_hwa"]["eval"]
    t4 = b4["runs"]["transformer_xmodal"]["eval"]
    np4 = b4["runs"]["ablation_no_hopfield"]["eval"]

    v_h4 = [
        h4["id_16x16"]["seg_iou"], h4["id_16x16"]["qa_acc"],
        h4["ood_comp_16x16"]["seg_iou"], h4["ood_comp_16x16"]["qa_acc"],
        h4["ood_canvas_24x24"]["seg_iou"], h4["ood_canvas_24x24"]["qa_acc"],
    ]
    v_t4 = [
        t4["id_16x16"]["seg_iou"], t4["id_16x16"]["qa_acc"],
        t4["ood_comp_16x16"]["seg_iou"], t4["ood_comp_16x16"]["qa_acc"],
        t4["ood_canvas_24x24"]["seg_iou"], t4["ood_canvas_24x24"]["qa_acc"],
    ]
    v_np4 = [
        np4["id_16x16"]["seg_iou"], np4["id_16x16"]["qa_acc"],
        np4["ood_comp_16x16"]["seg_iou"], np4["ood_comp_16x16"]["qa_acc"],
        np4["ood_canvas_24x24"]["seg_iou"], np4["ood_canvas_24x24"]["qa_acc"],
    ]

    bh4 = ax4.bar(x4 - w4, v_h4, width=w4, color=CYAN, label="Omni-HWA (Unified 1D+2D Wave)")
    bt4 = ax4.bar(x4, v_t4, width=w4, color=CORAL, label="Cross-Modal Transformer 3L")
    bnp4 = ax4.bar(x4 + w4, v_np4, width=w4, color=GOLD, label="Ablation: No Hopfield Pool")

    for bars, col in ((bh4, CYAN), (bt4, CORAL), (bnp4, GOLD)):
        for bar in bars:
            val = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.0f}", ha="center", va="bottom", fontsize=7.2, color=col, fontweight="bold")

    ax4.set_xticks(x4)
    ax4.set_xticklabels(m4_labels, fontsize=8)
    ax4.set_ylim(0, 115)
    ax4.set_ylabel("Score (%)")
    gap = h4["id_16x16"].get("phase_binding_gap", 0.0)
    ax4.set_title(f"4. Cross-Modal Text+Vision Binding (Phase Gap: {gap:+.3f})", fontsize=11, fontweight="bold", pad=10)
    ax4.legend(loc="lower left", frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=7.5, labelcolor=TEXT)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Rendered {out_path}")


def render_scaling_chart(results_dir: Path, out_path: Path):
    prof = json.loads((results_dir / "profile_scaling.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=200, facecolor=BG)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.83, bottom=0.14, wspace=0.25)

    fig.suptitle(
        "Omni-HWA Compute & Memory Scaling — O(N*K) Linear Complexity & O(1) Phantom BPTT VRAM",
        fontsize=14, fontweight="bold", color=TEXT, y=0.955,
    )
    fig.text(
        0.5, 0.895,
        f"Measured on {prof['device']} ({prof['dtype']}, B={prof['batch_size']}, D={prof['dim']})  |  HWA={prof['hwa_params']:,} params (12 ticks) vs TF-12L={prof['tf_12l_params']:,} params",
        ha="center", fontsize=9.2, color=MUTED,
    )

    # Panel A: Sequence length N -> Latency (ms) & VRAM
    _style_ax(ax1)
    ns = [128, 256, 512, 1024, 2048, 4096]
    x = np.arange(len(ns))
    hwa_p_ms = [prof["seq_len_scaling"][str(n)]["omni_hwa_phantom_bptt"]["median_ms"] for n in ns]
    hwa_f_ms = [prof["seq_len_scaling"][str(n)]["omni_hwa_full_bptt"]["median_ms"] for n in ns]
    tf_ms = [prof["seq_len_scaling"][str(n)]["transformer_12l_sdpa"]["median_ms"] for n in ns]

    ax1.plot(x, hwa_p_ms, "-o", color=CYAN, linewidth=2.6, markersize=7, label="Omni-HWA (Phantom BPTT, grad=4)")
    ax1.plot(x, hwa_f_ms, "--^", color=VIOLET, linewidth=2.0, markersize=6, label="Omni-HWA (Full BPTT, grad=12)")
    ax1.plot(x, tf_ms, "-s", color=CORAL, linewidth=2.6, markersize=7, label="Transformer 12L (Flash SDPA)")

    for i in (0, 3, 5):
        ax1.annotate(f"{hwa_p_ms[i]:.1f}ms", (i, hwa_p_ms[i]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color=CYAN, fontweight="bold")
        ax1.annotate(f"{tf_ms[i]:.1f}ms", (i, tf_ms[i]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color=CORAL, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(n) for n in ns])
    ax1.set_xlabel("Sequence / Spatial Node Count N")
    ax1.set_ylabel("Fwd + Bwd Step Time (ms)")
    ax1.set_title("A. Step Latency Scaling (N = 128 -> 4096)", fontsize=11, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=8.2, labelcolor=TEXT)

    # Panel B: Tick depth T -> Peak VRAM (MB)
    _style_ax(ax2)
    ts = [8, 16, 32, 64]
    xt = np.arange(len(ts))
    v_p = [prof["tick_depth_scaling"][str(t)]["phantom_grad4"]["peak_vram_mb"] for t in ts]
    v_f = [prof["tick_depth_scaling"][str(t)]["full_bptt"]["peak_vram_mb"] for t in ts]

    b1 = ax2.bar(xt - 0.18, v_p, width=0.34, color=EMERALD, label="Phantom BPTT (grad_ticks=4) -> O(1) VRAM")
    b2 = ax2.bar(xt + 0.18, v_f, width=0.34, color=CORAL, label="Full BPTT (grad_ticks=T) -> O(T) VRAM")

    for bars, col in ((b1, EMERALD), (b2, CORAL)):
        for bar in bars:
            val = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, val + max(v_f) * 0.02, f"{val:.0f} MB", ha="center", va="bottom", fontsize=8.2, color=col, fontweight="bold")

    ax2.set_xticks(xt)
    ax2.set_xticklabels([f"T={t}" for t in ts])
    ax2.set_ylim(0, max(v_f) * 1.18)
    ax2.set_xlabel("Settling Depth (Ticks T, at N=1024)")
    ax2.set_ylabel("Peak Training VRAM (MB)")
    ax2.set_title("B. Phantom BPTT Constant O(1) Memory Proof", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=8.2, labelcolor=TEXT)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Rendered {out_path}")


def _save_gif_from_frames(frames: List[np.ndarray], out_gif: Path, fps: int = 8):
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_gif.parent / f"_tmp_{out_gif.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for i, fr in enumerate(frames):
        Image.fromarray(fr).save(tmp_dir / f"f_{i:04d}.png")
    pal = tmp_dir / "palette.png"
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", str(fps), "-i", str(tmp_dir / "f_%04d.png"),
         "-vf", "palettegen=stats_mode=diff", str(pal)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", str(fps), "-i", str(tmp_dir / "f_%04d.png"),
         "-i", str(pal), "-lavfi", "paletteuse=dither=bayer:bayer_scale=3", str(out_gif)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for p in tmp_dir.glob("*"):
        p.unlink()
    tmp_dir.rmdir()
    print(f"Rendered {out_gif} ({out_gif.stat().st_size / 1024:.0f} KB)")


def render_maze_phase_gif(npz_path: Path, out_gif: Path, out_still: Path):
    data = np.load(npz_path)
    maze_inp = data["maze_inp"]  # (3, 20, 20)
    maze_gt = data["maze_gt"]    # (20, 20)
    probs = data["probs"]        # (T, 20, 20)
    phase = data["phase"]        # (T, 20, 20)
    energies = data["energies"]  # (T,)
    vit_prob = data["vit_prob"] if "vit_prob" in data else np.zeros_like(maze_gt)

    walls = maze_inp[0]
    start = maze_inp[1]
    goal = maze_inp[2]
    T = len(probs)

    def _compose_maze_rgb(prob_map: np.ndarray, color_rgb=(0.22, 0.74, 0.97)):
        h, w = walls.shape
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[walls > 0.5] = [0.07, 0.09, 0.14]
        img[walls <= 0.5] = [0.16, 0.21, 0.30]
        p = np.clip(prob_map * (1.0 - walls), 0.0, 1.0)[..., None]
        col = np.array(color_rgb, dtype=np.float32).reshape(1, 1, 3)
        img = img * (1.0 - p) + col * p
        img[start > 0.5] = [0.20, 0.95, 0.45]
        img[goal > 0.5] = [0.98, 0.80, 0.15]
        return np.clip(img, 0, 1)

    gt_rgb = _compose_maze_rgb(maze_gt, color_rgb=(0.20, 0.85, 0.55))
    vit_rgb = _compose_maze_rgb(vit_prob, color_rgb=(0.98, 0.44, 0.52))

    frames = []
    # Sample every tick + hold final frame for readability
    tick_indices = list(range(0, T, 2)) + [T - 1] * 8
    for idx in tick_indices:
        fig = plt.figure(figsize=(12, 4.4), dpi=110, facecolor=BG)
        gs = gridspec.GridSpec(2, 4, height_ratios=[3.6, 1.1], hspace=0.28, wspace=0.12, left=0.03, right=0.97, top=0.86, bottom=0.08)

        fig.suptitle(
            f"Omni-HWA Phase-Wave Thinking on UNSEEN OOD 20x20 Maze (Trained ONLY on 12x12)  —  Tick {idx + 1:02d}/{T}",
            fontsize=11.5, fontweight="bold", color=TEXT, y=0.95,
        )

        ax_gt = fig.add_subplot(gs[0, 0])
        ax_ph = fig.add_subplot(gs[0, 1])
        ax_hw = fig.add_subplot(gs[0, 2])
        ax_vt = fig.add_subplot(gs[0, 3])
        ax_en = fig.add_subplot(gs[1, :])

        ax_gt.imshow(gt_rgb, interpolation="nearest")
        ax_gt.set_title("Ground Truth Path\n(Green=Start, Gold=Goal)", fontsize=9, color=EMERALD, fontweight="bold")

        # Phase field masked to open corridors
        ph_disp = np.ma.masked_where(walls > 0.5, phase[idx])
        ax_ph.set_facecolor("#07090f")
        ax_ph.imshow(ph_disp, cmap="twilight_shifted", vmin=-np.pi, vmax=np.pi, interpolation="nearest")
        ax_ph.set_title(f"Complex Phase Field θ(x,y)\nTick {idx + 1} Wavefront", fontsize=9, color=VIOLET, fontweight="bold")

        ax_hw.imshow(_compose_maze_rgb(probs[idx], color_rgb=(0.22, 0.74, 0.97)), interpolation="nearest")
        pred_bin = (probs[idx] > 0.5) * (1.0 - walls)
        tp = (pred_bin * maze_gt).sum()
        f1 = 2 * tp / (pred_bin.sum() + maze_gt.sum() + 1e-6) * 100.0
        ax_hw.set_title(f"Omni-HWA Live Belief\nF1 = {f1:.1f}%", fontsize=9, color=CYAN, fontweight="bold")

        ax_vt.imshow(vit_rgb, interpolation="nearest")
        vbin = (vit_prob > 0.5) * (1.0 - walls)
        vtp = (vbin * maze_gt).sum()
        vf1 = 2 * vtp / (vbin.sum() + maze_gt.sum() + 1e-6) * 100.0
        ax_vt.set_title(f"Matched ViT-3L (OOD)\nF1 = {vf1:.1f}%", fontsize=9, color=CORAL, fontweight="bold")

        for a in (ax_gt, ax_ph, ax_hw, ax_vt):
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_color(BORDER)

        _style_ax(ax_en)
        ax_en.plot(np.arange(1, T + 1), energies, color=BORDER, linewidth=1.2)
        ax_en.plot(np.arange(1, idx + 2), energies[: idx + 1], color=GOLD, linewidth=2.2)
        ax_en.scatter([idx + 1], [energies[idx]], color=CYAN, s=36, zorder=5)
        ax_en.set_xlim(1, T)
        ax_en.set_ylim(0, max(energies) * 1.15)
        ax_en.set_ylabel("Energy E(t)", fontsize=8)
        ax_en.set_xlabel("Settling Tick t (Free Energy Convergence)", fontsize=8)

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        frames.append(buf)
        if idx == T - 1 and not out_still.exists():
            fig.savefig(out_still, dpi=180, facecolor=BG)
        plt.close(fig)

    _save_gif_from_frames(frames, out_gif, fps=7)
    print(f"Rendered {out_still}")


def render_world_heal_gif(hwa_npz: Path, tf_npz: Path, out_gif: Path, out_still: Path):
    dh = np.load(hwa_npz)
    dt = np.load(tf_npz)
    gt = dh["gt"]            # (F, 3, 32, 32)
    dmg = dh["in_damaged"]   # (F, 3, 32, 32)
    phwa = dh["pred"]        # (F, 3, 32, 32)
    ptf = dt["pred"]         # (F, 3, 32, 32)
    n_f = len(gt)

    def _psnr(a, b):
        mse = np.mean((a - b) ** 2)
        return float(-10.0 * np.log10(max(mse, 1e-7)))

    frames = []
    # Frame index 5 corresponds to simulation step t=7 (damage frame!)
    for i in range(n_f):
        t_sim = i + 2
        is_dmg = (t_sim == 7)
        fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.4), dpi=110, facecolor=BG)
        fig.subplots_adjust(left=0.03, right=0.97, top=0.78, bottom=0.06, wspace=0.10)

        banner = f"2D+T World Model Mid-Rollout Self-Healing — Frame t={t_sim:02d}"
        if is_dmg:
            banner += "   [40% SPATIAL BLACKOUT INJECTED!]"
        elif t_sim > 7:
            banner += f"   [Healing +{t_sim - 7} frames]"
        fig.suptitle(banner, fontsize=11.5, fontweight="bold", color=(GOLD if is_dmg else TEXT), y=0.93)

        p_h = _psnr(phwa[i], gt[i])
        p_t = _psnr(ptf[i], gt[i])

        panels = [
            (gt[i].transpose(1, 2, 0), "Ground Truth", EMERALD),
            (dmg[i].transpose(1, 2, 0), "Damaged Input" if is_dmg else "Previous Frame Input", GOLD if is_dmg else MUTED),
            (phwa[i].transpose(1, 2, 0), f"Omni-HWA ({p_h:.1f} dB)", CYAN),
            (ptf[i].transpose(1, 2, 0), f"Transformer DiT ({p_t:.1f} dB)", CORAL),
        ]
        for ax, (im, title, col) in zip(axes, panels):
            ax.imshow(np.clip(im, 0, 1), interpolation="nearest")
            ax.set_title(title, fontsize=9.5, color=col, fontweight="bold", pad=6)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(GOLD if (is_dmg and "Damaged" in title) else BORDER)
                sp.set_linewidth(2.0 if (is_dmg and "Damaged" in title) else 1.0)

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        # Hold damage frame slightly longer so viewer sees the hit clearly
        reps = 4 if is_dmg else 1
        for _ in range(reps):
            frames.append(buf)
        if t_sim == 9:  # 2 frames post-damage recovery still
            fig.savefig(out_still, dpi=180, facecolor=BG)
        plt.close(fig)

    _save_gif_from_frames(frames, out_gif, fps=4)
    print(f"Rendered {out_still}")


def main():
    base = Path(__file__).resolve().parent.parent
    res = base / "results"
    assets = base / "assets"
    render_benchmark_hero(res, assets / "omni_hwa_benchmark_hero.png")
    render_scaling_chart(res, assets / "scaling_vram_profile.png")
    if (res / "maze_phase_wave.npz").exists():
        render_maze_phase_gif(res / "maze_phase_wave.npz", assets / "phase_wave_thinking.gif", assets / "maze_phase_final.png")
    if (res / "world_heal_hwa.npz").exists() and (res / "world_heal_tf.npz").exists():
        render_world_heal_gif(res / "world_heal_hwa.npz", res / "world_heal_tf.npz", assets / "self_healing_world.gif", assets / "self_healing_still.png")


if __name__ == "__main__":
    main()

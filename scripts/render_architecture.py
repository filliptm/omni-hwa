"""Render a publication-grade 200-DPI dark-mode architecture diagram for Omni-HWA v2.1:
  assets/omni_hwa_architecture.png
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np


BG = "#080b14"
CARD = "#0f1524"
CARD_INNER = "#141d32"
BORDER = "#243454"
TEXT = "#e8eef8"
MUTED = "#94a3b8"
CYAN = "#38bdf8"
VIOLET = "#a78bfa"
EMERALD = "#34d399"
AMBER = "#fbbf24"
CORAL = "#fb7185"


def box(ax, x, y, w, h, fc=CARD, ec=BORDER, lw=1.4, r=0.014, alpha=1.0, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha, linestyle=ls,
    )
    ax.add_patch(p)
    return p


def arrow(ax, p1, p2, col=MUTED, lw=1.8, rad=0.0, ls="-"):
    a = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=6.5,head_width=3.8",
        color=col, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=2, shrinkB=2,
    )
    ax.add_patch(a)
    return a


def render_architecture(out_path: Path):
    fig = plt.figure(figsize=(16.5, 11.4), dpi=200, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # -------------------------------------------------------------------------
    # Header
    # -------------------------------------------------------------------------
    ax.text(
        0.5, 0.966,
        "Omni-HWA v2.1 Architecture — Weight-Tied Complex Phase-Wave Automaton",
        ha="center", va="center", fontsize=17.0, fontweight="bold", color=TEXT,
    )
    ax.text(
        0.5, 0.935,
        "Replacing stacked O(N²) self-attention layers with one complex oscillator cell (z = u + iv) + O(N) Holographic Hopfield Pool + Phantom BPTT",
        ha="center", va="center", fontsize=10.2, color=MUTED,
    )

    # =========================================================================
    # TOP HALF: Inside One Weight-Tied Complex Wave Cell (y = 0.43 .. 0.905)
    # =========================================================================
    box(ax, 0.022, 0.435, 0.956, 0.468, fc="#0b101d", ec="#233352", lw=1.6, r=0.016)
    ax.text(
        0.042, 0.880,
        "A.  INSIDE ONE WEIGHT-TIED COMPLEX WAVE CELL  (z = u + i·v,  iterated T ticks)",
        ha="left", va="center", fontsize=11.0, fontweight="bold", color=CYAN,
    )

    # 1. Input Tokens Box
    box(ax, 0.040, 0.595, 0.145, 0.235, fc=CARD, ec=CYAN, lw=1.6, r=0.014)
    ax.text(0.1125, 0.805, "Multimodal Input", ha="center", va="center", fontsize=10.0, fontweight="bold", color=CYAN)
    ax.text(0.1125, 0.770, "Any Geometry, O(N)", ha="center", va="center", fontsize=8.3, color=MUTED)
    for idx, (lbl, col) in enumerate([
        ("1D Sequence (L)", "#bae6fd"),
        ("2D Grid (H×W)", "#c4b5fd"),
        ("2D+T Video Stream", "#6ee7b7"),
        ("Joint 1D + 2D Graph", "#fde68a"),
    ]):
        yy = 0.728 - idx * 0.032
        box(ax, 0.052, yy - 0.011, 0.121, 0.023, fc=CARD_INNER, ec=BORDER, lw=0.9, r=0.006)
        ax.text(0.1125, yy, lbl, ha="center", va="center", fontsize=8.1, color=col, fontweight="bold")

    # 2. Complex State z_t = u + iv Node
    box(ax, 0.215, 0.640, 0.112, 0.145, fc="#10203a", ec=CYAN, lw=1.8, r=0.014)
    ax.text(0.271, 0.755, "Complex State", ha="center", va="center", fontsize=9.6, fontweight="bold", color=TEXT)
    ax.text(0.271, 0.720, "zₜ = uₜ + i·vₜ", ha="center", va="center", fontsize=11.0, fontweight="bold", color=CYAN, family="monospace")
    ax.text(0.271, 0.684, "|z|  →  features", ha="center", va="center", fontsize=8.1, color=EMERALD)
    ax.text(0.271, 0.659, "arg(z) → binding", ha="center", va="center", fontsize=8.1, color=VIOLET)

    arrow(ax, (0.189, 0.712), (0.211, 0.712), col=CYAN, lw=2.0)

    # 3A. Top Branch: Local Complex Wave Coupling
    box(ax, 0.366, 0.725, 0.268, 0.125, fc=CARD, ec=VIOLET, lw=1.7, r=0.014)
    ax.text(0.500, 0.828, "Local Complex Wave Coupling   O(N)", ha="center", va="center", fontsize=9.8, fontweight="bold", color=VIOLET)
    ax.text(
        0.500, 0.793,
        "Fused 2C multiscale depthwise stencils (1D conv / 2D Sobel + Laplacian)",
        ha="center", va="center", fontsize=8.0, color=TEXT,
    )
    ax.text(
        0.500, 0.764,
        "Smooth Cartesian Kuramoto phase coupling (zero atan2 discontinuities):",
        ha="center", va="center", fontsize=8.0, color=MUTED,
    )
    ax.text(
        0.500, 0.739,
        "sin Δθ = Im(ẑ_nbr · ẑ*)    •    cos Δθ = Re(ẑ_nbr · ẑ*)",
        ha="center", va="center", fontsize=8.3, color="#ddd6fe", family="monospace", fontweight="bold",
    )

    # 3B. Bottom Branch: Global O(N) Holographic Hopfield Pool
    box(ax, 0.366, 0.545, 0.268, 0.155, fc=CARD, ec=EMERALD, lw=1.7, r=0.014)
    ax.text(0.500, 0.678, "Global Holographic Hopfield Pool   O(N·K)", ha="center", va="center", fontsize=9.8, fontweight="bold", color=EMERALD)
    ax.text(
        0.500, 0.646,
        "K phase-coherent attractor slots  •  Scalable-Softmax (log N)",
        ha="center", va="center", fontsize=8.0, color=TEXT,
    )
    ax.text(
        0.500, 0.618,
        "ComplexSoftNorm + learned per-node pool_gate (scale-invariant OOD)",
        ha="center", va="center", fontsize=8.0, color=MUTED,
    )
    # Nested Zero-Backprop Memory badge inside Hopfield box
    box(ax, 0.373, 0.556, 0.254, 0.044, fc="#0b221a", ec=EMERALD, lw=1.1, r=0.008, ls="--")
    ax.text(
        0.500, 0.585,
        "+ Optional Zero-Backprop External Memory (Live LoRA)",
        ha="center", va="center", fontsize=7.8, fontweight="bold", color="#6ee7b7",
    )
    ax.text(
        0.500, 0.566,
        "encode_oneshot_memory(): M=12 patches • +20.6 pts ARC demo lift",
        ha="center", va="center", fontsize=7.0, color="#a7f3d0",
    )

    # Split arrows from z_t to Local Wave & Hopfield Pool
    arrow(ax, (0.331, 0.735), (0.362, 0.785), col=VIOLET, lw=1.9, rad=0.10)
    arrow(ax, (0.331, 0.688), (0.362, 0.630), col=EMERALD, lw=1.9, rad=-0.10)

    # 4. Complex Gated SwiGLU & Residual dt Update
    box(ax, 0.674, 0.612, 0.148, 0.200, fc=CARD, ec=AMBER, lw=1.7, r=0.014)
    ax.text(0.748, 0.788, "Complex SwiGLU", ha="center", va="center", fontsize=9.7, fontweight="bold", color=AMBER)
    ax.text(0.748, 0.758, "& Residual Update", ha="center", va="center", fontsize=9.2, fontweight="bold", color=TEXT)
    ax.text(0.748, 0.720, "zₜ₊₁ = Norm(zₜ + dt·Δz)", ha="center", va="center", fontsize=8.2, color="#fde68a", family="monospace", fontweight="bold")
    ax.text(0.748, 0.686, "ComplexAmplitudeRMSNorm", ha="center", va="center", fontsize=7.7, color=MUTED)
    ax.text(0.748, 0.660, "Preserves phase θ exactly", ha="center", va="center", fontsize=7.7, color=MUTED)
    ax.text(0.748, 0.633, "Bounded over 100+ ticks", ha="center", va="center", fontsize=7.7, color=EMERALD)

    # Merge arrows into SwiGLU Update
    arrow(ax, (0.638, 0.782), (0.670, 0.738), col=VIOLET, lw=1.9, rad=-0.08)
    arrow(ax, (0.638, 0.625), (0.670, 0.675), col=EMERALD, lw=1.9, rad=0.08)

    # 5. Output & Emergent Phase Field
    box(ax, 0.854, 0.608, 0.108, 0.208, fc=CARD, ec=CYAN, lw=1.6, r=0.014)
    ax.text(0.908, 0.790, "Outputs", ha="center", va="center", fontsize=9.8, fontweight="bold", color=CYAN)
    box(ax, 0.864, 0.722, 0.088, 0.044, fc=CARD_INNER, ec=BORDER, lw=0.9, r=0.007)
    ax.text(0.908, 0.744, "Task Head\n(RGB / Logits)", ha="center", va="center", fontsize=7.7, color=TEXT, fontweight="bold")
    box(ax, 0.864, 0.664, 0.088, 0.044, fc="#191330", ec=VIOLET, lw=0.9, r=0.007)
    ax.text(0.908, 0.686, "Phase Field\nθ = atan2(v,u)", ha="center", va="center", fontsize=7.6, color="#ddd6fe", fontweight="bold")
    box(ax, 0.864, 0.618, 0.088, 0.032, fc="#1d1709", ec=AMBER, lw=0.9, r=0.007)
    ax.text(0.908, 0.634, "Energy E(t)", ha="center", va="center", fontsize=7.7, color=AMBER, fontweight="bold")

    arrow(ax, (0.826, 0.712), (0.850, 0.712), col=CYAN, lw=2.0)

    # 6. Iterative Feedback Loop + Phantom BPTT Strip (y = 0.452 .. 0.522)
    box(ax, 0.215, 0.452, 0.607, 0.068, fc="#13192c", ec=AMBER, lw=1.4, r=0.011)
    ax.text(
        0.5185, 0.499,
        "WEIGHT-TIED ITERATIVE LOOP  (t = 1 … T)   •   PHANTOM BPTT  +  ENERGY-GATED HALTING",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color=AMBER,
    )
    ax.text(
        0.5185, 0.471,
        "Ticks 1..(T−4): torch.no_grad()  →  Final 4 ticks: Backprop  ⇒  Flat 429 MB VRAM (T=8→64, 18× less than Full BPTT)   |   Eval halts when E(t) < ε",
        ha="center", va="center", fontsize=7.8, color=TEXT,
    )
    # Feedback arrows from SwiGLU down into Loop Strip and back up into Complex State
    arrow(ax, (0.748, 0.608), (0.748, 0.524), col=AMBER, lw=1.9)
    arrow(ax, (0.271, 0.524), (0.271, 0.636), col=AMBER, lw=1.9)

    # =========================================================================
    # BOTTOM HALF: Standard Transformer O(N²) vs Omni-HWA O(N)  (y = 0.03 .. 0.405)
    # =========================================================================
    ax.text(
        0.025, 0.410,
        "B.  ARCHITECTURAL COMPARISON — STANDARD TRANSFORMER vs OMNI-HWA v2.1",
        ha="left", va="center", fontsize=11.0, fontweight="bold", color=TEXT,
    )

    # Left Card: Standard Transformer O(N²)
    box(ax, 0.022, 0.035, 0.464, 0.355, fc="#130d16", ec=CORAL, lw=1.6, r=0.015)
    ax.text(0.042, 0.365, "Standard Transformer  (Flash-SDPA)", ha="left", va="center", fontsize=11.5, fontweight="bold", color=CORAL)
    box(ax, 0.378, 0.348, 0.094, 0.031, fc="#2d121a", ec=CORAL, lw=1.0, r=0.008)
    ax.text(0.425, 0.3635, "O(N²) Global", ha="center", va="center", fontsize=8.5, fontweight="bold", color=CORAL)

    # Mini visual diagram inside Transformer card: stacked distinct layers + N×N matrix
    layer_colors = ["#3b1d2a", "#452130", "#4f2536", "#592a3d"]
    for li in range(4):
        ly = 0.205 + li * 0.031
        box(ax, 0.044, ly, 0.125, 0.024, fc=layer_colors[li], ec=CORAL, lw=0.9, r=0.005)
        ax.text(0.1065, ly + 0.012, f"Unique Layer {li+1} (W_{li+1})", ha="center", va="center", fontsize=7.5, color="#fecdd3", fontweight="bold")
    ax.text(0.1065, 0.186, "L distinct weight stacks\n(fixed compute depth)", ha="center", va="center", fontsize=7.5, color=MUTED)

    # Dense N×N attention heatmap visual
    ax_mat = fig.add_axes([0.190, 0.208, 0.085, 0.118])
    ax_mat.set_facecolor("#1a0f18")
    rng = np.random.default_rng(7)
    grid_n = 10
    mat = rng.uniform(0.25, 0.85, (grid_n, grid_n))
    np.fill_diagonal(mat, 1.0)
    ax_mat.imshow(mat, cmap="magma", vmin=0, vmax=1.05, interpolation="nearest")
    ax_mat.set_xticks([])
    ax_mat.set_yticks([])
    for sp in ax_mat.spines.values():
        sp.set_color(CORAL)
        sp.set_linewidth(1.1)
    ax.text(0.2325, 0.186, "Dense N×N Attention\n(grows quadratically)", ha="center", va="center", fontsize=7.5, color=MUTED)

    # Key properties list (Transformer)
    tf_bullets = [
        ("Memory @ 8K tokens:", "3,899 MB  (12L compiled BF16)"),
        ("Speed @ 8K tokens:", "366.4 ms / step"),
        ("Blackout Persistence:", "Collapses to 11.8–14.6 dB (no state)"),
        ("2D OOD Mazes (32×32):", "0.0% exact solve  (fixed depth L)"),
        ("Where it shines:", "Discrete 1D lookup & ARC induction"),
    ]
    for bi, (k, v) in enumerate(tf_bullets):
        yy = 0.312 - bi * 0.029
        ax.text(0.296, yy, f"• {k}", ha="left", va="center", fontsize=7.8, fontweight="bold", color="#fda4af")
        ax.text(0.296, yy - 0.013, f"   {v}", ha="left", va="center", fontsize=7.6, color=TEXT)

    # Bottom summary strip inside Transformer card
    box(ax, 0.042, 0.052, 0.424, 0.095, fc="#1d111a", ec="#4c1d2b", lw=1.0, r=0.009)
    ax.text(0.254, 0.123, "Scaling Bottleneck:  Compute ∝ L · N²  |  Parameters ∝ L · D²", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#fda4af", family="monospace")
    ax.text(0.254, 0.083, "Every token compares against every other token at every layer — great for sharp\ndiscrete lookup at short N, but expensive at 4K–16K tokens & stateless under blackout.", ha="center", va="center", fontsize=7.7, color=MUTED)

    # Right Card: Omni-HWA v2.1 O(N)
    box(ax, 0.514, 0.035, 0.464, 0.355, fc="#091522", ec=EMERALD, lw=1.6, r=0.015)
    ax.text(0.534, 0.365, "Omni-HWA v2.1  (Complex Phase-Wave)", ha="left", va="center", fontsize=11.5, fontweight="bold", color=EMERALD)
    box(ax, 0.870, 0.348, 0.094, 0.031, fc="#0b2820", ec=EMERALD, lw=1.0, r=0.008)
    ax.text(0.917, 0.3635, "O(N) Linear", ha="center", va="center", fontsize=8.5, fontweight="bold", color=EMERALD)

    # Mini visual diagram inside Omni-HWA card: 1 shared cell + loop + K Hopfield slots
    box(ax, 0.536, 0.226, 0.118, 0.080, fc="#0e2238", ec=CYAN, lw=1.5, r=0.010)
    ax.text(0.595, 0.280, "1 Shared Cell", ha="center", va="center", fontsize=8.6, fontweight="bold", color=CYAN)
    ax.text(0.595, 0.254, "Weight-Tied W\n× T adaptive ticks", ha="center", va="center", fontsize=7.5, color=TEXT)
    arrow(ax, (0.640, 0.310), (0.550, 0.310), col=AMBER, lw=1.6, rad=0.36)
    ax.text(0.595, 0.186, "Single cell reused T×\n(adaptive test-time compute)", ha="center", va="center", fontsize=7.5, color=MUTED)

    # Linear K-slot Hopfield bridge visual
    box(ax, 0.674, 0.214, 0.096, 0.112, fc="#0d221c", ec=EMERALD, lw=1.2, r=0.009)
    ax.text(0.722, 0.310, "K=16 Slots", ha="center", va="center", fontsize=8.0, fontweight="bold", color=EMERALD)
    for si in range(5):
        sy = 0.288 - si * 0.015
        box(ax, 0.686, sy - 0.004, 0.072, 0.009, fc=EMERALD, ec="none", alpha=0.35 + 0.12 * si, r=0.003)
    ax.text(0.722, 0.186, "O(N·K) Global Pool\n+ O(N) Wave Stencil", ha="center", va="center", fontsize=7.5, color=MUTED)

    # Key properties list (Omni-HWA)
    hwa_bullets = [
        ("Memory @ 8K tokens:", "2,453 MB  (−37% vs compiled TF!)"),
        ("Speed @ 8K tokens:", "194.2 ms  (1.89× faster, 0 breaks)"),
        ("Blackout Persistence:", "18.8–20.4 dB  (+4.2 to +6.9 dB!)"),
        ("Zero-Shot OOD Scaling:", "64→128 Δ −0.40 dB  |  7× maze grids"),
        ("Where it shines:", "Real video, world models & long N"),
    ]
    for bi, (k, v) in enumerate(hwa_bullets):
        yy = 0.312 - bi * 0.029
        ax.text(0.786, yy, f"• {k}", ha="left", va="center", fontsize=7.8, fontweight="bold", color="#6ee7b7")
        ax.text(0.786, yy - 0.013, f"   {v}", ha="left", va="center", fontsize=7.6, color=TEXT)

    # Bottom summary strip inside Omni-HWA card
    box(ax, 0.534, 0.052, 0.424, 0.095, fc="#0c201b", ec="#1c4a3c", lw=1.0, r=0.009)
    ax.text(0.746, 0.123, "Linear Scaling:  Compute ∝ T · N · (C + K)  |  VRAM ∝ O(1) in T", ha="center", va="center", fontsize=8.4, fontweight="bold", color=EMERALD, family="monospace")
    ax.text(0.746, 0.083, "Continuous complex waves propagate local geometry while K holographic slots\ncarry global context & zero-backprop memory — scaling cleanly to N=8,192+.", ha="center", va="center", fontsize=7.7, color=MUTED)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Rendered {out_path} ({out_path.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    render_architecture(base / "assets" / "omni_hwa_architecture.png")

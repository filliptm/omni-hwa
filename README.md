<p align="center">
  <img src="assets/banner.svg" alt="Omni-HWA: Unified Multimodal Holographic Wave Automaton" width="100%" />
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-34d399.svg?style=flat-square" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/PyTorch-2.4%2B%20%7C%20torch.compile-38bdf8.svg?style=flat-square" alt="PyTorch 2.4+">
  <img src="https://img.shields.io/badge/Graph%20Breaks-0-a78bfa.svg?style=flat-square" alt="Zero Graph Breaks">
  <img src="https://img.shields.io/badge/Complexity-O(N)%20Linear-fbbf24.svg?style=flat-square" alt="O(N) Linear">
  <img src="https://img.shields.io/badge/Benchmarks-8%20Verified%20JSONs-34d399.svg?style=flat-square" alt="Verified JSONs">
</p>

**Omni-HWA** (*Unified Multimodal Holographic Wave Automaton*) replaces a Transformer's stacked, quadratic $O(N^2)$ self-attention layers with a **single weight-tied, complex-valued neural wave cell** ($z = u + iv$) that iteratively settles a scene over time ticks. Local spatial and temporal structure propagates as continuous complex phase waves — using phase coherence to bind objects, motion, and cross-modal concepts — paired with an $O(N)$ **Holographic Hopfield Pool** for global context and zero-backprop one-shot memory, plus **Phantom BPTT** for constant $O(1)$ VRAM across arbitrarily deep settling ticks.

---

## Live Demonstrations

<table>
  <tr>
    <td align="center" width="52%">
      <img src="assets/real_ucf101_blackout_rollout.gif" alt="Real UCF-101 RGB Blackout and Occlusion Rollout" width="100%" />
      <br />
      <sub><b>Real UCF-101 RGB Video (64×64):</b> Persistent complex phase waves survive <b>4-frame total blackout (+4.24 dB)</b> and <b>50% spatial occlusion (+5.97 dB)</b> where a matched Flash-SDPA Transformer collapses.</sub>
    </td>
    <td align="center" width="48%">
      <img src="assets/phase_wave_thinking_v2.gif" alt="2D Maze Phase Wave Thinking OOD" width="100%" />
      <br />
      <sub><b>Zero-Shot OOD 2D Maze Thinking:</b> Trained only on 12×12 grids, complex phase waves propagate shortest paths across unseen <b>20×20 and 32×32 (7.1× larger)</b> mazes simply by running more settling ticks (ViT: 0% exact solve).</sub>
    </td>
  </tr>
</table>

---

## How Omni-HWA Works

<p align="center">
  <img src="assets/omni_hwa_architecture.png" alt="Omni-HWA v2.1 Architecture Diagram" width="100%" />
</p>

One unified cell (`omni_hwa/model.py`) operates natively on **1D sequences**, **2D grids**, **2D+T streaming video**, and **joint 1D+2D multimodal graphs** through four core mechanisms:

1. **Complex Oscillator State ($z = u + iv$) & Local Wave Coupling ($O(N)$)**  
   Each token carries $C$ complex oscillators ($2C$ real channels): amplitude $|z|$ encodes feature content while phase $\theta = \arg(z)$ encodes binding and continuity. Geometry-native fused $2C$ depthwise stencils (1D multiscale convolutions or 2D Sobel/Laplacian stencils) combine with smooth Cartesian Kuramoto coupling — $\sin\Delta\theta = \operatorname{Im}(\hat{z}_{\text{nbr}}\hat{z}^*)$ and $\cos\Delta\theta = \operatorname{Re}(\hat{z}_{\text{nbr}}\hat{z}^*)$ — with zero `atan2` discontinuities.
2. **Scale-Invariant Holographic Hopfield Pool ($O(N \cdot K)$) + Zero-Backprop External Memory**  
   $K$ phase-coherent global attractor slots aggregate and broadcast scene-wide context in linear time using Scalable-Softmax ($\log N$) write temperature, `ComplexSoftNorm`, and a learned per-node `pool_gate` so OOD canvas growth never dilutes local structure. Optional `encode_oneshot_memory()` injects up to $M=12$ relative-position-tagged object or demo patches with **zero gradient steps** (`+20.57 pts` / `25.2×` changed-cell lift on ARC-AGI-1).
3. **Weight-Tied Iterative Settling & Energy-Gated Halting**  
   Instead of $L$ distinct layers with fixed depth, Omni-HWA reuses one shared cell for $T$ ticks with `ComplexAmplitudeRMSNorm` (preserving exact phase $\theta$ over 100+ ticks). At inference, harder or larger inputs can dynamically run more ticks and halt early once relative wave energy $E(t) < \varepsilon$.
4. **Phantom BPTT & Zero-Graph-Break `torch.compile`**  
   During training, ticks $1\dots(T-4)$ run under `torch.no_grad()` and gradients flow only through the final 4 settling ticks, locking activation VRAM at a flat **429 MB** from $T=8$ all the way to $T=64$ (**18× less VRAM** than Full BPTT). Geometry-specialized compiled step functions compile with **0 graph breaks** and **0 recompiles**.

---

## Real-Dataset Benchmarks

All four real-dataset benchmarks were trained from scratch on **4× NVIDIA GB10** GPUs with strict zero-leakage train/eval splits and strict parameter parity (**every Omni-HWA model has $\le$ parameters than its matched Flash-SDPA Transformer baseline**). Raw JSON outputs are committed in [`results/`](results/).

<p align="center">
  <img src="assets/omni_hwa_real_benchmark_hero.png" alt="Omni-HWA v2.1 Real-Dataset Scaling Suite" width="100%" />
</p>

| Real Benchmark | Params (HWA / TF) | **Omni-HWA v2.1** | Real-Only HWA | Flash-SDPA TF | Headline Verified Result |
|---|---:|---:|---:|---:|---|
| **1. UCF-101 RGB 64×64** (`105` unseen clips) | `2.40M / 2.42M` | **20.39 dB** BO / **19.31 dB** occ / **19.80 dB** AR6 | 20.10 / 19.08 / 19.88 dB | 16.15 / 13.34 / 17.36 dB | **+5.97 dB** 50% occlusion, **+4.24 dB** 4-frame blackout, **+2.44 dB** 6-frame AR rollout (`209 FPS` B=1) |
| **2. UCF-101 RGB 128×128** (`N=4,096` tokens) | `1.42M / 1.54M` | **18.79 dB** BO (**18.62** end) / **20.96** clean | 18.97 (18.28) / 18.89 dB | 14.60 (11.76) / 21.19 dB | **+4.19 dB** avg / **+6.86 dB** 3rd-frame blackout vs TF; **+2.07 dB** clean over Real-Only (`77.4 FPS` B=1) |
| **2b. Zero-Shot 64→128** (`4×` unseen tokens) | `1.42M / 1.54M` | **19.87 dB** (`Δ −0.40 dB`) / **17.91 dB** BO | 19.11 dB (`Δ −0.64 dB`) | 21.75 dB (`Δ −0.53 dB`) / 14.80 BO | **Best zero-shot retention** (`−0.40 dB` drop) & **+3.11 dB** (+5.61 end) blackout advantage at `4×` unseen tokens |
| **3. Official Moving MNIST** (`64×64`, 4 splits) | `1.95M / 2.06M` | **0.602** 10→10 / **0.493** 2× / **0.585** 3-dig / **0.470** BO | 0.595 / 0.464 / 0.572 / 0.446 | 0.592 / 0.461 / 0.568 / 0.433 | **Complex Phase wins 4/4 SSIM splits** (`127.1` vs `130.2` official MSE; `+0.037` SSIM blackout recovery) |
| **4. Official ARC-AGI-1 Eval** (`277` held-out pairs) | `1.56M / 1.60M` | **21.42%** changed (`0.85% → 21.42%` demo lift) | 21.99% changed | **24.18%** changed | **+20.57 pts (25.2×)** zero-backprop demo memory lift; **1.25× faster** (`331s` vs `413s`) & **1.95× less VRAM** (`1.90` vs `3.71 GB`) |

### Visual Showcases — Moving MNIST, Held-Out ARC-AGI-1 & 128×128 High-Res Video

<p align="center">
  <img src="assets/real_moving_mnist_rollout.gif" alt="Official Moving MNIST 64x64 Rollout and 5-Frame Blackout" width="94%" />
</p>

<p align="center">
  <img src="assets/real_arc_and_highres_showcase.png" alt="Held-Out Official ARC-AGI-1 and 128x128 High-Res Real Video Showcase" width="100%" />
</p>

> Notice the bottom-right **64×64 Relative Phase $\Delta\theta(x,y)$** map at `128×128 (N=4,096)`: during a complete 3-frame zeroed blackout, the 4,096 complex oscillators autonomously maintain facial contour, brush, and lighting phase structure (`20.9 dB`), while Flash-SDPA TF-6L collapses to flat grey (`11.2 dB`).

---

## Core Stress Tests, Ablations & `torch.compile` Scaling

Before real datasets, we validated every architectural component (`use_complex_phase`, `use_hopfield_pool`, `use_adaptive_halt`, `Phantom BPTT`, and `torch.compile`) on controlled stress benchmarks (`~450K–478K` params vs `~472K–493K` matched Transformers).

<p align="center">
  <img src="assets/omni_hwa_v2_benchmark_hero.png" alt="Omni-HWA v2 Controlled Benchmarks and Ablations" width="100%" />
</p>

### Zero-Graph-Break `torch.compile` Speed & VRAM Crossover (`BF16`, `B=8`, `D=144`)

<p align="center">
  <img src="assets/omni_hwa_v2_compile_scaling.png" alt="Omni-HWA v2.1 Compiled Scaling vs 12L Flash-SDPA Transformer" width="100%" />
</p>

| Sequence Length `N` | Omni-HWA v2.1 Compiled (`ms` / `MB`) | 12L Flash-SDPA TF Compiled (`ms` / `MB`) | Speedup | VRAM Saved |
|---:|---:|---:|---:|---:|
| `1,024` | `20.1 ms` / `393 MB` | `18.5 ms` / `561 MB` | `0.92×` | **−29.9%** |
| `2,048` | `41.4 ms` / `681 MB` | `45.3 ms` / `1,043 MB` | **1.09×** | **−34.7%** |
| `4,096` | `91.2 ms` / `1,280 MB` | `128.0 ms` / `2,003 MB` | **1.40×** | **−36.1%** |
| **`8,192`** | **`194.2 ms` / `2,453 MB`** | **`366.4 ms` / `3,899 MB`** | **1.89× faster** | **−37.1% VRAM** |

* **Phantom BPTT Tick Scaling (`T=8 → 64`, `grad_ticks=4`):** Compiled Omni-HWA holds an exact flat **`429.08 MB`** VRAM at `T=8, 16, 32, 64` (vs `7,729.28 MB` Full BPTT at `T=64` — **18.0× VRAM reduction**), with `dynamo_counters: 0 graph breaks, 0 recompiles`.
* **Self-Healing World Model (40% Spatial Blackout + 1-Shot Multi-Patch Memory):**

<p align="center">
  <img src="assets/self_healing_world_v2.gif" alt="Omni-HWA v2 Self-Healing World Model" width="90%" />
</p>

---

## Honest Strengths & Limitations

We publish all ablations and failures alongside wins so researchers know exactly where Omni-HWA beats Transformers and where standard attention still wins:

| Where **Omni-HWA v2.1** Dominates | Where **Flash-SDPA Transformers** Still Lead |
|---|---|
| **Continuous spatiotemporal video & world models:** `+4.2` to `+6.9 dB` blackout persistence & `+5.97 dB` 50% occlusion recovery on real UCF-101 RGB video; `4/4` SSIM sweep on Moving MNIST. | **Discrete symbolic / associative lookup:** Outperforms Omni-HWA on 1-pass ARC-AGI-1 changed-cell accuracy (`24.18%` vs `21.42%`) and 1D multi-hop key-value recall at `L=1024` (`24.5%` vs `10.7%` for complex HWA; Real-Only HWA beats TF at `26.5%`). |
| **Long-context scaling (`N ≥ 2,048`) & deep ticks:** `1.89×` faster and `−37%` VRAM vs compiled 12L Flash-SDPA at `N=8,192`; flat `429 MB` VRAM from `T=8` to `T=64` via Phantom BPTT. | **Short-sequence, shallow-layer throughput:** At short `N` or when comparing a wide 8-tick recurrent cell (`D=256`) against a narrow 6-layer single-pass TF (`D=160`), Flash-SDPA runs faster per step (`103 ms` vs `291 ms` in Bench 4 Exp A). |
| **Zero-shot OOD spatial & resolution extrapolation:** Smallest `64→128` (`4×` token) degradation (`Δ −0.40 dB`), `99.37%` Seg IoU on unseen `24×24` cross-modal canvases, and `40–66%` exact solves on unseen `20×20` mazes vs `0%` ViT. | **Sharp 1-frame texture ceiling without recurrent rollout:** Slightly higher single-frame clean PSNR on `128×128` UCF-101 (`21.19` vs `20.96 dB`) before blackout or autoregressive drift begins. |

---

## Quickstart

### Installation

```bash
git clone https://github.com/filliptm/omni-hwa.git
cd omni-hwa
pip install -e ".[benchmarks]"
```

### Minimal Usage (`1D`, `2D`, or `Joint 1D+2D` + `torch.compile`)

```python
import torch
from omni_hwa import OmniHWAConfig, OmniHWACell

cfg = OmniHWAConfig(
    channels=64,       # C complex oscillators (D = 2*C = 128 real dims)
    num_slots=16,      # K global O(N) Holographic Hopfield slots
    num_ticks=12,      # Weight-tied settling iterations T
    grad_ticks=4,      # Phantom BPTT window (O(1) VRAM in T)
)
cell = OmniHWACell(cfg).cuda()
cell.compile_cell()    # Zero graph breaks across 1D, 2D, and joint modes

# 2D spatial field (B, H, W, C) — works at ANY H×W resolution zero-shot
u0 = torch.randn(4, 32, 32, cfg.channels, device="cuda")
v0 = torch.randn(4, 32, 32, cfg.channels, device="cuda")
out = cell.forward_2d(u0, v0, num_ticks=12)

u_final, v_final = out["u"], out["v"]
phase_field = torch.atan2(v_final, u_final)  # Emergent complex phase θ(x, y)
```

### Verify Unit Tests & Zero-Graph-Break Parity

```bash
python tests/test_omni_hwa.py
```

### Reproduce Every Benchmark

```bash
# 1. Real-Dataset Scaling Suite (downloads official datasets automatically into ./data/)
python -m omni_hwa.tasks.real_bench1_arc            # Official ARC-AGI-1 (400 train / 400 eval)
python -m omni_hwa.tasks.real_bench2_moving_mnist   # Official Moving MNIST 64x64 (10k test)
python -m omni_hwa.tasks.real_bench3_real_video     # Real UCF-101 RGB 64x64 (405 videos)
python -m omni_hwa.tasks.real_bench4_highres_scale  # Real UCF-101 128x128 (N=4,096) & 64->128

# 2. Controlled Stress Tests, Ablations & Compiled Scaling Profiler
python -m omni_hwa.tasks.bench1_1d_recall
python -m omni_hwa.tasks.bench2_2d_maze
python -m omni_hwa.tasks.bench3_video_world
python -m omni_hwa.tasks.bench4_crossmodal
python -m omni_hwa.tasks.profile_scaling

# 3. Re-render all publication charts & diagrams from saved JSON/NPZ outputs
python scripts/render_architecture.py
python scripts/render_real_visuals.py
python scripts/render_visuals_v2.py
```

---

## Repository Structure

```text
omni-hwa/
├── omni_hwa/
│   ├── model.py                         # Unified Omni-HWA v2.1 core cell, Hopfield Pool & Phantom BPTT
│   ├── baselines.py                     # Matched Flash-SDPA Transformer / ViT / DiT baselines
│   └── tasks/
│       ├── real_bench1_arc.py           # Official ARC-AGI-1 + zero-backprop demo memory
│       ├── real_bench2_moving_mnist.py  # Official Moving MNIST 64x64 (4 splits)
│       ├── real_bench3_real_video.py    # Real UCF-101 RGB 64x64 blackout & 50% occlusion
│       ├── real_bench4_highres_scale.py # Real UCF-101 128x128 (N=4,096) & zero-shot 64->128
│       ├── bench1_1d_recall.py          # 1D multi-hop recall & 8x OOD length
│       ├── bench2_2d_maze.py            # 2D shortest-path maze & 7.1x OOD grid scaling
│       ├── bench3_video_world.py        # Self-healing world model + 1-shot object memory
│       ├── bench4_crossmodal.py         # Joint 1D+2D phase-binding & 24x24 OOD canvas
│       └── profile_scaling.py           # torch.compile N=128..8192 & T=8..64 profiler
├── tests/test_omni_hwa.py               # Parameter parity, compile parity & grad unit tests
├── results/                             # Verified raw JSON logs backing every number above
├── scripts/                             # Visual & architecture diagram renderers
└── assets/                              # SVG banner, 200-DPI charts, architecture & live GIFs
```

---

## Roadmap & Project Status

> **Status (Dec 2026):** Paused after completing our 4-GPU multimodal Gates 1–3 architecture validation (**Hybrid 3:1 Omni-HWA** beat Dense DiT on unseen 512p video while running 1.32× faster at 1080p). See [`docs/CONTINUAL_OMNI_ROADMAP.md`](docs/CONTINUAL_OMNI_ROADMAP.md) for the full **Brain + Eyes + Voice + Imagination** continual-learning blueprint and benchmark summary.

---

## License

Released under the [MIT License](LICENSE) — Copyright © 2026 Fillip Isgro.

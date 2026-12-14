"""FLOPs, Latency & Peak VRAM Scaling Profiler (v2): Omni-HWA v2 vs Transformer-12L.

Profiles real measured GPU forward+backward latency and peak VRAM for BOTH eager
and `torch.compile(mode="default")` across:
  1. Sequence lengths N in {128, 256, 512, 1024, 2048, 4096, 8192} at T=12
     (Omni-HWA v2 Phantom BPTT grad=4 eager & compiled, Omni-HWA v2 Full BPTT eager,
      Transformer-12L SDPA eager & compiled)
  2. Settling depths T in {8, 16, 32, 64} at N=1024
     (Phantom BPTT grad=4 eager & compiled vs Full BPTT eager)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

from omni_hwa.baselines import ModernTransformerBlock, count_parameters
from omni_hwa.model import OmniHWAConfig, OmniHWACore


class MatchedTransformerStack(nn.Module):
    def __init__(self, dim: int = 144, num_layers: int = 12, num_heads: int = 6):
        super().__init__()
        self.blocks = nn.ModuleList(
            [ModernTransformerBlock(dim, num_heads=num_heads, mlp_ratio=2.0, use_rope=True) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for b in self.blocks:
            x = b(x)
        return x


def profile_train_step(fn, device: torch.device, warmup: int = 3, iters: int = 10) -> Dict[str, float]:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    return {
        "median_ms": round(float(np.median(times)), 3),
        "peak_vram_mb": round(peak_mb, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="results/profile_scaling_v2.json")
    parser.add_argument("--compile-mode", type=str, default="default")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch._dynamo.config.cache_size_limit = 64
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = 64
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = 256
    torch._dynamo.utils.counters.clear()
    print(f"Profiling Omni-HWA v2.1 vs Transformer-12L (eager + torch.compile) on {device} ({dtype})", flush=True)

    seq_lens = [128, 256, 512, 1024, 2048, 4096, 8192]
    batch_size = 8
    c = 72  # D = 2*C = 144

    hwa_phantom_eager = OmniHWACore(
        OmniHWAConfig(channels=c, num_slots=16, num_ticks=12, grad_ticks=4, mlp_ratio=2.0)
    ).to(device=device, dtype=dtype)
    hwa_phantom_compiled = OmniHWACore(
        OmniHWAConfig(channels=c, num_slots=16, num_ticks=12, grad_ticks=4, mlp_ratio=2.0)
    ).to(device=device, dtype=dtype)
    hwa_phantom_compiled.compile_cell(mode=args.compile_mode)

    hwa_full_eager = OmniHWACore(
        OmniHWAConfig(channels=c, num_slots=16, num_ticks=12, grad_ticks=12, mlp_ratio=2.0)
    ).to(device=device, dtype=dtype)

    tf_12l_eager = MatchedTransformerStack(dim=2 * c, num_layers=12, num_heads=6).to(device=device, dtype=dtype)
    tf_12l_compiled = torch.compile(
        MatchedTransformerStack(dim=2 * c, num_layers=12, num_heads=6).to(device=device, dtype=dtype),
        mode=args.compile_mode,
    )

    seq_results = {}
    for N in seq_lens:
        u = torch.randn(batch_size, N, c, device=device, dtype=dtype)
        v = torch.randn(batch_size, N, c, device=device, dtype=dtype)
        x = torch.randn(batch_size, N, 2 * c, device=device, dtype=dtype)

        def _hwa_p_eager():
            hwa_phantom_eager.zero_grad(set_to_none=True)
            out = hwa_phantom_eager(u, v, geometry="1d", num_ticks=12)
            (out["u"].pow(2).mean() + out["v"].pow(2).mean()).backward()

        def _hwa_p_comp():
            hwa_phantom_compiled.zero_grad(set_to_none=True)
            out = hwa_phantom_compiled(u, v, geometry="1d", num_ticks=12)
            (out["u"].pow(2).mean() + out["v"].pow(2).mean()).backward()

        def _hwa_f_eager():
            hwa_full_eager.zero_grad(set_to_none=True)
            out = hwa_full_eager(u, v, geometry="1d", num_ticks=12)
            (out["u"].pow(2).mean() + out["v"].pow(2).mean()).backward()

        def _tf_eager():
            tf_12l_eager.zero_grad(set_to_none=True)
            tf_12l_eager(x).pow(2).mean().backward()

        def _tf_comp():
            tf_12l_compiled.zero_grad(set_to_none=True)
            tf_12l_compiled(x).pow(2).mean().backward()

        hwa_phantom_eager.train()
        hwa_phantom_compiled.train()
        hwa_full_eager.train()
        tf_12l_eager.train()
        tf_12l_compiled.train()

        r_pe = profile_train_step(_hwa_p_eager, device)
        r_pc = profile_train_step(_hwa_p_comp, device)
        r_fe = profile_train_step(_hwa_f_eager, device)
        r_te = profile_train_step(_tf_eager, device)
        r_tc = profile_train_step(_tf_comp, device)

        seq_results[str(N)] = {
            "omni_hwa_v2_phantom_eager": r_pe,
            "omni_hwa_v2_phantom_compiled": r_pc,
            "omni_hwa_v2_full_bptt_eager": r_fe,
            "transformer_12l_sdpa_eager": r_te,
            "transformer_12l_sdpa_compiled": r_tc,
        }
        print(
            f"N={N:4d}: HWA-eager={r_pe['median_ms']}ms/{r_pe['peak_vram_mb']}MB | "
            f"HWA-comp={r_pc['median_ms']}ms/{r_pc['peak_vram_mb']}MB | "
            f"TF-eager={r_te['median_ms']}ms/{r_te['peak_vram_mb']}MB | "
            f"TF-comp={r_tc['median_ms']}ms/{r_tc['peak_vram_mb']}MB",
            flush=True,
        )

    # 2. Settling-depth VRAM scaling (T = 8, 16, 32, 64 at N=1024)
    tick_results = {}
    u_t = torch.randn(batch_size, 1024, c, device=device, dtype=dtype)
    v_t = torch.randn(batch_size, 1024, c, device=device, dtype=dtype)
    for T in [8, 16, 32, 64]:
        hwa_phantom_eager.cfg.grad_ticks = 4
        hwa_phantom_compiled.cfg.grad_ticks = 4
        hwa_full_eager.cfg.grad_ticks = T

        def _tp_eager():
            hwa_phantom_eager.zero_grad(set_to_none=True)
            out = hwa_phantom_eager(u_t, v_t, geometry="1d", num_ticks=T)
            (out["u"].pow(2).mean() + out["v"].pow(2).mean()).backward()

        def _tp_comp():
            hwa_phantom_compiled.zero_grad(set_to_none=True)
            out = hwa_phantom_compiled(u_t, v_t, geometry="1d", num_ticks=T)
            (out["u"].pow(2).mean() + out["v"].pow(2).mean()).backward()

        def _tf_bptt():
            hwa_full_eager.zero_grad(set_to_none=True)
            out = hwa_full_eager(u_t, v_t, geometry="1d", num_ticks=T)
            (out["u"].pow(2).mean() + out["v"].pow(2).mean()).backward()

        rpe = profile_train_step(_tp_eager, device, warmup=2, iters=6)
        rpc = profile_train_step(_tp_comp, device, warmup=2, iters=6)
        rfe = profile_train_step(_tf_bptt, device, warmup=2, iters=6)
        tick_results[str(T)] = {
            "phantom_grad4_eager": rpe,
            "phantom_grad4_compiled": rpc,
            "full_bptt_eager": rfe,
        }
        print(
            f"T={T:2d} (N=1024): Phantom-eager={rpe} | Phantom-comp={rpc} | Full-BPTT={rfe}",
            flush=True,
        )

    dynamo_counters = {
        "frames_total": int(torch._dynamo.utils.counters["frames"].get("total", 0)),
        "frames_ok": int(torch._dynamo.utils.counters["frames"].get("ok", 0)),
        "graph_breaks": dict(torch._dynamo.utils.counters["graph_break"]),
        "recompiles": dict(torch._dynamo.utils.counters["recompiles"]) if "recompiles" in torch._dynamo.utils.counters else {},
    }
    print(f"Dynamo counters: {dynamo_counters}", flush=True)

    out_data = {
        "version": "v2.1",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dtype": str(dtype),
        "compile_mode": args.compile_mode,
        "batch_size": batch_size,
        "dim": 2 * c,
        "hwa_params": count_parameters(hwa_phantom_eager),
        "tf_12l_params": count_parameters(tf_12l_eager),
        "dynamo_counters": dynamo_counters,
        "seq_len_scaling": seq_results,
        "tick_depth_scaling": tick_results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_data, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()

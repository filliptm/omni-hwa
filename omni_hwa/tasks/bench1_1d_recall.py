"""Benchmark 1 (1D): Long-Range Associative Recall & Multi-Hop Binding + OOD Length Scaling.

Task:
  A sequence of length L consists of key-value bindings `K_i V_i` separated by
  distractor noise tokens, followed by 4 query positions `Q K_q [MASK]` where
  the model must predict the bound value `V_q` (mixing 1-hop direct lookup and
  2-hop pointer chasing `K_a -> K_b, K_b -> V`).

  Trained ONLY on L = 128.
  Evaluated on:
    - ID:  L = 128
    - OOD: L = 256, 512, 1024 (2x, 4x, 8x training length!)

Tests whether Omni-HWA's Local 1D Wave Coupling (binding adjacent K->V pairs) +
O(N*K) Holographic Hopfield Pool (1-tick global retrieval) handles long-range
text/symbolic recall and extrapolates past training length without O(N^2) attention.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from omni_hwa.baselines import Transformer1DBaseline, count_parameters
from omni_hwa.model import OmniHWAConfig, OmniHWACore


# Token layout (vocab = 64):
#   0: PAD / NOISE_BASE..NOISE_BASE+15 (0..15)
#   16..39: KEYS (24 distinct keys)
#   40..59: VALUES (20 distinct values)
#   60: QUERY_1HOP token
#   61: QUERY_2HOP token
#   62: MASK token (target predicted here)
#   63: SEP token
VOCAB_SIZE = 64
KEY_START, NUM_KEYS = 16, 24
VAL_START, NUM_VALS = 40, 20
TOK_Q1 = 60
TOK_Q2 = 61
TOK_MASK = 62
TOK_SEP = 63


def generate_batch(
    batch_size: int,
    seq_len: int,
    num_pairs: int = 8,
    num_queries: int = 4,
    two_hop_prob: float = 0.35,
    rng: np.random.Generator | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate 1D associative recall + 2-hop pointer chasing batch.

    Returns:
        tokens: (B, L) long
        targets: (B, L) long (-100 at non-query positions)
        is_two_hop: (B, L) bool mask for 2-hop query positions
    """
    if rng is None:
        rng = np.random.default_rng()

    tokens = rng.integers(0, 16, size=(batch_size, seq_len), dtype=np.int64)
    targets = np.full((batch_size, seq_len), -100, dtype=np.int64)
    is_two_hop = np.zeros((batch_size, seq_len), dtype=bool)

    query_block_len = 1 + num_queries * 3  # SEP + (Q_tok, K, MASK) * num_queries
    avail_len = seq_len - query_block_len

    for b in range(batch_size):
        # Sample distinct keys
        keys = rng.choice(NUM_KEYS, size=num_pairs, replace=False) + KEY_START
        # First half map K -> Value, second half can chain K_a -> K_b -> Value
        n_direct = max(4, num_pairs - 3)
        direct_keys = keys[:n_direct]
        direct_vals = rng.integers(0, NUM_VALS, size=n_direct) + VAL_START
        chain_keys = keys[n_direct:]
        chain_targets = rng.choice(direct_keys, size=len(chain_keys), replace=True)

        kv_map = {}
        pairs = []
        for k, v in zip(direct_keys, direct_vals):
            kv_map[int(k)] = (int(v), False)
            pairs.append((int(k), int(v)))
        for ck, dk in zip(chain_keys, chain_targets):
            final_v = kv_map[int(dk)][0]
            kv_map[int(ck)] = (final_v, True)
            pairs.append((int(ck), int(dk)))

        rng.shuffle(pairs)

        # Place pairs at non-overlapping random positions across [0, avail_len - 2]
        stride = max(2, avail_len // len(pairs))
        for idx, (k, v) in enumerate(pairs):
            lo = idx * stride
            hi = min(avail_len - 2, (idx + 1) * stride - 2)
            pos = lo if hi <= lo else int(rng.integers(lo, hi + 1))
            tokens[b, pos] = k
            tokens[b, pos + 1] = v

        # Query suffix
        q_start = avail_len
        tokens[b, q_start] = TOK_SEP
        all_keys = list(kv_map.keys())
        direct_list = [int(k) for k in direct_keys]
        chain_list = [int(k) for k in chain_keys]

        for qi in range(num_queries):
            p = q_start + 1 + qi * 3
            use_2h = (len(chain_list) > 0) and (rng.random() < two_hop_prob)
            if use_2h:
                qk = int(rng.choice(chain_list))
                tokens[b, p] = TOK_Q2
                is_two_hop[b, p + 2] = True
            else:
                qk = int(rng.choice(direct_list))
                tokens[b, p] = TOK_Q1
            tokens[b, p + 1] = qk
            tokens[b, p + 2] = TOK_MASK
            targets[b, p + 2] = kv_map[qk][0]

    return (
        torch.from_numpy(tokens),
        torch.from_numpy(targets),
        torch.from_numpy(is_two_hop),
    )


class OmniHWA1DModel(nn.Module):
    """Omni-HWA wrapped for 1D symbolic/text sequence reasoning."""

    def __init__(self, vocab_size: int, cfg: OmniHWAConfig):
        super().__init__()
        self.cfg = cfg
        c = cfg.channels
        self.embed = nn.Embedding(vocab_size, 2 * c)
        self.core = OmniHWACore(cfg)
        self.head = nn.Linear(2 * c, vocab_size)

    def forward(self, tokens: torch.Tensor, num_ticks: int | None = None, return_all: bool = False):
        x = self.embed(tokens)
        u_in, v_in = x.chunk(2, dim=-1)
        out = self.core(
            u_in,
            v_in,
            geometry="1d",
            num_ticks=num_ticks,
            return_all_states=return_all,
        )
        logits = self.head(torch.cat([out["u"], out["v"]], dim=-1))
        if return_all and out["all_states"] is not None:
            all_logits = [self.head(torch.cat([su, sv], dim=-1)) for (su, sv) in out["all_states"]]
            return logits, out, all_logits
        return logits, out


def evaluate_model(
    model: nn.Module,
    is_hwa: bool,
    seq_lens: List[int],
    device: torch.device,
    num_batches: int = 20,
    batch_size: int = 32,
    eval_ticks: int | None = None,
    seed: int = 999,
) -> Dict[str, Dict[str, float]]:
    model.eval()
    results = {}
    with torch.no_grad():
        for L in seq_lens:
            rng = np.random.default_rng(seed + L)
            correct_all, total_all = 0, 0
            correct_1h, total_1h = 0, 0
            correct_2h, total_2h = 0, 0
            ticks_sum = 0.0
            lat_ms = []

            for bi in range(num_batches):
                tok, tgt, two_h = generate_batch(batch_size, L, num_pairs=8, num_queries=4, rng=rng)
                tok = tok.to(device)
                tgt = tgt.to(device)
                two_h = two_h.to(device)

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                if is_hwa:
                    logits, out = model(tok, num_ticks=eval_ticks)
                    ticks_sum += float(out["ticks_used"])
                else:
                    logits = model(tok)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                if bi >= 2:  # skip warmup
                    lat_ms.append((time.perf_counter() - t0) * 1000.0)

                preds = logits.argmax(dim=-1)
                valid = tgt != -100
                m1 = valid & (~two_h)
                m2 = valid & two_h

                correct_all += int((preds[valid] == tgt[valid]).sum().item())
                total_all += int(valid.sum().item())
                correct_1h += int((preds[m1] == tgt[m1]).sum().item())
                total_1h += int(m1.sum().item())
                correct_2h += int((preds[m2] == tgt[m2]).sum().item())
                total_2h += int(m2.sum().item())

            results[f"L={L}"] = {
                "acc_all": round(100.0 * correct_all / max(total_all, 1), 2),
                "acc_1hop": round(100.0 * correct_1h / max(total_1h, 1), 2),
                "acc_2hop": round(100.0 * correct_2h / max(total_2h, 1), 2),
                "avg_ticks": round(ticks_sum / num_batches, 2) if is_hwa else 0.0,
                "latency_ms": round(float(np.median(lat_ms)), 3) if lat_ms else 0.0,
            }
    return results


def train_and_eval(
    name: str,
    model: nn.Module,
    is_hwa: bool,
    device: torch.device,
    steps: int = 1200,
    batch_size: int = 64,
    lr: float = 2e-3,
    seed: int = 42,
    use_deep_sup: bool = True,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = model.to(device)
    n_params = count_parameters(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    loss_hist = []
    t_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    for step in range(1, steps + 1):
        tok, tgt, _ = generate_batch(batch_size, seq_len=128, num_pairs=8, num_queries=4, rng=rng)
        tok = tok.to(device)
        tgt = tgt.to(device)

        opt.zero_grad(set_to_none=True)
        if is_hwa:
            # Slight tick jitter teaches fixed-point attractor stability
            t_cur = int(rng.integers(10, 15))
            if use_deep_sup:
                logits, out, all_logits = model(tok, num_ticks=t_cur, return_all=True)
                # Deep supervision over the last grad_ticks states (Equilibrium Matching)
                k_sup = min(len(all_logits), max(1, model.cfg.grad_ticks))
                sub = all_logits[-k_sup:]
                weights = [0.5 ** (k_sup - 1 - i) for i in range(k_sup)]
                wsum = sum(weights)
                loss = sum(
                    (w / wsum) * F.cross_entropy(lg.reshape(-1, VOCAB_SIZE), tgt.reshape(-1), ignore_index=-100)
                    for w, lg in zip(weights, sub)
                )
            else:
                logits, out = model(tok, num_ticks=t_cur, return_all=False)
                loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), tgt.reshape(-1), ignore_index=-100)
        else:
            logits = model(tok)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), tgt.reshape(-1), ignore_index=-100)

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

    eval_res = evaluate_model(
        model,
        is_hwa=is_hwa,
        seq_lens=[128, 256, 512, 1024],
        device=device,
        num_batches=20,
        batch_size=32,
        eval_ticks=14 if is_hwa else None,
        seed=seed + 1000,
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
    parser.add_argument("--steps", type=int, default=1400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="results/bench1_1d_recall_v2.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Benchmark 1 (1D Recall + OOD Length) on {device}", flush=True)

    # 1. Full Omni-HWA (1D) — ~408K params
    hwa_cfg = OmniHWAConfig(
        channels=72,
        num_slots=24,
        num_ticks=12,
        grad_ticks=4,
        mlp_ratio=2.0,
        use_complex_phase=True,
        use_hopfield_pool=True,
        use_adaptive_halt=True,
        halt_threshold=0.02,
        min_ticks=4,
    )
    hwa_full = OmniHWA1DModel(VOCAB_SIZE, hwa_cfg)

    # 2. Parameter-matched Modern RoPE + SwiGLU Transformer (3 layers, slightly MORE params than HWA!)
    tf_model = Transformer1DBaseline(
        vocab_size=VOCAB_SIZE,
        dim=128,
        num_layers=3,
        num_heads=4,
        mlp_ratio=1.75,
    )

    # 3. Ablation A: Real-only (no complex phase rotation / Kuramoto)
    cfg_real = OmniHWAConfig(**{**hwa_cfg.__dict__, "use_complex_phase": False})
    hwa_real = OmniHWA1DModel(VOCAB_SIZE, cfg_real)

    # 4. Ablation B: No Hopfield Pool (local wave coupling only)
    cfg_nopool = OmniHWAConfig(**{**hwa_cfg.__dict__, "use_hopfield_pool": False})
    hwa_nopool = OmniHWA1DModel(VOCAB_SIZE, cfg_nopool)

    # 5. Ablation C: Fixed ticks (no adaptive halt, no deep supervision)
    cfg_fixed = OmniHWAConfig(**{**hwa_cfg.__dict__, "use_adaptive_halt": False})
    hwa_fixed = OmniHWA1DModel(VOCAB_SIZE, cfg_fixed)

    print(
        f"Param parity: Omni-HWA={count_parameters(hwa_full):,} vs Transformer={count_parameters(tf_model):,}",
        flush=True,
    )

    out_data = {
        "benchmark": "bench1_1d_recall",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "steps": args.steps,
        "train_seq_len": 128,
        "runs": {},
    }

    out_data["runs"]["omni_hwa"] = train_and_eval(
        "omni_hwa", hwa_full, True, device, steps=args.steps, batch_size=args.batch_size, lr=2e-3, seed=args.seed, use_deep_sup=True
    )
    out_data["runs"]["transformer_rope"] = train_and_eval(
        "transformer_rope", tf_model, False, device, steps=args.steps, batch_size=args.batch_size, lr=2e-3, seed=args.seed
    )
    out_data["runs"]["ablation_real_only"] = train_and_eval(
        "ablation_real_only", hwa_real, True, device, steps=args.steps, batch_size=args.batch_size, lr=2e-3, seed=args.seed, use_deep_sup=True
    )
    out_data["runs"]["ablation_no_hopfield"] = train_and_eval(
        "ablation_no_hopfield", hwa_nopool, True, device, steps=args.steps, batch_size=args.batch_size, lr=2e-3, seed=args.seed, use_deep_sup=True
    )
    out_data["runs"]["ablation_fixed_ticks"] = train_and_eval(
        "ablation_fixed_ticks", hwa_fixed, True, device, steps=args.steps, batch_size=args.batch_size, lr=2e-3, seed=args.seed, use_deep_sup=False
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_data, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()

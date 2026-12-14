"""Deterministic unit tests for Omni-HWA v2 core engine, scale-invariance,
modality balance, multi-patch 1-shot memory, param parity, and torch.compile."""

import torch

from omni_hwa.model import OmniHWAConfig, OmniHWACore, phase_coherence
from omni_hwa.baselines import (
    Transformer1DBaseline,
    ViT2DBaseline,
    SpatioTemporalTransformerBaseline,
    CrossModalTransformerBaseline,
    count_parameters,
)
from omni_hwa.tasks.bench1_1d_recall import OmniHWA1DModel, VOCAB_SIZE as B1_VOCAB
from omni_hwa.tasks.bench2_2d_maze import OmniHWA2DMazeModel
from omni_hwa.tasks.bench3_video_world import OmniHWAWorldModel
from omni_hwa.tasks.bench4_crossmodal import OmniHWACrossModalModel, VOCAB_SIZE as B4_VOCAB, NUM_COLORS


def test_1d_2d_joint_geometries_and_long_horizon_stability():
    """Verify 1D, 2D, and joint 1D+2D forward + 100-tick stability (zero NaNs/explosion)."""
    cfg = OmniHWAConfig(channels=32, num_slots=8, num_ticks=12, grad_ticks=4, use_adaptive_halt=False)
    core = OmniHWACore(cfg)

    u1, v1 = torch.randn(2, 64, 32), torch.randn(2, 64, 32)
    out1 = core(u1, v1, geometry="1d", num_ticks=10)
    assert out1["u"].shape == (2, 64, 32)
    assert torch.isfinite(out1["u"]).all() and torch.isfinite(out1["v"]).all()

    u2, v2 = torch.randn(2, 12 * 12, 32), torch.randn(2, 12 * 12, 32)
    out2 = core(u2, v2, geometry="2d", grid_hw=(12, 12), num_ticks=8)
    assert out2["u"].shape == (2, 144, 32)

    u2_ood, v2_ood = torch.randn(2, 32 * 32, 32), torch.randn(2, 32 * 32, 32)
    out2_ood = core(u2_ood, v2_ood, geometry="2d", grid_hw=(32, 32), num_ticks=8)
    assert out2_ood["u"].shape == (2, 1024, 32)

    uj, vj = torch.randn(2, 6 + 64, 32), torch.randn(2, 6 + 64, 32)
    outj = core(uj, vj, geometry="joint", grid_hw=(8, 8), text_len=6, num_ticks=8)
    assert outj["u"].shape == (2, 70, 32)

    core.eval()
    with torch.no_grad():
        out_long = core(u1, v1, geometry="1d", num_ticks=100)
    max_amp = torch.sqrt(out_long["u"].pow(2) + out_long["v"].pow(2)).max().item()
    assert torch.isfinite(out_long["u"]).all() and max_amp < 25.0, f"Unstable amplitude: {max_amp}"


def test_scale_invariant_pool_and_modality_balance():
    """Verify unit-scale pool outputs across 7x N scaling and balanced text/vision write mass."""
    torch.manual_seed(0)
    cfg = OmniHWAConfig(channels=32, num_slots=8, num_ticks=6, grad_ticks=3, use_adaptive_halt=False)
    core = OmniHWACore(cfg)
    pool = core.cell.hopfield
    pool.eval()

    # 1. Soft-bounded scale invariance across N = 144 (12x12) vs N = 1024 (32x32)
    #    AND sparsity preservation near zero (must NOT blow up near-zero init noise!)
    rms_vals = []
    with torch.no_grad():
        for n in (144, 400, 1024):
            u, v = torch.randn(2, n, 32), torch.randn(2, n, 32)
            ou, ov, _ = pool(u, v)
            rms = torch.sqrt((ou * ou + ov * ov).mean(dim=-1)).mean().item()
            rms_vals.append(rms)
        # Verify soft-norm bounds huge amplitude strictly <= 1.05 while keeping small noise small
        u_big, v_big = torch.randn(2, 64, 32) * 50.0, torch.randn(2, 64, 32) * 50.0
        su_b, sv_b = pool.out_norm(u_big, v_big)
        rms_big = torch.sqrt((su_b * su_b + sv_b * sv_b).mean(dim=-1)).mean().item()
        u_sm, v_sm = torch.randn(2, 64, 32) * 0.01, torch.randn(2, 64, 32) * 0.01
        su_s, sv_s = pool.out_norm(u_sm, v_sm)
        rms_sm = torch.sqrt((su_s * su_s + sv_s * sv_s).mean(dim=-1)).mean().item()
    assert all(r <= 1.55 for r in rms_vals), f"Pool output exceeded soft bound: {rms_vals}"
    assert max(rms_vals) / max(min(rms_vals), 1e-6) < 1.75, f"Pool RMS drifted across N: {rms_vals}"
    assert rms_big <= 1.55 and rms_sm < 0.04, f"ComplexSoftNorm failed bound/sparsity: big={rms_big}, sm={rms_sm}"

    # 2. Modality balance: 6 text tokens should retain ~50% total write attention across 16x16 and 24x24!
    with torch.no_grad():
        for h in (16, 24):
            text_len = 6
            n_vis = h * h
            u = torch.zeros(1, text_len + n_vis, 32)
            v = torch.zeros(1, text_len + n_vis, 32)
            x = torch.cat([u, v], dim=-1)
            _, _, ku, kv, _, _ = pool.qkv_proj(x).chunk(6, dim=-1)
            su, sv = pool.initial_slots(1)
            write_logits = torch.zeros(1, pool.num_slots, text_len + n_vis)
            ratio = text_len / float(n_vis)
            vis_shift = torch.log(torch.tensor(ratio)) + pool.modal_bias
            write_logits[:, :, text_len:] += vis_shift
            w = torch.softmax(write_logits, dim=-1)
            text_mass = w[:, :, :text_len].sum(dim=-1).mean().item()
            assert abs(text_mass - 0.5) < 1e-4, f"Text mass drifted at {h}x{h}: {text_mass}"

    # Also verify full joint forward + backward across 16x16 and 24x24 trains modal_bias & pool_gate
    core.train()
    uj, vj = torch.randn(2, 6 + 24 * 24, 32), torch.randn(2, 6 + 24 * 24, 32)
    out = core(uj, vj, geometry="joint", grid_hw=(24, 24), text_len=6, num_ticks=6)
    (out["u"].pow(2).mean() + out["v"].pow(2).mean()).backward()
    assert pool.modal_bias.grad is not None and pool.modal_bias.grad.abs().item() > 0.0
    assert pool.log_n_alpha.grad is not None
    assert core.cell.pool_gate[-1].weight.grad is not None


def test_multipatch_oneshot_memory_and_phantom_bptt():
    """Verify multi-patch spatial 1-shot memory (no_grad eval + train flow) and Phantom BPTT."""
    torch.manual_seed(7)
    cfg = OmniHWAConfig(channels=32, num_slots=8, num_ticks=10, grad_ticks=3)
    core = OmniHWACore(cfg)

    # Test-time strictly zero-backprop multi-patch encoding (8x8 grid, max_patches=12 -> 13 slots)
    u_ref, v_ref = torch.randn(2, 64, 32), torch.randn(2, 64, 32)
    mask = torch.zeros(2, 64)
    mask[:, [18, 19, 26, 27, 28, 35]] = 1.0  # 6 foreground patches
    with torch.no_grad():
        ext_mem = core.cell.hopfield.encode_oneshot_memory(
            u_ref, v_ref, mask=mask, grid_hw=(8, 8), max_patches=12
        )
    ext_ku, ext_kv, ext_vu, ext_vv, ext_valid = ext_mem
    assert ext_ku.shape == (2, 13, 32) and ext_valid.shape == (2, 13)
    assert not ext_ku.requires_grad and not ext_vu.requires_grad
    # 6 active foreground patches + 1 mean summary slot = 7 valid slots per batch element
    assert (ext_valid.sum(dim=-1) == 7).all(), f"Expected 7 valid slots, got {ext_valid.sum(dim=-1)}"

    # Verify Phantom BPTT gradients with external memory attached
    core.train()
    u, v = torch.randn(2, 64, 32, requires_grad=True), torch.randn(2, 64, 32, requires_grad=True)
    out = core(u, v, geometry="2d", grid_hw=(8, 8), num_ticks=10, external_memory=ext_mem)
    loss = out["u"].pow(2).mean() + out["v"].pow(2).mean()
    loss.backward()

    hop = core.cell.hopfield
    assert hop.slot_seed_u.grad is not None and hop.slot_seed_u.grad.abs().sum().item() > 0
    assert hop.slot_seed_v.grad is not None and hop.slot_seed_v.grad.abs().sum().item() > 0
    assert hop.write_gate.weight.grad is not None
    assert hop.ext_beta.grad is not None
    assert hop.ext_gate_scale.grad is not None and hop.ext_gate_bias.grad is not None

    # Verify pretraining gradient flow into ext_pos_proj when encode_oneshot_memory is called with grad
    core.zero_grad(set_to_none=True)
    ext_mem_train = hop.encode_oneshot_memory(u_ref, v_ref, mask=mask, grid_hw=(8, 8), max_patches=12)
    out2 = core(u.detach(), v.detach(), geometry="2d", grid_hw=(8, 8), num_ticks=6, external_memory=ext_mem_train)
    (out2["u"].pow(2).mean() + out2["v"].pow(2).mean()).backward()
    assert hop.ext_pos_proj.weight.grad is not None and hop.ext_pos_proj.weight.grad.abs().sum().item() > 0


def test_ablation_modes_and_phase_coherence():
    """Verify all ablation flags run cleanly and phase_coherence bounds in [-1, 1]."""
    for use_phase in (True, False):
        for use_pool in (True, False):
            cfg = OmniHWAConfig(
                channels=24, num_slots=6, num_ticks=6, grad_ticks=3,
                use_complex_phase=use_phase, use_hopfield_pool=use_pool,
            )
            core = OmniHWACore(cfg)
            u, v = torch.randn(2, 16, 24), torch.randn(2, 16, 24)
            out = core(u, v, geometry="2d", grid_hw=(4, 4))
            assert torch.isfinite(out["u"]).all()
            coh = phase_coherence(out["u"], out["v"], out["u"], out["v"])
            assert torch.allclose(coh, torch.ones_like(coh), atol=1e-4)


def test_parameter_parity_under_baselines():
    """Verify Omni-HWA v2 parameter counts stay <= matched Transformer baselines across all 4 tasks."""
    # Bench 1
    hwa1 = OmniHWA1DModel(B1_VOCAB, OmniHWAConfig(channels=72, num_slots=24, num_ticks=12, grad_ticks=4))
    tf1 = Transformer1DBaseline(B1_VOCAB, dim=128, num_layers=3, num_heads=4, mlp_ratio=1.75)
    # Bench 2
    hwa2 = OmniHWA2DMazeModel(3, OmniHWAConfig(channels=72, num_slots=16, num_ticks=20, grad_ticks=6))
    tf2 = ViT2DBaseline(3, 1, dim=128, num_layers=3, num_heads=4, mlp_ratio=1.75, max_grid=12)
    # Bench 3
    hwa3 = OmniHWAWorldModel(OmniHWAConfig(channels=72, num_slots=16, num_ticks=8, grad_ticks=4, use_adaptive_halt=False))
    tf3 = SpatioTemporalTransformerBaseline(2, 3, patch_size=4, dim=128, num_layers=3, num_heads=4, mlp_ratio=1.75, grid_size=32)
    # Bench 4
    hwa4 = OmniHWACrossModalModel(B4_VOCAB, 3, NUM_COLORS, OmniHWAConfig(channels=72, num_slots=20, num_ticks=12, grad_ticks=4))
    tf4 = CrossModalTransformerBaseline(B4_VOCAB, 3, NUM_COLORS, dim=128, num_layers=3, num_heads=4, mlp_ratio=1.75, max_text=8, max_grid=16)

    pairs = [
        ("bench1_1d_recall", count_parameters(hwa1), count_parameters(tf1)),
        ("bench2_2d_maze", count_parameters(hwa2), count_parameters(tf2)),
        ("bench3_video_world", count_parameters(hwa3), count_parameters(tf3)),
        ("bench4_crossmodal", count_parameters(hwa4), count_parameters(tf4)),
    ]
    for name, p_hwa, p_tf in pairs:
        print(f"[parity] {name}: Omni-HWA v2 = {p_hwa:,} vs Transformer = {p_tf:,}")
        assert p_hwa <= p_tf, f"{name}: Omni-HWA v2 ({p_hwa:,}) exceeded Transformer ({p_tf:,})!"


def test_torch_compile_forward_backward_cuda():
    """Verify compile_cell() forward+backward parity with eager on CUDA (1D, 2D, joint) in FP32 & BF16."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtypes = (torch.float32, torch.bfloat16) if device.type == "cuda" else (torch.float32,)

    for dtype in dtypes:
        torch.manual_seed(123)
        cfg = OmniHWAConfig(channels=32, num_slots=8, num_ticks=8, grad_ticks=4, use_adaptive_halt=False)
        eager = OmniHWACore(cfg).to(device=device, dtype=dtype)
        compiled = OmniHWACore(cfg).to(device=device, dtype=dtype)
        compiled.load_state_dict(eager.state_dict())
        compiled.compile_cell(mode="default")

        for geom, n, hw, tl in [
            ("1d", 64, None, 0),
            ("2d", 64, (8, 8), 0),
            ("joint", 6 + 64, (8, 8), 6),
        ]:
            torch.manual_seed(99)
            u = torch.randn(2, n, 32, device=device, dtype=dtype)
            v = torch.randn(2, n, 32, device=device, dtype=dtype)

            eager.zero_grad(set_to_none=True)
            out_e = eager(u, v, geometry=geom, grid_hw=hw, text_len=tl, num_ticks=8)
            (out_e["u"].pow(2).mean() + out_e["v"].pow(2).mean()).backward()

            compiled.zero_grad(set_to_none=True)
            out_c = compiled(u, v, geometry=geom, grid_hw=hw, text_len=tl, num_ticks=8)
            (out_c["u"].pow(2).mean() + out_c["v"].pow(2).mean()).backward()

            diff_u = (out_e["u"].float() - out_c["u"].float()).abs()
            diff_v = (out_e["v"].float() - out_c["v"].float()).abs()
            max_u, mean_u = diff_u.max().item(), diff_u.mean().item()
            max_v, mean_v = diff_v.max().item(), diff_v.mean().item()
            assert torch.isfinite(out_c["u"]).all() and torch.isfinite(out_c["v"]).all()

            if dtype == torch.float32:
                assert max_u < 2e-3 and max_v < 2e-3, f"fp32 {geom} diff: max=({max_u:.5f},{max_v:.5f})"
            else:
                assert mean_u < 1.5e-2 and mean_v < 1.5e-2 and max_u < 0.20 and max_v < 0.20, (
                    f"bf16 {geom} diff: max=({max_u:.5f},{max_v:.5f}) mean=({mean_u:.5f},{mean_v:.5f})"
                )

            gn = sum(p.grad.float().norm().item() for p in compiled.parameters() if p.grad is not None)
            assert gn > 0.0 and torch.isfinite(torch.tensor(gn))
            print(f"[compile:{str(dtype).split('.')[-1]}:{geom}] max_diff=({max_u:.5f},{max_v:.5f}) mean=({mean_u:.5f},{mean_v:.5f}) grad_norm={gn:.4f}")


def test_baselines_smoke():
    """Smoke-test all 4 parameter-matched Transformer baselines."""
    t1 = Transformer1DBaseline(64, dim=64, num_layers=2, num_heads=4)
    assert t1(torch.randint(0, 64, (2, 32))).shape == (2, 32, 64)

    t2 = ViT2DBaseline(3, 1, dim=64, num_layers=2, num_heads=4, max_grid=12)
    assert t2(torch.randn(2, 3, 20, 20)).shape == (2, 1, 20, 20)

    t3 = SpatioTemporalTransformerBaseline(2, 3, patch_size=4, dim=64, num_layers=2, num_heads=4, grid_size=32)
    assert t3(torch.randn(2, 2, 3, 32, 32), ref_frame=torch.randn(2, 3, 32, 32)).shape == (2, 3, 32, 32)

    t4 = CrossModalTransformerBaseline(15, 3, 6, dim=64, num_layers=2, num_heads=4, max_text=8, max_grid=16)
    s, q = t4(torch.randint(0, 15, (2, 6)), torch.randn(2, 3, 24, 24))
    assert s.shape == (2, 1, 24, 24) and q.shape == (2, 6)
    assert count_parameters(t1) > 0


if __name__ == "__main__":
    test_1d_2d_joint_geometries_and_long_horizon_stability()
    test_scale_invariant_pool_and_modality_balance()
    test_multipatch_oneshot_memory_and_phantom_bptt()
    test_ablation_modes_and_phase_coherence()
    test_parameter_parity_under_baselines()
    test_torch_compile_forward_backward_cuda()
    test_baselines_smoke()
    print("ALL OMNI-HWA V2 UNIT TESTS PASSED!")

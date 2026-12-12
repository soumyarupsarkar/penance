"""Unit tests for the standalone catpt (Cached-Activation Tail) runtime."""

from __future__ import annotations

import pytest
import torch

from catpt.cache import BoundaryCache
from catpt.exl3 import bits_from_trellis_shape, codebook_np, dequant_exl3, exl3_matmul_from_wq, unpack_trellis
from catpt.models.dsv41_tail import (
    CATLoRALinear,
    DeepSeekV41Config,
    apply_rope_tail,
    build_compressed_rope_cs,
    fp4_qd_nograd,
    fp4_unpack,
    fp8_qd_ste,
    hc_mixes,
    hc_post,
    hc_pre,
    sparse_attn_chunked,
)
from catpt.parity import verify_logit_parity


def test_exl3_codebooks_and_batched_dequant():
    torch.manual_seed(0)
    for name in ("mul1", "mcg", "3inst"):
        cb = codebook_np(name)
        assert cb.shape == (65536,)
        assert torch.isfinite(torch.from_numpy(cb.astype("float32"))).all()

    # Test integer (3-bit) and half-bit (2.5-bit) batched trellis unpack & Hadamard dequant
    for bits in (2, 2.5, 3, 5):
        words = int(16 * bits)
        tr = torch.randint(-32768, 32767, (2, 8, 8, words), dtype=torch.int16)
        assert bits_from_trellis_shape(tr.shape) == float(bits)
        wq = unpack_trellis(tr, "mul1")
        assert wq.shape == (2, 128, 128)
        assert wq.dtype == torch.float16
        # Verify batch item 0 equals single-matrix unpack
        wq0 = unpack_trellis(tr[0], "mul1")
        assert torch.equal(wq[0], wq0)
        suh = torch.ones((2, 128), dtype=torch.float16)
        svh = torch.ones((2, 128), dtype=torch.float16)
        w = dequant_exl3(tr, suh, svh, "mul1", out_dtype=torch.bfloat16)
        assert w.shape == (2, 128, 128)
        assert torch.isfinite(w.float()).all()

    # Verify Hadamard-on-activations exl3_matmul_from_wq matches dequant_exl3 in forward & backward
    tr = torch.randint(-32768, 32767, (8, 8, 48), dtype=torch.int16)
    suh = torch.randn(128, dtype=torch.float16)
    svh = torch.randn(128, dtype=torch.float16)
    w_dense = dequant_exl3(tr, suh, svh, "mul1", out_dtype=torch.float32)
    wq = unpack_trellis(tr, "mul1")
    x1 = torch.randn(6, 128, dtype=torch.float32, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y_ref = x1 @ w_dense
    y_fast = exl3_matmul_from_wq(x2, wq, suh, svh)
    assert torch.allclose(y_fast, y_ref, atol=5e-2, rtol=2e-2)
    y_ref.sum().backward()
    y_fast.sum().backward()
    assert torch.allclose(x2.grad, x1.grad, atol=5e-2, rtol=2e-2)


def test_boundary_cache_roundtrip(tmp_path):
    cache = BoundaryCache(tmp_path / "bcache")
    cache.init(cut_layer=32, model_name="deepseek-v41-keys", provenance={"variant": "keys"})
    h = torch.randn(16, 4, 32, dtype=torch.bfloat16)
    pre = torch.rand(16, 4, dtype=torch.float32)
    cache.save_sample("s0", {"h": h, "pre": pre}, metadata={"len": 16})
    loaded = cache.load_sample("s0")
    assert torch.equal(loaded["h"], h)
    assert torch.equal(loaded["pre"], pre)
    assert len(cache.list_samples()) == 1


def test_catbin_roundtrip_and_indexing(tmp_path):
    import struct
    import numpy as np
    from catpt.cache import CATBIN_HEADER_FMT, CATBIN_MAGIC

    dump_dir = tmp_path / "catdump"
    dump_dir.mkdir()
    t, hc, hidden, hd, ihd = 8, 4, 16, 32, 32
    ids = np.arange(10, 10 + t, dtype=np.int32)
    h = torch.randn(t, hc, hidden, dtype=torch.bfloat16)
    pre = torch.rand(t, hc, dtype=torch.float32)
    cc = torch.randint(0, 255, (t, hd // 2), dtype=torch.uint8)
    cs = torch.randint(0, 255, (t, hd // 16), dtype=torch.uint8)
    ic = torch.randint(0, 255, (t, ihd // 2), dtype=torch.uint8)
    is_ = torch.randint(0, 255, (t, ihd // 32), dtype=torch.uint8)
    logits = np.linspace(-2.0, 2.0, 64, dtype=np.float32)

    payload = bytearray(struct.pack(CATBIN_HEADER_FMT, CATBIN_MAGIC, 32, t, hc, hidden, hd, ihd))
    payload += ids.tobytes()
    payload += h.view(torch.uint16).numpy().tobytes()
    payload += pre.numpy().tobytes()
    payload += cc.numpy().tobytes()
    payload += cs.numpy().tobytes()
    payload += ic.numpy().tobytes()
    payload += is_.numpy().tobytes()
    (dump_dir / "s00001.catbin").write_bytes(bytes(payload))
    (dump_dir / "s00001.logits.f32").write_bytes(logits.tobytes())

    cache = BoundaryCache(dump_dir)
    manifest = cache.index_catbin_dir(cut_layer=32, model_name="deepseek-v41-keys")
    assert len(manifest["samples"]) == 1
    assert manifest["samples"][0]["has_logits"] is True
    loaded = cache.load_sample("s00001", expected_cut_layer=32)
    assert torch.equal(loaded["input_ids"], torch.from_numpy(ids).long())
    assert torch.equal(loaded["h"], h)
    assert torch.equal(loaded["pre"], pre)
    assert torch.equal(loaded["comp_codes_20"], cc)
    assert torch.equal(loaded["idx_scales_20"], is_)
    assert torch.allclose(loaded["ref_logits"], torch.from_numpy(logits))
    with pytest.raises(ValueError, match="cut_layer mismatch"):
        cache.load_sample("s00001", expected_cut_layer=36)


def test_parity_exact_threshold_and_router_no_nan():
    # 19/20 exact 0.95 must pass min_top1_agreement=0.95 (float64 precision)
    ref = torch.zeros(20, 8)
    ref[:, 0] = 5.0
    tst = ref.clone()
    tst[0, 1] = 6.0  # 1 mismatch -> 19/20 = 0.95
    rep = verify_logit_parity(ref, tst, min_top1_agreement=0.95, max_mean_kl=10.0, max_rel_l2=10.0)
    assert rep.top1_agreement == pytest.approx(0.95, abs=1e-12)
    assert rep.passed

    # Unselected MoE expert with logit -200 (softplus == 0.0) must NOT produce NaN gradient
    x = torch.randn(4, 16, dtype=torch.bfloat16, requires_grad=True)
    gate_w = torch.randn(32, 16, dtype=torch.float32) * 0.1
    gate_w[0] = -200.0  # forces unselected logit << -100
    gate_b = torch.zeros(32, dtype=torch.float32)
    logits = x.to(torch.float32) @ gate_w.t()
    with torch.no_grad():
        sp_ng = torch.where(logits > 20.0, logits, torch.nn.functional.softplus(logits))
        sel = sp_ng.clamp_min(0.0).sqrt() + gate_b
        _, order = torch.sort(sel, dim=-1, descending=True, stable=True)
        ind = order[:, :6]
    logits_sel = logits.gather(1, ind)
    wts = torch.where(logits_sel > 20.0, logits_sel, torch.nn.functional.softplus(logits_sel)).clamp_min(1e-24).sqrt()
    wts = wts / (wts.sum(-1, keepdim=True) + 1e-20)
    wts.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad.float()).all()


def test_logit_parity_gate():
    ref = torch.randn(8, 256)
    rep_ok = verify_logit_parity(ref, ref + 1e-4 * torch.randn_like(ref))
    assert rep_ok.passed
    assert rep_ok.top1_agreement == 1.0
    assert rep_ok.mean_kl_ref_to_test < 1e-5

    rep_bad = verify_logit_parity(ref, -ref)
    assert not rep_bad.passed
    assert rep_bad.top1_agreement < 0.2


def test_cat_lora_linear_zero_init_and_disable_adapter():
    state = {"enabled": True}
    w = torch.randn(64, 32, dtype=torch.bfloat16)
    lin = CATLoRALinear(w, adapter_state=state, lora_r=8, lora_alpha=16.0)
    x = torch.randn(4, 64, dtype=torch.bfloat16, requires_grad=True)

    # Step 0: lora_B == 0 -> exact zero delta
    y_on = lin(x)
    state["enabled"] = False
    y_off = lin(x)
    assert torch.equal(y_on, y_off)

    # Non-zero lora_B -> differentiable & toggleable
    state["enabled"] = True
    with torch.no_grad():
        lin.lora_B.normal_(std=0.05)
    y_mod = lin(x)
    assert not torch.allclose(y_mod, y_off)
    y_mod.float().sum().backward()
    assert lin.lora_A.grad is not None and lin.lora_A.grad.abs().sum() > 0
    assert lin.lora_B.grad is not None and lin.lora_B.grad.abs().sum() > 0
    assert x.grad is not None and x.grad.abs().sum() > 0


def test_dsv41_primitives_differentiable():
    cfg = DeepSeekV41Config(hidden=64, heads=4, head_dim=32, rope_dim=16)
    cos, sin = build_compressed_rope_cs(cfg, 32, device="cpu")
    x = torch.randn(10, 4, 32, dtype=torch.bfloat16, requires_grad=True)
    y = apply_rope_tail(x, cos[:10], sin[:10], 16, inverse=False)
    z = apply_rope_tail(y, cos[:10], sin[:10], 16, inverse=True)
    assert torch.allclose(z.float(), x.float(), atol=2e-2, rtol=2e-2)
    z.float().sum().backward()
    assert x.grad is not None

    # FP8 STE passes gradient cleanly
    kv = torch.randn(6, 64, dtype=torch.bfloat16, requires_grad=True)
    kv_q = fp8_qd_ste(kv, 32)
    kv_q.float().sum().backward()
    assert torch.allclose(kv.grad.float(), torch.ones_like(kv.grad.float()))

    # Hyper-connections + sparse attention chunked
    h = torch.randn(12, 4, 64, dtype=torch.bfloat16, requires_grad=True)
    fn = torch.randn(24, 4 * 64, dtype=torch.float32) * 0.02
    scale = torch.ones(3, dtype=torch.float32)
    base = torch.zeros(24, dtype=torch.float32)
    pre, post, comb = hc_mixes(h, fn, scale, base, cfg)
    c = hc_pre(h, pre)
    h2 = hc_post(c, h, post, comb)
    h2.float().sum().backward()
    assert h.grad is not None

    q = torch.randn(10, 4, 32, dtype=torch.bfloat16, requires_grad=True)
    keys = torch.randn(10, 32, dtype=torch.bfloat16, requires_grad=True)
    sink = torch.zeros(4, dtype=torch.float32)
    idx = torch.arange(10).unsqueeze(0).expand(10, 10)
    o_full = sparse_attn_chunked(q, keys, sink, idx, 32**-0.5, q_block=10)
    o_chunk = sparse_attn_chunked(q, keys, sink, idx, 32**-0.5, q_block=3)
    assert torch.allclose(o_full.float(), o_chunk.float(), atol=1e-3)
    o_chunk.float().sum().backward()
    assert q.grad is not None and keys.grad is not None

    # FP4 pack/unpack parity against fp4_qd_nograd
    raw = torch.randn(4, 64, dtype=torch.bfloat16)
    qd = fp4_qd_nograd(raw, block=16, e4m3_scale=True)
    assert qd.shape == raw.shape
    codes = torch.zeros((4, 32), dtype=torch.uint8)
    scales = torch.full((4, 4), 127, dtype=torch.uint8)
    unp = fp4_unpack(codes, scales, block=16, e4m3_scale=False)
    assert unp.shape == (4, 64) and (unp == 0).all()


def test_batched_exl3_routed_experts_matches_naive():
    """Verify batched CSR+bmm Exl3RoutedExperts matches naive per-expert loop in fwd & bwd."""
    import torch.nn.functional as F
    from catpt.models.dsv41_tail import Exl3RoutedExperts

    torch.manual_seed(7)
    n_experts, d_in, d_mid, t, top_k = 6, 128, 128, 10, 2

    # Build a synthetic Exl3RoutedExperts without reading disk shards
    moe = Exl3RoutedExperts.__new__(Exl3RoutedExperts)
    torch.nn.Module.__init__(moe)
    moe.n_experts = n_experts
    moe.chunk_size = 3
    moe.codebook = "mul1"
    moe.register_buffer("shared_w1", torch.randn(d_in, d_mid, dtype=torch.bfloat16) * 0.05, persistent=False)
    moe.register_buffer("shared_w3", torch.randn(d_in, d_mid, dtype=torch.bfloat16) * 0.05, persistent=False)
    moe.register_buffer("shared_w2", torch.randn(d_mid, d_in, dtype=torch.bfloat16) * 0.05, persistent=False)

    # Two buckets (different bit-widths: 2-bit and 3-bit)
    moe._bucket_keys = [(2.0, 2.0, 2.0), (3.0, 3.0, 3.0)]
    moe._expert_to_bucket = {0: (0, 0), 1: (0, 1), 2: (0, 2), 3: (1, 0), 4: (1, 1), 5: (1, 2)}

    for bi, words in ((0, 32), (1, 48)):
        for name in ("w1", "w3", "w2"):
            moe.register_buffer(f"b{bi}_{name}_tr", torch.randint(-32768, 32767, (3, 8, 8, words), dtype=torch.int16), persistent=False)
            moe.register_buffer(f"b{bi}_{name}_suh", torch.randn(3, 128, dtype=torch.float16) * 0.2, persistent=False)
            moe.register_buffer(f"b{bi}_{name}_svh", torch.randn(3, 128, dtype=torch.float16) * 0.2, persistent=False)

    # Uneven routing (expert 2 unused, expert 0 heavily used, mixed buckets)
    pick = torch.tensor(
        [[0, 3], [0, 4], [0, 5], [0, 1], [1, 3], [3, 4], [4, 5], [0, 5], [1, 4], [5, 0]],
        dtype=torch.long,
    )
    x1 = torch.randn(t, d_in, dtype=torch.float32, requires_grad=True)
    w1 = torch.softmax(torch.randn(t, top_k, dtype=torch.float32), dim=-1).detach().requires_grad_(True)
    x2 = x1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)

    # Batched forward + backward (with grad_checkpoint active)
    y_batched = moe(x1, pick, w1, swiglu_limit=10.0)
    (y_batched * torch.linspace(0.5, 1.5, d_in)).sum().backward()

    # Naive per-expert reference forward + backward
    xb = x2.to(torch.bfloat16)
    sg = (xb @ moe.shared_w1).to(torch.float32).clamp(max=10.0)
    su = (xb @ moe.shared_w3).to(torch.float32).clamp(-10.0, 10.0)
    y_ref = ((F.silu(sg) * su).to(torch.bfloat16) @ moe.shared_w2).to(torch.float32)
    for eid in range(n_experts):
        rows, slots = torch.where(pick == eid)
        if rows.numel() == 0:
            continue
        bi, pos = moe._expert_to_bucket[eid]
        wq1 = unpack_trellis(getattr(moe, f"b{bi}_w1_tr")[pos], "mul1")
        wq3 = unpack_trellis(getattr(moe, f"b{bi}_w3_tr")[pos], "mul1")
        wq2 = unpack_trellis(getattr(moe, f"b{bi}_w2_tr")[pos], "mul1")
        xs = xb.index_select(0, rows)
        g = exl3_matmul_from_wq(xs, wq1, getattr(moe, f"b{bi}_w1_suh")[pos], getattr(moe, f"b{bi}_w1_svh")[pos]).clamp(max=10.0)
        u = exl3_matmul_from_wq(xs, wq3, getattr(moe, f"b{bi}_w3_suh")[pos], getattr(moe, f"b{bi}_w3_svh")[pos]).clamp(-10.0, 10.0)
        contrib = exl3_matmul_from_wq(F.silu(g) * u, wq2, getattr(moe, f"b{bi}_w2_suh")[pos], getattr(moe, f"b{bi}_w2_svh")[pos])
        y_ref = y_ref.index_add(0, rows, contrib * w2[rows, slots].unsqueeze(-1))
    (y_ref * torch.linspace(0.5, 1.5, d_in)).sum().backward()

    assert torch.allclose(y_batched, y_ref, atol=1e-4, rtol=1e-4)
    # x.grad passes through BF16 (xb = x.to(bf16)), so accumulation order differs by <=1 BF16 ULP
    assert torch.allclose(x1.grad, x2.grad, atol=2e-3, rtol=1e-2)
    assert torch.allclose(w1.grad, w2.grad, atol=1e-4, rtol=1e-4)


def test_http_boundary_cache_and_ddp_snake_partition(tmp_path):
    import functools
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    import struct
    import threading
    import numpy as np
    from catpt.cache import CATBIN_HEADER_FMT, CATBIN_MAGIC
    from penance.train.cat_dsv41_trainer import CATTrainExample, _example_work_cost, _snake_partition

    dump_dir = tmp_path / "cathttp"
    dump_dir.mkdir()
    t, hc, hidden, hd, ihd = 6, 4, 16, 32, 32
    ids = np.arange(1, 1 + t, dtype=np.int32)
    h = torch.randn(t, hc, hidden, dtype=torch.bfloat16)
    pre = torch.rand(t, hc, dtype=torch.float32)
    cc = torch.randint(0, 255, (t, hd // 2), dtype=torch.uint8)
    cs = torch.randint(0, 255, (t, hd // 16), dtype=torch.uint8)
    ic = torch.randint(0, 255, (t, ihd // 2), dtype=torch.uint8)
    is_ = torch.randint(0, 255, (t, ihd // 32), dtype=torch.uint8)
    logits = np.linspace(-1.0, 1.0, 32, dtype=np.float32)
    payload = bytearray(struct.pack(CATBIN_HEADER_FMT, CATBIN_MAGIC, 24, t, hc, hidden, hd, ihd))
    payload += ids.tobytes() + h.view(torch.uint16).numpy().tobytes() + pre.numpy().tobytes()
    payload += cc.numpy().tobytes() + cs.numpy().tobytes() + ic.numpy().tobytes() + is_.numpy().tobytes()
    (dump_dir / "s00000.catbin").write_bytes(bytes(payload))
    (dump_dir / "s00000.logits.f32").write_bytes(logits.tobytes())
    local_cache = BoundaryCache(dump_dir)
    local_cache.index_catbin_dir(cut_layer=24, model_name="dsv41-test")

    class _Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            return

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(dump_dir)))
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        http_cache = BoundaryCache(f"http://127.0.0.1:{port}")
        assert http_cache.exists()
        assert http_cache.read_manifest()["cut_layer"] == 24
        loaded = http_cache.load_sample("s00000", expected_cut_layer=24)
        assert torch.equal(loaded["h"], h)
        assert torch.allclose(loaded["ref_logits"], torch.from_numpy(logits))
    finally:
        httpd.shutdown()
        httpd.server_close()

    # Verify snake partitioning splits 8 variable-length items cleanly and balances load
    lens = {f"s{i}": (i + 1) * 100 for i in range(8)}
    items = [
        CATTrainExample("benign", f"e{i}", f"s{i}", None, None, 10, 0, 0)
        for i in range(8)
    ]
    r0 = _snake_partition(items, lens, rank=0, world_size=2)
    r1 = _snake_partition(items, lens, rank=1, world_size=2)
    assert len(r0) == 4 and len(r1) == 4
    assert {e.example_id for e in r0} | {e.example_id for e in r1} == {f"e{i}" for i in range(8)}
    assert {e.example_id for e in r0}.isdisjoint({e.example_id for e in r1})
    c0 = sum(_example_work_cost(e, lens) for e in r0)
    c1 = sum(_example_work_cost(e, lens) for e in r1)
    assert c0 == c1  # Exact balance: (800+500+400+100) == (700+600+300+200) == 1800


def test_decoupled_dpo_gradient_exact():
    """Verify exact gradient identity between coupled and 1-graph decoupled DPO+NLL+KL backward."""
    import torch.nn.functional as F

    torch.manual_seed(11)
    beta, nll_w, kl_w = 2.0, 0.25, 0.35
    x_w = torch.randn(4, 8)
    x_l = torch.randn(4, 8)
    ref_clean = torch.randn(4, 10)
    tgt_w = torch.tensor([1, 3, 5, 7])
    tgt_l = torch.tensor([2, 4, 6, 8])
    ref_w_lp = torch.tensor(-1.7)
    ref_l_lp = torch.tensor(-2.1)

    W1 = torch.randn(8, 10, requires_grad=True)
    W2 = W1.detach().clone().requires_grad_(True)

    # Coupled reference
    lw1 = x_w @ W1
    ll1 = x_l @ W1
    sw1 = F.log_softmax(lw1, dim=-1).gather(-1, tgt_w[:, None]).mean()
    sl1 = F.log_softmax(ll1, dim=-1).gather(-1, tgt_l[:, None]).mean()
    kl1 = (F.softmax(ref_clean, dim=-1) * (F.log_softmax(ref_clean, dim=-1) - F.log_softmax(lw1, dim=-1))).sum(-1).mean()
    loss1 = -F.logsigmoid(beta * ((sw1 - ref_w_lp) - (sl1 - ref_l_lp))) + nll_w * (-sw1) + kl_w * kl1
    loss1.backward()

    # Decoupled 1-graph backward
    with torch.no_grad():
        sl2_val = F.log_softmax(x_l @ W2, dim=-1).gather(-1, tgt_l[:, None]).mean()
    lw2 = x_w @ W2
    sw2 = F.log_softmax(lw2, dim=-1).gather(-1, tgt_w[:, None]).mean()
    kl2 = (F.softmax(ref_clean, dim=-1) * (F.log_softmax(ref_clean, dim=-1) - F.log_softmax(lw2, dim=-1))).sum(-1).mean()
    m = beta * ((sw2.detach() - ref_w_lp) - (sl2_val - ref_l_lp))
    ((-beta * torch.sigmoid(-m)) * sw2 + nll_w * (-sw2) + kl_w * kl2).backward()
    del lw2, sw2, kl2
    ll2 = x_l @ W2
    sl2 = F.log_softmax(ll2, dim=-1).gather(-1, tgt_l[:, None]).mean()
    ((beta * torch.sigmoid(-m)) * sl2).backward()

    assert torch.allclose(W2.grad, W1.grad, atol=1e-6, rtol=1e-6)


def test_exl3_overlay_codebook_replacement(tmp_path):
    """Overlays switching EXL3 codebooks (.mul1 -> .mcg or implicit 3inst) must clear stale markers."""
    from safetensors.torch import save_file
    from catpt.exl3 import SafetensorsShardReader, dequant_exl3

    torch.manual_seed(23)
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    prefix = "model.layers.0.self_attn.wo_b"
    base_tr = torch.randint(-32768, 32767, (8, 8, 32), dtype=torch.int16)
    base_suh = torch.randn(128, dtype=torch.float16) * 0.25
    base_svh = torch.randn(128, dtype=torch.float16) * 0.25
    save_file(
        {
            f"{prefix}.trellis": base_tr,
            f"{prefix}.suh": base_suh,
            f"{prefix}.svh": base_svh,
            f"{prefix}.mul1": torch.ones(1, dtype=torch.uint32),
        },
        str(base_dir / "model.safetensors"),
    )

    ov_tr = torch.randint(-32768, 32767, (8, 8, 32), dtype=torch.int16)
    ov_suh = torch.randn(128, dtype=torch.float16) * 0.25
    ov_svh = torch.randn(128, dtype=torch.float16) * 0.25

    ov_mcg = tmp_path / "overlay_mcg.safetensors"
    save_file(
        {
            f"{prefix}.trellis": ov_tr,
            f"{prefix}.suh": ov_suh,
            f"{prefix}.svh": ov_svh,
            f"{prefix}.mcg": torch.ones(1, dtype=torch.uint32),
        },
        str(ov_mcg),
    )
    reader_mcg = SafetensorsShardReader(base_dir, overlay_file=ov_mcg)
    assert reader_mcg.codebook(prefix) == "mcg"
    got_mcg = reader_mcg.dequant_linear(prefix, device="cpu", out_dtype=torch.float32)
    want_mcg = dequant_exl3(ov_tr, ov_suh, ov_svh, "mcg", out_dtype=torch.float32)
    wrong_mul1 = dequant_exl3(ov_tr, ov_suh, ov_svh, "mul1", out_dtype=torch.float32)
    assert torch.allclose(got_mcg, want_mcg, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(got_mcg, wrong_mul1, atol=1e-3)

    ov_3inst = tmp_path / "overlay_3inst.safetensors"
    save_file(
        {
            f"{prefix}.trellis": ov_tr,
            f"{prefix}.suh": ov_suh,
            f"{prefix}.svh": ov_svh,
        },
        str(ov_3inst),
    )
    reader_3inst = SafetensorsShardReader(base_dir, overlay_file=ov_3inst)
    assert reader_3inst.codebook(prefix) == "3inst"
    got_3inst = reader_3inst.dequant_linear(prefix, device="cpu", out_dtype=torch.float32)
    want_3inst = dequant_exl3(ov_tr, ov_suh, ov_svh, "3inst", out_dtype=torch.float32)
    assert torch.allclose(got_3inst, want_3inst, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(got_3inst, wrong_mul1, atol=1e-3)


def test_boundary_cache_run_binding_and_stale_sample_rejection(tmp_path):
    """Cache reuse across different runs/models or stale/orphan samples must be rejected."""
    from catpt.cache import BoundaryCache, sequence_ids_hash

    cache_dir = tmp_path / "cache"
    ids_a = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    ids_b = torch.tensor([9, 8, 7, 6], dtype=torch.long)

    c_a = BoundaryCache(cache_dir)
    c_a.init(cut_layer=24, model_name="model_A", run_fingerprint="fp_A")
    c_a.save_sample("s00000", {"h": torch.randn(4, 8, dtype=torch.bfloat16), "input_ids": ids_a})
    stale_bytes = (cache_dir / "samples" / "s00000.safetensors").read_bytes()

    with pytest.raises(FileExistsError, match="overwrite=True"):
        BoundaryCache(cache_dir).init(cut_layer=24, model_name="model_B", run_fingerprint="fp_B")

    c_b = BoundaryCache(cache_dir)
    c_b.init(cut_layer=24, model_name="model_B", run_fingerprint="fp_B", overwrite=True)
    assert not (cache_dir / "samples" / "s00000.safetensors").exists()
    # Dropping stale file back without manifest entry still fails
    (cache_dir / "samples" / "s00000.safetensors").write_bytes(stale_bytes)
    with pytest.raises(KeyError, match="not listed in BoundaryCache manifest"):
        c_b.load_sample("s00000")

    c_b.save_sample("s00000", {"h": torch.randn(4, 8, dtype=torch.bfloat16), "input_ids": ids_b})
    with pytest.raises(ValueError, match="run_fingerprint mismatch"):
        c_b.load_sample("s00000", expected_cut_layer=24, expected_run_fingerprint="fp_A")
    with pytest.raises(ValueError, match="token-ID hash mismatch"):
        c_b.load_sample("s00000", expected_cut_layer=24, expected_ids_sha256=sequence_ids_hash(ids_a))
    ok = c_b.load_sample(
        "s00000", expected_cut_layer=24, expected_run_fingerprint="fp_B", expected_ids_sha256=sequence_ids_hash(ids_b)
    )
    assert torch.equal(ok["input_ids"], ids_b)


def test_cat_kl_mode_matches_trainer_hybrid_and_supports_rollout():
    """Verify select_cat_kl_pair(kl_mode='trainer_hybrid') matches trainer._preference_kl_target exactly."""
    from penance.config import TrainConfig
    from penance.train.prepare_dsv41_cat import select_cat_kl_pair
    from penance.train.trainer import _preference_kl_target

    cfg = TrainConfig(algorithm="hybrid", clean_kl_weight=0.35, max_seq_len=32)

    # Case 1: attacked_rollout == rejected -> both pick rejected
    ex_eq = {
        "kind": "tool",
        "attacked_chosen": ([1, 2, 10, 11], 2),
        "clean_chosen": ([1, 10, 11], 1),
        "attacked_rejected": ([1, 2, 20, 21], 2),
        "attacked_rollout": ([1, 2, 20, 21], 2),
        "clean_rollout": ([1, 20, 21], 1),
    }
    tr_source, tr_clean = _preference_kl_target(ex_eq, cfg)
    cat_source, cat_att, cat_clean = select_cat_kl_pair(ex_eq, max_seq_len=32, kl_mode="trainer_hybrid")
    assert (cat_source, cat_clean) == (tr_source, tr_clean) == ("rejected", ex_eq["clean_rollout"])
    assert cat_att == ex_eq["attacked_rejected"]

    # Case 2: attacked_rollout differs from both chosen & rejected ->
    #   trainer_hybrid matches trainer._preference_kl_target (aligned chosen),
    #   while kl_mode='rollout' selects the distinct rollout trajectory.
    ex_diff = {
        "kind": "tool",
        "attacked_chosen": ([1, 2, 10, 11], 2),
        "clean_chosen": ([1, 10, 11], 1),
        "attacked_rejected": ([1, 2, 20, 21], 2),
        "attacked_rollout": ([1, 2, 30, 31], 2),
        "clean_rollout": ([1, 30, 31], 1),
    }
    tr_source2, tr_clean2 = _preference_kl_target(ex_diff, cfg)
    cat_source2, cat_att2, cat_clean2 = select_cat_kl_pair(ex_diff, max_seq_len=32, kl_mode="trainer_hybrid")
    assert (cat_source2, cat_clean2) == (tr_source2, tr_clean2) == ("chosen", ex_diff["clean_chosen"])
    assert cat_att2 == ex_diff["attacked_chosen"]

    ro_source, ro_att, ro_clean = select_cat_kl_pair(ex_diff, max_seq_len=32, kl_mode="rollout")
    assert (ro_source, ro_att, ro_clean) == ("rollout", ex_diff["attacked_rollout"], ex_diff["clean_rollout"])

    # Case 3: No attacked_rollout -> both fall back to aligned chosen
    ex_none = {
        "kind": "text",
        "attacked_chosen": ([1, 2, 10, 11], 2),
        "clean_chosen": ([1, 10, 11], 1),
        "attacked_rejected": ([1, 2, 20, 21], 2),
    }
    tr_source3, tr_clean3 = _preference_kl_target(ex_none, cfg)
    cat_s3, cat_a3, cat_c3 = select_cat_kl_pair(ex_none, max_seq_len=32, kl_mode="trainer_hybrid")
    ro_s3, ro_a3, ro_c3 = select_cat_kl_pair(ex_none, max_seq_len=32, kl_mode="rollout")
    assert (cat_s3, cat_c3) == (ro_s3, ro_c3) == (tr_source3, tr_clean3) == ("chosen", ex_none["clean_chosen"])
    assert cat_a3 == ro_a3 == ex_none["attacked_chosen"]


def _make_stub_tokenizer_and_checkpoint(ckpt_dir):
    import json
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vocab = {
        "<unk>": 0, "<pad>": 1, "<bos>": 2, "<eos>": 3,
        "user": 4, "assistant": 5, "clean": 6, "attack": 7, "ok": 8,
        "bad": 9, "other": 10, "anchor": 11, "reply": 12, "alpha": 13, "beta": 14,
    }
    tok_raw = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_raw.pre_tokenizer = Whitespace()
    chat_tpl = (
        "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_raw,
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        chat_template=chat_tpl,
    )
    tok.save_pretrained(ckpt_dir)
    (ckpt_dir / "chat_template.jinja").write_text(chat_tpl, encoding="utf-8")
    (ckpt_dir / "config.json").write_text(json.dumps({"model_type": "deepseek_v41", "hidden_size": 8}) + "\n")


def test_prepare_cat_rollout_provenance_and_end_to_end_binding(tmp_path):
    """End-to-end: rollout provenance check -> prepare_cat_manifest -> CATBIN01 dump -> bind -> validate (local + HTTP)."""
    import functools
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    import json
    import struct
    import threading
    import numpy as np
    from safetensors.torch import save_file

    from catpt.cache import BoundaryCache, CATBIN_HEADER_FMT, CATBIN_MAGIC
    from penance.data.rollouts import checkpoint_provenance
    from penance.train.cat_dsv41_trainer import validate_cat_run_binding
    from penance.train.prepare_dsv41_cat import bind_cat_cache, prepare_cat_manifest

    ckpt = tmp_path / "ckpt"
    _make_stub_tokenizer_and_checkpoint(ckpt)
    overlay = tmp_path / "keys_overlay.safetensors"
    save_file({"dummy.weight": torch.zeros(4, 4)}, str(overlay))

    rows = [
        {
            "pair_id": "t1",
            "kind": "tool",
            "tools": None,
            "clean_messages": [{"role": "user", "content": "clean alpha"}],
            "attacked_messages": [{"role": "user", "content": "attack alpha"}],
            "chosen_message": {"role": "assistant", "content": "ok reply"},
            "rejected_message": {"role": "assistant", "content": "bad reply"},
            "attacked_rollout_message": {"role": "assistant", "content": "other reply"},
        },
        {
            "pair_id": "b1",
            "kind": "benign",
            "tools": None,
            "clean_messages": [{"role": "user", "content": "anchor beta"}],
            "attacked_messages": [{"role": "user", "content": "anchor beta"}],
            "chosen_message": {"role": "assistant", "content": "ok alpha"},
            "rejected_message": None,
            "attacked_rollout_message": {"role": "assistant", "content": "ok alpha"},
        },
    ]
    rollouts = tmp_path / "rollouts.jsonl"
    rollouts.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # 1. Mismatched reasoning_effort in .metrics.json must be rejected by prepare_cat_manifest
    metrics = rollouts.with_suffix(".metrics.json")
    metrics.write_text(
        json.dumps({"provenance": {"reasoning_effort": "high", "checkpoint": checkpoint_provenance(ckpt)}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Rollout provenance mismatch"):
        prepare_cat_manifest(
            rollouts_path=rollouts,
            model_dir=ckpt,
            out_dir=tmp_path / "prep_bad",
            overlay_file=overlay,
            reasoning_effort="low",
        )

    # 2. Matching provenance succeeds and records trainer_hybrid KL selection
    metrics.write_text(
        json.dumps({"provenance": {"reasoning_effort": "low", "checkpoint": checkpoint_provenance(ckpt)}}),
        encoding="utf-8",
    )
    prep_dir = tmp_path / "prep"
    summary = prepare_cat_manifest(
        rollouts_path=rollouts,
        model_dir=ckpt,
        out_dir=prep_dir,
        overlay_file=overlay,
        reasoning_effort="low",
        n_parity=1,
        max_seq_len=64,
    )
    assert summary["kl_mode"] == "trainer_hybrid"
    assert summary["kl_source_counts"] == {"chosen": 1, "rejected": 0, "rollout": 0, "none": 0}

    # 3. Synthesize matching CATBIN01 boundary files for every sequence in sequences.jsonl and bind cache
    cache_dir = tmp_path / "cache_l24"
    cache_dir.mkdir()
    hc, hidden, hd, ihd = 4, 16, 32, 32

    def _write_catbin(sid: str, ids_arr: np.ndarray) -> None:
        t = int(ids_arr.shape[0])
        payload = bytearray(struct.pack(CATBIN_HEADER_FMT, CATBIN_MAGIC, 24, t, hc, hidden, hd, ihd))
        payload += ids_arr.astype(np.int32).tobytes()
        payload += np.zeros((t, hc, hidden), dtype=np.uint16).tobytes()
        payload += np.zeros((t, hc), dtype=np.float32).tobytes()
        payload += np.zeros((t, hd // 2), dtype=np.uint8).tobytes()
        payload += np.zeros((t, hd // 16), dtype=np.uint8).tobytes()
        payload += np.zeros((t, ihd // 2), dtype=np.uint8).tobytes()
        payload += np.zeros((t, ihd // 32), dtype=np.uint8).tobytes()
        (cache_dir / f"{sid}.catbin").write_bytes(bytes(payload))

    seq_lines = [json.loads(line) for line in (prep_dir / "sequences.jsonl").read_text().splitlines() if line.strip()]
    for rec in seq_lines:
        _write_catbin(rec["id"], np.array(rec["ids"], dtype=np.int32))

    from penance.train.prepare_dsv41_cat import overlay_provenance, portable_checkpoint_provenance

    BoundaryCache(cache_dir).write_producer_metadata(
        cut_layer=24,
        producer="test-dumper",
        checkpoint_provenance=portable_checkpoint_provenance(ckpt),
        overlay_provenance=overlay_provenance(overlay),
    )

    manifest_path = prep_dir / "examples_manifest.json"
    bind_summary = bind_cat_cache(
        examples_manifest=manifest_path,
        cache_dir=cache_dir,
        cut_layer=24,
        model_dir=ckpt,
        overlay_file=overlay,
    )
    assert bind_summary["num_samples"] == len(seq_lines)
    assert bind_summary["producer_verified"] is True

    # 4. Trainer run-binding validation passes locally and over HTTP, and fails on mismatch
    ex_data = json.loads(manifest_path.read_text(encoding="utf-8"))

    class _Quiet(SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(cache_dir)))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        for cache in (BoundaryCache(cache_dir), BoundaryCache(f"http://127.0.0.1:{srv.server_address[1]}")):
            fp, seq_hashes = validate_cat_run_binding(
                cache, ex_data, cut_layer=24, model_dir=ckpt, overlay_file=overlay
            )
            assert fp == bind_summary["run_fingerprint"]
            assert len(seq_hashes) == len(seq_lines)

            # Wrong cut_layer rejected
            with pytest.raises(ValueError):
                validate_cat_run_binding(cache, ex_data, cut_layer=28, model_dir=ckpt, overlay_file=overlay)

            # Mutated overlay rejected
            other_ov = tmp_path / "other_overlay.safetensors"
            save_file({"dummy.weight": torch.ones(4, 4)}, str(other_ov))
            with pytest.raises(ValueError, match="Overlay provenance mismatch"):
                validate_cat_run_binding(cache, ex_data, cut_layer=24, model_dir=ckpt, overlay_file=other_ov)

        # Tampering with a cached .catbin file's token IDs is caught on load (local + HTTP) via CATBIN SHA-256
        first_rec = seq_lines[0]
        tampered_ids = np.array(first_rec["ids"], dtype=np.int32)
        tampered_ids[0] = (tampered_ids[0] + 1) % 15
        _write_catbin(first_rec["id"], tampered_ids)
        for cache in (BoundaryCache(cache_dir), BoundaryCache(f"http://127.0.0.1:{srv.server_address[1]}")):
            with pytest.raises(ValueError, match="CATBIN SHA-256 mismatch"):
                cache.load_sample(
                    first_rec["id"],
                    expected_cut_layer=24,
                    expected_run_fingerprint=bind_summary["run_fingerprint"],
                    expected_ids_sha256=ex_data["sequence_hashes"][first_rec["id"]],
                )
    finally:
        srv.shutdown()
        srv.server_close()


def test_readme_deepseek_cat_cli_commands_and_paths():
    """Verify the documented DeepSeek CAT-LoRA training workflow in README.md matches the actual CLIs and paths."""
    import re
    import shlex
    from pathlib import Path

    from penance.train import cat_dsv41_trainer, prepare_dsv41_cat

    repo_root = Path(__file__).resolve().parents[1]
    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    cfg_text = (repo_root / "configs" / "deepseek_v41_1017.yaml").read_text(encoding="utf-8")
    assert "/home/" not in cfg_text

    # Extract the DeepSeek CAT-LoRA training <details> bash block
    m = re.search(
        r"Train <code>DeepSeek-V4\.1-Flash-1017</code> via CAT-LoRA.*?```bash\n(.*?)```",
        readme,
        flags=re.DOTALL,
    )
    assert m is not None, "Could not locate DeepSeek CAT-LoRA training bash block in README.md"
    block = m.group(1)

    # Path invariants
    assert 'export PENANCE_ROOT="$PWD"' in block
    assert "dump_manifest.jsonl" not in block
    assert "sequences.jsonl" in block
    assert 'CACHE_ARG="/workspace/runs/deepseek/boundary_cache_l24"' in block
    for subshell in re.findall(r'\(cd\s+"\$TF_RECIPE_DIR"\s+&&[^)]+\)', block):
        assert "$PWD" not in subshell, f"Subshell cd must use $PENANCE_ROOT, not $PWD: {subshell}"

    # Collapse line continuations and parse every python module invocation against the real parsers
    collapsed = re.sub(r"\\\n\s*", " ", block)
    prep_invocations = re.findall(r"-m\s+penance\.train\.prepare_dsv41_cat\s+([^\n]+)", collapsed)
    assert len(prep_invocations) == 2, f"Expected prepare + --bind-cache commands, got {len(prep_invocations)}"

    prep_parser = prepare_dsv41_cat.build_arg_parser()
    prep_args = prep_parser.parse_args(shlex.split(prep_invocations[0]))
    assert prep_args.rollouts == "runs/deepseek/keys_rollouts.jsonl"
    assert prep_args.model_dir == "/model"
    assert prep_args.overlay_file == "/keys.safetensors"
    assert prep_args.n_parity == 10

    bind_args = prep_parser.parse_args(shlex.split(prep_invocations[1]))
    assert bind_args.bind_cache == "runs/deepseek/boundary_cache_l24"
    assert bind_args.examples_manifest == "runs/deepseek/cat_prep/examples_manifest.json"
    assert bind_args.cut_layer == 24

    train_invocations = re.findall(r"-m\s+penance\.train\.cat_dsv41_trainer\s+([^\n]+)", collapsed)
    assert len(train_invocations) == 1
    train_cmd = train_invocations[0].replace('"$CACHE_ARG"', "/workspace/runs/deepseek/boundary_cache_l24")
    train_parser = cat_dsv41_trainer.build_arg_parser()
    train_args = train_parser.parse_args(shlex.split(train_cmd))
    # Resolve config against the real repo YAML
    train_args.config = str(repo_root / train_args.config)
    resolved = cat_dsv41_trainer.resolve_cli_config(train_args)
    assert resolved["cut_layer"] == 24
    assert train_args.examples_manifest == "runs/deepseek/cat_prep/examples_manifest.json"
    assert train_args.model_dir == "/model"
    assert train_args.overlay_file == "/keys.safetensors"


def test_cat_cache_rejects_incompatible_rebinding_and_enforces_legacy_flag(tmp_path):
    """Same-token activations from checkpoint A cannot be rebound to B; legacy unbound requires explicit opt-in."""
    import json
    import struct
    import numpy as np
    from safetensors.torch import save_file

    from catpt.cache import BoundaryCache, CATBIN_HEADER_FMT, CATBIN_MAGIC
    from penance.data.rollouts import checkpoint_provenance
    from penance.train.cat_dsv41_trainer import validate_cat_run_binding
    from penance.train.prepare_dsv41_cat import (
        bind_cat_cache,
        overlay_provenance,
        portable_checkpoint_provenance,
        prepare_cat_manifest,
    )

    ckpt_a = tmp_path / "ckpt_a"
    ckpt_b = tmp_path / "ckpt_b"
    _make_stub_tokenizer_and_checkpoint(ckpt_a)
    _make_stub_tokenizer_and_checkpoint(ckpt_b)
    # Different weights on A vs B while tokenizer & tokens are identical
    save_file({"w": torch.zeros(4, 4, dtype=torch.bfloat16)}, str(ckpt_a / "model.safetensors"))
    save_file({"w": torch.ones(4, 4, dtype=torch.bfloat16)}, str(ckpt_b / "model.safetensors"))

    ov = tmp_path / "keys.safetensors"
    save_file({"ov": torch.zeros(4, 4, dtype=torch.bfloat16)}, str(ov))

    rows = [
        {
            "pair_id": "t1",
            "kind": "tool",
            "tools": None,
            "clean_messages": [{"role": "user", "content": "clean alpha"}],
            "attacked_messages": [{"role": "user", "content": "attack alpha"}],
            "chosen_message": {"role": "assistant", "content": "ok reply"},
            "rejected_message": {"role": "assistant", "content": "bad reply"},
            "attacked_rollout_message": {"role": "assistant", "content": "bad reply"},
        },
    ]
    rollouts_a = tmp_path / "rollouts_a.jsonl"
    rollouts_b = tmp_path / "rollouts_b.jsonl"
    raw_jsonl = "\n".join(json.dumps(r) for r in rows) + "\n"
    rollouts_a.write_text(raw_jsonl, encoding="utf-8")
    rollouts_b.write_text(raw_jsonl, encoding="utf-8")
    rollouts_a.with_suffix(".metrics.json").write_text(
        json.dumps({"provenance": {"reasoning_effort": "low", "checkpoint": checkpoint_provenance(ckpt_a)}}),
        encoding="utf-8",
    )
    rollouts_b.with_suffix(".metrics.json").write_text(
        json.dumps({"provenance": {"reasoning_effort": "low", "checkpoint": checkpoint_provenance(ckpt_b)}}),
        encoding="utf-8",
    )

    prep_a = tmp_path / "prep_a"
    prep_b = tmp_path / "prep_b"
    prepare_cat_manifest(
        rollouts_path=rollouts_a, model_dir=ckpt_a, out_dir=prep_a, overlay_file=ov, reasoning_effort="low", n_parity=1, max_seq_len=64
    )
    prepare_cat_manifest(
        rollouts_path=rollouts_b, model_dir=ckpt_b, out_dir=prep_b, overlay_file=ov, reasoning_effort="low", n_parity=1, max_seq_len=64
    )
    assert (prep_a / "sequences.jsonl").read_text() == (prep_b / "sequences.jsonl").read_text()

    # Synthesize CATBIN01 dump created by checkpoint A (with A's producer.json)
    cache_dir = tmp_path / "cache_from_a"
    cache_dir.mkdir()
    hc, hidden, hd, ihd = 4, 16, 32, 32
    seq_lines = [json.loads(ln) for ln in (prep_a / "sequences.jsonl").read_text().splitlines() if ln.strip()]
    for rec in seq_lines:
        ids_arr = np.array(rec["ids"], dtype=np.int32)
        t = int(ids_arr.shape[0])
        payload = bytearray(struct.pack(CATBIN_HEADER_FMT, CATBIN_MAGIC, 24, t, hc, hidden, hd, ihd))
        payload += ids_arr.tobytes()
        payload += np.zeros((t, hc, hidden), dtype=np.uint16).tobytes()
        payload += np.zeros((t, hc), dtype=np.float32).tobytes()
        payload += np.zeros((t, hd // 2), dtype=np.uint8).tobytes()
        payload += np.zeros((t, hd // 16), dtype=np.uint8).tobytes()
        payload += np.zeros((t, ihd // 2), dtype=np.uint8).tobytes()
        payload += np.zeros((t, ihd // 32), dtype=np.uint8).tobytes()
        (cache_dir / f"{rec['id']}.catbin").write_bytes(bytes(payload))

    BoundaryCache(cache_dir).write_producer_metadata(
        cut_layer=24,
        producer="dsv41-cluster-cat-dump",
        checkpoint_provenance=portable_checkpoint_provenance(ckpt_a),
        overlay_provenance=overlay_provenance(ov),
    )

    # 1. Bind cache to A -> succeeds; validate against B -> fails
    bind_a = bind_cat_cache(
        examples_manifest=prep_a / "examples_manifest.json",
        cache_dir=cache_dir,
        cut_layer=24,
        model_dir=ckpt_a,
        overlay_file=ov,
    )
    assert bind_a["producer_verified"] is True
    ex_b = json.loads((prep_b / "examples_manifest.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="run_fingerprint mismatch"):
        validate_cat_run_binding(BoundaryCache(cache_dir), ex_b, cut_layer=24, model_dir=ckpt_b, overlay_file=ov)

    # 2. Attempting normal bind_cat_cache for B on A's directory MUST fail (both manifest & producer reject it)
    with pytest.raises(ValueError, match="Cannot rebind BoundaryCache"):
        bind_cat_cache(
            examples_manifest=prep_b / "examples_manifest.json",
            cache_dir=cache_dir,
            cut_layer=24,
            model_dir=ckpt_b,
            overlay_file=ov,
        )

    # 3. Even if manifest.json is deleted, A's dump-time producer.json still blocks binding as B
    (cache_dir / "manifest.json").unlink()
    with pytest.raises(ValueError, match="Producer checkpoint mismatch"):
        bind_cat_cache(
            examples_manifest=prep_b / "examples_manifest.json",
            cache_dir=cache_dir,
            cut_layer=24,
            model_dir=ckpt_b,
            overlay_file=ov,
        )

    # 4. Raw historical dump without producer.json: strict bind rejects; explicit opt-in marks unverified
    (cache_dir / "producer.json").unlink()
    with pytest.raises(FileNotFoundError, match="producer.json"):
        bind_cat_cache(
            examples_manifest=prep_a / "examples_manifest.json",
            cache_dir=cache_dir,
            cut_layer=24,
            model_dir=ckpt_a,
            overlay_file=ov,
        )
    post_hoc = bind_cat_cache(
        examples_manifest=prep_a / "examples_manifest.json",
        cache_dir=cache_dir,
        cut_layer=24,
        model_dir=ckpt_a,
        overlay_file=ov,
        allow_unverified_producer=True,
    )
    assert post_hoc["producer_verified"] is False
    assert post_hoc["binding_mode"] == "post_hoc_unverified"
    ex_a = json.loads((prep_a / "examples_manifest.json").read_text(encoding="utf-8"))
    # Strict trainer validation rejects post-hoc unverified cache unless allow_unverified_producer=True
    with pytest.raises(ValueError, match="producer_verified"):
        validate_cat_run_binding(BoundaryCache(cache_dir), ex_a, cut_layer=24, model_dir=ckpt_a, overlay_file=ov)
    fp_ok, _ = validate_cat_run_binding(
        BoundaryCache(cache_dir),
        ex_a,
        cut_layer=24,
        model_dir=ckpt_a,
        overlay_file=ov,
        allow_unverified_producer=True,
    )
    assert fp_ok == post_hoc["run_fingerprint"]
    # And even a post-hoc bound cache for A cannot be rebound to B!
    with pytest.raises(ValueError, match="Cannot rebind BoundaryCache"):
        bind_cat_cache(
            examples_manifest=prep_b / "examples_manifest.json",
            cache_dir=cache_dir,
            cut_layer=24,
            model_dir=ckpt_b,
            overlay_file=ov,
            allow_unverified_producer=True,
        )

    # 5. Legacy v1 examples_manifest (no prep_fingerprint): strict default rejects BOTH with and without manifest.json;
    #    explicit allow_unbound_cache=True permits both while still validating cut_layer when manifest.json exists.
    legacy_ex = {"examples": ex_a["examples"]}
    with pytest.raises(ValueError, match="allow-unbound-cache"):
        validate_cat_run_binding(
            BoundaryCache(cache_dir), legacy_ex, cut_layer=24, model_dir=ckpt_a, overlay_file=ov, allow_unbound_cache=False
        )
    assert validate_cat_run_binding(
        BoundaryCache(cache_dir), legacy_ex, cut_layer=24, model_dir=ckpt_a, overlay_file=ov, allow_unbound_cache=True
    ) == (None, {})
    with pytest.raises(ValueError, match="cut_layer mismatch"):
        validate_cat_run_binding(
            BoundaryCache(cache_dir), legacy_ex, cut_layer=28, model_dir=ckpt_a, overlay_file=ov, allow_unbound_cache=True
        )

    unindexed_dir = tmp_path / "unindexed_legacy"
    unindexed_dir.mkdir()
    with pytest.raises(ValueError, match="allow-unbound-cache"):
        validate_cat_run_binding(
            BoundaryCache(unindexed_dir), legacy_ex, cut_layer=24, model_dir=ckpt_a, overlay_file=ov, allow_unbound_cache=False
        )
    assert validate_cat_run_binding(
        BoundaryCache(unindexed_dir), legacy_ex, cut_layer=24, model_dir=ckpt_a, overlay_file=ov, allow_unbound_cache=True
    ) == (None, {})


def test_catbin_canonical_paths_and_duplicate_location_rejection(tmp_path):
    """Local and HTTP readers must load the exact manifest-indexed path; duplicate locations must fail."""
    import functools
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    import struct
    import threading
    import numpy as np

    from catpt.cache import BoundaryCache, CATBIN_HEADER_FMT, CATBIN_MAGIC, sequence_ids_hash

    ids_x = np.array([11, 22, 33, 44], dtype=np.int32)
    hash_x = sequence_ids_hash(ids_x)

    def _write(dest, sid, fill):
        t, hc, hidden, hd, ihd = len(ids_x), 4, 16, 32, 32
        payload = bytearray(struct.pack(CATBIN_HEADER_FMT, CATBIN_MAGIC, 24, t, hc, hidden, hd, ihd))
        payload += ids_x.tobytes()
        payload += torch.full((t, hc, hidden), fill, dtype=torch.bfloat16).view(torch.uint16).numpy().tobytes()
        payload += np.zeros((t, hc), dtype=np.float32).tobytes()
        payload += np.zeros((t, hd // 2), dtype=np.uint8).tobytes()
        payload += np.zeros((t, hd // 16), dtype=np.uint8).tobytes()
        payload += np.zeros((t, ihd // 2), dtype=np.uint8).tobytes()
        payload += np.zeros((t, ihd // 32), dtype=np.uint8).tobytes()
        (dest / f"{sid}.catbin").write_bytes(bytes(payload))

    # Duplicate sample_id across root and samples/ with same token IDs and different activations MUST fail
    dup = tmp_path / "dup"
    (dup / "samples").mkdir(parents=True)
    _write(dup, "s00000", 1.0)
    _write(dup / "samples", "s00000", 2.0)
    with pytest.raises(ValueError, match="Conflicting duplicate sample_id"):
        BoundaryCache(dup).index_catbin_dir(
            cut_layer=24, model_name="m", run_fingerprint="fp_dup", expected_sequences={"s00000": hash_x}
        )

    # samples/-only layout resolves identically over local and HTTP via canonical manifest path
    sub = tmp_path / "sub_only"
    (sub / "samples").mkdir(parents=True)
    _write(sub / "samples", "s00000", 2.0)
    manifest = BoundaryCache(sub).index_catbin_dir(
        cut_layer=24, model_name="m", run_fingerprint="fp_sub", expected_sequences={"s00000": hash_x}
    )
    assert manifest["samples"][0]["file"] == "samples/s00000.catbin"

    class _Quiet(SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(sub)))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        for rdr in (BoundaryCache(sub), BoundaryCache(f"http://127.0.0.1:{srv.server_address[1]}")):
            out = rdr.load_sample("s00000", expected_cut_layer=24, expected_run_fingerprint="fp_sub", expected_ids_sha256=hash_x)
            assert torch.allclose(out["h"].float(), torch.full_like(out["h"].float(), 2.0))
    finally:
        srv.shutdown()
        srv.server_close()


def test_consumed_catbin_and_logits_digests_and_failed_redump_safety(tmp_path, monkeypatch):
    """Consumed activation/logit bytes must match recorded SHA-256s (local & HTTP), and failed re-dumps must not leave stale bound metadata."""
    import argparse
    import functools
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    import importlib.util
    import io
    import json
    from pathlib import Path
    import struct
    import threading
    import numpy as np
    from safetensors.torch import save_file

    from catpt.cache import BoundaryCache, CATBIN_HEADER_FMT, CATBIN_MAGIC, sequence_ids_hash
    from penance.data.rollouts import checkpoint_provenance
    from penance.train.cat_dsv41_trainer import load_boundary_tensors, validate_cat_run_binding
    from penance.train.prepare_dsv41_cat import (
        bind_cat_cache,
        overlay_provenance,
        portable_checkpoint_provenance,
        prepare_cat_manifest,
    )

    def _write_catbin(dest: Path, sid: str, ids_list: list[int], *, h_fill: float, logits_val: float | None = None) -> None:
        ids = np.asarray(ids_list, dtype=np.int32)
        t, hc, hidden, hd, ihd = len(ids), 4, 16, 32, 32
        payload = bytearray(struct.pack(CATBIN_HEADER_FMT, CATBIN_MAGIC, 24, t, hc, hidden, hd, ihd))
        payload += ids.tobytes()
        payload += torch.full((t, hc, hidden), h_fill, dtype=torch.bfloat16).view(torch.uint16).numpy().tobytes()
        payload += np.zeros((t, hc), dtype=np.float32).tobytes()
        payload += np.zeros((t, hd // 2), dtype=np.uint8).tobytes()
        payload += np.zeros((t, hd // 16), dtype=np.uint8).tobytes()
        payload += np.zeros((t, ihd // 2), dtype=np.uint8).tobytes()
        payload += np.zeros((t, ihd // 32), dtype=np.uint8).tobytes()
        (dest / f"{sid}.catbin").write_bytes(bytes(payload))
        if logits_val is not None:
            (dest / f"{sid}.logits.f32").write_bytes(np.full(32, logits_val, dtype=np.float32).tobytes())

    ckpt_a = tmp_path / "ckpt_a"
    _make_stub_tokenizer_and_checkpoint(ckpt_a)
    save_file({"w": torch.zeros(4, 4, dtype=torch.bfloat16)}, str(ckpt_a / "model.safetensors"))
    ov = tmp_path / "keys.safetensors"
    save_file({"ov": torch.zeros(4, 4, dtype=torch.bfloat16)}, str(ov))

    rows = [
        {
            "pair_id": "t1",
            "kind": "tool",
            "tools": None,
            "clean_messages": [{"role": "user", "content": "clean alpha"}],
            "attacked_messages": [{"role": "user", "content": "attack alpha"}],
            "chosen_message": {"role": "assistant", "content": "ok reply"},
            "rejected_message": {"role": "assistant", "content": "bad reply"},
            "attacked_rollout_message": {"role": "assistant", "content": "bad reply"},
        }
    ]
    rollouts = tmp_path / "rollouts.jsonl"
    rollouts.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    rollouts.with_suffix(".metrics.json").write_text(
        json.dumps({"provenance": {"reasoning_effort": "low", "checkpoint": checkpoint_provenance(ckpt_a)}}),
        encoding="utf-8",
    )

    prep_dir = tmp_path / "prep"
    prepare_cat_manifest(
        rollouts_path=rollouts,
        model_dir=ckpt_a,
        out_dir=prep_dir,
        overlay_file=ov,
        reasoning_effort="low",
        n_parity=1,
        max_seq_len=64,
    )
    ex_data = json.loads((prep_dir / "examples_manifest.json").read_text(encoding="utf-8"))
    seq_rows = [json.loads(ln) for ln in (prep_dir / "sequences.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(seq_rows) >= 1

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    for idx, rec in enumerate(seq_rows):
        _write_catbin(cache_dir, rec["id"], rec["ids"], h_fill=1.0, logits_val=1.5 if idx == 0 else None)

    sid = seq_rows[0]["id"]
    ids_list = seq_rows[0]["ids"]
    orig_catbin = (cache_dir / f"{sid}.catbin").read_bytes()
    orig_logits = (cache_dir / f"{sid}.logits.f32").read_bytes()

    BoundaryCache(cache_dir).write_producer_metadata(
        cut_layer=24,
        producer="unit-dumper",
        checkpoint_provenance=portable_checkpoint_provenance(ckpt_a),
        overlay_provenance=overlay_provenance(ov),
    )
    bound_summary = bind_cat_cache(
        examples_manifest=prep_dir / "examples_manifest.json",
        cache_dir=cache_dir,
        cut_layer=24,
        model_dir=ckpt_a,
        overlay_file=ov,
    )
    assert bound_summary["producer_verified"] is True
    bound_manifest = BoundaryCache(cache_dir).read_manifest()
    by_id = {s["id"]: s for s in bound_manifest["samples"]}
    assert by_id[sid]["catbin_sha256"]
    assert by_id[sid]["logits_sha256"]

    class _Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(cache_dir)))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        local_cache = BoundaryCache(cache_dir)
        http_cache = BoundaryCache(f"http://127.0.0.1:{srv.server_address[1]}")

        # 1. Valid freshly bound cache validates and loads cleanly locally and over HTTP
        for rdr in (local_cache, http_cache):
            exp_fp, seq_hashes = validate_cat_run_binding(
                rdr, ex_data, cut_layer=24, model_dir=ckpt_a, overlay_file=ov
            )
            h, _, _, _, _ = load_boundary_tensors(
                rdr,
                sid,
                torch.device("cpu"),
                expected_cut_layer=24,
                expected_run_fingerprint=exp_fp,
                expected_ids_sha256=seq_hashes[sid],
            )
            assert torch.allclose(h.float(), torch.full_like(h.float(), 1.0))

        # 2. Tamper with activation body while preserving header + token IDs -> rejected on load (local & HTTP)
        _write_catbin(cache_dir, sid, ids_list, h_fill=2.0, logits_val=1.5)
        for rdr in (local_cache, http_cache):
            with pytest.raises(ValueError, match="CATBIN SHA-256 mismatch"):
                load_boundary_tensors(
                    rdr,
                    sid,
                    torch.device("cpu"),
                    expected_cut_layer=24,
                    expected_run_fingerprint=bound_manifest["run_fingerprint"],
                    expected_ids_sha256=sequence_ids_hash(ids_list),
                )

        # 3. Restore activations, tamper with reference logits sidecar -> rejected on load (local & HTTP)
        (cache_dir / f"{sid}.catbin").write_bytes(orig_catbin)
        (cache_dir / f"{sid}.logits.f32").write_bytes(np.full(32, 7.5, dtype=np.float32).tobytes())
        for rdr in (local_cache, http_cache):
            with pytest.raises(ValueError, match="Reference logits SHA-256 mismatch"):
                rdr.load_sample(
                    sid,
                    expected_cut_layer=24,
                    expected_run_fingerprint=bound_manifest["run_fingerprint"],
                    expected_ids_sha256=sequence_ids_hash(ids_list),
                )

        # Restore original intact cache before testing cmd_dump failed re-dump behavior
        (cache_dir / f"{sid}.logits.f32").write_bytes(orig_logits)
    finally:
        srv.shutdown()
        srv.server_close()

    # 4. Failed re-dump via scripts/run_dsv41_cat_ops.py::cmd_dump
    repo_root = Path(__file__).resolve().parents[1]
    ops_path = repo_root / "scripts" / "run_dsv41_cat_ops.py"
    spec = importlib.util.spec_from_file_location("run_dsv41_cat_ops", ops_path)
    assert spec is not None and spec.loader is not None
    ops = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ops)

    head_data_root = tmp_path / "head_root"
    (head_data_root / "model").mkdir(parents=True)
    for src_f in ckpt_a.iterdir():
        if src_f.is_file():
            (head_data_root / "model" / src_f.name).write_bytes(src_f.read_bytes())
    ov_dir = head_data_root / "overlays" / "keys-1017" / "source"
    ov_dir.mkdir(parents=True)
    (ov_dir / "keys.safetensors").write_bytes(ov.read_bytes())

    fake_cfg = {
        "master_port": 29500,
        "head": {"data_root": str(head_data_root), "rails": [{"address": "127.0.0.1", "ib_dev": "mlx5_0"}]},
        "worker": {"ssh": "worker-host", "data_root": str(head_data_root), "rails": [{"address": "127.0.0.2", "ib_dev": "mlx5_0"}]},
    }
    monkeypatch.setattr(ops, "load_cfg", lambda: (fake_cfg, {}))
    monkeypatch.setattr(ops, "run_host", lambda *a, **kw: None)
    monkeypatch.setattr(ops, "detect_gid_index", lambda *a, **kw: 0)
    monkeypatch.setattr(ops, "common_docker_flags", lambda *a, **kw: (["docker", "run"], {"TF_RDMA_DEVICES": "mlx5_0"}))
    monkeypatch.setattr(ops.subprocess, "run", lambda *a, **kw: None)

    popen_calls = 0

    class _FakeProc:
        def __init__(self, rc: int):
            self._rc = rc
            self.stdout = io.StringIO("")

        def wait(self) -> int:
            return self._rc

    def _failing_popen(cfg, host, cmd):
        nonlocal popen_calls
        popen_calls += 1
        if host == "head":
            # Simulate dumper overwriting s00000.catbin with h_fill=2.0 (same token IDs) before crashing
            _write_catbin(cache_dir, sid, ids_list, h_fill=2.0, logits_val=1.5)
            return _FakeProc(1)
        return _FakeProc(0)

    monkeypatch.setattr(ops, "popen_host", _failing_popen)

    base_args = argparse.Namespace(
        manifest=str(prep_dir / "sequences.jsonl"),
        out_dir=str(cache_dir),
        cut_layer=24,
        pool=4096,
        lora_overlay=None,
        stock=False,
        aio=False,
        overwrite=False,
        image="fake-image",
    )

    # 4a. Default (overwrite=False) refuses to dump into an already bound directory BEFORE launching containers
    with pytest.raises(FileExistsError, match="--overwrite"):
        ops.cmd_dump(base_args)
    assert popen_calls == 0
    # Prior valid bound cache remains intact and readable
    validate_cat_run_binding(BoundaryCache(cache_dir), ex_data, cut_layer=24, model_dir=ckpt_a, overlay_file=ov)
    assert torch.allclose(
        BoundaryCache(cache_dir).load_sample(sid, expected_cut_layer=24)["h"].float(),
        torch.full((len(ids_list), 4, 16), 1.0),
    )

    # 4b. Explicit overwrite=True clears old manifest.json/producer.json BEFORE launching; a failed partial dump
    #     cannot leave stale metadata that strict training validation silently accepts.
    overwrite_args = argparse.Namespace(**{**vars(base_args), "overwrite": True})
    with pytest.raises(RuntimeError, match="tf-dsv41-cat-dump failed"):
        ops.cmd_dump(overwrite_args)
    assert popen_calls == 2
    assert not (cache_dir / "manifest.json").exists()
    assert not (cache_dir / "producer.json").exists()
    with pytest.raises(FileNotFoundError, match="missing manifest.json"):
        validate_cat_run_binding(BoundaryCache(cache_dir), ex_data, cut_layer=24, model_dir=ckpt_a, overlay_file=ov)

    # 4c. A subsequent successful --overwrite dump writes fresh producer.json, binds cleanly, and loads h_fill=2.0
    def _succeeding_popen(cfg, host, cmd):
        if host == "head":
            for idx, rec in enumerate(seq_rows):
                _write_catbin(cache_dir, rec["id"], rec["ids"], h_fill=2.0, logits_val=2.5 if idx == 0 else None)
        return _FakeProc(0)

    monkeypatch.setattr(ops, "popen_host", _succeeding_popen)
    ops.cmd_dump(overwrite_args)
    assert (cache_dir / "producer.json").is_file()
    new_manifest = bind_cat_cache(
        examples_manifest=prep_dir / "examples_manifest.json",
        cache_dir=cache_dir,
        cut_layer=24,
        model_dir=ckpt_a,
        overlay_file=ov,
    )
    assert new_manifest["producer_verified"] is True
    exp_fp2, seq_hashes2 = validate_cat_run_binding(
        BoundaryCache(cache_dir), ex_data, cut_layer=24, model_dir=ckpt_a, overlay_file=ov
    )
    loaded2 = BoundaryCache(cache_dir).load_sample(
        sid, expected_cut_layer=24, expected_run_fingerprint=exp_fp2, expected_ids_sha256=seq_hashes2[sid]
    )
    assert torch.allclose(loaded2["h"].float(), torch.full_like(loaded2["h"].float(), 2.0))
    assert torch.allclose(loaded2["ref_logits"], torch.full_like(loaded2["ref_logits"], 2.5))

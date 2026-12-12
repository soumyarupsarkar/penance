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

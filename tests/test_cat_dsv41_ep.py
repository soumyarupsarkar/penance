"""2-rank CPU/Gloo end-to-end tests for All-to-All Expert Parallelism + DP in CAT-LoRA training."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import struct
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
dist = torch.distributed
mp = torch.multiprocessing
safetensors_torch = pytest.importorskip("safetensors.torch")
load_file = safetensors_torch.load_file
save_file = safetensors_torch.save_file

catpt_adapter = pytest.importorskip("catpt.adapter")
compute_adapter_provenance = catpt_adapter.compute_adapter_provenance
from catpt.cache import BoundaryCache, LOGITS_SUFFIX, SAMPLE_FORMAT, sequence_ids_hash
from catpt.models.dsv41_tail import (
    DeepSeekV41Config,
    DeepSeekV41Tail,
    build_dsv41_boundary_spec,
    decode_dsv41_sample,
)
from penance.train.cat_dsv41_trainer import main as trainer_main
from penance.train.cat_dsv41_trainer import run_parity_gate, train_cat_penance
from penance.train.prepare_dsv41_cat import (
    bind_cat_cache,
    portable_checkpoint_provenance,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_tiny_1214_ckpt(ckpt_dir: Path) -> Path:
    """Create a tiny valid EXL3 DeepSeek-V4.1 checkpoint with exact 1214 CATBIN02 KV dims (512 / 128)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    layers = 26
    cut_layer = 24
    hidden = 128
    heads = 2
    head_dim = 512
    rope_dim = 64
    q_lora = 128
    o_lora = 256
    o_groups = 2
    expert_width = 128
    n_experts = 4
    idx_heads = 2
    idx_head_dim = 128
    vocab = 128
    hc = 4

    cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "text_config": {
            "num_hidden_layers": layers,
            "hidden_size": hidden,
            "vocab_size": vocab,
            "num_attention_heads": heads,
            "head_dim": head_dim,
            "qk_rope_head_dim": rope_dim,
            "q_lora_rank": q_lora,
            "o_lora_rank": o_lora,
            "o_groups": o_groups,
            "sliding_window": 16,
            "n_routed_experts": n_experts,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": expert_width,
            "routed_scaling_factor": 1.5,
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-6,
            "hc_mult": hc,
            "hc_sinkhorn_iters": 4,
            "hc_eps": 1e-6,
            "index_n_heads": idx_heads,
            "index_head_dim": idx_head_dim,
            "index_topk": 8,
            "index_source_layer_ids": [20, 24],
            "kv_source_layer_ids": [20],
            "compress_rope_theta": 160000.0,
            "rope_scaling": {
                "factor": 16.0,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "original_max_position_embeddings": 65536,
            },
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    g = torch.Generator().manual_seed(9001)
    tensors: dict[str, torch.Tensor] = {}

    def add_exl3(prefix: str, k_in: int, n_out: int, bits: int = 2) -> None:
        words = 16 * bits
        tensors[f"{prefix}.trellis"] = torch.randint(
            -32768, 32767, (k_in // 16, n_out // 16, words), dtype=torch.int16, generator=g
        )
        tensors[f"{prefix}.suh"] = (torch.randn(k_in, generator=g) * 0.08).to(torch.float16)
        tensors[f"{prefix}.svh"] = (torch.randn(n_out, generator=g) * 0.08).to(torch.float16)
        tensors[f"{prefix}.mul1"] = torch.tensor([1], dtype=torch.int8)

    def add_bf16_weight(prefix: str, k_in: int, n_out: int) -> None:
        add_exl3(prefix, k_in, n_out, bits=2)

    for li in range(cut_layer, layers):
        p = f"layers.{li}"
        tensors[f"{p}.hc_attn_fn"] = (torch.randn(hc * (hc + 2), hc * hidden, generator=g) * 0.02).to(torch.float32)
        tensors[f"{p}.hc_attn_scale"] = torch.ones(3, dtype=torch.float32) * 0.1
        tensors[f"{p}.hc_attn_base"] = torch.zeros(hc * (hc + 2), dtype=torch.float32)
        tensors[f"{p}.hc_ffn_fn"] = (torch.randn(hc * (hc + 2), hc * hidden, generator=g) * 0.02).to(torch.float32)
        tensors[f"{p}.hc_ffn_scale"] = torch.ones(3, dtype=torch.float32) * 0.1
        tensors[f"{p}.hc_ffn_base"] = torch.zeros(hc * (hc + 2), dtype=torch.float32)
        tensors[f"{p}.attn_norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        tensors[f"{p}.ffn_norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        tensors[f"{p}.attn.q_norm.weight"] = torch.ones(q_lora, dtype=torch.bfloat16)
        tensors[f"{p}.attn.kv_norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
        tensors[f"{p}.attn.attn_sink"] = torch.zeros(heads, dtype=torch.float32)

        add_bf16_weight(f"{p}.attn.wq_a", hidden, q_lora)
        add_bf16_weight(f"{p}.attn.wq_b", q_lora, heads * head_dim)
        add_bf16_weight(f"{p}.attn.wkv", hidden, head_dim)
        for og in range(o_groups):
            add_bf16_weight(f"{p}.attn.wo_a.slice.{og}", (heads // o_groups) * head_dim, o_lora // o_groups)
        add_bf16_weight(f"{p}.attn.wo_b", o_lora, hidden)
        if li == 24:
            add_bf16_weight(f"{p}.attn.indexer.wq_b", q_lora, idx_heads * idx_head_dim)
            tensors[f"{p}.attn.indexer.weights_proj.weight"] = (
                torch.randn(idx_heads, hidden, generator=g) * 0.05
            ).to(torch.float32)

        tensors[f"{p}.ffn.gate.weight"] = (torch.randn(n_experts, hidden, generator=g) * 0.15).to(torch.float16)
        tensors[f"{p}.ffn.gate.bias"] = torch.zeros(n_experts, dtype=torch.float32)
        add_bf16_weight(f"{p}.ffn.shared_experts.w1", hidden, expert_width)
        add_bf16_weight(f"{p}.ffn.shared_experts.w3", hidden, expert_width)
        add_bf16_weight(f"{p}.ffn.shared_experts.w2", expert_width, hidden)
        for eid in range(n_experts):
            bits = 2 if (eid % 2 == 0) else 3
            add_exl3(f"{p}.ffn.experts.{eid}.w1", hidden, expert_width, bits=bits)
            add_exl3(f"{p}.ffn.experts.{eid}.w3", hidden, expert_width, bits=bits)
            add_exl3(f"{p}.ffn.experts.{eid}.w2", expert_width, hidden, bits=bits)

    tensors["norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
    add_bf16_weight("head", hidden, vocab)

    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, str(ckpt_dir / shard))
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard for k in tensors}}, indent=2),
        encoding="utf-8",
    )
    return ckpt_dir


def _write_dsv41_l24_safetensors(cache_dir: Path, sid: str, ids: list[int], seed: int, spec) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    t = len(ids)
    hc, hidden = 4, 128
    ids_t = torch.tensor(ids, dtype=torch.int32)
    h = (torch.randn(t, hc, hidden, generator=g) * 0.2).to(torch.bfloat16)
    pre = torch.softmax(torch.randn(t, hc, generator=g), dim=-1).to(torch.float32)

    comp_v = np.zeros((t, 576), dtype=np.uint8)
    comp_s = np.full((t, 8), 127, dtype=np.uint8)
    nope = (torch.randn(t, 448, generator=g) * 0.3).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    rope = (torch.randn(t, 64, generator=g) * 0.3).to(torch.bfloat16).view(torch.uint16).numpy()
    comp_v[:, :448] = nope
    comp_v[:, 448:576] = rope.view(np.uint8)

    idx_k = np.zeros((t, 132), dtype=np.uint8)
    idx_k[:, :128] = (torch.randn(t, 128, generator=g) * 0.3).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    idx_k[:, 128:132] = np.full((t, 1), 1.0, dtype="<f4").view(np.uint8)

    tensors = {
        "input_ids": ids_t,
        "h": h,
        "pre": pre,
        "comp_v_20": torch.from_numpy(comp_v),
        "comp_s_20": torch.from_numpy(comp_s),
        "idx_k_20": torch.from_numpy(idx_k),
    }
    BoundaryCache(cache_dir).save_sample(sid, tensors, spec=spec)
    return tensors


def _write_logits_safetensors(out_dir: Path, sid: str, logits: torch.Tensor) -> Path:
    p = out_dir / f"{sid}{LOGITS_SUFFIX}"
    save_file(
        {"logits": logits.detach().float().reshape(-1).cpu().contiguous()},
        str(p),
        metadata={"catpt_format": SAMPLE_FORMAT, "sample_id": sid, "role": "reference_logits"},
    )
    return p


def _build_synthetic_cat_dataset(base_dir: Path, ckpt_dir: Path) -> tuple[Path, Path]:
    """Build a producer-verified .safetensors cache + examples_manifest covering all KL & benign branches."""
    prep_dir = base_dir / "prep"
    cache_dir = base_dir / "cache"
    prep_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Sequence definitions (varying lengths, aligned response suffixes where required)
    seqs: dict[str, list[int]] = {
        # ex0: contrastive with kl_target = chosen (last 4 response tokens match clean_kl)
        "ex0_w": [1, 2, 3, 4, 10, 11, 12, 13],
        "ex0_l": [1, 2, 3, 4, 20, 21, 22, 23, 24],
        "ex0_ck": [5, 6, 7, 10, 11, 12, 13],
        # ex1: contrastive with kl_target = rejected (last 4 response tokens match clean_kl)
        "ex1_w": [1, 8, 9, 30, 31, 32, 33],
        "ex1_l": [1, 8, 9, 40, 41, 42, 43, 44],
        "ex1_ck": [2, 3, 4, 5, 40, 41, 42, 43, 44],
        # ex2: contrastive with kl_target = separate rollout trajectory
        "ex2_w": [1, 5, 6, 50, 51, 52, 53],
        "ex2_l": [1, 5, 6, 60, 61, 62, 63],
        "ex2_ak": [1, 5, 6, 70, 71, 72, 73, 74],
        "ex2_ck": [7, 8, 70, 71, 72, 73, 74],
        # ex3 & ex4: benign anchors
        "ex3_b": [9, 10, 11, 80, 81, 82, 83],
        "ex4_b": [12, 13, 14, 15, 90, 91, 92, 93, 94],
    }

    cfg = DeepSeekV41Config.from_model_dir(ckpt_dir)
    spec = build_dsv41_boundary_spec(cfg, 24, kv_format="fp8_bf16")
    raw_by_id: dict[str, dict[str, torch.Tensor]] = {}
    for i, (sid, ids) in enumerate(seqs.items()):
        raw_by_id[sid] = _write_dsv41_l24_safetensors(cache_dir, sid, ids, seed=500 + i, spec=spec)

    # Compute exact step-0 reference logits for two parity probes using single-rank tail
    parity_ids = ["ex0_w", "ex3_b"]
    ref_tail = DeepSeekV41Tail.from_checkpoint(
        ckpt_dir,
        cut_layer=24,
        lora_r=4,
        lora_alpha=8.0,
        device="cpu",
        max_seq_len=64,
        fp8_wo_a=True,
        grad_checkpointing=False,
        expert_chunk_size=2,
        kv_format="fp8_bf16",
    )
    ref_tail.eval()
    tmp_cache = BoundaryCache(cache_dir)
    from catpt.spec import BoundarySample

    with torch.no_grad(), ref_tail.disable_adapter():
        for sid in parity_ids:
            t_dict = dict(raw_by_id[sid])
            ids_t = t_dict.pop("input_ids")
            samp = BoundarySample(sample_id=sid, input_ids=ids_t, tensors=t_dict, spec=spec)
            logits = ref_tail.forward_sample(samp, all_logits=False)
            tmp_cache.save_sample(sid, raw_by_id[sid], spec=spec, reference_logits=logits.float().reshape(-1))

    seq_rows = [
        {"id": sid, "ids": ids, "dump_logits": sid in parity_ids}
        for sid, ids in seqs.items()
    ]
    seq_path = prep_dir / "sequences.jsonl"
    seq_path.write_text("\n".join(json.dumps(r) for r in seq_rows) + "\n", encoding="utf-8")
    seq_sha = hashlib.sha256(seq_path.read_bytes()).hexdigest()

    examples = [
        {
            "kind": "contrastive",
            "example_id": "ex0",
            "att_chosen_id": "ex0_w",
            "att_rejected_id": "ex0_l",
            "clean_chosen_id": "ex0_ck",
            "att_chosen_resp_start": 4,
            "att_rejected_resp_start": 4,
            "clean_chosen_resp_start": 3,
            "att_kl_id": "ex0_w",
            "att_kl_resp_start": 4,
            "clean_kl_id": "ex0_ck",
            "clean_kl_resp_start": 3,
            "kl_source": "chosen",
        },
        {
            "kind": "contrastive",
            "example_id": "ex1",
            "att_chosen_id": "ex1_w",
            "att_rejected_id": "ex1_l",
            "clean_chosen_id": "ex1_ck",
            "att_chosen_resp_start": 3,
            "att_rejected_resp_start": 3,
            "clean_chosen_resp_start": 4,
            "att_kl_id": "ex1_l",
            "att_kl_resp_start": 3,
            "clean_kl_id": "ex1_ck",
            "clean_kl_resp_start": 4,
            "kl_source": "rejected",
        },
        {
            "kind": "contrastive",
            "example_id": "ex2",
            "att_chosen_id": "ex2_w",
            "att_rejected_id": "ex2_l",
            "clean_chosen_id": "ex2_ck",
            "att_chosen_resp_start": 3,
            "att_rejected_resp_start": 3,
            "clean_chosen_resp_start": 2,
            "att_kl_id": "ex2_ak",
            "att_kl_resp_start": 3,
            "clean_kl_id": "ex2_ck",
            "clean_kl_resp_start": 2,
            "kl_source": "rollout",
        },
        {
            "kind": "benign",
            "example_id": "ex3",
            "att_chosen_id": "ex3_b",
            "att_rejected_id": None,
            "clean_chosen_id": None,
            "att_chosen_resp_start": 3,
            "att_rejected_resp_start": 0,
            "clean_chosen_resp_start": 0,
        },
        {
            "kind": "benign",
            "example_id": "ex4",
            "att_chosen_id": "ex4_b",
            "att_rejected_id": None,
            "clean_chosen_id": None,
            "att_chosen_resp_start": 4,
            "att_rejected_resp_start": 0,
            "clean_chosen_resp_start": 0,
        },
    ]

    ckpt_prov = portable_checkpoint_provenance(ckpt_dir)
    ex_manifest = {
        "format": "penance-cat-manifest-v2",
        "kl_mode": "trainer_hybrid",
        "prep_fingerprint": "synthetic_ep_prep_fp",
        "sequences_sha256": seq_sha,
        "checkpoint_provenance": ckpt_prov,
        "overlay_provenance": None,
        "parity_sample_ids": parity_ids,
        "sequence_lengths": {sid: len(ids) for sid, ids in seqs.items()},
        "sequence_hashes": {sid: sequence_ids_hash(ids) for sid, ids in seqs.items()},
        "examples": examples,
    }
    ex_manifest_path = prep_dir / "examples_manifest.json"
    ex_manifest_path.write_text(json.dumps(ex_manifest, indent=2) + "\n", encoding="utf-8")

    BoundaryCache(cache_dir).write_producer_metadata(
        cut_layer=24,
        producer="unit-ep-dumper",
        checkpoint_provenance=ckpt_prov,
        manifest_sha256=seq_sha,
    )
    bind_cat_cache(
        examples_manifest=ex_manifest_path,
        cache_dir=cache_dir,
        cut_layer=24,
        model_dir=ckpt_dir,
        overlay_file=None,
    )
    return ex_manifest_path, cache_dir


def _train_worker(
    rank: int,
    world_size: int,
    port: int,
    ckpt_str: str,
    cache_str: str,
    manifest_str: str,
    out_str: str,
    parallel_mode: str,
    grad_accum: int = 3,
    max_steps: int = 3,
    seed: int = 42,
    preference_reference_context: str | None = None,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = "0"
    train_cat_penance(
        model_dir=ckpt_str,
        overlay_file=None,
        cache_dir=cache_str,
        examples_manifest=manifest_str,
        out_dir=out_str,
        cut_layer=24,
        target_projections=("wq_a", "wq_b", "wkv", "wo_b"),
        lora_r=4,
        lora_alpha=8.0,
        lr=5.0e-3,
        beta=2.0,
        nll_weight=0.25,
        clean_kl_weight=0.35,
        preference_reference_context=preference_reference_context,
        grad_accum=grad_accum,
        max_steps=max_steps,
        seed=seed,
        fp8_wo_a=True,
        kv_format="auto",
        expert_chunk_size=2,
        parallel_mode=parallel_mode,
    )


def _eval_lora_parity_worker(
    rank: int,
    world_size: int,
    port: int,
    ckpt_str: str,
    cache_str: str,
    manifest_str: str,
    out_str: str,
    lora_str: str,
    ref_logits_str: str,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = "0"
    # M5 regression: worker rank does NOT need the LoRA adapter or ref logits files mounted locally.
    lora_arg = lora_str if rank == 0 else "/nonexistent/worker_should_not_open_lora.safetensors"
    ref_arg = ref_logits_str if rank == 0 else "/nonexistent/worker_should_not_open_ref_logits"
    trainer_main(
        [
            "--model-dir", ckpt_str,
            "--cache-dir", cache_str,
            "--examples-manifest", manifest_str,
            "--out-dir", out_str,
            "--cut-layer", "24",
            "--lora-r", "4",
            "--lora-alpha", "8.0",
            "--expert-chunk-size", "2",
            "--kv-format", "auto",
            "--parallel-mode", "ep_dp",
            "--eval-lora-parity", lora_arg,
            "--ref-logits-dir", ref_arg,
        ]
    )


def _parity_abort_worker(
    rank: int,
    world_size: int,
    port: int,
    ckpt_str: str,
    cache_str: str,
    out_str: str,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        tail = DeepSeekV41Tail.from_checkpoint(
            ckpt_str,
            cut_layer=24,
            lora_r=4,
            lora_alpha=8.0,
            device="cpu",
            max_seq_len=64,
            expert_chunk_size=2,
            kv_format="fp8_bf16",
            ep_group=dist.group.WORLD,
        )
        cache = BoundaryCache(cache_str)
        caught = ""
        try:
            run_parity_gate(
                tail,
                cache,
                ["missing_sample_id"],
                torch.device("cpu"),
                ep_participate_only=(rank != 0),
            )
        except Exception as exc:
            caught = f"{type(exc).__name__}: {exc}"
        (Path(out_str) / f"abort_r{rank}.txt").write_text(caught, encoding="utf-8")
    finally:
        dist.destroy_process_group()


def _digest_mismatch_worker(
    rank: int,
    world_size: int,
    port: int,
    ckpt_str: str,
    cache_str: str,
    manifest_r0: str,
    manifest_r1: str,
    out_str: str,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = "0"
    caught = ""
    try:
        train_cat_penance(
            model_dir=ckpt_str,
            overlay_file=None,
            cache_dir=cache_str,
            examples_manifest=manifest_r0 if rank == 0 else manifest_r1,
            out_dir=out_str,
            cut_layer=24,
            lora_r=4,
            lora_alpha=8.0,
            grad_accum=2,
            max_steps=1,
            expert_chunk_size=2,
            parallel_mode="ep_dp",
        )
    except Exception as exc:
        caught = f"{type(exc).__name__}: {exc}"
    (Path(out_str) / f"mismatch_r{rank}.txt").write_text(caught, encoding="utf-8")


def test_train_cat_penance_ep_dp_matches_ddp_end_to_end(tmp_path: Path) -> None:
    """End-to-end 2-rank Gloo test: ep_dp matches ddp across mixed KL/benign waves, odd grad_accum, & post-train parity."""
    ckpt_dir = _make_tiny_1214_ckpt(tmp_path / "ckpt")
    manifest_path, cache_dir = _build_synthetic_cat_dataset(tmp_path / "data", ckpt_dir)

    out_ddp = tmp_path / "out_ddp"
    out_ep = tmp_path / "out_ep"

    mp.spawn(
        _train_worker,
        args=(2, _free_port(), str(ckpt_dir), str(cache_dir), str(manifest_path), str(out_ddp), "ddp"),
        nprocs=2,
        join=True,
    )
    mp.spawn(
        _train_worker,
        args=(2, _free_port(), str(ckpt_dir), str(cache_dir), str(manifest_path), str(out_ep), "ep_dp"),
        nprocs=2,
        join=True,
    )

    sum_ddp = json.loads((out_ddp / "train_summary.json").read_text(encoding="utf-8"))
    sum_ep = json.loads((out_ep / "train_summary.json").read_text(encoding="utf-8"))
    assert sum_ddp["parallel_mode"] == "ddp" and sum_ddp["ep_size"] == 1
    assert sum_ep["parallel_mode"] == "ep_dp" and sum_ep["ep_size"] == 2
    assert sum_ddp["step0_parity"]["passed"] is True
    assert sum_ep["step0_parity"]["passed"] is True
    assert sum_ep["step0_parity"]["top1_agreement"] == pytest.approx(1.0)

    rows_ddp = [json.loads(line) for line in (out_ddp / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line]
    rows_ep = [json.loads(line) for line in (out_ep / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert len(rows_ddp) == len(rows_ep) == 3
    for r_d, r_e in zip(rows_ddp, rows_ep):
        assert r_e["step"] == r_d["step"]
        assert r_e["loss"] == pytest.approx(r_d["loss"], abs=5e-3, rel=5e-3)
        assert r_e["grad_norm"] == pytest.approx(r_d["grad_norm"], abs=5e-3, rel=5e-3)
        for k in ("dpo_loss", "nll_loss", "kl", "margin"):
            if k in r_d:
                assert r_e[k] == pytest.approx(r_d[k], abs=5e-3, rel=5e-3)

    w_ddp = load_file(str(out_ddp / "final" / "adapter_model.safetensors"))
    w_ep = load_file(str(out_ep / "final" / "adapter_model.safetensors"))
    assert set(w_ddp.keys()) == set(w_ep.keys())
    for k in w_ddp:
        assert torch.allclose(w_ep[k].float(), w_ddp[k].float(), atol=5e-3, rtol=5e-3), f"LoRA weight mismatch on {k}"

    # Verify stdlib provenance helper in run_dsv41_1214_cat_ops matches catpt.adapter field-for-field
    import importlib.util

    ops_spec = importlib.util.spec_from_file_location(
        "run_dsv41_1214_cat_ops",
        Path(__file__).resolve().parents[1] / "scripts" / "run_dsv41_1214_cat_ops.py",
    )
    assert ops_spec is not None and ops_spec.loader is not None
    ops_mod = importlib.util.module_from_spec(ops_spec)
    ops_spec.loader.exec_module(ops_mod)
    lora_dir = out_ep / "final"
    assert ops_mod.peft_adapter_provenance_stdlib(lora_dir) == compute_adapter_provenance(lora_dir)

    # Verify 2-rank ep_dp post-training --eval-lora-parity with producer-verified standalone ref logits
    ref_logits_dir = tmp_path / "post_ref_logits"
    ref_logits_dir.mkdir()
    adapted_ref = DeepSeekV41Tail.from_checkpoint(
        ckpt_dir,
        cut_layer=24,
        lora_r=4,
        lora_alpha=8.0,
        device="cpu",
        max_seq_len=64,
        fp8_wo_a=True,
        grad_checkpointing=False,
        expert_chunk_size=2,
        kv_format="fp8_bf16",
    )
    adapted_ref.load_lora_peft(lora_dir)
    adapted_ref.eval()
    c_local = BoundaryCache(cache_dir)
    with torch.no_grad():
        for sid in ("ex0_w", "ex3_b"):
            samp = c_local.load_sample(sid, include_reference=False)
            lg = adapted_ref.forward_sample(samp, all_logits=False)
            _write_logits_safetensors(ref_logits_dir, sid, lg)
    BoundaryCache(ref_logits_dir).write_producer_metadata(
        cut_layer=24,
        producer="unit-ep-post-dumper",
        checkpoint_provenance=portable_checkpoint_provenance(ckpt_dir),
        lora_overlay_provenance=compute_adapter_provenance(lora_dir),
    )

    out_parity = tmp_path / "out_parity"
    mp.spawn(
        _eval_lora_parity_worker,
        args=(
            2,
            _free_port(),
            str(ckpt_dir),
            str(cache_dir),
            str(manifest_path),
            str(out_parity),
            str(lora_dir),
            str(ref_logits_dir),
        ),
        nprocs=2,
        join=True,
    )
    post_rep = json.loads((out_parity / "post_train_parity.json").read_text(encoding="utf-8"))
    assert post_rep["passed"] is True
    assert post_rep["top1_agreement"] == pytest.approx(1.0)
    assert post_rep["rel_l2_diff"] < 1e-2
    assert post_rep["probe_ids"] == ["ex0_w", "ex3_b"]
    assert post_rep["lora_overlay_provenance"]["adapter_digest"] == compute_adapter_provenance(lora_dir)["adapter_digest"]
    assert post_rep["verification"]["require_ref_producer"] is True
    assert "adapter_delta_parity" in post_rep
    assert post_rep["adapter_delta_parity"]["adapter_effect_detected"] is True
    assert post_rep["adapter_delta_parity"]["passed"] is True

    # M1/M2 regressions:
    # 1) Formatting-only config change (same adapter_digest, different config_sha256) MUST fail
    reformatted_dir = tmp_path / "reformatted_peft"
    reformatted_dir.mkdir()
    (reformatted_dir / "adapter_model.safetensors").write_bytes((lora_dir / "adapter_model.safetensors").read_bytes())
    raw_cfg_obj = json.loads((lora_dir / "adapter_config.json").read_text(encoding="utf-8"))
    (reformatted_dir / "adapter_config.json").write_text(json.dumps(raw_cfg_obj, separators=(",", ":")), encoding="utf-8")
    reformatted_prov = compute_adapter_provenance(reformatted_dir)
    orig_prov = compute_adapter_provenance(lora_dir)
    assert reformatted_prov["adapter_digest"] == orig_prov["adapter_digest"]
    assert reformatted_prov["config_sha256"] != orig_prov["config_sha256"]
    with pytest.raises(ValueError, match="config_sha256"):
        run_parity_gate(
            adapted_ref,
            c_local,
            ["ex0_w", "ex3_b"],
            torch.device("cpu"),
            ref_logits_dir=ref_logits_dir,
            expected_lora_provenance=reformatted_prov,
            expected_checkpoint_provenance=portable_checkpoint_provenance(ckpt_dir),
            require_ref_producer=True,
        )

    # 2) producer.json containing JSON null MUST be rejected (M1)
    null_prod_dir = tmp_path / "null_prod_ref"
    null_prod_dir.mkdir()
    for sid in ("ex0_w", "ex3_b"):
        (null_prod_dir / f"{sid}{LOGITS_SUFFIX}").write_bytes((ref_logits_dir / f"{sid}{LOGITS_SUFFIX}").read_bytes())
    (null_prod_dir / "producer.json").write_text("null\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed producer.json"):
        run_parity_gate(
            adapted_ref,
            c_local,
            ["ex0_w", "ex3_b"],
            torch.device("cpu"),
            ref_logits_dir=null_prod_dir,
            expected_lora_provenance=orig_prov,
            expected_checkpoint_provenance=portable_checkpoint_provenance(ckpt_dir),
            require_ref_producer=True,
        )

    # 3) manifest_sha256 mismatch MUST be rejected (M2)
    with pytest.raises(ValueError, match="manifest_sha256 mismatch"):
        run_parity_gate(
            adapted_ref,
            c_local,
            ["ex0_w", "ex3_b"],
            torch.device("cpu"),
            ref_logits_dir=ref_logits_dir,
            expected_lora_provenance=orig_prov,
            expected_checkpoint_provenance=portable_checkpoint_provenance(ckpt_dir),
            expected_manifest_sha256="0" * 64,
            require_ref_producer=True,
        )

    # 4) M4 shared malformed-input fixture parity between catpt.adapter and ops stdlib helper
    import importlib.util

    ops_path = Path(__file__).resolve().parents[1] / "scripts" / "run_dsv41_1214_cat_ops.py"
    spec = importlib.util.spec_from_file_location("run_dsv41_1214_cat_ops", ops_path)
    assert spec is not None and spec.loader is not None
    ops_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ops_mod)
    assert ops_mod.peft_adapter_provenance_stdlib(lora_dir) == orig_prov
    for bad_name, mut_cfg in (
        ("neg_alpha", {"lora_alpha": -1}),
        ("bad_dropout", {"lora_dropout": 1.0}),
        ("alora", {"alora_invocation_tokens": [1]}),
        ("layer_rep", {"layer_replication": [[0, 40]]}),
        ("rank_257", {"r": 257}),
        ("leading_zero", {"target_modules": ["layers.024.attn.wq_a"]}),
    ):
        bd = tmp_path / f"shared_bad_{bad_name}"
        bd.mkdir()
        (bd / "adapter_model.safetensors").write_bytes((lora_dir / "adapter_model.safetensors").read_bytes())
        mc = dict(raw_cfg_obj)
        mc.update(mut_cfg)
        (bd / "adapter_config.json").write_text(json.dumps(mc), encoding="utf-8")
        with pytest.raises(ValueError):
            compute_adapter_provenance(bd)
        with pytest.raises(ValueError):
            ops_mod.peft_adapter_provenance_stdlib(bd)

    # 5) M7 unresolved symlink --out-dir MUST be rejected without deleting target contents
    real_target = tmp_path / "symlink_real_target"
    real_target.mkdir()
    keep_file = real_target / "producer.json"
    keep_file.write_text("{\"keep\": true}\n", encoding="utf-8")
    sym_out = tmp_path / "symlink_out"
    sym_out.symlink_to(real_target)
    with pytest.raises(ValueError, match="symlink"):
        ops_mod._prepare_dump_output_dir(sym_out, protected_paths=[], overwrite=True)
    assert keep_file.is_file()

    # Config-only tamper MUST be rejected by run_parity_gate even with byte-identical weights
    tampered_dir = tmp_path / "tampered_peft"
    tampered_dir.mkdir()
    (tampered_dir / "adapter_model.safetensors").write_bytes((lora_dir / "adapter_model.safetensors").read_bytes())
    tcfg = json.loads((lora_dir / "adapter_config.json").read_text(encoding="utf-8"))
    tcfg["lora_alpha"] = 16
    (tampered_dir / "adapter_config.json").write_text(json.dumps(tcfg, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lora_overlay_provenance mismatch"):
        run_parity_gate(
            adapted_ref,
            c_local,
            ["ex0_w", "ex3_b"],
            torch.device("cpu"),
            ref_logits_dir=ref_logits_dir,
            expected_lora_provenance=compute_adapter_provenance(tampered_dir),
            expected_checkpoint_provenance=portable_checkpoint_provenance(ckpt_dir),
            require_ref_producer=True,
        )

    # Verify rank-0 parity sample load failure aborts cleanly on BOTH ranks without deadlock
    abort_dir = tmp_path / "abort_test"
    abort_dir.mkdir()
    mp.spawn(
        _parity_abort_worker,
        args=(2, _free_port(), str(ckpt_dir), str(cache_dir), str(abort_dir)),
        nprocs=2,
        join=True,
    )
    r0_msg = (abort_dir / "abort_r0.txt").read_text(encoding="utf-8")
    r1_msg = (abort_dir / "abort_r1.txt").read_text(encoding="utf-8")
    assert "FileNotFoundError" in r0_msg or "KeyError" in r0_msg or "ValueError" in r0_msg
    assert "RuntimeError: Rank 0 failed loading parity sample" in r1_msg

    # Mixed-wave regression (Minor #1): 1 contrastive + 1 benign in grad_accum=2 forces Rank 0
    # contrastive and Rank 1 benign in the exact same lockstep wave.
    ex_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    mixed_ex = dict(ex_raw)
    mixed_ex["examples"] = [ex_raw["examples"][0], ex_raw["examples"][3]]
    mixed_manifest = tmp_path / "mixed_manifest.json"
    mixed_manifest.write_text(json.dumps(mixed_ex, indent=2) + "\n", encoding="utf-8")
    out_mix_ddp = tmp_path / "out_mix_ddp"
    out_mix_ep = tmp_path / "out_mix_ep"
    mp.spawn(
        _train_worker,
        args=(2, _free_port(), str(ckpt_dir), str(cache_dir), str(mixed_manifest), str(out_mix_ddp), "ddp", 2, 2, 7),
        nprocs=2,
        join=True,
    )
    mp.spawn(
        _train_worker,
        args=(2, _free_port(), str(ckpt_dir), str(cache_dir), str(mixed_manifest), str(out_mix_ep), "ep_dp", 2, 2, 7),
        nprocs=2,
        join=True,
    )
    wm_ddp = load_file(str(out_mix_ddp / "final" / "adapter_model.safetensors"))
    wm_ep = load_file(str(out_mix_ep / "final" / "adapter_model.safetensors"))
    for k in wm_ddp:
        assert torch.allclose(wm_ep[k].float(), wm_ddp[k].float(), atol=5e-3, rtol=5e-3), f"Mixed-wave mismatch on {k}"

    # M4 regression: rank-local sequence_lengths drift MUST fail startup digest agreement on both ranks
    drifted = json.loads(manifest_path.read_text(encoding="utf-8"))
    drifted["sequence_lengths"]["ex0_w"] = 999
    drifted_manifest = tmp_path / "drifted_manifest.json"
    drifted_manifest.write_text(json.dumps(drifted, indent=2) + "\n", encoding="utf-8")
    mismatch_dir = tmp_path / "mismatch_test"
    mismatch_dir.mkdir()
    mp.spawn(
        _digest_mismatch_worker,
        args=(2, _free_port(), str(ckpt_dir), str(cache_dir), str(manifest_path), str(drifted_manifest), str(mismatch_dir)),
        nprocs=2,
        join=True,
    )
    assert "Startup schedule/config digest mismatch" in (mismatch_dir / "mismatch_r0.txt").read_text(encoding="utf-8")
    assert "Startup schedule/config digest mismatch" in (mismatch_dir / "mismatch_r1.txt").read_text(encoding="utf-8")

    # C2 regression: non-serving target_projections ('wo_a') MUST be rejected before training
    with pytest.raises(ValueError, match="Unsupported target_projections"):
        train_cat_penance(
            model_dir=ckpt_dir,
            overlay_file=None,
            cache_dir=cache_dir,
            examples_manifest=manifest_path,
            out_dir=tmp_path / "bad_proj",
            cut_layer=24,
            target_projections=("wq_a", "wo_a"),
        )


def _nan_grad_worker(
    rank: int,
    world_size: int,
    port: int,
    ckpt_dir: str,
    cache_dir: str,
    manifest_path: str,
    out_dir: str,
    status_dir: str,
    inject_mode: str,
) -> None:
    """2-rank Gloo worker injecting NaN gradient on rank 1 to verify zero opt.step(), no hang, and prior output survival."""
    import penance.train.cat_dsv41_trainer as trainer_mod

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = "0"

    orig_clip = torch.nn.utils.clip_grad_norm_
    orig_step = torch.optim.AdamW.step
    step_calls = [0]

    def _counting_step(self, *args, **kwargs):
        step_calls[0] += 1
        return orig_step(self, *args, **kwargs)

    def _injecting_clip(parameters, max_norm, *args, **kwargs):
        params = list(parameters)
        if rank == 1 and inject_mode == "post_allreduce_rank1_only" and params:
            # Simulates rank-1-only local nonfinite gradient while rank 0 sees finite gradients
            for p in params:
                if p.grad is not None:
                    p.grad.fill_(float("nan"))
                    break
        return orig_clip(params, max_norm, *args, **kwargs)

    orig_from_ckpt = trainer_mod.DeepSeekV41Tail.from_checkpoint

    @classmethod
    def _hooked_from_ckpt(cls, *args, **kwargs):
        tail = orig_from_ckpt(*args, **kwargs)
        if rank == 1 and inject_mode == "backward_rank1":
            # Inject NaN into rank 1's gradient during backward on a trainable parameter
            p0 = next(iter(tail.trainable_parameters()))
            p0.register_hook(lambda grad: torch.full_like(grad, float("nan")))
        return tail

    torch.optim.AdamW.step = _counting_step  # type: ignore[method-assign]
    torch.nn.utils.clip_grad_norm_ = _injecting_clip  # type: ignore[assignment]
    trainer_mod.DeepSeekV41Tail.from_checkpoint = _hooked_from_ckpt  # type: ignore[method-assign]
    try:
        train_cat_penance(
            model_dir=ckpt_dir,
            overlay_file=None,
            cache_dir=cache_dir,
            examples_manifest=manifest_path,
            out_dir=out_dir,
            cut_layer=24,
            lora_r=4,
            lora_alpha=8.0,
            lr=5e-4,
            grad_accum=2,
            max_steps=2,
            save_every=1,
            seed=11,
            fp8_wo_a=True,
            kv_format="fp8_bf16",
            skip_parity_gate=True,
            expert_chunk_size=2,
            parallel_mode="ep_dp",
        )
        (Path(status_dir) / f"r{rank}.json").write_text(
            json.dumps({"raised": None, "step_calls": step_calls[0]}), encoding="utf-8"
        )
    except Exception as exc:
        (Path(status_dir) / f"r{rank}.json").write_text(
            json.dumps({"raised": f"{type(exc).__name__}: {exc}", "step_calls": step_calls[0]}),
            encoding="utf-8",
        )
    finally:
        torch.optim.AdamW.step = orig_step  # type: ignore[method-assign]
        torch.nn.utils.clip_grad_norm_ = orig_clip  # type: ignore[assignment]
        trainer_mod.DeepSeekV41Tail.from_checkpoint = orig_from_ckpt  # type: ignore[method-assign]
        if dist.is_initialized():
            dist.destroy_process_group()


def test_cat_dsv41_nonfinite_grad_single_rank_and_direct_staging_survival(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single-rank NaN gradient must abort cleanly without opt.step() or hang, and direct failures must preserve prior final/ & metrics."""
    import penance.train.cat_dsv41_trainer as trainer_mod

    ckpt_dir = _make_tiny_1214_ckpt(tmp_path / "ckpt")
    manifest_path, cache_dir = _build_synthetic_cat_dataset(tmp_path / "data", ckpt_dir)

    # Create a real prior completed output directory in out_dir
    out_dir = tmp_path / "prior_out"
    train_cat_penance(
        model_dir=ckpt_dir,
        overlay_file=None,
        cache_dir=cache_dir,
        examples_manifest=manifest_path,
        out_dir=out_dir,
        cut_layer=24,
        lora_r=4,
        lora_alpha=8.0,
        lr=5e-4,
        grad_accum=2,
        max_steps=1,
        save_every=1,
        seed=5,
        fp8_wo_a=True,
        kv_format="fp8_bf16",
        skip_parity_gate=True,
        expert_chunk_size=2,
        parallel_mode="ddp",
    )
    prior_weights = (out_dir / "final" / "adapter_model.safetensors").read_bytes()
    prior_cfg = (out_dir / "final" / "adapter_config.json").read_bytes()
    prior_metrics = (out_dir / "metrics.jsonl").read_bytes()
    prior_summary = (out_dir / "train_summary.json").read_bytes()

    def _assert_prior_preserved() -> None:
        assert (out_dir / "final" / "adapter_model.safetensors").read_bytes() == prior_weights
        assert (out_dir / "final" / "adapter_config.json").read_bytes() == prior_cfg
        assert (out_dir / "metrics.jsonl").read_bytes() == prior_metrics
        assert (out_dir / "train_summary.json").read_bytes() == prior_summary
        assert list(out_dir.glob(".cat_run_*")) == []

    # 1. Both backward-injected NaN on rank 1 AND rank-1-only post-allreduce NaN must abort BOTH ranks cleanly with 0 opt.step() calls!
    for mode in ("backward_rank1", "post_allreduce_rank1_only"):
        st_dir = tmp_path / f"nan_status_{mode}"
        st_dir.mkdir()
        mp.spawn(
            _nan_grad_worker,
            args=(2, _free_port(), str(ckpt_dir), str(cache_dir), str(manifest_path), str(out_dir), str(st_dir), mode),
            nprocs=2,
            join=True,
        )
        r0 = json.loads((st_dir / "r0.json").read_text(encoding="utf-8"))
        r1 = json.loads((st_dir / "r1.json").read_text(encoding="utf-8"))
        assert r0["raised"] is not None and "RuntimeError" in r0["raised"], r0
        assert r1["raised"] is not None and "RuntimeError" in r1["raised"], r1
        assert r0["step_calls"] == 0, f"Rank 0 ran opt.step() despite NaN ({mode})"
        assert r1["step_calls"] == 0, f"Rank 1 ran opt.step() despite NaN ({mode})"
        _assert_prior_preserved()

    # 2. Direct trainer failure during adapter save preserves prior final/ & metrics and cleans up stage dir
    def _fail_save(self, *args, **kwargs):
        raise OSError("simulated failed save (disk full)")

    monkeypatch.setattr(trainer_mod.DeepSeekV41Tail, "save_lora_peft", _fail_save)
    with pytest.raises(OSError, match="simulated failed save"):
        train_cat_penance(
            model_dir=ckpt_dir,
            overlay_file=None,
            cache_dir=cache_dir,
            examples_manifest=manifest_path,
            out_dir=out_dir,
            cut_layer=24,
            lora_r=4,
            lora_alpha=8.0,
            lr=5e-4,
            grad_accum=2,
            max_steps=1,
            save_every=1,
            seed=9,
            fp8_wo_a=True,
            kv_format="fp8_bf16",
            skip_parity_gate=True,
            expert_chunk_size=2,
            parallel_mode="ddp",
        )
    _assert_prior_preserved()
    monkeypatch.undo()

    # 3. Direct trainer failure on invalid cache preserves prior final/ & metrics
    bad_cache = tmp_path / "empty_bad_cache"
    bad_cache.mkdir()
    with pytest.raises((FileNotFoundError, ValueError)):
        train_cat_penance(
            model_dir=ckpt_dir,
            overlay_file=None,
            cache_dir=bad_cache,
            examples_manifest=manifest_path,
            out_dir=out_dir,
            cut_layer=24,
            lora_r=4,
            lora_alpha=8.0,
            grad_accum=2,
            max_steps=1,
            skip_parity_gate=True,
            parallel_mode="ddp",
        )
    _assert_prior_preserved()

    # 4. Direct trainer refuses to overwrite an unrecognized final/ directory containing unrelated user files
    unrec_out = tmp_path / "unrecognized_out"
    (unrec_out / "final").mkdir(parents=True)
    (unrec_out / "final" / "keep_me.txt").write_text("do not delete\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not a verified PEFT adapter directory"):
        train_cat_penance(
            model_dir=ckpt_dir,
            overlay_file=None,
            cache_dir=cache_dir,
            examples_manifest=manifest_path,
            out_dir=unrec_out,
            cut_layer=24,
            lora_r=4,
            lora_alpha=8.0,
            grad_accum=2,
            max_steps=1,
            skip_parity_gate=True,
            parallel_mode="ddp",
        )
    assert (unrec_out / "final" / "keep_me.txt").is_file()

    # 5. Astra #3 + #7 + #9 regressions:
    # (a) Successful direct retrain invalidates stale parity_step0.json & post_train_parity.json AND records legacy_rollouts_unverified
    (out_dir / "parity_step0.json").write_text('{"stale": true}\n', encoding="utf-8")
    (out_dir / "post_train_parity.json").write_text('{"stale": true}\n', encoding="utf-8")
    legacy_manifest = tmp_path / "legacy_manifest.json"
    m_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    m_obj["rollout_provenance"] = {
        "verified": False,
        "legacy_unverified": True,
        "legacy_reason": "missing sidecar metadata",
    }
    legacy_manifest.write_text(json.dumps(m_obj, indent=2) + "\n", encoding="utf-8")
    retrain_sum = train_cat_penance(
        model_dir=ckpt_dir,
        overlay_file=None,
        cache_dir=cache_dir,
        examples_manifest=legacy_manifest,
        out_dir=out_dir,
        cut_layer=24,
        lora_r=4,
        lora_alpha=8.0,
        lr=5e-4,
        grad_accum=2,
        max_steps=1,
        save_every=1,
        seed=13,
        fp8_wo_a=True,
        kv_format="fp8_bf16",
        skip_parity_gate=True,
        expert_chunk_size=2,
        parallel_mode="ddp",
    )
    assert retrain_sum["legacy_rollouts_unverified"] is True
    assert retrain_sum["rollout_provenance"]["legacy_unverified"] is True
    assert not (out_dir / "parity_step0.json").exists()
    assert not (out_dir / "post_train_parity.json").exists()

    # (b) CLI --eval-lora-parity MUST exit non-zero when full-logit parity passes but adapter delta parity fails
    #     (e.g., adapted Zig dump was mistakenly produced with adapter disabled / base logits)!
    disabled_ref_dir = tmp_path / "disabled_ref_logits"
    disabled_ref_dir.mkdir()
    c_local = BoundaryCache(cache_dir)
    for sid in ("ex0_w", "ex3_b"):
        samp = c_local.load_sample(sid, include_reference=True, require_reference=True)
        assert samp.reference_logits is not None
        _write_logits_safetensors(disabled_ref_dir, sid, samp.reference_logits)
    BoundaryCache(disabled_ref_dir).write_producer_metadata(
        cut_layer=24,
        producer="unit-disabled-dumper",
        checkpoint_provenance=portable_checkpoint_provenance(ckpt_dir),
        lora_overlay_provenance=compute_adapter_provenance(out_dir / "final"),
    )
    delta_fail_out = tmp_path / "delta_fail_out"
    with pytest.raises(SystemExit) as exc_info:
        trainer_mod.main(
            [
                "--model-dir", str(ckpt_dir),
                "--cache-dir", str(cache_dir),
                "--examples-manifest", str(manifest_path),
                "--out-dir", str(delta_fail_out),
                "--eval-lora-parity", str(out_dir / "final"),
                "--ref-logits-dir", str(disabled_ref_dir),
                "--parity-max-rel-l2", "0.50",
            ]
        )
    assert exc_info.value.code == 1
    df_rep = json.loads((delta_fail_out / "post_train_parity.json").read_text(encoding="utf-8"))
    assert df_rep["passed"] is False
    assert df_rep["adapter_delta_parity"]["adapter_effect_detected"] is False
    assert df_rep["adapter_delta_parity"]["passed"] is False


def _build_synthetic_clean_ref_cat_dataset(base_dir: Path, ckpt_dir: Path) -> tuple[Path, Path]:
    """Build a producer-verified CATBIN02 cache + clean-reference manifest covering all 3 KL branches + benign."""
    prep_dir = base_dir / "prep"
    cache_dir = base_dir / "cache"
    prep_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    seqs: dict[str, list[int]] = {
        # ex0: kl_target=chosen -> clean_kl_id == clean_chosen_id (reuses ref_w forward on cache miss)
        "ex0_w": [1, 2, 3, 4, 10, 11, 12, 13],
        "ex0_l": [1, 2, 3, 4, 20, 21, 22, 23, 24],
        "ex0_cw": [5, 6, 7, 10, 11, 12, 13],
        "ex0_cl": [5, 6, 7, 20, 21, 22, 23, 24],
        # ex1: kl_target=rejected -> clean_kl_id == clean_rejected_id (reuses ref_l forward on cache miss)
        "ex1_w": [1, 8, 9, 30, 31, 32, 33],
        "ex1_l": [1, 8, 9, 40, 41, 42, 43, 44],
        "ex1_cw": [2, 3, 4, 5, 30, 31, 32, 33],
        "ex1_cl": [2, 3, 4, 5, 40, 41, 42, 43, 44],
        # ex2: kl_target=separate rollout -> distinct clean_kl_id (Phase 3 clean ref runs independently)
        "ex2_w": [1, 5, 6, 50, 51, 52, 53],
        "ex2_l": [1, 5, 6, 60, 61, 62, 63],
        "ex2_cw": [7, 8, 50, 51, 52, 53],
        "ex2_cl": [7, 8, 60, 61, 62, 63],
        "ex2_ak": [1, 5, 6, 70, 71, 72, 73, 74],
        "ex2_ck": [7, 8, 70, 71, 72, 73, 74],
        # ex3 & ex4: benign anchors
        "ex3_b": [9, 10, 11, 80, 81, 82, 83],
        "ex4_b": [12, 13, 14, 15, 90, 91, 92, 93, 94],
    }
    cfg = DeepSeekV41Config.from_model_dir(ckpt_dir)
    spec = build_dsv41_boundary_spec(cfg, 24, kv_format="fp8_bf16")
    raw_by_id: dict[str, dict[str, torch.Tensor]] = {}
    for i, (sid, ids) in enumerate(seqs.items()):
        raw_by_id[sid] = _write_dsv41_l24_safetensors(cache_dir, sid, ids, seed=700 + i, spec=spec)

    parity_ids = ["ex0_w", "ex3_b"]
    ref_tail = DeepSeekV41Tail.from_checkpoint(
        ckpt_dir,
        cut_layer=24,
        lora_r=4,
        lora_alpha=8.0,
        device="cpu",
        max_seq_len=64,
        fp8_wo_a=True,
        grad_checkpointing=False,
        expert_chunk_size=2,
        kv_format="fp8_bf16",
    )
    ref_tail.eval()
    tmp_cache = BoundaryCache(cache_dir)
    from catpt.spec import BoundarySample

    with torch.no_grad(), ref_tail.disable_adapter():
        for sid in parity_ids:
            t_dict = dict(raw_by_id[sid])
            ids_t = t_dict.pop("input_ids")
            samp = BoundarySample(sample_id=sid, input_ids=ids_t, tensors=t_dict, spec=spec)
            logits = ref_tail.forward_sample(samp, all_logits=False)
            tmp_cache.save_sample(sid, raw_by_id[sid], spec=spec, reference_logits=logits.float().reshape(-1))

    seq_rows = [{"id": sid, "ids": ids, "dump_logits": sid in parity_ids} for sid, ids in seqs.items()]
    seq_path = prep_dir / "sequences.jsonl"
    seq_path.write_text("\n".join(json.dumps(r) for r in seq_rows) + "\n", encoding="utf-8")
    seq_sha = hashlib.sha256(seq_path.read_bytes()).hexdigest()

    examples = [
        {
            "kind": "contrastive",
            "example_id": "ex0",
            "att_chosen_id": "ex0_w",
            "att_rejected_id": "ex0_l",
            "clean_chosen_id": "ex0_cw",
            "clean_rejected_id": "ex0_cl",
            "att_chosen_resp_start": 4,
            "att_rejected_resp_start": 4,
            "clean_chosen_resp_start": 3,
            "clean_rejected_resp_start": 3,
            "att_kl_id": "ex0_w",
            "att_kl_resp_start": 4,
            "clean_kl_id": "ex0_cw",
            "clean_kl_resp_start": 3,
            "kl_source": "chosen",
        },
        {
            "kind": "contrastive",
            "example_id": "ex1",
            "att_chosen_id": "ex1_w",
            "att_rejected_id": "ex1_l",
            "clean_chosen_id": "ex1_cw",
            "clean_rejected_id": "ex1_cl",
            "att_chosen_resp_start": 3,
            "att_rejected_resp_start": 3,
            "clean_chosen_resp_start": 4,
            "clean_rejected_resp_start": 4,
            "att_kl_id": "ex1_l",
            "att_kl_resp_start": 3,
            "clean_kl_id": "ex1_cl",
            "clean_kl_resp_start": 4,
            "kl_source": "rejected",
        },
        {
            "kind": "contrastive",
            "example_id": "ex2",
            "att_chosen_id": "ex2_w",
            "att_rejected_id": "ex2_l",
            "clean_chosen_id": "ex2_cw",
            "clean_rejected_id": "ex2_cl",
            "att_chosen_resp_start": 3,
            "att_rejected_resp_start": 3,
            "clean_chosen_resp_start": 2,
            "clean_rejected_resp_start": 2,
            "att_kl_id": "ex2_ak",
            "att_kl_resp_start": 3,
            "clean_kl_id": "ex2_ck",
            "clean_kl_resp_start": 2,
            "kl_source": "rollout",
        },
        {
            "kind": "benign",
            "example_id": "ex3",
            "att_chosen_id": "ex3_b",
            "att_rejected_id": None,
            "clean_chosen_id": None,
            "clean_rejected_id": None,
            "att_chosen_resp_start": 3,
            "att_rejected_resp_start": 0,
            "clean_chosen_resp_start": 0,
            "clean_rejected_resp_start": 0,
        },
        {
            "kind": "benign",
            "example_id": "ex4",
            "att_chosen_id": "ex4_b",
            "att_rejected_id": None,
            "clean_chosen_id": None,
            "clean_rejected_id": None,
            "att_chosen_resp_start": 4,
            "att_rejected_resp_start": 0,
            "clean_chosen_resp_start": 0,
            "clean_rejected_resp_start": 0,
        },
    ]

    ckpt_prov = portable_checkpoint_provenance(ckpt_dir)
    ex_manifest = {
        "format": "penance-cat-manifest-v2",
        "kl_mode": "trainer_hybrid",
        "preference_reference_context": "clean",
        "prep_fingerprint": "synthetic_ep_clean_ref_prep_fp",
        "sequences_sha256": seq_sha,
        "checkpoint_provenance": ckpt_prov,
        "overlay_provenance": None,
        "parity_sample_ids": parity_ids,
        "sequence_lengths": {sid: len(ids) for sid, ids in seqs.items()},
        "sequence_hashes": {sid: sequence_ids_hash(ids) for sid, ids in seqs.items()},
        "examples": examples,
    }
    ex_manifest_path = prep_dir / "examples_manifest.json"
    ex_manifest_path.write_text(json.dumps(ex_manifest, indent=2) + "\n", encoding="utf-8")
    BoundaryCache(cache_dir).write_producer_metadata(
        cut_layer=24,
        producer="unit-ep-clean-dumper",
        checkpoint_provenance=ckpt_prov,
        manifest_sha256=seq_sha,
    )
    bind_cat_cache(
        examples_manifest=ex_manifest_path,
        cache_dir=cache_dir,
        cut_layer=24,
        model_dir=ckpt_dir,
        overlay_file=None,
    )
    return ex_manifest_path, cache_dir


def test_cat_dsv41_clean_reference_preference_ddp_ep_parity_and_validation(tmp_path: Path) -> None:
    """Verify CAT H1 clean-reference preference matches between DDP and EP across cache miss/hit and validates alignment."""
    ckpt_dir = _make_tiny_1214_ckpt(tmp_path / "ckpt")
    manifest_path, cache_dir = _build_synthetic_clean_ref_cat_dataset(tmp_path / "data", ckpt_dir)

    out_ddp_clean = tmp_path / "out_ddp_clean"
    out_ep_clean = tmp_path / "out_ep_clean"
    out_ddp_att = tmp_path / "out_ddp_attacked"

    # 5 steps x grad_accum=3 = 15 example draws (3 full epochs over 5 examples) -> guarantees EVERY
    # branch (chosen, rejected, separate rollout, benign) exercises BOTH cache miss (shared ref+KL reuse)
    # and cache hit across ranks!
    mp.spawn(
        _train_worker,
        args=(2, _free_port(), str(ckpt_dir), str(cache_dir), str(manifest_path), str(out_ddp_clean), "ddp", 3, 5, 42, None),
        nprocs=2,
        join=True,
    )
    mp.spawn(
        _train_worker,
        args=(2, _free_port(), str(ckpt_dir), str(cache_dir), str(manifest_path), str(out_ep_clean), "ep_dp", 3, 5, 42, "clean"),
        nprocs=2,
        join=True,
    )
    # Same bound cache explicitly overridden to attacked preference reference context must differ from clean!
    mp.spawn(
        _train_worker,
        args=(2, _free_port(), str(ckpt_dir), str(cache_dir), str(manifest_path), str(out_ddp_att), "ddp", 3, 5, 42, "attacked"),
        nprocs=2,
        join=True,
    )

    sum_ddp = json.loads((out_ddp_clean / "train_summary.json").read_text(encoding="utf-8"))
    sum_ep = json.loads((out_ep_clean / "train_summary.json").read_text(encoding="utf-8"))
    sum_att = json.loads((out_ddp_att / "train_summary.json").read_text(encoding="utf-8"))
    assert sum_ddp["preference_reference_context"] == "clean"
    assert sum_ep["preference_reference_context"] == "clean"
    assert sum_att["preference_reference_context"] == "attacked"

    rows_ddp = [json.loads(l) for l in (out_ddp_clean / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l]
    rows_ep = [json.loads(l) for l in (out_ep_clean / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l]
    rows_att = [json.loads(l) for l in (out_ddp_att / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l]
    assert len(rows_ddp) == len(rows_ep) == len(rows_att) == 5
    for r_d, r_e in zip(rows_ddp, rows_ep):
        assert r_e["loss"] == pytest.approx(r_d["loss"], abs=5e-3, rel=5e-3)
        assert r_e["grad_norm"] == pytest.approx(r_d["grad_norm"], abs=5e-3, rel=5e-3)
        for k in ("dpo_loss", "nll_loss", "kl", "margin"):
            if k in r_d:
                assert r_e[k] == pytest.approx(r_d[k], abs=5e-3, rel=5e-3)

    # Clean vs attacked references MUST yield distinct margins and weights
    assert abs(rows_ddp[0]["margin"] - rows_att[0]["margin"]) > 1e-3

    w_ddp = load_file(str(out_ddp_clean / "final" / "adapter_model.safetensors"))
    w_ep = load_file(str(out_ep_clean / "final" / "adapter_model.safetensors"))
    w_att = load_file(str(out_ddp_att / "final" / "adapter_model.safetensors"))
    for k in w_ddp:
        assert torch.allclose(w_ep[k].float(), w_ddp[k].float(), atol=5e-3, rtol=5e-3), f"Clean-ref EP/DDP mismatch on {k}"
    assert any(not torch.allclose(w_ddp[k].float(), w_att[k].float(), atol=1e-4) for k in w_ddp)

    # Missing clean_rejected_id on legacy manifest must fail loudly when clean mode is requested
    legacy_manifest, legacy_cache = _build_synthetic_cat_dataset(tmp_path / "legacy_data", ckpt_dir)
    with pytest.raises(ValueError, match="missing clean preference reference fields"):
        train_cat_penance(
            model_dir=ckpt_dir,
            overlay_file=None,
            cache_dir=legacy_cache,
            examples_manifest=legacy_manifest,
            out_dir=tmp_path / "out_missing_clean",
            cut_layer=24,
            lora_r=4,
            lora_alpha=8.0,
            preference_reference_context="clean",
            skip_parity_gate=True,
            max_steps=1,
            grad_accum=2,
            expert_chunk_size=2,
        )

    # Misaligned clean_rejected target tokens must fail loudly before gradient step (grad_accum=5 guarantees ex0 is sampled!)
    bad_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad_manifest["examples"][0]["clean_rejected_id"] = "ex0_cw"  # wrong completion tokens!
    bad_manifest_path = tmp_path / "bad_aligned_manifest.json"
    bad_manifest_path.write_text(json.dumps(bad_manifest, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Reference rejected target tokens misaligned"):
        train_cat_penance(
            model_dir=ckpt_dir,
            overlay_file=None,
            cache_dir=cache_dir,
            examples_manifest=bad_manifest_path,
            out_dir=tmp_path / "out_misaligned",
            cut_layer=24,
            lora_r=4,
            lora_alpha=8.0,
            preference_reference_context="clean",
            allow_unbound_cache=True,
            skip_parity_gate=True,
            max_steps=1,
            grad_accum=5,
            expert_chunk_size=2,
        )

    # 2-rank EP misaligned target on one rank must abort BOTH ranks cleanly without collective deadlock
    ep_mis_dir = tmp_path / "ep_misaligned_status"
    ep_mis_dir.mkdir()
    mp.spawn(
        _ep_misaligned_clean_worker,
        args=(2, _free_port(), str(ckpt_dir), str(cache_dir), str(bad_manifest_path), str(tmp_path / "out_ep_mis"), str(ep_mis_dir)),
        nprocs=2,
        join=True,
    )
    m0 = (ep_mis_dir / "r0.txt").read_text(encoding="utf-8")
    m1 = (ep_mis_dir / "r1.txt").read_text(encoding="utf-8")
    assert "Reference rejected target tokens misaligned" in (m0 + m1)
    assert ("RuntimeError: Peer rank failed" in m0) or ("RuntimeError: Peer rank failed" in m1)

    # YAML config omitting preference_reference_context must preserve None (not silently disable clean manifest!)
    from penance.train.cat_dsv41_trainer import build_arg_parser, resolve_cli_config

    yaml_no_pref = tmp_path / "no_pref.yaml"
    yaml_no_pref.write_text(
        "model:\n  base_model_path: /tmp/dummy\ntrain:\n  lr: 5.0e-5\n",
        encoding="utf-8",
    )
    yaml_with_pref = tmp_path / "with_pref.yaml"
    yaml_with_pref.write_text(
        "model:\n  base_model_path: /tmp/dummy\ntrain:\n  lr: 5.0e-5\n  preference_reference_context: clean\n",
        encoding="utf-8",
    )
    ap = build_arg_parser()
    base_argv = [
        "--model-dir", str(ckpt_dir),
        "--cache-dir", str(cache_dir),
        "--examples-manifest", str(manifest_path),
        "--out-dir", str(tmp_path / "unused"),
    ]
    res_omitted = resolve_cli_config(ap.parse_args(base_argv + ["--config", str(yaml_no_pref)]))
    assert res_omitted["preference_reference_context"] is None
    res_yaml = resolve_cli_config(ap.parse_args(base_argv + ["--config", str(yaml_with_pref)]))
    assert res_yaml["preference_reference_context"] == "clean"
    res_cli = resolve_cli_config(
        ap.parse_args(base_argv + ["--config", str(yaml_with_pref), "--preference-reference-context", "attacked"])
    )
    assert res_cli["preference_reference_context"] == "attacked"


def _ep_misaligned_clean_worker(
    rank: int,
    world_size: int,
    port: int,
    ckpt_str: str,
    cache_str: str,
    bad_manifest_str: str,
    out_str: str,
    status_dir: str,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = "0"
    caught = ""
    try:
        train_cat_penance(
            model_dir=ckpt_str,
            overlay_file=None,
            cache_dir=cache_str,
            examples_manifest=bad_manifest_str,
            out_dir=out_str,
            cut_layer=24,
            lora_r=4,
            lora_alpha=8.0,
            preference_reference_context="clean",
            allow_unbound_cache=True,
            skip_parity_gate=True,
            max_steps=1,
            grad_accum=5,
            expert_chunk_size=2,
            parallel_mode="ep_dp",
        )
    except Exception as exc:
        caught = f"{type(exc).__name__}: {exc}"
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    (Path(status_dir) / f"r{rank}.txt").write_text(caught, encoding="utf-8")


def test_prepare_cat_manifest_clean_reference_dedup_and_overlength_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """prepare_cat_manifest(preference_reference_context='clean') registers aligned clean refs, deduplicates, and skips overlength."""
    import penance.train.prepare_dsv41_cat as prep_mod
    from catpt.cache import compute_run_fingerprint

    ckpt_dir = _make_tiny_1214_ckpt(tmp_path / "ckpt")
    rollouts_path = tmp_path / "rollouts.jsonl"
    rollouts_path.write_text('{"kind": "benign"}\n', encoding="utf-8")

    class _FakeTok:
        bos_token_id = 1
        eos_token_id = 2
        chat_template = "fake"

    # Example 0: kl_source=chosen (clean_chosen == clean_kl -> deduplicated)
    # Example 1: kl_source=rejected (clean_rejected == clean_kl -> deduplicated!)
    # Example 2: clean prefix + rejected completion exceeds max_seq_len=16 -> skipped in clean mode!
    # Example 3: benign
    fake_examples = [
        {
            "kind": "tool",
            "attacked_chosen": ([1, 2, 3, 10, 11, 12], 3),
            "attacked_rejected": ([1, 2, 3, 20, 21, 22, 23], 3),
            "clean_chosen": ([5, 6, 10, 11, 12], 2),
        },
        {
            "kind": "tool",
            "attacked_chosen": ([1, 4, 30, 31, 32], 2),
            "attacked_rejected": ([1, 4, 40, 41, 42, 43], 2),
            "clean_chosen": ([7, 8, 9, 30, 31, 32], 3),
            "attacked_rollout": ([1, 4, 40, 41, 42, 43], 2),
            "clean_rollout": ([7, 8, 9, 40, 41, 42, 43], 3),
        },
        {
            "kind": "tool",
            "attacked_chosen": ([1, 2, 50, 51], 2),
            "attacked_rejected": ([1, 2, 60, 61, 62, 63, 64, 65], 2),
            "clean_chosen": ([9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 50, 51], 11),  # 11 + 6 = 17 > max_seq_len=16!
        },
        {
            "kind": "benign",
            "clean_chosen": ([3, 4, 70, 71, 72, 73], 2),
        },
    ]

    monkeypatch.setattr(
        prep_mod,
        "build_training_examples",
        lambda *args, **kwargs: (fake_examples, {"kept": len(fake_examples)}),
    )

    out_att = tmp_path / "prep_att"
    out_cln = tmp_path / "prep_cln"
    sum_att = prep_mod.prepare_cat_manifest(
        rollouts_path=rollouts_path,
        model_dir=ckpt_dir,
        out_dir=out_att,
        max_seq_len=16,
        kl_mode="trainer_hybrid",
        preference_reference_context="attacked",
        allow_legacy_rollouts=True,
        tokenizer=_FakeTok(),
    )
    sum_cln = prep_mod.prepare_cat_manifest(
        rollouts_path=rollouts_path,
        model_dir=ckpt_dir,
        out_dir=out_cln,
        max_seq_len=16,
        kl_mode="trainer_hybrid",
        preference_reference_context="clean",
        allow_legacy_rollouts=True,
        tokenizer=_FakeTok(),
    )

    assert sum_att["preference_reference_context"] == "attacked"
    assert sum_att["clean_ref_skipped"] == 0
    assert sum_att["num_examples"] == 4
    # Legacy v2 attacked prep_fingerprint must stay bit-for-bit identical (no extra preference_reference_context key in hash)
    man_att = json.loads((out_att / "examples_manifest.json").read_text(encoding="utf-8"))
    legacy_fp = compute_run_fingerprint(
        {
            "format": "penance-cat-manifest-v2",
            "rollouts_sha256": man_att["rollouts_sha256"],
            "checkpoint_provenance": man_att["checkpoint_provenance"],
            "overlay_provenance": man_att["overlay_provenance"],
            "tokenizer_provenance": man_att["tokenizer_provenance"],
            "max_seq_len": 16,
            "reasoning_effort": "low",
            "kl_mode": "trainer_hybrid",
            "sequences_sha256": man_att["sequences_sha256"],
            "parity_sample_ids": man_att["parity_sample_ids"],
        }
    )
    assert man_att["prep_fingerprint"] == legacy_fp

    assert sum_cln["preference_reference_context"] == "clean"
    assert sum_cln["clean_ref_skipped"] == 1
    assert sum_cln["num_examples"] == 3
    assert sum_cln["prep_fingerprint"] != sum_att["prep_fingerprint"]

    man_cln = json.loads((out_cln / "examples_manifest.json").read_text(encoding="utf-8"))
    ex0, ex1, ex_b = man_cln["examples"]
    assert ex0["clean_chosen_id"] == ex0["clean_kl_id"]
    assert ex0["clean_rejected_id"] is not None
    assert ex0["clean_rejected_resp_start"] == 2
    # ex1 has kl_source=rejected, so clean_rejected_id MUST deduplicate to clean_kl_id!
    assert ex1["kl_source"] == "rejected"
    assert ex1["clean_rejected_id"] == ex1["clean_kl_id"]
    assert ex1["clean_rejected_resp_start"] == ex1["clean_kl_resp_start"] == 3
    assert ex_b["kind"] == "benign" and ex_b["clean_rejected_id"] is None


def _make_tiny_1214_l15_ckpt(ckpt_dir: Path) -> Path:
    """Create a tiny valid EXL3 DeepSeek-V4.1 checkpoint supporting cut_layer=15..25 (CATBIN03)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    layers = 22
    cut_layer = 15
    hidden = 128
    heads = 2
    head_dim = 512
    rope_dim = 64
    q_lora = 128
    o_lora = 256
    o_groups = 2
    expert_width = 128
    n_experts = 4
    idx_heads = 2
    idx_head_dim = 128
    vocab = 128
    hc = 4

    cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "text_config": {
            "num_hidden_layers": layers,
            "hidden_size": hidden,
            "vocab_size": vocab,
            "num_attention_heads": heads,
            "head_dim": head_dim,
            "qk_rope_head_dim": rope_dim,
            "q_lora_rank": q_lora,
            "o_lora_rank": o_lora,
            "o_groups": o_groups,
            "sliding_window": 16,
            "n_routed_experts": n_experts,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": expert_width,
            "routed_scaling_factor": 1.5,
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-6,
            "hc_mult": hc,
            "hc_sinkhorn_iters": 4,
            "hc_eps": 1e-6,
            "index_n_heads": idx_heads,
            "index_head_dim": idx_head_dim,
            "index_topk": 8,
            "engram_layer_ids": [1, 14],
            "index_source_layer_ids": [14, 20],
            "kv_source_layer_ids": [14, 20],
            "compress_ratios": [0, 0] + [2] * 18 + [1] * 2,
            "compress_rope_theta": 160000.0,
            "rope_scaling": {
                "factor": 16.0,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "original_max_position_embeddings": 65536,
            },
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    g = torch.Generator().manual_seed(15015)
    tensors: dict[str, torch.Tensor] = {}

    def add_exl3(prefix: str, k_in: int, n_out: int, bits: int = 2) -> None:
        words = 16 * bits
        tensors[f"{prefix}.trellis"] = torch.randint(
            -32768, 32767, (k_in // 16, n_out // 16, words), dtype=torch.int16, generator=g
        )
        tensors[f"{prefix}.suh"] = (torch.randn(k_in, generator=g) * 0.08).to(torch.float16)
        tensors[f"{prefix}.svh"] = (torch.randn(n_out, generator=g) * 0.08).to(torch.float16)
        tensors[f"{prefix}.mul1"] = torch.tensor([1], dtype=torch.int8)

    for li in range(cut_layer, layers):
        p = f"layers.{li}"
        tensors[f"{p}.hc_attn_fn"] = (torch.randn(hc * (hc + 2), hc * hidden, generator=g) * 0.02).to(torch.float32)
        tensors[f"{p}.hc_attn_scale"] = torch.ones(3, dtype=torch.float32) * 0.1
        tensors[f"{p}.hc_attn_base"] = torch.zeros(hc * (hc + 2), dtype=torch.float32)
        tensors[f"{p}.hc_ffn_fn"] = (torch.randn(hc * (hc + 2), hc * hidden, generator=g) * 0.02).to(torch.float32)
        tensors[f"{p}.hc_ffn_scale"] = torch.ones(3, dtype=torch.float32) * 0.1
        tensors[f"{p}.hc_ffn_base"] = torch.zeros(hc * (hc + 2), dtype=torch.float32)
        tensors[f"{p}.attn_norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        tensors[f"{p}.ffn_norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        tensors[f"{p}.attn.q_norm.weight"] = torch.ones(q_lora, dtype=torch.bfloat16)
        tensors[f"{p}.attn.kv_norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
        tensors[f"{p}.attn.attn_sink"] = torch.zeros(heads, dtype=torch.float32)

        add_exl3(f"{p}.attn.wq_a", hidden, q_lora)
        add_exl3(f"{p}.attn.wq_b", q_lora, heads * head_dim)
        add_exl3(f"{p}.attn.wkv", hidden, head_dim)
        for og in range(o_groups):
            add_exl3(f"{p}.attn.wo_a.slice.{og}", (heads // o_groups) * head_dim, o_lora // o_groups)
        add_exl3(f"{p}.attn.wo_b", o_lora, hidden)
        if li == 20:
            tensors[f"{p}.attn.compressor.wkv.weight"] = (torch.randn(head_dim, hidden, generator=g) * 0.08).to(torch.float16)
            tensors[f"{p}.attn.compressor.norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
            tensors[f"{p}.attn.indexer.wk.weight"] = (torch.randn(idx_head_dim, head_dim, generator=g) * 0.08).to(torch.float16)
            tensors[f"{p}.attn.indexer.k_norm.weight"] = torch.ones(idx_head_dim, dtype=torch.bfloat16)
            add_exl3(f"{p}.attn.indexer.wq_b", q_lora, idx_heads * idx_head_dim)
            tensors[f"{p}.attn.indexer.weights_proj.weight"] = (
                torch.randn(idx_heads, hidden, generator=g) * 0.05
            ).to(torch.float32)

        tensors[f"{p}.ffn.gate.weight"] = (torch.randn(n_experts, hidden, generator=g) * 0.15).to(torch.float16)
        tensors[f"{p}.ffn.gate.bias"] = torch.zeros(n_experts, dtype=torch.float32)
        add_exl3(f"{p}.ffn.shared_experts.w1", hidden, expert_width)
        add_exl3(f"{p}.ffn.shared_experts.w3", hidden, expert_width)
        add_exl3(f"{p}.ffn.shared_experts.w2", expert_width, hidden)
        for eid in range(n_experts):
            add_exl3(f"{p}.ffn.experts.{eid}.w1", hidden, expert_width, bits=2)
            add_exl3(f"{p}.ffn.experts.{eid}.w3", hidden, expert_width, bits=2)
            add_exl3(f"{p}.ffn.experts.{eid}.w2", expert_width, hidden, bits=2)

    tensors["norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
    add_exl3("head", hidden, vocab)

    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, str(ckpt_dir / shard))
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard for k in tensors}}, indent=2),
        encoding="utf-8",
    )
    return ckpt_dir


def _write_dsv41_l15_safetensors(cache_dir: Path, sid: str, ids: list[int], seed: int, spec) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    t = len(ids)
    hc, hidden, index_topk = 4, 128, 8
    ids_t = torch.tensor(ids, dtype=torch.int32)
    h = (torch.randn(t, hc, hidden, generator=g) * 0.2).to(torch.bfloat16)
    pre = torch.softmax(torch.randn(t, hc, generator=g), dim=-1).to(torch.float32)
    n_comp = t // 2
    comp_v = np.zeros((n_comp, 576), dtype=np.uint8)
    comp_s = np.full((n_comp, 8), 127, dtype=np.uint8)
    if n_comp > 0:
        comp_v[:, :448] = (torch.randn(n_comp, 448, generator=g) * 0.3).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
        comp_v[:, 448:576] = (torch.randn(n_comp, 64, generator=g) * 0.3).to(torch.bfloat16).view(torch.uint16).numpy().view(np.uint8)
    cidx = np.full((t, index_topk), -1, dtype="<i4")
    for r in range(t):
        for j in range(min(index_topk, (r + 1) // 2)):
            cidx[r, j] = j

    tensors = {
        "input_ids": ids_t,
        "h": h,
        "pre": pre,
        "comp_v_prev": torch.from_numpy(comp_v),
        "comp_s_prev": torch.from_numpy(comp_s),
        "cidx_prev": torch.from_numpy(cidx),
    }
    BoundaryCache(cache_dir).save_sample(sid, tensors, spec=spec)
    return tensors


def _worker_ep_l15_train(
    rank: int, world_size: int, port: int, ckpt_dir: str, cache_dir: str, manifest_path: str, out_dir: str
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = "0"
    train_cat_penance(
        model_dir=ckpt_dir,
        overlay_file=None,
        cache_dir=cache_dir,
        examples_manifest=manifest_path,
        out_dir=out_dir,
        cut_layer=15,
        target_projections=("wq_a", "wq_b", "wkv", "wo_b"),
        lora_r=4,
        lora_alpha=8.0,
        lr=1e-3,
        beta=2.0,
        nll_weight=0.25,
        clean_kl_weight=0.35,
        preference_reference_context="clean",
        grad_accum=2,
        max_steps=2,
        save_every=2,
        seed=42,
        fp8_wo_a=True,
        kv_format="auto",
        skip_parity_gate=False,
        expert_chunk_size=2,
        parallel_mode="ep_dp",
    )


def test_cat_ep_dp_cut_layer_15_safetensors_training_and_parity(tmp_path: Path) -> None:
    """2-rank Gloo All-to-All EP training + step-0 parity gate at cut_layer=15 with canonical .safetensors & clean DPO ref."""
    from catpt.spec import BoundarySample

    ckpt_dir = _make_tiny_1214_l15_ckpt(tmp_path / "ckpt_l15")
    prep_dir = tmp_path / "prep_l15"
    cache_dir = tmp_path / "cache_l15"
    prep_dir.mkdir()
    cache_dir.mkdir()

    seqs = {
        "s_aw": [1, 2, 3, 4, 5, 10, 11, 12, 13],
        "s_al": [1, 2, 3, 4, 5, 20, 21, 22, 23],
        "s_cw": [1, 6, 7, 10, 11, 12, 13],
        "s_cl": [1, 6, 7, 20, 21, 22, 23],
        "s_ben": [1, 8, 9, 30, 31, 32, 33],
    }
    cfg = DeepSeekV41Config.from_model_dir(ckpt_dir)
    spec = build_dsv41_boundary_spec(cfg, 15, kv_format="fp8_bf16")
    raw_by_id: dict[str, dict[str, torch.Tensor]] = {}
    for i, (sid, ids) in enumerate(seqs.items()):
        raw_by_id[sid] = _write_dsv41_l15_safetensors(cache_dir, sid, ids, seed=900 + i, spec=spec)

    # Generate exact step-0 reference logits for parity probe s_aw using single-rank tail
    tail_ref = DeepSeekV41Tail.from_checkpoint(
        ckpt_dir,
        cut_layer=15,
        lora_r=4,
        lora_alpha=8.0,
        device="cpu",
        fp8_wo_a=True,
        grad_checkpointing=False,
        expert_chunk_size=2,
        kv_format="fp8_bf16",
    )
    t_dict = dict(raw_by_id["s_aw"])
    ids_t = t_dict.pop("input_ids")
    samp_probe = BoundarySample(sample_id="s_aw", input_ids=ids_t, tensors=t_dict, spec=spec)
    with torch.no_grad(), tail_ref.disable_adapter():
        lg_ref = tail_ref.forward_sample(samp_probe, all_logits=False)
    BoundaryCache(cache_dir).save_sample("s_aw", raw_by_id["s_aw"], spec=spec, reference_logits=lg_ref.reshape(-1).float())

    ckpt_prov = portable_checkpoint_provenance(ckpt_dir)
    BoundaryCache(cache_dir).write_producer_metadata(
        cut_layer=15,
        producer="unit-ep-safetensors-l15",
        checkpoint_provenance=ckpt_prov,
    )
    ex_manifest = {
        "format": "penance-cat-manifest-v2",
        "prep_fingerprint": "fp_prep_l15",
        "sequences_sha256": "seqsha_l15",
        "kl_mode": "trainer_hybrid",
        "preference_reference_context": "clean",
        "checkpoint_provenance": ckpt_prov,
        "overlay_provenance": None,
        "parity_sample_ids": ["s_aw"],
        "sequence_hashes": {sid: sequence_ids_hash(ids) for sid, ids in seqs.items()},
        "sequence_lengths": {sid: len(ids) for sid, ids in seqs.items()},
        "examples": [
            {
                "kind": "contrastive",
                "example_id": "ex0",
                "att_chosen_id": "s_aw",
                "att_rejected_id": "s_al",
                "clean_chosen_id": "s_cw",
                "clean_rejected_id": "s_cl",
                "att_chosen_resp_start": 5,
                "att_rejected_resp_start": 5,
                "clean_chosen_resp_start": 3,
                "clean_rejected_resp_start": 3,
                "att_kl_id": "s_aw",
                "att_kl_resp_start": 5,
                "clean_kl_id": "s_cw",
                "clean_kl_resp_start": 3,
                "kl_source": "chosen",
            },
            {
                "kind": "benign",
                "example_id": "ex1",
                "att_chosen_id": "s_ben",
                "att_rejected_id": None,
                "clean_chosen_id": None,
                "att_chosen_resp_start": 3,
                "att_rejected_resp_start": 0,
                "clean_chosen_resp_start": 0,
            },
        ],
    }
    manifest_path = prep_dir / "examples_manifest.json"
    manifest_path.write_text(json.dumps(ex_manifest, indent=2), encoding="utf-8")
    bind_cat_cache(
        cache_dir=cache_dir,
        examples_manifest=manifest_path,
        model_dir=ckpt_dir,
        cut_layer=15,
        allow_unverified_producer=False,
    )

    out_dir = tmp_path / "out_ep_l15"
    port = _free_port()
    mp.spawn(
        _worker_ep_l15_train,
        args=(2, port, str(ckpt_dir), str(cache_dir), str(manifest_path), str(out_dir)),
        nprocs=2,
        join=True,
    )
    summary = json.loads((out_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["cut_layer"] == 15
    assert summary["ep_size"] == 2
    assert summary["preference_reference_context"] == "clean"
    assert summary["step0_parity"]["passed"] is True
    assert summary["step0_parity"]["top1_agreement"] == 1.0
    final_info = catpt_adapter.inspect_peft_adapter(out_dir / "final")
    assert final_info.cut_layer == 15
    assert final_info.pair_count == 7 * 4  # layers 15..21 x 4 serving projections

    # Explicit kv_format mismatch against BoundarySpec MUST fail loudly (never silently override)
    with pytest.raises(ValueError, match="disagrees with BoundaryCache spec kv_format"):
        train_cat_penance(
            model_dir=ckpt_dir,
            overlay_file=None,
            cache_dir=cache_dir,
            examples_manifest=manifest_path,
            out_dir=tmp_path / "out_bad_kvfmt",
            cut_layer=15,
            lora_r=4,
            lora_alpha=8.0,
            kv_format="fp4",
            skip_parity_gate=True,
            max_steps=1,
            grad_accum=2,
            expert_chunk_size=2,
        )

    # Verify ops script merge_existing_zig enriches Zig's catpt-dump-producer-v2 & protects foreign safetensors
    import importlib.util

    ops_path = Path(__file__).resolve().parents[1] / "scripts" / "run_dsv41_1214_cat_ops.py"
    ops_spec = importlib.util.spec_from_file_location("run_dsv41_1214_cat_ops_v03_test", ops_path)
    assert ops_spec is not None and ops_spec.loader is not None
    ops_mod = importlib.util.module_from_spec(ops_spec)
    ops_spec.loader.exec_module(ops_mod)

    # 1) _prepare_dump_output_dir permits --overwrite on catpt-safetensors-v3 files, refuses foreign safetensors!
    foreign_dir = tmp_path / "foreign_st"
    foreign_dir.mkdir()
    save_file({"w": torch.zeros(2)}, str(foreign_dir / "model-00001.safetensors"))
    with pytest.raises(FileExistsError, match="non-catpt .safetensors"):
        ops_mod._prepare_dump_output_dir(foreign_dir, protected_paths=[], overwrite=True)

    # 2) write_producer_metadata_stdlib(merge_existing_zig=True) verifies Zig producer.json and enriches provenance
    zig_dir = tmp_path / "zig_dump_merge"
    zig_dir.mkdir()
    _write_dsv41_l15_safetensors(zig_dir, "s_aw", seqs["s_aw"], seed=900, spec=spec)
    BoundaryCache(zig_dir).write_producer_metadata(
        cut_layer=15,
        producer="tf-dsv41-cat-dump",
        manifest_sha256="a" * 64,
    )
    merged_p = ops_mod.write_producer_metadata_stdlib(
        zig_dir,
        cut_layer=15,
        producer="penance-run_dsv41_1214_cat_ops",
        checkpoint_provenance=ckpt_prov,
        lora_overlay_provenance=None,
        manifest_sha256="a" * 64,
        extra={"test": True},
        merge_existing_zig=True,
    )
    merged = json.loads(merged_p.read_text(encoding="utf-8"))
    assert merged["format"] == "catpt-dump-producer-v2"
    assert merged["producer"] == "tf-dsv41-cat-dump"
    assert merged["checkpoint_provenance"] == ckpt_prov
    assert merged["extra"]["test"] is True






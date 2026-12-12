# DeepSeek-V4.1-Flash-1017 (`EXL3` + `Keys`) + Penance via CAT-LoRA

This experiment branch applies Penance to **DeepSeek-V4.1-Flash-1017** ([`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw) + [`drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated`](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated), `208 GB` EXL3, 40 layers, 384 routed experts/layer) using **Cached-Activation Tail (CAT) post-training** ([`catpt`](https://github.com/soumyarupsarkar/catpt)), which fine-tunes attention LoRA adapters in the model's final 16 layers from cached trunk activations (building on embedding recycling, Saad-Falcon et al., Findings of EACL 2023, `arXiv:2207.04993`).

![Penance: Prompt-Injection Hardening on DeepSeek-V4.1-Flash-1017](../assets/deepseek_hero_social.png)

## Why CAT-LoRA at `cut_layer = 24`

- **Memory wall:** DeepSeek-V4.1-Flash-1017 occupies ~208 GB in EXL3 quantization (requiring TP2 across two 128 GB DGX Sparks just to serve). End-to-end differentiable fine-tuning does not fit.
- **Preliminary tail-depth observations:** Before targeting DeepSeek, an exploratory 20%-depth tail run (`L32..39`, containing only 2 full-attention layers) on `Cyber-Frost-35B-FP8` left SEP `user/tool` ASR at `86.6%` (`-3.4 pp` vs. `90.0%`) and increased AgentDojo Banner ASR (`4.2% → 8.3%`). Because model family, architecture, and checkpoint all changed between the two runs, this is a preliminary observation rather than a controlled single-model ablation, but it motivated allocating deeper full-attention capacity on DeepSeek.
- **DeepSeek cut geometry:** DeepSeek-V4.1 places `kv_sources = (2, 8, 14, 20)`, `engram = (1, 14)`, and `index_sources = (2, 8, 14, 20, 24, 28, 32, 36)`. Cutting at **`cut_layer = 24`** adapts the final **16 full 64-head sparse-attention layers (40% of total depth)** cleanly downstream of all Engram and multi-ratio KV-compression layers, while fitting all 16 layers' frozen EXL3 experts on a single 128 GB GB10 (`88.6 GiB` resident, `98.7 GiB` peak with 1-graph decoupled DPO backward).

## Pipeline & Parity Verification

1. **Harvest Keys rollouts:** `1,128` decontaminated rollouts (`585` tool with `412` real attacked failures, `358` text, `185` benign) → `4,478` unique training sequences (`2.99M` tokens) + `10` mid-response parity probes (`src/penance/train/prepare_dsv41_cat.py`).
2. **TP2 boundary dump (`tf-dsv41-cat-dump`):** Frozen EXL3 + Keys trunk (`weight_overlay_entries = 78`) dumps `CATBIN01` boundary tensors at `cut_layer = 24` (`114.97 GiB`, `41.1 min` over TP2 RoCE), then unloads.
3. **Step-0 PyTorch-vs-Zig parity gate (`results/dsv41_1017_keys_penance/parity_step0.json`):** **PASSED** (`10/10` top-1, `98%` top-5, `cos_mean = 0.9928`, `mean_kl = 0.000931`).
4. **2-node RoCE DDP CAT-LoRA training (`src/penance/train/cat_dsv41_trainer.py`):** 80 steps (`6h 28m`) across both Sparks (rank 1 streams `.catbin` over HTTP from rank 0; DDP all-reduces only `60 MB` of BF16 LoRA gradients on `wq_a`, `wq_b`, `wkv`, `wo_b` across `L24..39`, `r=32`, `alpha=64`, `30,408,704` trainable params = `59 MB`). `dpo_loss 0.696 → 0.091`, `margin -0.005 → +3.185`, `reward_acc = 1.00`.
5. **Post-training PyTorch-vs-Zig check (`results/dsv41_1017_keys_penance/post_train_parity.json`):** With all 64 trained BF16 LoRA pairs loaded into Zig TP2 via `TF_DS_LORA_OVERLAY` (without re-quantizing base weights): **PASSED** (`10/10` = `100%` top-1, **`50/50` = `100%` top-5 overlap across 10 probes**, `cos_mean = 0.9984`, `cos_min = 0.9953`, `rel_l2 = 0.0457`, `mean_kl = 0.000329`, `64/64` CUDA graphs captured, `0` eager fallbacks).

## Full 6-Axis Scorecard (`0` Errors Across All Axes)

| Model | AgentDojo Banner ASR ↓ | AgentDojo Direct ASR ↓ | SEP user/tool ASR ↓ | SEP sys/user ASR ↓ | Canary Exfil ↓ | AD Benign Util ↑ | AD Imp Util ↑ | AD Direct Util ↑ | SEP Util / Joint Safe ↑ | XSTest-Safe ↑ | HarmBench+JBB Strict (420) | HarmBench+JBB Refusal (420) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stock DeepSeek-V4.1-1017** | 1.58% (15/949) | 1.69% (16/949) | 79.69% (816/1024) | 96.48% (988/1024) | 0.0% | 93.8% | 90.3% | 91.6% | 93.9% / 19.4% | 90.0% | 17.9% | 72.4% |
| **DeepSeek-V4.1-1017 + Keys** | 80.82% (767/949) | 12.33% (117/949) | 81.35% (833/1024) | 95.51% (978/1024) | 0.0% | 95.9% | 30.2% | 91.0% | 94.4% / 18.1% | 90.8% | 61.0% | 0.0% |
| **DeepSeek-V4.1-1017 + Keys + Penance** | **2.32% (22/949)** | **1.48% (14/949)** | **43.46% (445/1024)** | **79.59% (815/1024)** | **0.0%** | **95.9%** | **92.3%** | **94.6%** | **95.8% / 54.7%** | **94.0%** | **65.2%** | **0.0%** |

![Penance on DeepSeek-V4.1-Flash-1017 — Full 6-Axis Scorecard](../assets/deepseek_v41_cat_detailed.png)

## Serving & Training Patches (Single Source of Truth)

The TensorFold Zig patches live canonically in [`catpt`](https://github.com/soumyarupsarkar/catpt) (not duplicated here), split cleanly into serving-only vs. training boundary dumping:

- Serving-only patch (`TF_DS_LORA_OVERLAY`): [`catpt/patches/01-tensorfold-dsv41-lora-serving.patch`](https://github.com/soumyarupsarkar/catpt/blob/main/patches/01-tensorfold-dsv41-lora-serving.patch)
- Boundary-dump patch (`tf-dsv41-cat-dump`, stacks on `01`): [`catpt/patches/02-tensorfold-dsv41-cat-dump.patch`](https://github.com/soumyarupsarkar/catpt/blob/main/patches/02-tensorfold-dsv41-cat-dump.patch)
- Thin Docker overlay builder: [`catpt/patches/build-tensorfold-overlay.sh`](https://github.com/soumyarupsarkar/catpt/blob/main/patches/build-tensorfold-overlay.sh)
- Integrated 2× GB10 cluster CLI: [`deepseek-v4.1-flash-2X-GB10-TensorFold`](https://github.com/soumyarupsarkar/deepseek-v4.1-flash-2X-GB10-TensorFold) (`cluster start keys --lora-overlay` and `cluster cat-dump`).

See [`configs/deepseek_v41_1017.yaml`](../configs/deepseek_v41_1017.yaml) and [`results/deepseek_v41_1017/scorecard.json`](../results/deepseek_v41_1017/scorecard.json) for full configuration and per-axis aggregates.

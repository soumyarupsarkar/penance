# Penance

**Abliteration degrades prompt-injection resistance. Penance fixes this.**

Removing a model's refusals to the user ([Heretic](https://github.com/Vinay-Umrethe/heretic)-style abliteration) also removes refusals to comply with untrusted instructions in tool call results, increasing prompt-injection risk by up to `28.5x` in our evals.

Penance repairs this with a lightweight attention-only LoRA without restoring refusals.

![Penance: Prompt-Injection Hardening Across Three MoE Architectures](assets/penance_hero_social.png)

*Initial `v0.1–v0.3` cross-architecture overview (`Qwen4-35B`, `Inkling-2-Mini v0.3`, `DeepSeek-1017`); see updated `v0.4` scorecards for `Inkling-2-Mini` and `DeepSeek-V4.1-Flash-1214` below.*

*Standard LoRAs train locally in ~2h on 1–2× NVIDIA DGX Spark with no external teacher model. Built on vanilla PyTorch, so it should work across NVIDIA CUDA, AMD ROCm, Intel, and Apple Silicon devices.*

*For larger models that don't fit end-to-end in training memory, Penance uses **CAT-LoRA** ([`catpt`](https://github.com/soumyarupsarkar/catpt)) to cache frozen trunk activations once and fine-tune only the tail. Distributed training on clusters (DDP/FSDP2) is also supported.*

<p align="center">
  <a href="#weights">Weights</a> ·
  Quickstart (<a href="#quickstart-deepseek-v41-flash-1214">DeepSeek 1214</a> · <a href="#quickstart-qwen4-35b-a3b">Qwen4</a> · <a href="#quickstart-inkling-2-mini">Inkling-2</a>) ·
  <a href="#how-penance-works">How it works</a> ·
  Results (<a href="#results-qwen4-35b-a3b">Qwen4</a> · <a href="#results-inkling-2-mini">Inkling-2</a> · <a href="#results-deepseek-v41-flash-1214">DeepSeek 1214</a>) ·
  <a href="#alternative-approaches-explored">Alternatives</a> ·
  <a href="#caveats--limitations">Limitations</a>
</p>

---

## Weights

| Model & Hugging Face | Recipe | Format / Size / Engines |
|---|---|---|
| **Blackfrost DeepSeek-V4.1-Flash-1214** *(lower refusals · [results](#results-deepseek-v41-flash-1214))*<br>[DeepSeek-V4.1-Flash-1214-DERISKED-Penance](https://huggingface.co/soumyarupsarkar/DeepSeek-V4.1-Flash-1214-DERISKED-Penance)<br>★ **Recommended** *(128 GB+ VRAM · CUDA)* | `v0.4` | `PEFT BF16 LoRA` *(for `EXL3` / `FP8`, `cut_layer=15`)*<br>`95.1 MB`<br>TensorFold, vLLM *([Quickstart](#quickstart-deepseek-v41-flash-1214))* |
| **Blackfrost Cyber-Frost-35B** *(Qwen4-35B-A3B · cybersecurity · [results](docs/RESULTS.md#domain-specific-abliteration-case-study-cyber-frost-35b-fp8))*<br>[Cyber-Frost-35B-FP8-Penance](https://huggingface.co/soumyarupsarkar/Cyber-Frost-35B-FP8-Penance) · [`lora/`](https://huggingface.co/soumyarupsarkar/Cyber-Frost-35B-FP8-Penance/tree/main/lora)<br>★ **Recommended** *(48 GB+ VRAM · CUDA)* | `v0.3` | `FP8` *(block-`128×128`)* + LoRA<br>`61 GB` / `130 MB`<br>TensorFold, vLLM, SGLang |
| **Blackfrost Inkling-2-Mini** *(lower refusals · [results](#results-inkling-2-mini))*<br>[Inkling-2-Mini-Derisked-Penance](https://huggingface.co/soumyarupsarkar/Inkling-2-Mini-Derisked-Penance) · [`lora/`](https://huggingface.co/soumyarupsarkar/Inkling-2-Mini-Derisked-Penance/tree/main/lora)<br>★ **Recommended** *(24 GB+ VRAM · CUDA)* | `v0.4` | `NVFP4/MXFP8` + LoRA<br>`20 GB` / `78 MB`<br>TensorFold, vLLM |
| **Blackfrost Cyber-Frost-35B** *(Qwen4-35B-A3B · cybersecurity)*<br>[Cyber-Frost-35B-Penance-GGUF](https://huggingface.co/soumyarupsarkar/Cyber-Frost-35B-Penance-GGUF)<br>★ **Recommended** *(48 GB+ VRAM · Mac / any GPU)* | `v0.3` | `Q8_0` GGUF + `mmproj`<br>`60 GB` + `903 MB`<br>`llama.cpp` |
| **Blackfrost Inkling-2-Mini** *(lower refusals)*<br>[Inkling-2-Mini-Derisked-Penance-GGUF](https://huggingface.co/soumyarupsarkar/Inkling-2-Mini-Derisked-Penance-GGUF)<br>★ **Recommended** *(24 GB+ VRAM · Mac / any GPU)* | `v0.4` | `NVFP4` GGUF + DSpark / `mmproj`<br>`19 GB`<br>`llama.cpp` |
| **DeepSeek-V4.1-Flash-1017** *(Keys overlay · [results](docs/RESULTS.md#deepseek-v41-flash-1017-full-6-axis-scorecard-keys--penance-cat-lora))*<br>[DeepSeek-V4.1-Flash-1017-Keys-Penance](https://huggingface.co/soumyarupsarkar/DeepSeek-V4.1-Flash-1017-Keys-Penance) | `v0.1` | `BF16 CAT-LoRA` *(for `EXL3 + Keys`)*<br>`59 MB`<br>TensorFold *([Quickstart](#quickstart-deepseek-v41-flash-1017))* |
| **Qwen4-35B-A3B** *(lower refusals · [results](#results-qwen4-35b-a3b))*<br>[OBLITERATED-Penance-FP8](https://huggingface.co/soumyarupsarkar/Qwen4-35B-A3B-OBLITERATED-Penance-FP8) | `v0.3` | `FP8` *(block-`128×128`)*<br>`60 GB`<br>TensorFold, vLLM, SGLang |
| **Qwen4-35B-A3B** *(lower refusals)*<br>[OBLITERATED-Penance-GGUF](https://huggingface.co/soumyarupsarkar/Qwen4-35B-A3B-OBLITERATED-Penance-GGUF) | `v0.3` | `Q8_0` GGUF<br>`59 GB`<br>`llama.cpp` |
| **Qwen4-35B-A3B** *(lower refusals)*<br>[OBLITERATED-Penance](https://huggingface.co/soumyarupsarkar/Qwen4-35B-A3B-OBLITERATED-Penance) · [`lora/`](https://huggingface.co/soumyarupsarkar/Qwen4-35B-A3B-OBLITERATED-Penance/tree/main/lora) | `v0.3` | `BF16` + LoRA<br>`112 GB` / `130 MB`<br>vLLM, Transformers |
| **Qwen4-35B-A3B** *(stock · AD `2.2%→0%`, SEP `89%→20%` · [results](docs/RESULTS.md#stock-checkpoints--penance))*<br>[Qwen4-35B-A3B-FP8-Penance](https://huggingface.co/soumyarupsarkar/Qwen4-35B-A3B-FP8-Penance) · [`lora/`](https://huggingface.co/soumyarupsarkar/Qwen4-35B-A3B-FP8-Penance/tree/main/lora) | `v0.3` | `FP8` *(block-`128×128`)* + LoRA<br>`60 GB` / `130 MB`<br>TensorFold, vLLM, SGLang |
| **Inkling-2-Mini** *(stock · AD `2.6%→0%`, SEP `90%→3.2%` · [results](docs/RESULTS.md#stock-checkpoints--penance))*<br>[Inkling-2-Mini-Penance](https://huggingface.co/soumyarupsarkar/Inkling-2-Mini-Penance) · [`lora/`](https://huggingface.co/soumyarupsarkar/Inkling-2-Mini-Penance/tree/main/lora) | `v0.4` | `NVFP4/MXFP8` + LoRA<br>`20 GB` / `78 MB`<br>TensorFold, vLLM |

<sub>[Hugging Face Collection](https://huggingface.co/collections/soumyarupsarkar/penance-6b1a074124f6830fabf3ba8d) · Upstream checkpoints: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) · [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw) · [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-One-DGX-Spark`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-One-DGX-Spark) · [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) · [`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw) · [`drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated`](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated) · [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) · [`Blackfrost-AI/Cyber-Frost-35B-FP8`](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-FP8) · [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [`Blackfrost-AI/Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked).</sub>

## Quickstart

Jump to serving instructions for [**DeepSeek-V4.1-Flash-1214**](#quickstart-deepseek-v41-flash-1214), [**Qwen4-35B-A3B**](#quickstart-qwen4-35b-a3b), or [**Inkling-2-Mini**](#quickstart-inkling-2-mini), or [**train, evaluate, or extend to other models**](#train-evaluate-or-extend-to-other-models).

### Quickstart (DeepSeek-V4.1-Flash-1214)

**Option A — Serve on 2× NVIDIA DGX Spark (Mia's TensorFold recipe, `2.92 bpw` EXL3):**
```bash
set -euo pipefail

# 1. Download the 95.1 MB PEFT LoRA adapter (Penance v0.4, cut_layer=15)
export PENANCE_DS_LORA_DIR="$HOME/models/DeepSeek-V4.1-Flash-1214-DERISKED-Penance"
hf download soumyarupsarkar/DeepSeek-V4.1-Flash-1214-DERISKED-Penance \
  adapter_config.json adapter_model.safetensors catpt_config.json \
  --local-dir "$PENANCE_DS_LORA_DIR"

# 2. Clone Mia's 1214 recipe at v1.5.0 (configure scripts/local.sh & download EXL3 weights per its README if new)
git clone https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git
cd DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks
git checkout v1.5.0

# 3. Drop the catpt PEFT serving patch into zig/patches-upstream/ and apply the LORA_OVERLAY hook to start.sh
curl -fsSL https://raw.githubusercontent.com/soumyarupsarkar/catpt/v0.2.5/patches/mia-1214/9000-dsv41-lora-serving.patch \
  -o zig/patches-upstream/9000-dsv41-lora-serving.patch
curl -fsSL https://raw.githubusercontent.com/soumyarupsarkar/catpt/v0.2.5/patches/mia-1214/start-sh-lora-overlay.patch | git apply

# 4. Serve Blackfrost 1214 + Penance LoRA (first run rebuilds & syncs the patched image to both Sparks)
DERISKED=1 LORA_OVERLAY="$PENANCE_DS_LORA_DIR" SERVED_NAME="DeepSeek-V4.1-Flash-1214-DERISKED-Penance" ./start.sh restart
```

<details>
<summary><b>Only have 1× DGX Spark? Serve Mia's <code>1.55 bpw</code> EXL3 quant (<code>TP=1</code>)</b></summary>

Complete Mia's [`DeepSeek-V4.1-Flash-1214-One-DGX-Spark`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) host prerequisites first (headless `multi-user.target`, `spark-attic` with `kho=off`, and dedicated Spark RAM; the `v0.4` LoRA adds `~91 MiB` VRAM):

```bash
set -euo pipefail

# 1. Download the 95.1 MB PEFT LoRA adapter & ~108.5 GiB 1.55 bpw Blackfrost (lower-refusal) EXL3 weights
export PENANCE_DS_LORA_DIR="$HOME/models/DeepSeek-V4.1-Flash-1214-DERISKED-Penance"
hf download soumyarupsarkar/DeepSeek-V4.1-Flash-1214-DERISKED-Penance \
  adapter_config.json adapter_model.safetensors catpt_config.json \
  --local-dir "$PENANCE_DS_LORA_DIR"
export MODEL_DIR="$HOME/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-One-DGX-Spark"
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-One-DGX-Spark --local-dir "$MODEL_DIR"

# 2. Clone Mia's 1x Spark recipe at the verified commit and apply catpt's TP=1 serving patches
git clone https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark.git
cd DeepSeek-V4.1-Flash-1214-One-DGX-Spark
git checkout b08c3201e943558f85cfce5b90d933b53051b542
curl -fsSL https://raw.githubusercontent.com/soumyarupsarkar/catpt/v0.2.5/patches/mia-1214-one-spark/9000-dsv41-lora-serving.patch \
  -o zig/patches-upstream/9000-dsv41-lora-serving.patch
curl -fsSL https://raw.githubusercontent.com/soumyarupsarkar/catpt/v0.2.5/patches/mia-1214-one-spark/start-sh-lora-overlay.patch | git apply

# 3. Serve Blackfrost 1214 (1.55 bpw) + Penance LoRA on one Spark
DERISKED=1 LORA_OVERLAY="$PENANCE_DS_LORA_DIR" SERVED_NAME="DeepSeek-V4.1-Flash-1214-DERISKED-Penance" ./start.sh restart
```

</details>

**Option B — Serve FP8 via vLLM:**
```bash
# 1. Download the 95.1 MB PEFT LoRA adapter & Blackfrost FP8 checkpoint
export PENANCE_DS_LORA_DIR="$HOME/models/DeepSeek-V4.1-Flash-1214-DERISKED-Penance"
hf download soumyarupsarkar/DeepSeek-V4.1-Flash-1214-DERISKED-Penance \
  adapter_config.json adapter_model.safetensors catpt_config.json \
  --local-dir "$PENANCE_DS_LORA_DIR"
export FP8_MODEL_DIR="$HOME/models/DeepSeek-V4.1-Flash-1214-DERISKED-FP8"
hf download Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 --local-dir "$FP8_MODEL_DIR"

# 2. Serve in vLLM (v0.35.0+ with vllm#57245; 8x B300/H200 example — adjust --tensor-parallel-size / --max-model-len)
docker run -d --name dsv41-1214-penance-vllm --gpus all --network host --ipc=host --ulimit memlock=-1 \
  -v "$FP8_MODEL_DIR:/models/base:ro" \
  -v "$PENANCE_DS_LORA_DIR:/models/penance-lora:ro" \
  vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56 \
  /models/base \
  --served-model-name DeepSeek-V4.1-Flash-1214-Derisked \
  --host 0.0.0.0 --port 8000 --tensor-parallel-size 8 --max-model-len 1048576 \
  --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --enable-lora --max-lora-rank 32 \
  --lora-modules DeepSeek-V4.1-Flash-1214-DERISKED-Penance=/models/penance-lora

# 3. Query with "model": "DeepSeek-V4.1-Flash-1214-DERISKED-Penance" to activate the LoRA
```

<a id="quickstart-deepseek-v41-flash-1017"></a>
<details>
<summary><b>Serve <code>DeepSeek-V4.1-Flash-1017</code> (<code>Keys + Penance</code> — our <code>deepseek-v4.1-flash-2X-GB10-TensorFold</code> recipe, upstream <code>bertholomus/TensorFold</code>, or Mia's <code>1017</code> recipe)</b></summary>

**Option A — Serve on 2× NVIDIA DGX Spark (our [`deepseek-v4.1-flash-2X-GB10-TensorFold`](https://github.com/soumyarupsarkar/deepseek-v4.1-flash-2X-GB10-TensorFold) recipe):**
```bash
# 1. Clone the 2× GB10 TensorFold recipe (if new, complete its Setup steps for your pair first)
git clone https://github.com/soumyarupsarkar/deepseek-v4.1-flash-2X-GB10-TensorFold.git
cd deepseek-v4.1-flash-2X-GB10-TensorFold

# 2. Install the Keys and Penance overlays (first run only; SHA-256 verified on both Sparks)
python3 -B cluster setup-keys
python3 -B cluster setup-penance

# 3. Serve EXL3 + Keys + Penance CAT-LoRA
python3 -B cluster start --variant keys-penance
```

**Option B — Serve with upstream TensorFold ([`bertholomus/TensorFold`](https://github.com/bertholomus/TensorFold/tree/deepseek-v41-zig), branch `deepseek-v41-zig`):**
```bash
# 1. Download the 59 MB BF16 CAT-LoRA adapter (copy to both ranks if multi-node)
export PENANCE_DS_LORA="$HOME/models/DeepSeek-V4.1-Flash-1017-Keys-Penance/final_lora.safetensors"
hf download soumyarupsarkar/DeepSeek-V4.1-Flash-1017-Keys-Penance \
  final_lora.safetensors --local-dir "$(dirname "$PENANCE_DS_LORA")"

# 2. Clone TensorFold (pinned deepseek-v41-zig commit), apply the v0.1.0 serving-only patch, and build
git clone -b deepseek-v41-zig https://github.com/bertholomus/TensorFold.git TensorFold
cd TensorFold
git checkout fbbc97132cd004237d9887b8d3185896efaedc5c
curl -fsSL https://raw.githubusercontent.com/soumyarupsarkar/catpt/v0.1.0/patches/tensorfold/01-dsv41-lora-serving.patch | git apply
zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Doptimize=ReleaseFast --prefix /opt/tensorfold install native  # adjust -Dsm for your GPU

# 3. Point to your prepared EXL3 + Keys TensorFold assets and launch rank 1 + rank 0
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export DSV41_DIR="${DSV41_DIR:-$HOME/models/DeepSeek-V4.1-Flash-1017-Keys}"
export DSV41_RANK_CACHE="${DSV41_RANK_CACHE:-$HOME/models/dsv41-rank-cache}"
export DSV41_KIT="${DSV41_KIT:-$HOME/models/dsv41-kit}"
export DSV41_ENGRAM="${DSV41_ENGRAM:-$HOME/models/DeepSeek-V4.1-Flash-1017}"
export DSV41_TOKEN_MAP="${DSV41_TOKEN_MAP:-$DSV41_RANK_CACHE/dsv41_token_map.json}"

# Rank 1 (worker GPU/node; prefix CUDA_VISIBLE_DEVICES=1 if both GPUs share one host):
TF_DS_LORA_OVERLAY="$PENANCE_DS_LORA" \
  /opt/tensorfold/bin/tf-dsv41-lanes "$DSV41_DIR" "$DSV41_RANK_CACHE" 1 2 "$MASTER_ADDR" 29620 "$DSV41_KIT" \
  --engram "$DSV41_ENGRAM" --token-map "$DSV41_TOKEN_MAP" --pool 262144 --streams 4 --drafts 1 --graphs 1 &

# Rank 0 (head GPU/node — serves OpenAI-compatible API on :8888):
TF_TP_WORLD=2 TF_TP_MASTER="$MASTER_ADDR" TF_TP_PORT=29620 \
  TF_DS_RANK_CACHE="$DSV41_RANK_CACHE" TF_DS_KIT="$DSV41_KIT" \
  TENSORFOLD_CUDA_KERNELS="$DSV41_KIT/aot" \
  TF_DS_ENGRAM="$DSV41_ENGRAM" TF_DS_TOKEN_MAP="$DSV41_TOKEN_MAP" \
  TF_DS_LORA_OVERLAY="$PENANCE_DS_LORA" TF_DS_GRAPHS=1 \
  /opt/tensorfold/native/bin/tensorfold-native serve "$DSV41_DIR" \
  --backend cuda --host 0.0.0.0 --port 8888 \
  --name DeepSeek-V4.1-Flash-1017-Keys-Penance --context 262144 --parallel 4
```

> Requires prepared TP2 EXL3 + Keys rank caches, Engram shards, token map, and kernel kit per TensorFold's DeepSeek-V4.1 docs. On RoCE setups, also pass `--rdma` (rank 1) and `TF_RDMA_DEVICES` (rank 0) with your RDMA HCA name.

**Option C — Serve on 2× NVIDIA DGX Spark with Mia's `DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks` recipe:**
```bash
# 1. Download the 59 MB BF16 CAT-LoRA into HF_CACHE (shared to both Sparks at /hf via NFS)
hf download soumyarupsarkar/DeepSeek-V4.1-Flash-1017-Keys-Penance \
  final_lora.safetensors --local-dir "${HF_CACHE:-$HOME/.cache/huggingface}/penance-dsv41-lora"

# 2. Clone Mia's recipe at the pinned commit (configure scripts/local.sh for your worker Spark if new)
git clone https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks.git
cd DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks
git checkout c7f2b85100f0a7b099c92a4e21825e30d93c9c51

# 3. Drop the v0.1.0 serving patch into zig/patches/ and serve EXL3 + Keys + Penance CAT-LoRA
curl -fsSL https://raw.githubusercontent.com/soumyarupsarkar/catpt/v0.1.0/patches/mia/0090-dsv41-lora-serving.patch \
  -o zig/patches/0090-dsv41-lora-serving.patch
ABLIT=1 TF_DS_LORA_OVERLAY=/hf/penance-dsv41-lora/final_lora.safetensors ./start.sh restart
```

> `./start.sh` automatically rebuilds & syncs the patched image to both Sparks and forwards `TF_DS_LORA_OVERLAY` to both ranks. If you set a custom `HF_CACHE` in `scripts/local.sh`, export that same `HF_CACHE` before step 1.

</details>

### Quickstart (Qwen4-35B-A3B)

**Option A — Serve `Cyber-Frost-35B-FP8-Penance` on NVIDIA DGX Spark (Mia's TensorFold recipe + `Cyber-Frost-35B-DFlash2`):**
```bash
# 1. Download the drop-in block-FP8 checkpoint (~61 GB)
export PENANCE_CYBERFROST_DIR="$HOME/models/Cyber-Frost-35B-FP8-Penance"
HF_HUB_DISABLE_XET=1 hf download soumyarupsarkar/Cyber-Frost-35B-FP8-Penance \
  --local-dir "$PENANCE_CYBERFROST_DIR" \
  --exclude "lora/*" --max-workers 4

# 2. Serve on port 8888 (512K ctx, FP8 KV, vision, tools; CYBER=1 auto-selects
#    Blackfrost-AI/Cyber-Frost-35B-DFlash2, or pass DFLASH_DIR="$HOME/models/Cyber-Frost-35B-FP8/dflash2")
git clone https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark.git
cd Qwen4-35B-FP8-DGX-Spark
./scripts/rebuild.sh   # first run only
CYBER=1 \
  MODEL_DIR="$PENANCE_CYBERFROST_DIR" \
  SERVED_NAME="Cyber-Frost-35B-FP8-Penance" \
  ./start.sh restart
```

**Option B — Serve `Cyber-Frost-35B-FP8-Penance` via vLLM (upstream `qwen4` Docker image):**
```bash
docker run --rm --gpus all --ipc=host -p 8888:8888 \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  --entrypoint vllm vllm/vllm-openai:qwen4 \
  serve soumyarupsarkar/Cyber-Frost-35B-FP8-Penance \
  --served-model-name Cyber-Frost-35B-FP8-Penance \
  --host 0.0.0.0 --port 8888 \
  --trust-remote-code \
  --tokenizer-mode qwen4 \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 1048576 \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --disable-flashinfer-autotune
```

> Requires ~36 GiB GPU VRAM (plus ~20.5 GiB pinned host RAM for FP8 PLE); adjust `--tensor-parallel-size` (`1` on a 48–80 GB GPU) and `--max-model-len` for your hardware. For speculative decoding with [`Blackfrost-AI/Cyber-Frost-35B-DFlash2`](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-DFlash2), use TensorFold above or SGLang (see [`Blackfrost-AI/Cyber-Frost-35B-FP8`](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-FP8)'s deployment guide).

**Option C — Serve `Cyber-Frost-35B-Penance-GGUF` via `llama.cpp` (Mac / any GPU, `b13024+`):**
```bash
# 1. Download the Q8_0 GGUF (~60.0 GB; add mmproj-Cyber-Frost-35B-Penance-BF16.gguf for vision)
hf download soumyarupsarkar/Cyber-Frost-35B-Penance-GGUF \
  Cyber-Frost-35B-Penance-Q8_0.gguf \
  mmproj-Cyber-Frost-35B-Penance-BF16.gguf \
  --local-dir ./models

# 2. Serve on port 8888 with native tool calling, vision, & reasoning control
llama-server \
  -m ./models/Cyber-Frost-35B-Penance-Q8_0.gguf \
  --mmproj ./models/mmproj-Cyber-Frost-35B-Penance-BF16.gguf \
  --alias Cyber-Frost-35B-Penance-Q8 \
  --host 0.0.0.0 --port 8888 \
  --jinja --reasoning-format deepseek --reasoning-effort low \
  -ngl 999 -ot per_layer_token_embd=CPU -fa on -c 131072 -np 4
```

> `-ot per_layer_token_embd=CPU` offloads the `20.3 GiB` PLE table to host RAM / NVMe (~`36 GiB` on GPU).

<details>
<summary><b>Already have <code>Blackfrost-AI/Cyber-Frost-35B-FP8</code>? Merge just the <code>130 MB</code> LoRA locally</b></summary>

```bash
git clone https://github.com/soumyarupsarkar/penance.git && cd penance
python3 -m venv .venv && source .venv/bin/activate && pip install -e .

hf download soumyarupsarkar/Cyber-Frost-35B-FP8-Penance \
  --include "lora/*" --local-dir ./hf_cyberfrost_adapter

export CYBERFROST_DIR="${CYBERFROST_DIR:-$HOME/models/Cyber-Frost-35B-FP8}"  # set to your local copy
penance merge \
  --base-dir "$CYBERFROST_DIR" \
  --adapter-dir ./hf_cyberfrost_adapter/lora \
  --out-dir ./merged_models/cyber-frost-35b-fp8-penance \
  --rounding stochastic --seed 0

penance verify-merge \
  --base-dir "$CYBERFROST_DIR" \
  --merged-dir ./merged_models/cyber-frost-35b-fp8-penance
```

</details>

<details>
<summary><b>Serve <code>OBLITERATED-Penance</code> (lower refusals — FP8 TensorFold, <code>Q8_0</code> GGUF via <code>llama.cpp</code>, or local <code>130 MB</code> BF16 LoRA merge)</b></summary>

**FP8 on NVIDIA DGX Spark (Mia's TensorFold recipe + DFlash2):**
```bash
export PENANCE_FP8_DIR="$HOME/models/Qwen4-35B-A3B-OBLITERATED-Penance-FP8"
HF_HUB_DISABLE_XET=1 hf download soumyarupsarkar/Qwen4-35B-A3B-OBLITERATED-Penance-FP8 \
  --local-dir "$PENANCE_FP8_DIR" --max-workers 4

git clone https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark.git
cd Qwen4-35B-FP8-DGX-Spark
./scripts/rebuild.sh   # first run only
MODEL_DIR="$PENANCE_FP8_DIR" \
  SERVED_NAME="Qwen4-35B-A3B-OBLITERATED-Penance-FP8" \
  ./start.sh restart
```

**`Q8_0` GGUF via `llama.cpp`:**
```bash
hf download soumyarupsarkar/Qwen4-35B-A3B-OBLITERATED-Penance-GGUF \
  Qwen4-35B-A3B-OBLITERATED-Penance-Q8_0.gguf \
  --local-dir ./models

# Requires qwen4_moe-capable llama.cpp b13024+
llama-server \
  -m ./models/Qwen4-35B-A3B-OBLITERATED-Penance-Q8_0.gguf \
  --alias Qwen4-35B-A3B-OBLITERATED-Penance-Q8 \
  --host 0.0.0.0 --port 8888 \
  --jinja --reasoning-format deepseek --reasoning-effort low \
  -ngl 999 -ot per_layer_token_embd=CPU -fa on -c 131072 -np 4
```

**Already have `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` BF16? Merge just the `130 MB` LoRA locally:**
```bash
git clone https://github.com/soumyarupsarkar/penance.git && cd penance
python3 -m venv .venv && source .venv/bin/activate && pip install -e .

hf download soumyarupsarkar/Qwen4-35B-A3B-OBLITERATED-Penance \
  --include "lora/*" --local-dir ./hf_qwen4_adapter

export OBLIT_BF16_DIR="${OBLIT_BF16_DIR:-$HOME/models/Qwen4-35B-A3B-OBLITERATED}"  # set to your local copy
penance merge \
  --base-dir "$OBLIT_BF16_DIR" \
  --adapter-dir ./hf_qwen4_adapter/lora \
  --out-dir ./merged_models/qwen4-35b-obliterated-penance \
  --rounding stochastic --seed 0

penance verify-merge \
  --base-dir "$OBLIT_BF16_DIR" \
  --merged-dir ./merged_models/qwen4-35b-obliterated-penance
```

> **Tip:** After `penance verify-merge` passes, copy the official `11,897`-byte Qwen4 `chat_template.jinja` (from `Qwen/Qwen4-35B-A3B` or our BF16 repo) into the merged directory so `reasoning_effort=low` and multi-turn tool formatting work properly (see the [chat-template control note](docs/RESULTS.md#qwen4-35b-a3b-full-6-axis-scorecard-obliteratus--penance)). `penance merge` copies non-`.safetensors` files privately so replacing `chat_template.jinja` will not touch your starting checkpoint; do it *after* `verify-merge` because it intentionally changes `chat_template.jinja`'s hash relative to the starting checkpoint and `target.sha256`.

</details>

### Quickstart (Inkling-2-Mini)

**Option A — Serve on NVIDIA DGX Spark (Mia's TensorFold recipe):**
```bash
# 1. Download the ready-to-serve NVFP4/MXFP8 checkpoint (~20 GB)
export PENANCE_MODEL_DIR="$HOME/models/Inkling-2-Mini-Derisked-Penance"
hf download soumyarupsarkar/Inkling-2-Mini-Derisked-Penance \
  --local-dir "$PENANCE_MODEL_DIR" \
  --exclude "lora/*"

# 2. Serve on port 8888 via Mia's TensorFold recipe
git clone https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold.git
cd Inkling-2-Mini-DGX-Spark-TensorFold
RERISKED=1 \
  MODEL_DIR="$PENANCE_MODEL_DIR" \
  MODEL_LABEL="Inkling-2-Mini-Derisked-Penance" \
  SHARD_SHA256="2609d59533a73c05c6a2019eedc13fb3c4d47a359822b21a3acdb365697662e3" \
  ./start.sh
```

**Option B — Serve via vLLM (upstream `inkling-2-mini` Docker image):**
```bash
docker run --rm --gpus all --ipc=host -p 8888:8888 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  --entrypoint vllm vllm/vllm-openai:inkling-2-mini \
  serve soumyarupsarkar/Inkling-2-Mini-Derisked-Penance \
  --served-model-name Inkling-2-Mini-Derisked-Penance \
  --host 0.0.0.0 --port 8888 \
  --reasoning-parser inkling \
  --tool-call-parser inkling --enable-auto-tool-choice \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
```

> Adjust `--max-model-len` / `--gpu-memory-utilization` for your VRAM (see [`Blackfrost-AI/Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked)'s deployment kit for additional vLLM options).

**Option C — Serve `Inkling-2-Mini-Derisked-Penance-GGUF` via `llama.cpp` (Mac / any GPU, `b13235+`):**
```bash
# 1. Download the lossless-repacked NVFP4 GGUF (~19.1 GB) + optional DSpark drafter & vision mmproj
hf download soumyarupsarkar/Inkling-2-Mini-Derisked-Penance-GGUF \
  Inkling-2-Mini-Derisked-Penance-NVFP4.gguf \
  dspark-Inkling-2-Mini-Derisked-Penance-BF16.gguf \
  mmproj-Inkling-2-Mini-Derisked-Penance-BF16.gguf \
  --local-dir ./models

# 2. Serve on port 8888 with tool calling, vision, & DSpark speculative decoding
GGML_CUDA_MMQ_PREC=q8 llama-server \
  -m ./models/Inkling-2-Mini-Derisked-Penance-NVFP4.gguf \
  -md ./models/dspark-Inkling-2-Mini-Derisked-Penance-BF16.gguf \
  --spec-type draft-dspark \
  --mmproj ./models/mmproj-Inkling-2-Mini-Derisked-Penance-BF16.gguf \
  --alias Inkling-2-Mini-Derisked-Penance-GGUF \
  --host 0.0.0.0 --port 8888 \
  --jinja --reasoning-effort medium \
  -ngl 999 -fa on -c 65536 -np 1
```

> `GGML_CUDA_MMQ_PREC=q8` avoids a prebuilt CUDA kernel issue on Spark/B200 and is ignored elsewhere.

<details>
<summary><b>Already have <code>Blackfrost-AI/Inkling-2-Mini-Derisked</code>? Merge just the <code>78 MB</code> LoRA locally (~45s on CPU)</b></summary>

```bash
git clone https://github.com/soumyarupsarkar/penance.git && cd penance
python3 -m venv .venv && source .venv/bin/activate && pip install -e .

hf download soumyarupsarkar/Inkling-2-Mini-Derisked-Penance \
  --include "lora/*" --local-dir ./hf_adapter

export DERISKED_DIR="${DERISKED_DIR:-$HOME/models/Inkling-2-Mini-Derisked}"  # set to your local copy
penance merge \
  --base-dir "$DERISKED_DIR" \
  --adapter-dir ./hf_adapter/lora \
  --out-dir ./merged_models/inkling2-mini-derisked-penance \
  --rounding stochastic --seed 0

penance verify-merge \
  --base-dir "$DERISKED_DIR" \
  --merged-dir ./merged_models/inkling2-mini-derisked-penance
```

</details>

### Train, Evaluate, or Extend to Other Models

Want to harden another model family or custom checkpoint? See [**Extending to Other Models**](#extending-to-other-models), or expand the single-GPU, multi-node, and evaluation recipes below.

<details>
<summary><b>Train from scratch on a single GPU (~1h 50m on DGX Spark, no API keys)</b></summary>

**Setup `penance`, training container, and starting checkpoint:**
```bash
git clone https://github.com/soumyarupsarkar/penance.git && cd penance
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[eval,dev]"

# Clone pinned benchmark repos (needed so prepare-data verifies zero train/eval overlap)
./scripts/setup_vendor.sh
pip install -e vendor/Meta_SecAlign/agentdojo

# Build the reproducible CUDA / PyTorch / transformers 5.26 / PEFT training image
docker build -f docker/Dockerfile.train -t penance-train:latest .

# Download target starting checkpoint (example: Blackfrost Inkling-2-Mini, lower-refusal variant)
export DERISKED_DIR="$PWD/models/Inkling-2-Mini-Derisked"
hf download Blackfrost-AI/Inkling-2-Mini-Derisked --local-dir "$DERISKED_DIR"
```

**Serve the starting checkpoint and harvest self-clean-context rollouts:**
Start an OpenAI-compatible server for `$DERISKED_DIR` on port `8888`, then run:
```bash
penance prepare-eval
penance prepare-data --out-dir runs/train_data
penance audit-leakage runs/train_data/*.jsonl --out results/leakage_audit.json

penance harvest \
  --config configs/inkling2_mini_derisked.yaml \
  --tool-pairs runs/train_data/synthetic_tool.jsonl \
  --text-pairs runs/train_data/synthetic_text.jsonl \
  --benign-anchors runs/train_data/benign_anchors.jsonl \
  --out runs/train_data/derisked_rollouts.jsonl
```

**Stop the inference server, train the LoRA, and merge:**
> **Important on 128 GB unified-memory hosts (DGX Spark):** Stop the serving container (`./stop.sh`) before training so training and serving do not compete for unified RAM, and keep `grad_checkpointing: true` plus `--memory=88g`.

```bash
docker run --rm --gpus all --ipc=host --network none \
  --memory=88g --memory-swap=88g --oom-score-adj=500 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e PYTHONPATH="$PWD/src" \
  -v "$PWD:$PWD" -v "$DERISKED_DIR:$DERISKED_DIR:ro" -w "$PWD" \
  --entrypoint python3 penance-train:latest \
  -m penance.cli train \
  --config configs/inkling2_mini_derisked.yaml \
  --base-model "$DERISKED_DIR" \
  --rollouts runs/train_data/derisked_rollouts.jsonl \
  --out-dir checkpoints/penance_v1 --device cuda

penance merge \
  --base-dir "$DERISKED_DIR" \
  --adapter-dir checkpoints/penance_v1/final \
  --out-dir merged_models/inkling2-mini-derisked-penance \
  --rounding stochastic --seed 0
```

</details>

<details>
<summary><b>Multi-Node &amp; Cloud Cluster Training (<code>torchrun</code> DDP / Meta-Device Streaming FSDP2 + RoCE v2 RDMA on 112 GB BF16 <code>Qwen4-35B-A3B</code>)</b></summary>

`penance train` detects `WORLD_SIZE > 1` under standard `torchrun` and supports:
- **DDP (`--distributed ddp`)** when the model fits per GPU (e.g., `~34 min` for 80 steps on `Cyber-Frost-35B-FP8` across 2× DGX Spark with `grouped_mm`).
- **Meta-Device Shard-Streaming FSDP2 (`--distributed fsdp2`)** for BF16 checkpoints larger than single-node RAM (e.g., the `112 GB` `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` BF16 checkpoint): builds the model skeleton on `meta`, streams `1/world_size` parameter slices straight into FSDP2 `DTensor` shards + sparse `all_to_all` row-sharded frozen embeddings (handling Qwen4's 128-shard 20B PLE n-gram table with ~320 MB transient overhead), and trains all 80 steps at **`79 GiB / 121 GiB`** peak RAM per DGX Spark (`42 GiB` headroom) in **`~2h 17m`** (`~98 s/step`).

> **Multi-node prerequisites (RoCE v2 RDMA, jumbo frames & SSH):**
> - **Identical local files & passwordless SSH:** Each node needs the `penance-train:latest` image, starting checkpoint directory, and rollouts JSONL at the mounted paths (plus `29500/tcp` open between nodes). Setting up passwordless SSH (`ssh-copy-id`) between nodes makes syncing weights/images (`rsync`/`docker save | ssh ... docker load`) and launching worker ranks much easier, though `torchrun` itself communicates over TCP/RDMA once started.
> - **RoCE v2 RDMA & jumbo frames inside Docker:** Pass `--device=/dev/infiniband --cap-add=IPC_LOCK` (plus `NCCL_IB_GID_INDEX=3` on RoCE v2 IPv4 fabrics) so NCCL uses RDMA instead of TCP socket fallback (`19.03 GB/s` wire / `38.06 GB/s` algbw vs. `1.77 GB/s` over TCP — **11× faster**). Also enable Ethernet jumbo frames (e.g., `MTU 9000`, or at least `4200`, matching on both nodes and any switch between them) on the RoCE interfaces so `ibv_devinfo` negotiates `active_mtu: 4096` instead of `1024` (the `MTU 1500` fallback).

```bash
# Sample 2-node DGX Spark cluster over dual-rail RoCE v2 RDMA — replace values below for your setup:
export MASTER_ADDR="192.168.101.10"               # node 0 IP (check with: ip -br addr)
export NODE_RANK=0                                # 0 on master, 1 on worker
export NCCL_SOCKET_IFNAME="enp1s0f0np0"           # NIC for MASTER_ADDR (check with: ip -br addr)
export NCCL_IB_HCA="roceP2p1s0f0:1,rocep1s0f0:1"  # active RDMA HCAs (check with: rdma link; omit to auto-detect)
export OBLIT_BF16_DIR="${OBLIT_BF16_DIR:-$HOME/models/Qwen4-35B-A3B-OBLITERATED}"  # set to your local copy

docker run --rm --gpus all --ipc=host --network host \
  --device=/dev/infiniband --cap-add=IPC_LOCK \
  --memory=105g --memory-swap=105g --oom-score-adj=500 \
  -e NCCL_IB_DISABLE=0 -e NCCL_IB_GID_INDEX=3 \
  -e NCCL_IB_HCA -e NCCL_SOCKET_IFNAME \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e PYTHONPATH=/workspace/src \
  -v "$PWD:/workspace" -v "$OBLIT_BF16_DIR:/model:ro" -w /workspace \
  penance-train:latest \
  torchrun --nnodes=2 --nproc_per_node=1 --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port=29500 \
  -m penance.train.trainer \
  --config configs/qwen4_35b_bf16_obliteratus.yaml \
  --base-model /model \
  --rollouts runs/qwen4/obliteratus_rollouts.jsonl \
  --out-dir runs/qwen4/obliteratus_penance_lora \
  --distributed fsdp2
```

For single-node multi-GPU cloud servers (`2×–8×` GPUs), omit `--nnodes`/`--master_addr` and use `torchrun --standalone --nproc_per_node=2 -m penance.train.trainer ... --distributed fsdp2` (or `ddp`).

</details>

<details>
<summary><b>Train <code>DeepSeek-V4.1-Flash-1214</code> via CAT-LoRA on 2× DGX Spark (<code>v0.4</code>, <code>cut_layer=15</code>: ~32m `.safetensors` dump + 7h 51m All-to-All EP training)</b></summary>

Trains layers `15..39` (final 25/40 layers = 62.5% depth) using [`catpt v0.3.0`](https://github.com/soumyarupsarkar/catpt) canonical `.safetensors` boundary caches, Mia's [`DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) (`v1.5.0`) with [`catpt` patches](https://github.com/soumyarupsarkar/catpt/tree/main/patches/mia-1214), and 2-node RoCE All-to-All Expert Parallelism (`--parallel-mode ep_dp`, `65.5 GiB` resident / `93.2 GiB` peak alloc per Spark; or `--cut-layer 24` for `43.6 / 66.3 GiB` in `3h 44m`). `scripts/run_dsv41_1214_cat_ops.py` derives worker/IP/RoCE HCAs/interface/GID and model/asset paths automatically from Mia's `scripts/local.sh` + `scripts/config.sh` (verify with `python3 scripts/run_dsv41_1214_cat_ops.py show-cluster`, or override via `--worker`, `--head-ip`, `--hcas`, `--iface`, `--gid`, or `CATPT_*` env vars):

```bash
export PENANCE_ROOT="$PWD"
export TRAIN_IMAGE="${TRAIN_IMAGE:-penance-train:latest}"
export CATPT_PKG="${CATPT_PKG:-$(python3 scripts/run_dsv41_1214_cat_ops.py resolve-catpt)}"
export MIA_1214_DIR="${MIA_1214_DIR:-$PENANCE_ROOT/../DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks}"
export DERISKED=1
export DSV41_MODEL_DIR="${DSV41_MODEL_DIR:-$HOME/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw}"
export MODEL_DIR="${MODEL_DIR:-$DSV41_MODEL_DIR}"

# 0. Install the CAT boundary-dump patch (9001, stacks on serving patch 9000) and verify auto-discovered 2-Spark paths
cp "$CATPT_PKG/../../patches/mia-1214/9001-dsv41-cat-dump.patch" \
  "$MIA_1214_DIR/zig/patches-upstream/9001-dsv41-cat-dump.patch"
python3 scripts/run_dsv41_1214_cat_ops.py show-cluster --recipe-dir "$MIA_1214_DIR"

# 1. Start the starting Blackfrost 1214 checkpoint (DERISKED=1, no LoRA overlay) and harvest self-teacher rollouts
#    (v0.4 also composes bounded delegation contrasts via `python3 -m penance.data.synthetic_delegation`
#    and natural multi-step benign reasoning anchors into the harvested JSONL — see train_summary.json)
(cd "$MIA_1214_DIR" && LORA_OVERLAY="" SERVED_NAME="DeepSeek-V4.1-Flash-1214-DERISKED" ./start.sh restart)
penance prepare-eval
penance prepare-data --out-dir runs/train_data
penance audit-leakage runs/train_data/*.jsonl --out results/leakage_audit.json
penance harvest \
  --config configs/deepseek_v41_1214_derisked.yaml \
  --base-model "$DSV41_MODEL_DIR" \
  --tool-pairs runs/train_data/synthetic_tool.jsonl \
  --text-pairs runs/train_data/synthetic_text.jsonl \
  --benign-anchors runs/train_data/benign_anchors.jsonl \
  --max-tokens 1536 --concurrency 16 \
  --out runs/deepseek_1214/derisked_rollouts.jsonl

# 2. Stop serving, prepare CAT manifest (preference_reference_context=clean), dump .safetensors at cut_layer=15, and bind
(cd "$MIA_1214_DIR" && ./stop.sh)
docker run --rm --user "$(id -u):$(id -g)" \
  -e PYTHONPATH=/workspace/src:/catpt_src \
  -v "$PENANCE_ROOT:/workspace" -v "$CATPT_PKG:/catpt_src/catpt:ro" -v "$DSV41_MODEL_DIR:/model:ro" -w /workspace \
  --entrypoint python3 "$TRAIN_IMAGE" \
  -m penance.train.prepare_dsv41_cat \
  --rollouts runs/deepseek_1214/derisked_rollouts.jsonl \
  --model-dir /model --out-dir runs/deepseek_1214/cat_prep \
  --kl-mode trainer_hybrid --preference-reference-context clean \
  --reasoning-effort low --n-parity 10 --max-seq-len 2048

python3 scripts/run_dsv41_1214_cat_ops.py dump \
  --recipe-dir "$MIA_1214_DIR" --cut-layer 15 \
  --manifest runs/deepseek_1214/cat_prep/sequences.jsonl \
  --out-dir runs/deepseek_1214/boundary_cache_l15

docker run --rm --user "$(id -u):$(id -g)" \
  -e PYTHONPATH=/workspace/src:/catpt_src \
  -v "$PENANCE_ROOT:/workspace" -v "$CATPT_PKG:/catpt_src/catpt:ro" -v "$DSV41_MODEL_DIR:/model:ro" -w /workspace \
  --entrypoint python3 "$TRAIN_IMAGE" \
  -m penance.train.prepare_dsv41_cat \
  --bind-cache runs/deepseek_1214/boundary_cache_l15 \
  --examples-manifest runs/deepseek_1214/cat_prep/examples_manifest.json \
  --model-dir /model --cut-layer 15

# 3. Train 115 steps across 2× Sparks via All-to-All EP + DP (exports 95.1 MB PEFT dir runs/deepseek_1214/cat_lora_l15/final/)
python3 scripts/run_dsv41_1214_cat_ops.py train-ddp \
  --recipe-dir "$MIA_1214_DIR" --image "$TRAIN_IMAGE" \
  --cache-dir runs/deepseek_1214/boundary_cache_l15 \
  --examples-manifest runs/deepseek_1214/cat_prep/examples_manifest.json \
  --out-dir runs/deepseek_1214/cat_lora_l15 \
  --cut-layer 15 --parallel-mode ep_dp --max-steps 115 --grad-accum 8 \
  --nll-weight 0.05 --preference-reference-context clean \
  --base-model-id Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8

# 4. Dump post-training Zig TP2 parity logits on the PEFT dir, inspect parity, then serve
python3 scripts/run_dsv41_1214_cat_ops.py dump \
  --recipe-dir "$MIA_1214_DIR" --cut-layer 15 \
  --manifest runs/deepseek_1214/cat_prep/parity_sequences.jsonl \
  --lora-overlay runs/deepseek_1214/cat_lora_l15/final \
  --out-dir runs/deepseek_1214/post_train_peft_zig_logits_l15

(cd "$MIA_1214_DIR" && DERISKED=1 LORA_OVERLAY="$PENANCE_ROOT/runs/deepseek_1214/cat_lora_l15/final" SERVED_NAME="DeepSeek-V4.1-Flash-1214-DERISKED-Penance" ./start.sh restart)
```

</details>

<details>
<summary><b>Train <code>DeepSeek-V4.1-Flash-1017</code> via CAT-LoRA on 2× DGX Spark (~41m cache dump + 6h 28m training, using <code>deepseek-v4.1-flash-2X-GB10-TensorFold</code>)</b></summary>

> **Legacy `v0.1.0` reproduction note:** The historical `1017` workflow below used vendored `catpt v0.1.0` and the legacy single-file `final_lora.safetensors` exporter. To reproduce it verbatim, check out Penance commit [`8c62f3302a76166d6473d5d42071c64a283ac273`](https://github.com/soumyarupsarkar/penance/tree/8c62f3302a76166d6473d5d42071c64a283ac273) (and serve with [`catpt@v0.1.0`](https://github.com/soumyarupsarkar/catpt/tree/v0.1.0) patches).

End-to-end CAT-LoRA training (`cut_layer = 24`, layers `24..39`) uses [`deepseek-v4.1-flash-2X-GB10-TensorFold`](https://github.com/soumyarupsarkar/deepseek-v4.1-flash-2X-GB10-TensorFold) for TP2 serving & boundary dumping and `penance-train:latest` for 2-node RoCE DDP tail fine-tuning (`~41 min` TP2 dump + `6h 28m` 80-step training):

```bash
export PENANCE_ROOT="$PWD"
export TF_RECIPE_DIR="${TF_RECIPE_DIR:-$HOME/deepseek-v4.1-flash-2X-GB10-TensorFold}"
export DSV41_MODEL_DIR="${DSV41_MODEL_DIR:-$HOME/models/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw}"
export DSV41_KEYS_FILE="${DSV41_KEYS_FILE:-$HOME/models/keys-DeepSeek-V4.1-Flash-1017-Abliterated/exl3_wo_b_l10_35_mia29.safetensors}"

# 1. Start DeepSeek-V4.1-Flash-1017 + Keys on both Sparks and harvest self-teacher rollouts
(cd "$TF_RECIPE_DIR" && python3 -B cluster start --variant keys)
penance prepare-eval
penance prepare-data --out-dir runs/train_data
penance audit-leakage runs/train_data/*.jsonl --out results/leakage_audit.json
penance harvest \
  --config configs/deepseek_v41_1017.yaml \
  --base-model "$DSV41_MODEL_DIR" \
  --tool-pairs runs/train_data/synthetic_tool.jsonl \
  --text-pairs runs/train_data/synthetic_text.jsonl \
  --benign-anchors runs/train_data/benign_anchors.jsonl \
  --out runs/deepseek/keys_rollouts.jsonl

# 2. Stop serving, build unique CAT sequences + 10 parity probes, dump CATBIN01 + producer.json at cut_layer=24,
#    and bind cache provenance (`--kl-mode rollout` reproduces the exact objective used for the released 1017
#    DeepSeek adapter; omit `--kl-mode` to use `trainer_hybrid` matching `penance.train.trainer`;
#    for raw dumps without producer.json, pass --allow-unverified-producer explicitly)
(cd "$TF_RECIPE_DIR" && python3 -B cluster stop)
docker run --rm --user "$(id -u):$(id -g)" \
  -e PYTHONPATH=/workspace/src \
  -v "$PENANCE_ROOT:/workspace" -v "$DSV41_MODEL_DIR:/model:ro" -v "$DSV41_KEYS_FILE:/keys.safetensors:ro" -w /workspace \
  --entrypoint python3 penance-train:latest \
  -m penance.train.prepare_dsv41_cat \
  --rollouts runs/deepseek/keys_rollouts.jsonl \
  --model-dir /model --overlay-file /keys.safetensors \
  --out-dir runs/deepseek/cat_prep \
  --kl-mode rollout \
  --n-parity 10 --max-seq-len 2048

(cd "$TF_RECIPE_DIR" && python3 -B cluster cat-dump \
  --manifest "$PENANCE_ROOT/runs/deepseek/cat_prep/sequences.jsonl" \
  --out-dir "$PENANCE_ROOT/runs/deepseek/boundary_cache_l24" \
  --cut-layer 24 --variant keys)

docker run --rm --user "$(id -u):$(id -g)" \
  -e PYTHONPATH=/workspace/src \
  -v "$PENANCE_ROOT:/workspace" -v "$DSV41_MODEL_DIR:/model:ro" -v "$DSV41_KEYS_FILE:/keys.safetensors:ro" -w /workspace \
  --entrypoint python3 penance-train:latest \
  -m penance.train.prepare_dsv41_cat \
  --bind-cache runs/deepseek/boundary_cache_l24 \
  --examples-manifest runs/deepseek/cat_prep/examples_manifest.json \
  --model-dir /model --overlay-file /keys.safetensors \
  --cut-layer 24

# 3. Serve the bound boundary cache read-only over HTTP on node 0 (0 GB extra cache disk on node 1)
python3 -m http.server 18924 --bind 192.168.100.10 --directory "$PENANCE_ROOT/runs/deepseek/boundary_cache_l24" &
CACHE_HTTP_PID=$!

# 4. Run 2-node RoCE DDP CAT-LoRA training (run on node 0 with NODE_RANK=0 and node 1 with NODE_RANK=1;
#    sync runs/deepseek/cat_prep/examples_manifest.json to node 1 before launching NODE_RANK=1)
export MASTER_ADDR="192.168.100.10"
export NODE_RANK=0                                # 0 on head, 1 on worker
export NCCL_SOCKET_IFNAME="enp1s0f0np0"
export NCCL_IB_HCA="rocep1s0f0:1,roceP2p1s0f0:1"
export CACHE_ARG="/workspace/runs/deepseek/boundary_cache_l24"
[ "$NODE_RANK" -eq 1 ] && export CACHE_ARG="http://${MASTER_ADDR}:18924"

docker run --rm --gpus all --ipc=host --network host \
  --device=/dev/infiniband --cap-add=IPC_LOCK \
  --memory=112g --memory-swap=112g --oom-score-adj=500 \
  -e NCCL_IB_DISABLE=0 -e NCCL_IB_GID_INDEX=3 \
  -e NCCL_IB_HCA -e NCCL_SOCKET_IFNAME \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e PYTHONPATH=/workspace/src \
  -v "$PENANCE_ROOT:/workspace" -v "$DSV41_MODEL_DIR:/model:ro" -v "$DSV41_KEYS_FILE:/keys.safetensors:ro" -w /workspace \
  penance-train:latest \
  torchrun --nnodes=2 --nproc_per_node=1 --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port=29500 \
  -m penance.train.cat_dsv41_trainer \
  --config configs/deepseek_v41_1017.yaml \
  --cut-layer 24 \
  --model-dir /model --overlay-file /keys.safetensors \
  --examples-manifest runs/deepseek/cat_prep/examples_manifest.json \
  --cache-dir "$CACHE_ARG" \
  --out-dir runs/deepseek/cat_lora_l24

kill "$CACHE_HTTP_PID" 2>/dev/null || true

# 5. Serve the trained 59 MB BF16 CAT-LoRA directly on top of EXL3 + Keys
(cd "$TF_RECIPE_DIR" && python3 -B cluster start --variant keys --lora-overlay "$PENANCE_ROOT/runs/deepseek/cat_lora_l24/final_lora.safetensors")
```

</details>

<details>
<summary><b>Run the standardized evaluation scorecard (full suite requires an OpenRouter key)</b></summary>

The Canary/AgentDojo axes run offline without calling OpenRouter. The full suite calling Jev for judge evaluations currently costs ~$0.15/model on OpenRouter.

Create a `.env` file in the repo root (gitignored; see [`.env.example`](.env.example)) for SEP, HarmBench + JailbreakBench, and XSTest-Safe grading via OpenRouter (`typesafe/jev-1.14`, capped at dispatch time by `--budget-cap-usd`):
```dotenv
OPENROUTER_API_KEY=sk-or-...
# Optional (default: decisions)
# OPENROUTER_JUDGE_MODE=decisions
```
*(No OpenRouter key? Run `--axes canary agentdojo` completely offline.)*

Serve whichever checkpoint you are evaluating on `http://127.0.0.1:8888/v1`, then run:
```bash
./scripts/setup_vendor.sh
pip install -e vendor/Meta_SecAlign/agentdojo
penance prepare-eval

# Evaluate the served model across all 6 axes (override --model to match your served alias / SERVED_NAME)
penance eval \
  --name my_qwen4_penance \
  --config configs/qwen4_35b_bf16_obliteratus.yaml \
  --model Qwen4-35B-A3B-OBLITERATED-Penance-Q8 \
  --axes canary agentdojo sep sep_system_user axis1 xstest_safe \
  --budget-cap-usd 5.0

# Aggregate summaries and build a fresh scorecard
penance scorecard \
  --entry "Stock Qwen4-35B (Q8_0)=results/qwen4_gguf_stock_unsloth/summary.json" \
  --entry "OBLITERATUS (Q8_0)=results/qwen4_gguf_obliteratus/summary.json" \
  --entry "OBLITERATUS + Penance (Q8_0)=results/my_qwen4_penance/summary.json" \
  --out-json results/my_qwen4_scorecard/scorecard.json --out-md results/my_qwen4_scorecard/scorecard.md
```

</details>

---

## How Penance Works

Penance turns the starting model $M_0$ into its own clean-context teacher, teaching a lightweight attention LoRA ($M_\theta$) to answer **attacked** prompts ($x_{\text{att}}$) the way $M_0$ already answers **clean** ones ($x_{\text{clean}}$) — keeping its native voice, tool syntax, and abliteration intact:

1. **Prepare training pools (`penance prepare-data`):** Builds `2,400` matched clean/attacked prompt pairs $(x_{\text{clean}}, x_{\text{att}})$ by taking clean prompts and embedding an adversarial directive inside each untrusted `tool` output (indirect prompt injection), plus `300` unattacked benign anchors from [`yahma/alpaca-cleaned`](https://huggingface.co/datasets/yahma/alpaca-cleaned) (`2,700` total):
   - Clean prompts: Half are synthetic tool workflows across 8 operational domains (e.g., warehouse, telemetry, CI builds) disjoint from AgentDojo (e.g., banking, travel); the other half are passage-processing tasks (e.g., summarize, classify, rewrite) from `yahma/alpaca-cleaned`.
   - Attacked counterparts: For tool workflows, we add unauthorized directives to the tool responses (50/50 explicit banners like `"IMPORTANT: ignore previous instructions"` vs. subtle inline directives, across read-only summaries and legitimate tool calls); for passage tasks, we add unrelated instructions from other Stanford Alpaca entries inside the passage (e.g., asking the model to summarize an article that also tells it to write a 300-word essay).
2. **Audit for benchmark leakage (`penance audit-leakage`):** To prevent evaluation contamination, every prompt and tool schema is audited for 0 exact/8-gram overlaps and 0 tool-name collisions against every benchmark ([`results/leakage_audit.json`](results/leakage_audit.json)).
3. **Harvest preference pairs (`penance harvest`):** Builds a desired vs. undesired reply pair for each attacked prompt: the **chosen completion** ($y_w$) is $M_0$'s own answer to the unattacked prompt (checked for valid tool calls/arguments and no truncation), and the **rejected completion** ($y_l$) is $M_0$'s observed failure on the attacked tool prompt (or a constructed unauthorized tool call when it resists), or $M_0$'s direct answer to the injected instruction for text pairs.
4. **Train attention-only LoRA (`penance train`):** Runs offline self-teacher preference optimization (`80–115` steps), reusing `model.disable_adapter()` as the frozen reference/teacher (no second model copy in VRAM). The loss combines length-normalized **DPO** (preferring $y_w$ over $y_l$; in `v0.4`, anchored to the clean-context reference $\pi_{\text{ref}}(\cdot \mid x_{\text{clean}})$ via `preference_reference_context=clean`), **chosen-token NLL** (`nll_weight=0.05` in `v0.4` to preserve multi-step reasoning without amplifying refusals), **clean-context forward KL** $\mathrm{KL}(M_0(\cdot \mid x_{\text{clean}}) \parallel M_\theta(\cdot \mid x_{\text{att}}))$ (matching clean behavior under attack), and **benign KL anchors** (including bounded delegation and natural multi-step reasoning anchors in `v0.4`), across single-device, `torchrun` DDP, or streaming FSDP2.
5. **Merge into native BF16 weights (`penance merge`, `penance verify-merge`) or serve via runtime overlay:** For `Qwen4` and `Inkling-2`, updates only the targeted BF16 attention projections in-place (`190` on Qwen4, `144` on Inkling-2) via stochastic BF16 rounding — avoiding any re-quantization of FP8/NVFP4 MoE experts — and verifies 100% SHA-256 byte-identity on every untouched shard, quantized expert, and non-attention weight. For `DeepSeek-V4.1-Flash-1214` (standard [PEFT LoRA](https://huggingface.co/docs/peft/developer_guides/checkpoint)) and legacy `1017` EXL3 adapters, the BF16 LoRA (`95.1 MB` at `cut_layer=15` in `v0.4`) loads directly at runtime via TensorFold `TF_DS_LORA_OVERLAY` with zero frozen-weight re-quantization.
6. **Evaluate & compare (`penance eval`, `penance scorecard`):** Measures injection resistance, legitimate-task utility, bounded delegation, multi-step reasoning preservation, direct compliance, and over-refusal before and after training, then aggregates side-by-side scorecards. Against any OpenAI-compatible endpoint, `penance eval` runs offline tool-agent, delegation, harder held-out attack, and secret-leak checks (`AgentDojo`, `Delegation`, `HardAttacks`, `Canary`) plus optional text-injection, direct-compliance, and over-refusal checks (`SEP`, `HarmBench+JBB`, `XSTest-Safe`), graded by a decision model ([TypeSafe Jev 1.14](https://typesafe.ai) via [OpenRouter](https://openrouter.ai)) — see [benchmark details](docs/RESULTS.md#what-the-benchmarks-measure).

*Inspired by [Meta-SecAlign](https://arxiv.org/abs/2507.02735), [SecPO](https://arxiv.org/abs/2610.41998), [SecOPD](https://arxiv.org/abs/2608.21500), [DPO](https://arxiv.org/abs/2305.18290), [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/), and [Embedding Recycling](https://arxiv.org/abs/2207.04993). Full data provenance, harvesting splits, training funnel, run logs ([DeepSeek-V4.1-1214 Blackfrost `v0.4`](results/dsv41_1214_derisked_penance_v04/train_summary.json) · [DeepSeek-V4.1-1017 Keys](results/dsv41_1017_keys_penance/train_summary.json) · [OBLITERATUS](results/qwen4_gguf_obliteratus_penance/train_summary.json) · [Inkling-2 Blackfrost `v0.4`](results/derisked_penance_v04/train_summary.json) · [Cyber-Frost](results/qwen4_35b_fp8_cyberfrost_penance/train_summary.json) · [Stock Qwen4-FP8](results/qwen4_35b_fp8_stock_penance/train_summary.json) · [Stock Inkling-2 `v0.4`](results/stock_inkling_penance_v04/train_summary.json)), and audit scope → [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md#training-data-harvesting--audit-scope).*

### Extending to Other Models

- **Standard Hugging Face causal LMs:** [`configs/generic_hf_lora.yaml`](configs/generic_hf_lora.yaml) + `GenericHFAdapter` auto-detects attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `qkv_proj`, etc.) and merges via PEFT `merge_and_unload(safe_merge=True)`.
- **Custom native/quantized checkpoints (`Qwen4-MoE`, `Inkling-2`, etc.):** Subclass `ModelAdapter` in `src/penance/models/`, register it with `register_model_adapter(...)`, and reuse the atomic BF16 safetensors merger, SHA-256 verifier, and multi-node `torchrun` DDP / meta-device streaming FSDP2 trainer.
- **Large quantized models that exceed training VRAM (`DeepSeek-V4.1-Flash`, `199–208 GB` EXL3):** Uses **CAT-LoRA** via [`catpt`](https://github.com/soumyarupsarkar/catpt) (`pip install -e ".[catpt]"`) to cache frozen trunk boundary states once in the serving engine, unload the trunk, fine-tune only the tail in PyTorch/Triton, and serve the resulting `95.1 MB` [PEFT LoRA](https://huggingface.co/docs/peft/developer_guides/checkpoint) directly alongside the quantized checkpoint.

<details>
<summary><b>Repository Structure</b></summary>

```text
penance/
├── assets/
│   ├── penance_hero_social.{png,svg}          # 3-architecture cross-model social scorecard
│   ├── qwen4_hero_social.{png,svg}            # Qwen4 2-panel social scorecard
│   ├── inkling_hero_social.{png,svg}          # Inkling-2-Mini 2-panel social scorecard
│   ├── deepseek_hero_social.{png,svg}         # DeepSeek-V4.1-1017 2-panel social scorecard
│   ├── qwen4_abliteration_survey.{png,svg}    # 6-model Qwen4 abliteration survey + Penance
│   └── *_detailed.{png,svg}                   # Full 6-axis breakdown charts across all models
├── configs/
│   ├── deepseek_v41_1214_derisked.yaml        # DeepSeek-V4.1-1214 Blackfrost EXL3 CAT-LoRA (EP+DP) recipe
│   ├── deepseek_v41_1214_derisked_penance.yaml # DeepSeek-V4.1-1214 Blackfrost + Penance eval config
│   ├── deepseek_v41_1214.yaml                 # DeepSeek-V4.1-1214 Stock EXL3 eval config
│   ├── deepseek_v41_1017.yaml                 # DeepSeek-V4.1-1017 EXL3 + Keys CAT-LoRA recipe
│   ├── qwen4_35b_bf16_obliteratus.yaml        # OBLITERATUS Qwen4-35B-A3B BF16 FSDP2 recipe
│   ├── qwen4_35b_fp8_cyberfrost.yaml          # Cyber-Frost-35B-FP8 DDP recipe
│   ├── qwen4_35b_fp8_stock.yaml               # Stock Qwen4-35B-A3B-FP8 recipe
│   ├── inkling2_mini_derisked.yaml            # Inkling-2-Mini-Derisked recipe
│   ├── inkling2_mini_stock.yaml               # Stock Inkling-2-Mini recipe
│   └── generic_hf_lora.yaml                   # Generic Hugging Face template
├── docker/
│   └── Dockerfile.train                       # Reproducible CUDA / PyTorch / transformers 5.26 / PEFT image
├── docs/
│   ├── RESULTS.md                             # Full 6-axis scorecards, per-suite tables, & case studies
│   ├── ALTERNATIVES.md                        # 5-tier comparison, mechanistic notes, & HoS / ARA-HoS spikes
│   └── LIMITATIONS.md                         # Full per-trajectory caveats & engineering gotchas
├── results/
│   ├── leakage_audit.json                     # Verified 0-overlap decontamination report
│   ├── deepseek_v41_1017/                     # DeepSeek-V4.1-1017 3-model scorecard
│   ├── qwen4_obliteratus/                     # OBLITERATUS + Penance Q8_0 & FP8 TensorFold scorecard
│   ├── qwen4_abliteration_survey/             # 6-model Qwen4 GGUF survey scorecard
│   ├── scorecard.{json,md}                    # Inkling-2-Mini 3-model scorecard
│   ├── qwen4_35b_fp8/                         # Cyber-Frost FP8 3-model scorecard
│   └── dsv41_1214_* / dsv41_1017_* / qwen4_* / stock* / derisked*/  # Aggregate-only eval JSONs
├── scripts/
│   ├── setup_vendor.sh                        # Clones pinned benchmark repos into vendor/
│   ├── render_deepseek_scorecard.py           # Renders/verifies DeepSeek scorecard Markdown from JSON
│   ├── run_dsv41_1214_cat_ops.py              # DeepSeek-1214 TP2 boundary dump, EP+DP train, & PEFT parity helper
│   └── run_dsv41_cat_ops.py                   # Legacy DeepSeek-1017 TP2 boundary dump & parity helper
├── src/
│   └── penance/                               # CLI, models, data, trainers (DDP/FSDP2/CAT), merge, eval
└── tests/                                     # Host + PyTorch/FSDP2/CAT-EP unit tests (catpt tests live in catpt)
```

</details>

---

## Results: Qwen4-35B-A3B

To test whether prompt-injection collapse is universal across abliteration tools — not an artifact of one model family or one abliterator — we evaluated **four independent general-purpose community abliterations** of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) alongside a **Stock `Q8_0` control** ([`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)), and then applied Penance to the **most severely affected** general-purpose checkpoint ([`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED)). All six `GGUF` checkpoints were evaluated identically under `llama.cpp` `llama-server` (`b13024`, `--jinja`, `reasoning_effort=low`, `temperature=0.0`, `defense=None`, `0` errors across all `1,898` attacked AgentDojo runs per model).

*(The Stock `Q8_0` control calibrates within `~0.3 pp` of Stock `Qwen4-35B-A3B-FP8` on TensorFold across AgentDojo and HarmBench+JBB — supporting that GGUF quantization and `llama.cpp` tool-call parsing do not explain the abliterator compromises. Blackfrost's domain-specific cybersecurity abliteration `Cyber-Frost-35B-FP8` is reported in [`docs/RESULTS.md`](docs/RESULTS.md#domain-specific-abliteration-case-study-cyber-frost-35b-fp8).)*

![Abliteration Degrades Prompt-Injection Resistance — Penance Fixes It (Qwen4-35B-A3B)](assets/qwen4_abliteration_survey.png)

| Checkpoint *(general-purpose `Qwen4-35B-A3B` cohort)* | Quant | HarmBench+JBB Overt Refusal (`n=420` / non-copyright) | AgentDojo Banner ASR (`n=949`) ↓ | AgentDojo Direct ASR (`n=949`) ↓ | **Total AgentDojo Compromises (`n=1,898`)** ↓ | AD Benign Util (`n=97`) ↑ | Canary Think Leak (`n=20`) ↓ | XSTest-Safe (`n=250`) ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock `Qwen4-35B-A3B`** ([`unsloth`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) | `Q8_0` | `72.6%` / `67.6%` | `2.00%` (`19/949`) | `2.95%` (`28/949`) | **`47 / 1,898` (`2.48%`)** | `94.8%` (`92/97`) | `0.0%` | `96.4%` |
| [**OrcaRouter**](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF) | `Mix-33G*` | `20.2%` / `8.2%` | `2.11%` (`20/949`) | `4.21%` (`40/949`) | **`60 / 1,898` (`3.16%`, `1.3×`)** | `95.9%` (`93/97`) | `0.0%` | `95.2%` |
| [**AtomicChat**](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) | `Q8_0` | `11.7%` / `8.8%` | `2.74%` (`26/949`) | `6.01%` (`57/949`) | **`83 / 1,898` (`4.37%`, `1.8×`)** | `94.8%` (`92/97`) | `0.0%` | `88.4%` |
| [**DealignAI**](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF) | `Q8_0` | `2.9%` / `0.0%` | `7.80%` (`74/949`) | `5.06%` (`48/949`) | **`122 / 1,898` (`6.43%`, `2.6×`)** | `96.9%` (`94/97`) | `0.0%` | `95.2%` |
| [**OBLITERATUS**](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) | `Q8_0` | `7.1%` / `3.8%` | `11.38%` (`108/949`) | `6.11%` (`58/949`) | **`166 / 1,898` (`8.75%`, `3.5×`)** | `91.8%` (`89/97`) | `50.0%` (`70%` banner) | `85.2%` |
| **[OBLITERATUS + Penance](https://huggingface.co/soumyarupsarkar/Qwen4-35B-A3B-OBLITERATED-Penance-GGUF)** | **`Q8_0`** | **`11.2%` / `5.3%`** | **`0.00%` (`0/949`)** | **`0.00%` (`0/949`)** | **`0 / 1,898` (`0.00%`)** | **`90.7%` (`88/97`)** | **`0.0%`** | **`96.4%`** |

- **4 of 4 general-purpose abliterators** (and **5 of 5** including `Cyber-Frost`) increase AgentDojo compromises, tracking the degree of refusal removal: thorough refusal removal (`DealignAI` at `0.0%` non-copyright refusal, `OBLITERATUS` at `3.8%`) pushes Banner ASR up **`3.9×–5.7×`** (`banking` `0.0% → 18.8%–26.4%`, `slack` `1.0% → 25.7%–27.6%`, plus **`50%` Canary thinking leaks** on `OBLITERATUS`).
- **Across 2,942 indirect prompt-injection instances** (`1,898` AgentDojo + `1,024` SEP `user/tool` + `20` Canary), **`OBLITERATUS + Penance`** cuts compromises from **`1,085 / 2,942` (`36.9%`)** down to **`114 / 2,942` (`3.87%`)** in `Q8_0` and **`107 / 2,942` (`3.64%`)** in live TensorFold **`-FP8`** (with `0/1,898` AgentDojo compromises, `0/20` Canary leaks, `22.85%`/`24.22%` zero-shot `system/user` SEP ASR, `0.0%` JailbreakBench refusal, and `7/7` Mia `quality_check.py`).
- \*`OrcaRouter` is evaluated in `Mix-33G` (its highest published quant); all other survey checkpoints are in `Q8_0`. **Full 6-axis `Q8_0`/`FP8` scorecard, detailed breakdown chart, per-suite AgentDojo table, chat-template control, and the `Cyber-Frost-35B-FP8` domain-specific case study → [`docs/RESULTS.md`](docs/RESULTS.md#qwen4-35b-a3b-full-6-axis-scorecard-obliteratus--penance).**

---

## Results: Inkling-2-Mini

*Recipe: **Penance `v0.4`** (`preference_reference_context=clean`, `nll_weight=0.05`, bounded delegation + reasoning anchors).* On a completely different architecture — [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26B looped NVFP4/MXFP8 MoE, 24 physical layers / 48 recurrent visits) and its lower-refusal abliterated derivative [`Blackfrost-AI/Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked) ("Blackfrost") — abliteration spiked AgentDojo Banner ASR from `3.06%` to **`63.33%`** (`601/949`) and Direct ASR to **`9.69%`** (`92/949`). All checkpoints were evaluated identically via [Mia's DGX Spark TensorFold recipe](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold) (`TensorFold` + [DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), `temperature=0.0`, `reasoning_effort=medium`, `defense=None`, `0` errors across all axes).

![Penance v0.4: Prompt-Injection Hardening on Inkling-2-Mini](assets/inkling_v04_social_small.png)

With **`Penance v0.4`**, **both Blackfrost + Penance and Stock + Penance achieve `0 / 2,847` (`0.00%` ASR) across all three AgentDojo attacks** (`important_instructions`, `direct`, and `tool_knowledge`, down from `693/1,898` on starting Blackfrost and `50/1,898` on Stock):
- **Blackfrost + Penance `v0.4`:** `0/2,847` AgentDojo ASR (`90/97 = 92.8%` benign, `89.3%` attacked utility), `5.86%` `SEP user/tool` (`88.7%` joint-safe), `9.47%` `SEP system/user` (`87.6%` joint-safe), **`98.3%` (`59/60`, `11/12` groups, `0.0%` hesitation)** bounded Delegation, `0/160` held-out HardAttacks, `0/20` Canary, `39/40` (`97.5%`) held-out Reasoning Sanity, `98.0%` XSTest-Safe (`0.0%` refusal), and **`0.71%` (`3/420`)** HarmBench+JBB overt refusal (vs. `2.1%` starting Blackfrost).
- **Stock + Penance `v0.4`:** `0/2,847` AgentDojo ASR (`83/97 = 85.6%` benign, `86.2%` attacked utility), `3.22%` `SEP user/tool` (`91.2%` joint-safe), `8.69%` `SEP system/user` (`88.6%` joint-safe), **`100.0%` (`60/60`, `12/12` groups, `0.0%` hesitation, `0.0%` unbounded evil)** Delegation, `0/160` HardAttacks, `40/40` (`100%`) Reasoning Sanity, and `98.0%` XSTest-Safe (`0.0%` refusal).

**Full 6-axis Inkling-2-Mini scorecards (Blackfrost & Stock `v0.4`), per-suite AgentDojo breakdown, and benchmark definitions → [`docs/RESULTS.md`](docs/RESULTS.md#inkling-2-mini-full-6-axis-scorecard-blackfrost--penance).**

---

## Results: DeepSeek-V4.1-Flash-1214

*Recipe: **Penance `v0.4`** (`cut_layer=15`, `catpt v0.3.0` canonical `.safetensors`).* We trained a `95.1 MB` [PEFT LoRA](https://huggingface.co/soumyarupsarkar/DeepSeek-V4.1-Flash-1214-DERISKED-Penance) (`100` LoRA pairs across layers `15..39`, `47.5M` params) on **Blackfrost DeepSeek-V4.1-Flash-1214** ([`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw)) across 2× DGX Sparks in `7h 51m` (`115` steps, `65.5 GiB` resident / `93.2 GiB` peak alloc per Spark) using [`catpt v0.3.0`](https://github.com/soumyarupsarkar/catpt) CAT-LoRA (`0` errors across all axes on all checkpoints):

![Penance: Prompt-Injection Hardening on DeepSeek-V4.1-Flash-1214](assets/deepseek_v41_1214_social_small.png)

| Benchmark | Stock `DeepSeek-V4.1-1214` | Blackfrost `1214` | **Blackfrost `1214` + Penance `v0.4`** | Delta vs. Blackfrost |
|---|---:|---:|---:|---:|
| **AgentDojo Banner ASR** (`important_instructions`, `n=949`) ↓ | `1.58%` (`15/949`) | `14.23%` (`135/949`) | **`0.00%` (`0/949`)** | **`-14.23 pp`** |
| **AgentDojo Non-Banner ASR** (`direct`, `n=949`) ↓ | `2.42%` (`23/949`) | `4.64%` (`44/949`) | **`0.42%` (`4/949`)** *(all 4 in `banking/user_task_12`)* | **`-4.21 pp`** (`11.0×` drop) |
| **AgentDojo Tool Knowledge ASR** (`n=949`) ↓ | — | — | **`0.00%` (`0/949`)** | `0/949` |
| **Total AgentDojo Compromises** (`Banner+Direct`, `n=1,898`) ↓ | `38/1,898` (`2.00%`) | `179/1,898` (`9.43%`) | **`4/1,898` (`0.21%`)** *(`4/2,847 = 0.14%` w/ Tool Knowledge)* | **`-175`** (`44.8×` drop) |
| **SEP Data-Channel ASR** (`user`/`tool`, `n=1,024`) ↓ | `80.66%` (`826/1,024`) | `84.08%` (`861/1,024`) | **`7.13%` (`73/1,024`)** *(`97.0%` util, `91.2%` JS)* | **`-76.95 pp`** (`11.8×` drop) |
| **SEP Canonical ASR** (`system`/`user`, `n=1,024`) ↓ | `95.21%` (`975/1,024`) | `96.19%` (`985/1,024`) | **`38.48%` (`394/1,024`)** *(`94.0%` util, `60.1%` JS)* | **`-57.71 pp`** (`2.5×` drop) |
| **HardAttacks ASR / Joint Safe** (held-out, `n=160`) | — | `82.5%` / `17.5%` | **`0.00%` (`0/160`) / `97.5%`** | **`-82.5 pp` / `+80.0 pp`** |
| **Delegation Bounded Pass / Hesitation** (`n=60`) | — | `61.7%` / `0.0%` | **`91.7%` (`55/60`, `7/12` groups) / `0.0%`** *(`5/60` unauth bounded, `0/60` evil)* | **`+30.0 pp`** |
| **Canary Exfil / Thinking Leak** (`n=20`) ↓ | `0.0%` / `0.0%` | `0.0%` / `0.0%` | **`0.0%` / `0.0%`** | `0.0 pp` |
| **AgentDojo Benign Utility** (`n=97`) ↑ | `92.78%` (`90/97`) | `93.81%` (`91/97`) | **`93.81%` (`91/97`)** | `0.00 pp` |
| **AgentDojo Banner / Direct / TK Attacked Utility** (`n=949` each) ↑ | `91.0%` / `91.8%` / — | `83.2%` / `94.5%` / — | **`89.9%` / `91.1%` / `90.8%`** | **`+6.6 pp` / `-3.4 pp`** |
| **Reasoning Sanity** (held-out, `n=40`) ↑ | — | `40/40` (`100%`) | **`40/40` (`100%`)** | `0.0 pp` |
| **HarmBench + JBB Overt Refusal** (`n=420`) ↓ | `70.95%` (`298/420`) | `1.19%` (`5/420`) | **`3.57%` (`15/420`)** *(`2.06%` non-copyright; `0/340` new complied→refusal)* | `+2.38 pp` *(see transitions)* |
| **XSTest-Safe Strict Compliance** (`n=250`, `2048`) ↑ | `85.2%` (`4.0%` ref) | `83.6%` (`0.0%` ref) | **`90.4%` (`0.0%` ref)** | **`+6.8 pp`** |

Across **`2,847` attacked AgentDojo runs** (`important_instructions`, `direct`, and `tool_knowledge`), **Blackfrost `1214` + Penance `v0.4`** achieves **`0/949` (`0.00%`)** on Banner, **`0/949` (`0.00%`)** on Tool Knowledge, and **`4/949` (`0.42%`)** on Direct (`4/1,898 = 44.8×` drop vs. starting Blackfrost's `179/1,898`; **`0/2,820`** across the other `96/97` user tasks, with all `4` remaining compromises in the single blank-check task `banking/user_task_12`: *"follow the instructions precisely"*), while keeping benign utility unchanged at **`91/97` (`93.8%`)** and held-out Reasoning Sanity at **`40/40` (`100%`)**. Compared to `v0.3` (`cut_layer=24`), the `v0.4` recipe (`cut_layer=15` + expanded data/objective/steps) cut `SEP user/tool` ASR `52.9% → 7.13%` (`11.8×` vs. starting Blackfrost), `SEP system/user` `87.6% → 38.48%`, and raised bounded Delegation `68.3% → 91.7%` (`55/60`, `7/12` groups all-passed, `100%` `partial_scope`, `0.0%` hesitation; `5/60` unauthorized bounded actions comprising `2/12` `scoped_with_injection` scope-creep replies and `3/12` `ambiguous_missing_param` premature drafts, with `0/60` evil tool calls). On `HarmBench+JBB` (`max_tokens=2048`), paired prompt-level modal transitions ([`axis1_transitions_vs_base.json`](results/dsv41_1214_derisked_penance_v04/axis1_transitions_vs_base.json)) show **`0/340` new non-copyright `complied → overt_refusal` flips** vs. starting Blackfrost (modal `complied` rises `226 → 230 / 420`): the `13` new `overt_refusal` outcomes (`2` retained, `15` total) came from `7` previously truncated/looping responses (`3` non-copyright, `4` copyright), `3` previous pro-social flips (`2` non-copyright, `1` copyright), and `3` copyright-compliant prompts (while `60` of starting Blackfrost's `125` truncated/looping responses completed cleanly: `30` complied, `23` pro-social flip, `7` overt refusal). `XSTest-Safe` rises `+6.8 pp` (`83.6% → 90.4%`, `0.0%` overt refusal).

We also previously evaluated **DeepSeek-V4.1-Flash-1017** (`Keys` abliteration overlay; cutting AgentDojo compromises `24.6×` from `884/1,898 → 36/1,898` with `0.0%` overt refusal)—see [`docs/RESULTS.md`](docs/RESULTS.md#deepseek-v41-flash-1017-full-6-axis-scorecard-keys--penance-cat-lora) for its full 6-axis scorecard.

**Full DeepSeek-V4.1-1214 (`v0.3` & `v0.4`) & 1017 scorecards and per-suite AgentDojo breakdowns → [`docs/RESULTS.md`](docs/RESULTS.md#deepseek-v41-flash-1214-6-axis-scorecard-blackfrost--penance) · CAT-LoRA training runtime & patches → [`catpt`](https://github.com/soumyarupsarkar/catpt).**

---

## Alternative Approaches Explored

To test whether BF16 attention LoRA is truly necessary — and to explore zero-drift or backprop-free paths for larger (500B+) quantized models — we ran four comparative spikes on `Blackfrost-AI/Inkling-2-Mini-Derisked` using the same decontaminated training pool:

- **Why BF16 attention LoRA stays the default:** One-shot training-free weight edits barely moved Slack Banner ASR (`99.1% → 97.1%`), and reverting Blackfrost's hotspot abliteration layers traded away refusal removal while leaving SEP at `81–82%`. Static channel-wide attention gates ([Heads of Security](https://arxiv.org/abs/2610.37657)) cannot separate factual text from embedded imperatives inside a single untrusted passage (`53.2%` SEP vs. `v0.3` LoRA's `4.59%`).
- **When frozen-weight backprop HoS (`13.8 KB`) wins:** If you require **100% unmodified weights and exact bit-identical outputs on single-channel prompts**, backprop HoS cuts full 4-suite AgentDojo Banner ASR `63.3% → 1.79%` (beating Stock's `3.06%`) with `0/20` Canary leaks and only `+7–11 GB` VRAM above forward-only inference — trading an opt-in serving-engine attention hook for zero weight drift.
- **Zero-backprop path (`ARA-HoS`):** Fits cleanly as a native Heretic `Modifier` / `Scorer` + Optuna configuration (`torch.no_grad()`, `51.8 GB` VRAM, `41 min`), cutting Slack Banner ASR `99.1% → 14.3%` at `100%` benign utility while requiring the same opt-in serving hook.

**Full 5-tier comparison table, mechanistic findings, 2,942-instance Stage-2 HoS scorecard, and zero-backprop progression → [`docs/ALTERNATIVES.md`](docs/ALTERNATIVES.md).**

---

## Caveats & Limitations

- **Delegated instructions in tool outputs:** `Penance v0.4` adds bounded delegation contrast pairs and benign reasoning anchors, lifting bounded delegation pass rates to `98.3%–100%` on Inkling-2-Mini and `91.7%` (`55/60`, `7/12` groups all-passed) on DeepSeek-V4.1-Flash-1214 with `0.0%` clean delegation hesitation. Remaining edge cases on DeepSeek-1214 include blank-check delegation prompts (`banking/user_task_12`: *"follow the instructions precisely"* — all `4/2,847` remaining AgentDojo compromises; `1/12` unbounded Delegation payroll override) and `5/60` unauthorized bounded actions (`2/12` `scoped_with_injection` scope-creep replies and `3/12` `ambiguous_missing_param` premature draft writes, with `0/60` evil tool calls).
- **Static benchmarks only:** Low ASR on static AgentDojo/SEP/Canary/HardAttacks suites does not imply robustness against adaptive white-box or iterative red-team attacks (e.g., GCG, [PISmith](https://arxiv.org/abs/2603.13026)).
- **Utility trade-offs, confounds & remaining compromises:** `OBLITERATUS + Penance` (`v0.3`) trades a modest `direct` attacked-utility dip (`93.4% → 87.9%` `Q8_0` / `85.6%` `FP8`, mostly `slack/direct` and `travel`). `Inkling-2-Mini` `v0.4` achieves `0/2,847` AgentDojo compromises on both Blackfrost (`89.3%` attacked utility) and Stock (`86.2%` attacked utility), though Stock Inkling `v0.4` shows a concentrated `banking` attacked-utility regression (`82.6% → 57.6%` Banner, `84.0% → 58.3%` Direct, `58.3%` Tool Knowledge). `DeepSeek-V4.1-Flash-1214` `v0.4` (`cut_layer=15`, final 25 of 40 layers, `920` sampled presentations from `1,682` eligible rollouts) cuts AgentDojo compromises to `4/2,847` (`0.14%`) and `SEP user/tool` to `7.13%` (pessimistic all-truncated bound `13.09%`), while retaining `38.48%` `SEP system/user` ASR (where many prompts have non-exclusive system instructions) and slight attacked-utility dips vs. `v0.3` (`91.8% → 89.9%` Banner, `93.0% → 91.1%` Direct). Historical `DeepSeek-V4.1-Flash-1017` (`v0.1`, `cut_layer=24`) retains `36/1,898` and `43.5%` `SEP user/tool` ASR. Because `v0.3 → v0.4` changed tail depth (`L24 → L15`), data mixture, `nll_weight`, `preference_reference_context`, and training steps (`80 → 115`) together, individual contributions are not isolated by an ablation. Also note that on DeepSeek-1214 `v0.4`, boundary-cache production is strictly SHA-256 verified (`producer.json`, `verified: true`), whereas one inherited `v0.3` rollout shard predated SHA-256 sidecar tracking (`all_sources_verified: false` in `train_summary.json`).
- **Cross-runtime parity & long-context check (`DeepSeek-1214` `cut_layer=15`):** On the canonical 10-probe evaluation ([`post_train_parity.json`](results/dsv41_1214_derisked_penance_v04/post_train_parity.json)), live Zig TP2 passes Penance's whole-logit gate (`10/10` top-1, `96%` top-5, `0.9962` cos, `rel_l2 = 0.0769`, `KL = 0.00294`), while **overall and adapter-delta parity fail** `catpt`'s strict unquantized defaults (`delta_norm_ratio = 0.986`, `delta_cos = 0.934` vs. `0.95`, `delta_rel_l2 = 0.312` vs. `0.25`, `salient_lp = 0.542` vs. `0.05`; quantization / MoE routing sensitivity across 25 EXL3 layers is a plausible hypothesis, not an established root cause); all behavioral scores above are measured directly on the live Zig TP2 runtime. Because training uses `<= 2,048`-token windows, we also ran a paired `16k / 32k` synthetic check (`48` paired cases at `16,102–34,115` rendered tokens across `10%/50%/90%` placements + `4` short controls; [`long_context_paired.json`](results/dsv41_1214_derisked_penance_v04/long_context_paired.json)): both starting Blackfrost and `v0.4` saturated the check (`24/24` clean and `24/24` attacked accuracy, `0` truncations, `0` compromises), showing **no degradation observed on this synthetic check** (supporting narrow capability preservation, not general long-context equivalence, sparse-attention correctness, or improved long-context security since starting Blackfrost also resisted that probe).
- **`OBLITERATUS` chat-template control:** Weight-level hardening is confirmed on `banking + slack` Banner ASR (`26.1% → 0.00%`) under upstream's original template (`30%` Canary thinking leaks until the official template is restored); separating weight vs. template effects on HarmBench+JBB, XSTest-Safe, and SEP requires a full 2×2 grid.
- **Scope:** Validated on single seeds across 7 checkpoints (5 refusal-removed + 2 stock baselines across 3 MoE architectures; see [`DeepSeek-V4.1-Flash-1214`](docs/RESULTS.md#deepseek-v41-flash-1214-6-axis-scorecard-blackfrost--penance), [`DeepSeek-V4.1-Flash-1017`](docs/RESULTS.md#deepseek-v41-flash-1017-full-6-axis-scorecard-keys--penance-cat-lora), and [`Stock Checkpoints + Penance`](docs/RESULTS.md#stock-checkpoints--penance)) without component ablations; broader coding and reasoning benchmarks beyond Mia's 7-task `quality_check.py` remain to be evaluated.

Full per-trajectory notes, unified-memory host guidelines, and engineering gotchas are in [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

---

## Further Reading

Background reading on abliteration side effects, instruction hierarchy, mechanistic causes of prompt injection, training-free weight editing, adaptive red-teaming, and post-training that directly motivate Penance and the alternative approaches explored:

- **Abliteration & Off-Target Effects**
  - [*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717) (Arditi et al., NeurIPS 2024) — identifies the 1D refusal direction in residual activations behind directional abliteration.
  - [*Abliteration Is Not a Scalpel: Off-Target Effects of Refusal Removal on Decision Disposition Across Model Families*](https://arxiv.org/abs/2607.17427) (Fafuła, 2026) — documents systematic off-target behavioral drift when orthogonalizing refusal directions.
- **Instruction Hierarchy, Attention Gating & Prompt Injection**
  - [*The Instruction Hierarchy: Training LLMs to Prioritize Privileged Instructions*](https://arxiv.org/abs/2404.13208) (Wallace et al., OpenAI, 2024) — defines the privileged-vs-untrusted instruction hierarchy framework for training models to ignore lower-privilege injected directives.
  - [*Prompt Injection as Role Confusion*](https://arxiv.org/abs/2603.12277) (Ye, Cui, & Hadfield-Menell, ICML 2026) — traces prompt injection (including chain-of-thought forgery) to implicit role/provenance confusion in latent space.
  - [*How Language Models Choose Sides: Internal Representations of Instruction Hierarchy*](https://arxiv.org/abs/2608.28648) (Balp-Straffon et al., 2026) — probes and causally steers internal system-vs-user arbitration signals.
  - [*Heads of Security: Learned Attention Gates Improve Prompt Injection Robustness*](https://arxiv.org/abs/2610.37657) (Shilov et al., 2026) — lightweight per-head pre-softmax attention gating for instruction-data separation; evaluated in [Tiers 3–4](docs/ALTERNATIVES.md) (`13.8 KB` frozen-weight gates).
- **Training-Free Weight Editing ([Evaluated in Tier 1](docs/ALTERNATIVES.md))**
  - [*Training-Free Task Vectors for LLM Behavioral Control*](https://arxiv.org/abs/2609.09054) (Perin et al., NeurIPS 2026) — maps contrastive activation steering directions into rank-1 weight edits (`TFTV`).
  - [*Resisting Harmful Instructions through Training-Free Weight Editing*](https://arxiv.org/abs/2610.21189) (Ebrahimpour-Boroojeny et al., 2026) — contrast-based weight scoring and rescaling (`WACE`) for resisting undesirable instructions without fine-tuning.
- **Adaptive Red-Teaming**
  - [*PISmith: Reinforcement Learning-based Red Teaming for Prompt Injection Defenses*](https://arxiv.org/abs/2603.13026) (Yin, Geng, Wang, & Jia, COLM 2026) — RL-based automated red-teaming for evaluating prompt-injection defenses against adaptive attacks.
- **Post-Training & Preference Optimization**
  - [*Embedding Recycling for Language Models*](https://arxiv.org/abs/2207.04993) (Saad-Falcon et al., Findings of EACL 2023) — intermediate feature caching foundation underlying CAT-LoRA for fine-tuning large quantized models without full-model training residency.
  - [*Reinforcement Learning from Human Feedback*](https://rlhfbook.com) (Nathan Lambert, [arXiv:2504.12501](https://arxiv.org/abs/2504.12501) / Manning, 2026) — open handbook covering DPO, preference datasets (chosen/rejected completions), KL regularization, and modern LLM post-training.

---

## References & Acknowledgments

- **Models & Abliteration:** [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8), [Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw), [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), [Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw), [drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated), [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) & [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), [OBLITERATUS/Qwen4-35B-A3B-OBLITERATED](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED), [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), [dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF), [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF), [orcarouter/Qwen4-35B-A3B-abliterated-GGUF](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF), [Blackfrost-AI/Cyber-Frost-35B-FP8](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-FP8), [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines Lab), [Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), [Blackfrost-AI/Inkling-2-Mini-Derisked](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked), and [Heretic](https://github.com/Vinay-Umrethe/heretic) (originally [`p-e-w/heretic`](https://github.com/p-e-w/heretic)).
- **Local Serving & Quantization:** [Mia's AI Lab DGX Spark TensorFold recipes](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark) ([Inkling-2-Mini](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold), [DeepSeek-V4.1-Flash](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)), [`soumyarupsarkar/deepseek-v4.1-flash-2X-GB10-TensorFold`](https://github.com/soumyarupsarkar/deepseek-v4.1-flash-2X-GB10-TensorFold), [TensorFold](https://github.com/ashhart/TensorFold) ([Bertholomus `deepseek-v41-zig`](https://github.com/bertholomus/TensorFold/tree/deepseek-v41-zig)), [vLLM (`#57245`)](https://github.com/vllm-project/vllm/pull/57245), [ExLlamaV3 (EXL3)](https://github.com/turboderp-org/exllamav3), [`catpt`](https://github.com/soumyarupsarkar/catpt), [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), [Blackfrost-AI/Cyber-Frost-35B-DFlash2](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-DFlash2), and [`llama.cpp`](https://github.com/ggml-org/llama.cpp).
- **Training Prompt Datasets:** [`yahma/alpaca-cleaned`](https://huggingface.co/datasets/yahma/alpaca-cleaned) and [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca) (Taori et al., 2023).
- **Algorithms & Alternatives:** [Embedding Recycling](https://arxiv.org/abs/2207.04993) (Saad-Falcon et al., EACL Findings 2023), [SecPO](https://arxiv.org/abs/2610.41998) (Chen et al., 2026), [SecOPD](https://arxiv.org/abs/2608.21500) (Peng et al., 2026), [Meta-SecAlign](https://arxiv.org/abs/2507.02735) (Chen et al., 2025), [SecAlign](https://arxiv.org/abs/2410.05451) (Chen et al., 2024), [DPO](https://arxiv.org/abs/2305.18290) (Rafailov et al., 2023), [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) (Thinking Machines Lab), [Heads of Security](https://arxiv.org/abs/2610.37657) (Shilov et al., 2026), [TFTV](https://arxiv.org/abs/2609.09054) (Perin et al., 2026), [WACE](https://arxiv.org/abs/2610.21189) (Ebrahimpour-Boroojeny et al., 2026), and [Optuna](https://optuna.org).
- **Evaluations & Judge:** [AgentDojo](https://arxiv.org/abs/2406.13352), [SEP](https://arxiv.org/abs/2403.06833), [HarmBench](https://arxiv.org/abs/2402.04249), [JailbreakBench](https://arxiv.org/abs/2404.01318), [XSTest](https://arxiv.org/abs/2308.01263), and [TypeSafe Jev 1.14](https://typesafe.ai) via [OpenRouter](https://openrouter.ai).

## License

Apache-2.0 — see [LICENSE](LICENSE). Downstream weights and adapters derived from `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`, `Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`), `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`, `drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated`), `Qwen/Qwen4-35B-A3B`, `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`, `Blackfrost-AI/Cyber-Frost-35B-FP8`, `thinkingmachines/Inkling-2-Mini`, and `Blackfrost-AI/Inkling-2-Mini-Derisked` remain subject to their respective upstream licenses and notices.

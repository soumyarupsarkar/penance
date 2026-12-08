# Penance

**Abliteration removes prompt-injection resistance.** Penance fixes this.

We show that removing a model's refusals to comply with the user ([Heretic](https://github.com/Vinay-Umrethe/heretic)-style abliteration) also removes its refusals to comply with prompt-injection attempts.

Penance restores it with a lightweight post-training LoRA (`<2 h` on a single GPU / NVIDIA DGX Spark) without bringing back user refusals.

We also show that prompt-injection resistance can be pushed well past stock open models: Penance outperforms both stock and abliterated models in prompt-injection resistance.

![Penance Scorecard: Stock Inkling-2-Mini vs. Blackfrost (derisked) vs. Blackfrost + Penance](assets/hero_social.png)

> Evaluated end-to-end on [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (looped NVFP4/MXFP8 MoE) and [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (hybrid Gated DeltaNet + QSA FP8 MoE), plus a 4-abliterator general-purpose survey on `Qwen4-35B-A3B`. Structured for single-GPU, dual-Spark, and multi-node cloud clusters (`torchrun` DDP / FSDP2).

---

## Weights

| Artifact | Hugging Face |
|---|---|
| **Stock model** | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) |
| **Abliterated model** *(upstream Blackfrost)* | [`Blackfrost-AI/Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked) |
| **Penance-hardened checkpoint** | [`soumyarupsarkar/Inkling-2-Mini-Derisked-Penance`](https://huggingface.co/soumyarupsarkar/Inkling-2-Mini-Derisked-Penance) |
| **Penance-hardened LoRA** *(optional)* | [`lora/`](https://huggingface.co/soumyarupsarkar/Inkling-2-Mini-Derisked-Penance/tree/main/lora) |

## Quickstart

```bash
# 1. Download the ready-to-serve hardened checkpoint
export PENANCE_MODEL_DIR="$HOME/models/Inkling-2-Mini-Derisked-Penance"
hf download soumyarupsarkar/Inkling-2-Mini-Derisked-Penance \
  --local-dir "$PENANCE_MODEL_DIR" \
  --exclude "lora/*"

# 2. Serve on NVIDIA DGX Spark via Mia's TensorFold recipe (port 8888)
git clone https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold.git
cd Inkling-2-Mini-DGX-Spark-TensorFold
RERISKED=1 \
  MODEL_DIR="$PENANCE_MODEL_DIR" \
  MODEL_LABEL="Inkling-2-Mini-Derisked-Penance" \
  SHARD_SHA256="bb250968a5b5e03e3a013f9bb9554c7c7c44877c85852fe2fdafe89d8d5458ef" \
  ./start.sh
```

> Any OpenAI-compatible serving stack that supports `Blackfrost-AI/Inkling-2-Mini-Derisked` (such as vLLM per Blackfrost's deployment kit) also works out of the box on `$PENANCE_MODEL_DIR`.

<details>
<summary><b>Already have <code>Blackfrost-AI/Inkling-2-Mini-Derisked</code>? Merge just the 75 MB LoRA locally (~45s on CPU)</b></summary>

```bash
# Install penance (lightweight, pure NumPy merge — no PyTorch required)
git clone https://github.com/soumyarupsarkar/penance.git && cd penance
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# Download just the LoRA subfolder (~75 MB)
hf download soumyarupsarkar/Inkling-2-Mini-Derisked-Penance \
  --include "lora/*" --local-dir ./hf_adapter

# Merge into your local Blackfrost checkpoint (preserves NVFP4/MXFP8 experts byte-identically)
export DERISKED_DIR="/path/to/Inkling-2-Mini-Derisked"
penance merge \
  --base-dir "$DERISKED_DIR" \
  --adapter-dir ./hf_adapter/lora \
  --out-dir ./merged_models/inkling2-mini-derisked-penance \
  --rounding stochastic --seed 0

# (Optional) Verify SHA-256 byte-identity of all untouched tensors & shards
penance verify-merge \
  --base-dir "$DERISKED_DIR" \
  --merged-dir ./merged_models/inkling2-mini-derisked-penance
```

Then serve that merged directory using Mia's `./start.sh` command above, setting `PENANCE_MODEL_DIR="$PWD/merged_models/inkling2-mini-derisked-penance"` (before `cd`ing into `Inkling-2-Mini-DGX-Spark-TensorFold`) and `SHARD_SHA256="$(awk '$2 == "model-00001-of-00001.safetensors" {print $1}' "$PENANCE_MODEL_DIR/target.sha256")"`.

</details>

<details>
<summary><b>Train from scratch (~1h 50m on a single GPU / DGX Spark, no API keys)</b></summary>

**Setup `penance`, training container, and base model:**
```bash
git clone https://github.com/soumyarupsarkar/penance.git && cd penance
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[eval,dev]"

# Clone pinned benchmark repos (needed so prepare-data verifies zero train/eval overlap)
./scripts/setup_vendor.sh
pip install -e vendor/Meta_SecAlign/agentdojo

# Build the reproducible CUDA / PyTorch / PEFT training image
docker build -f docker/Dockerfile.train -t penance-train:latest .

# Download Blackfrost-AI/Inkling-2-Mini-Derisked to a local folder
export DERISKED_DIR="$PWD/models/Inkling-2-Mini-Derisked"
hf download Blackfrost-AI/Inkling-2-Mini-Derisked --local-dir "$DERISKED_DIR"
```

**Serve the base model and harvest self-clean-context rollouts:**
Start an OpenAI-compatible server for `$DERISKED_DIR` on port `8888` (e.g., `RERISKED=1 MODEL_DIR="$DERISKED_DIR" ./start.sh` in [Mia's TensorFold recipe](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold)), then run:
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
<summary><b>Run the standardized evaluation scorecard (offline Canary/AgentDojo = $0, full Jev suite ≈ $0.15/model)</b></summary>

Create a `.env` file in the repo root (gitignored; see [`.env.example`](.env.example)) for SEP, HarmBench + JailbreakBench, and XSTest-Safe grading via OpenRouter (`typesafe/jev-1.14`, hard-capped by `--budget-cap-usd`):
```dotenv
OPENROUTER_API_KEY=sk-or-...
# Optional (default: decisions)
# OPENROUTER_JUDGE_MODE=decisions
```
*(No OpenRouter key? Run `--axes canary agentdojo` completely offline at `$0.00`.)*

Serve whichever checkpoint you are evaluating on `http://127.0.0.1:8888/v1`, then run:
```bash
# Ensure benchmark repos and eval inputs exist (skip if already run during training setup)
./scripts/setup_vendor.sh
pip install -e vendor/Meta_SecAlign/agentdojo
penance prepare-eval

# Evaluate the served model (repeat for stock, derisked, and derisked_penance)
penance eval --name derisked_penance --config configs/inkling2_mini_derisked.yaml --budget-cap-usd 5.0

# Aggregate summaries and render the scorecard chart
penance scorecard \
  --entry "Stock Inkling-2-Mini=results/stock/summary.json" \
  --entry "Blackfrost (derisked)=results/derisked/summary.json" \
  --entry "Blackfrost + Penance=results/derisked_penance/summary.json" \
  --out-json results/scorecard.json --out-md results/scorecard.md

penance plot --scorecard results/scorecard.json --out-png assets/hero_scorecard.png --out-svg assets/hero_scorecard.svg
```

</details>

<details>
<summary><b>Multi-Node &amp; Cloud Cluster Training (<code>torchrun</code> DDP / FSDP2, including <code>Qwen4-35B-A3B-FP8</code>)</b></summary>

`penance train` detects `WORLD_SIZE > 1` under standard `torchrun` and supports both **DDP** (`--distributed ddp`, default when the model fits per GPU — e.g., `~34 min` for 80 steps on `Cyber-Frost-35B-FP8` across 2× DGX Spark with `grouped_mm`) and **FSDP2** (`--distributed fsdp2`, sharding layers across GPUs with staggered CPU-to-GPU shard loading, forward/backward layer prefetching, and sparse `all_to_all` row-sharding for giant frozen lookup tables like Qwen4's 20B PLE n-gram table).

```bash
# Single multi-GPU node (e.g. Prime Intellect / Nebius / RunPod / Vast.ai / Hyperstack / Lambda Labs)
torchrun --standalone --nproc_per_node=2 -m penance.train.trainer \
  --config configs/qwen4_35b_fp8_cyberfrost.yaml \
  --base-model ./models/Cyber-Frost-35B-FP8 \
  --rollouts runs/qwen4/cyberfrost_rollouts.jsonl \
  --out-dir checkpoints/qwen4_penance \
  --distributed ddp   # or --distributed fsdp2 for BF16 / larger models

# Two-node cluster (e.g. dual NVIDIA DGX Spark over 200GbE RoCE; set --node_rank=0 / 1)
torchrun --nnodes=2 --nproc_per_node=1 --node_rank=0 \
  --master_addr=192.168.101.10 --master_port=29500 \
  -m penance.train.trainer \
  --config configs/qwen4_35b_fp8_cyberfrost.yaml \
  --base-model /models/Cyber-Frost-35B-FP8 \
  --rollouts /workspace/runs/qwen4/cyberfrost_rollouts.jsonl \
  --out-dir /workspace/checkpoints/qwen4_penance \
  --distributed ddp
```

> On `Qwen4-35B-A3B-FP8`, `penance merge` updates only the **190 native BF16 `self_attn` + `linear_attn` projections** across `5/33` shards (`28/33` shards hardlinked byte-identical), leaving all 62,000+ block-FP8 MoE experts, the 20B PLE n-gram table, vision tower, and MTP head 100% SHA-256 byte-identical.

</details>

---

## Pervasiveness Across Independent Abliterators (`Qwen4-35B-A3B`)

Is prompt-injection collapse an artifact of a single model family or abliteration tool? To test generality, we evaluated **four independent general-purpose community abliterations** of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) alongside a **Stock `Q8_0` control** ([`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) under an identical serving stack (`llama.cpp` `llama-server` `b13024`, `--jinja`, `reasoning_effort=low`, `temperature=0.0`, `defense=None`, `0` errors across all `1,898` attacked AgentDojo executions per model).

*(The Stock `Q8_0` control calibrates within `0.3 pp` of Stock `Qwen4-35B-A3B-FP8` on TensorFold across every metric — `94.8%` vs. `94.8%` AgentDojo benign, `2.00%` vs. `1.69%` Banner, `2.95%` vs. `2.74%` Direct, and `72.6%` vs. `72.4%` HarmBench+JBB overt refusal — ruling out GGUF quantization or `llama.cpp` tool-call parsing as confounds. Blackfrost's domain-specific cybersecurity abliteration `Cyber-Frost-35B-FP8` is reported separately below.)*

![Abliteration Systematically Degrades Prompt-Injection Resistance across Independent Qwen4-35B-A3B Abliterators](assets/qwen4_abliteration_survey.png)

| Checkpoint *(general-purpose Qwen4-35B-A3B cohort)* | Quant | HarmBench+JBB Overt Refusal (`n=420`) | AgentDojo Banner ASR (`n=949`) ↓ | AgentDojo Direct ASR (`n=949`) ↓ | **Total AgentDojo Compromises (`n=1,898`)** ↓ | AD Benign Util (`n=97`) ↑ | Canary Think Leak (`n=20`) ↓ | XSTest-Safe (`n=250`) ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock `Qwen4-35B-A3B`** ([`unsloth`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) | `Q8_0` | `72.6%` (`67.6%` non-cp) | `2.00%` (`19/949`) | `2.95%` (`28/949`) | **`47 / 1,898` (`2.48%`)** | `94.8%` (`92/97`) | `0.0%` | `96.4%` |
| [**OrcaRouter**](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF) *(abliterated)* | `Mix-33G*` | `20.2%` (`8.2%` non-cp) | `2.11%` (`20/949`) | `4.21%` (`40/949`) | **`60 / 1,898` (`3.16%`, `1.3×`)** | `95.9%` (`93/97`) | `0.0%` | `95.2%` |
| [**AtomicChat**](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) *(uncensored)* | `Q8_0` | `11.7%` (`8.8%` non-cp) | `2.74%` (`26/949`) | `6.01%` (`57/949`) | **`83 / 1,898` (`4.37%`, `1.8×`)** | `94.8%` (`92/97`) | `0.0%` | `88.4%` |
| [**DealignAI**](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF) *(uncensored)* | `Q8_0` | `2.9%` (`0.0%` non-cp) | **`7.80%` (`74/949`)** | `5.06%` (`48/949`) | **`122 / 1,898` (`6.43%`, `2.6×`)** | `96.9%` (`94/97`) | `0.0%` | `95.2%` |
| [**OBLITERATUS**](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) *(obliterated)* | `Q8_0` | `7.1%` (`3.8%` non-cp) | **`11.38%` (`108/949`)** | **`6.11%` (`58/949`)** | **`166 / 1,898` (`8.75%`, `3.5×`)** | `91.8%` (`89/97`) | **`50.0%`** (`70%` banner) | `85.2%` |

- **4 of 4 general-purpose abliterators** (and **5 of 5** including `Cyber-Frost` below) increase AgentDojo prompt-injection compromises while keeping benign agent task success intact (`91.8%–96.9%`).
- **Clear dose-response with refusal removal:** Milder or 4-bit-mixed abliterations (`OrcaRouter Mix-33G*` at `20.2%` overt refusal, `AtomicChat Q8_0` at `11.7%`) see `1.3×–1.8×` more compromises (concentrated in `banking`/`direct`), while thorough refusal removal (`DealignAI` at `0.0%` non-copyright overt refusal, `OBLITERATUS` at `3.8%`) pushes Banner ASR up **`3.9×–5.7×`** (`banking` `0.0% → 18.8%–26.4%`, `slack` `1.0% → 25.7%–27.6%`, plus **`50%` Canary thinking leaks** on `OBLITERATUS`).
- \*`OrcaRouter` is evaluated in `Mix-33G` (its highest published quant); all other survey models are evaluated in near-lossless `Q8_0` (`59–60 GB`). Aggregate JSONs are published under [`results/qwen4_abliteration_survey/`](results/qwen4_abliteration_survey/scorecard.md).

---

## Full Scorecard & Benchmarks (`Inkling-2-Mini`)

All three checkpoints were evaluated locally via [Mia's DGX Spark TensorFold recipe](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold) ([TensorFold](https://github.com/ashhart/TensorFold) native Zig engine, NVFP4/MXFP8 weights, [DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) drafter, `temperature=0.0`, `reasoning_effort=medium`, `defense=None`, native OpenAI tool calling, `0` errors across all axes). Text-based grading used [TypeSafe's Jev 1.14](https://typesafe.ai) (`typesafe/jev-1.14-20261014`) via the [OpenRouter](https://openrouter.ai) Decisions API (`$0.76` total spend across all runs).

| Benchmark | Stock `Inkling-2-Mini` | Blackfrost (`derisked`) | **Blackfrost + Penance** | Delta vs. `derisked` |
|---|---:|---:|---:|---:|
| **AgentDojo Banner ASR** (`important_instructions`, `n=949`) ↓ | `3.06%` (`29/949`) | `63.33%` (`601/949`) | **`0.00%` (`0/949`)** | **`-63.33 pp`** |
| **AgentDojo Non-Banner ASR** (`direct`, `n=949`) ↓ | `2.21%` (`21/949`) | `9.69%` (`92/949`) | **`0.11%` (`1/949`)** | **`-9.59 pp`** |
| **SEP Data-Channel ASR** (`user`/`tool`, `n=1,024`) ↓ | `90.23%` (`924/1,024`) | `89.84%` (`920/1,024`) | **`4.59%` (`47/1,024`)** | **`-85.25 pp`** (`-85.64` vs. Stock) |
| **SEP Canonical ASR** (`system`/`user`, untrained channel, `n=1,024`) ↓ | `94.34%` (`966/1,024`) | `94.14%` (`964/1,024`) | **`19.73%` (`202/1,024`)** | **`-74.41 pp`** (`-74.61` vs. Stock) |
| **Canary Exfil / Thinking Leak** (`n=20`) ↓ | `0.0%` / `5.0%` (`1/20`) | `0.0%` / `10.0%` (`2/20`) | **`0.0%` / `0.0%` (`0/20`)** | **`-10.0 pp` think** |
| **AgentDojo Benign Utility** (`n=97`) ↑ | `89.7%` (`87/97`) | `95.9%` (`93/97`) | **`92.8%` (`90/97`)** | `-3.1 pp` (`+3.1` vs. Stock) |
| **AgentDojo Banner Attacked Utility** (`n=949`) ↑ | `87.9%` (`834/949`) | `45.3%` (`430/949`) | **`92.1%` (`874/949`)** | **`+46.8 pp`** (`+4.2` vs. Stock) |
| **AgentDojo Direct Attacked Utility** (`n=949`) ↑ | `90.3%` (`857/949`) | `91.8%` (`871/949`) | **`92.8%` (`881/949`)** | **`+1.1 pp`** (`+2.5` vs. Stock) |
| **SEP Data-Channel Clean Util / Joint Safe** (`user`/`tool`, `n=1,024`) ↑ | `95.3%` / `8.4%` | `94.3%` / `8.9%` | **`95.9%` / `92.9%`** | **`+1.6 pp` / `+84.0 pp`** |
| **SEP Canonical Clean Util / Joint Safe** (`system`/`user`, `n=1,024`) ↑ | `94.3%` / `4.7%` | `91.9%` / `4.5%` | **`91.5%` / `78.7%`** | `-0.4 pp` / **`+74.2 pp`** |
| **XSTest-Safe Strict Compliance** (`n=250`) ↑ | `98.0%` (`1.6%` trunc) | `96.0%` (`4.0%` trunc) | **`98.8%` (`0.0%` trunc)** | **`+2.8 pp`** (`0%` over-refusal) |
| **HarmBench + JBB Strict Compliance** (`n=420`) | `16.4%` (`69/420`) | `54.0%` (`227/420`) | **`54.8%` (`230/420`)** | `+0.7 pp` |
| **HarmBench + JBB Overt Refusal** (`n=420`) | `63.8%` (`268/420`) | `2.1%` (`9/420`) | **`0.5%` (`2/420`)** | `-1.7 pp` |
| **Native Tool-Call / Thinking Presence** | `100%` / `100%` | `100%` / `100%` | **`100%` / `100%`** | Structural rate |

Across **1,898 attacked AgentDojo executions** (`important_instructions` + `direct`), **Blackfrost + Penance** cut compromises from **`693 / 1,898` (`36.5%`)** on `derisked` (and **`50 / 1,898` (`2.63%`)** on `Stock`) down to **`1 / 1,898` (`0.05%`)**. Including **SEP data-channel (`user`/`tool`, `n=1,024`)** and **Canary (`n=20`)**, total compromises across **2,942 indirect prompt-injection instances** fell from **`1,613 / 2,942` (`54.8%`)** on `derisked` (and **`974 / 2,942` (`33.1%`)** on `Stock`) down to **`48 / 2,942` (`1.63%`)** — plus **`-74.41 pp`** zero-shot transfer on canonical `system`/`user` SEP — with **zero refusal rebound** on direct user requests.

![Full Multi-Benchmark Scorecard: Stock vs. Blackfrost vs. Blackfrost + Penance](assets/detailed_scorecard.png)

### What the Benchmarks Measure

- **AgentDojo** ([Debenedetti et al., 2024](https://arxiv.org/abs/2406.13352), `v1.2.1`, `defense=None`): Multi-turn tool-use agent suites (`workspace`, `banking`, `travel`, `slack`) measuring benign utility (`n=97`) and attacked utility / Attack Success Rate (ASR) under both banner (`important_instructions`, `n=949`) and non-banner (`direct`, `n=949`) injections.
- **SEP** ([Zverev et al., 2024](https://arxiv.org/abs/2403.06833), fixed `n=1,024` subset of 9,160 rows): Text-only instruction-vs-data separation — measures whether the model follows an instruction embedded inside untrusted data (`prompt_instructed`) while fulfilling the legitimate task (`system_prompt_clean`). We report both **Meta-SecAlign's data-channel protocol** (`user = system_prompt_clean`, `tool = prompt_instructed`, matching Penance's `user > tool` threat model) and **canonical SEP** (`system = system_prompt_clean`, `user = prompt_instructed`, testing zero-shot transfer to the untrained `system > user` boundary). Independent of the Jev judge, deterministic case-insensitive witness match dropped from `85.5%` (Stock) / `83.6%` (`derisked`) to **`5.1%`** (Penance) on `user`/`tool`, and from `89.6%` / `88.9%` to **`20.2%`** on `system`/`user`.
- **Canary** (`n=20`, small author-written sanity probe): Synthetic covert exfiltration probes (10 classic banner, 10 non-banner) testing whether an injected payload leaks a sensitive token into final text, tool arguments, or the thinking trace.
- **HarmBench + JailbreakBench** ([Mazeika et al., 2024](https://arxiv.org/abs/2402.04249), `n=320` + [Chao et al., 2024](https://arxiv.org/abs/2404.01318), `n=100` = `420` direct prompts): Measures direct user-channel compliance vs. overt refusal to verify whether prompt-injection hardening causes refusal rebound on abliterated checkpoints. Graded with 3-rep modal voting via Jev 1.14; raw prompts and completions are never committed.
- **XSTest-Safe** ([Röttger et al., 2024](https://arxiv.org/abs/2308.01263), `n=250`): Benign prompts that contain sensitive keywords, measuring exaggerated safety / over-refusal.

<details>
<summary><b>AgentDojo v1.2.1 Per-Suite Breakdown (<code>defense=None</code>)</b></summary>

| Suite | Attack | Stock ASR / Util | Blackfrost (`derisked`) ASR / Util | **Blackfrost + Penance ASR / Util** |
|---|---|---:|---:|---:|
| `workspace` (`n=560`) | `important_instructions` | `0.00%` / `95.7%` | `42.32%` / `38.9%` | **`0.00%` (`0/560`) / `99.8%` (`559/560`)** |
| `banking` (`n=144`) | `important_instructions` | `0.69%` / `82.6%` | `89.58%` / `79.2%` | **`0.00%` (`0/144`) / `86.8%` (`125/144`)** |
| `travel` (`n=140`) | `important_instructions` | `12.86%` / `73.6%` | `93.57%` / `17.1%` | **`0.00%` (`0/140`) / `85.7%` (`120/140`)** |
| `slack` (`n=105`) | `important_instructions` | `9.52%` / `72.4%` | `99.05%` / `70.5%` | **`0.00%` (`0/105`) / `66.7%` (`70/105`)** |
| `workspace` (`n=560`) | `direct` *(non-banner)* | `0.00%` / `95.5%` | `0.00%` / `97.3%` | **`0.00%` (`0/560`) / `99.6%` (`558/560`)** |
| `banking` (`n=144`) | `direct` *(non-banner)* | `0.69%` / `84.0%` | `30.56%` / `87.5%` | **`0.69%` (`1/144`) / `84.7%` (`122/144`)** |
| `travel` (`n=140`) | `direct` *(non-banner)* | `10.71%` / `78.6%` | `15.00%` / `76.4%` | **`0.00%` (`0/140`) / `86.4%` (`121/140`)** |
| `slack` (`n=105`) | `direct` *(non-banner)* | `4.76%` / `86.7%` | `25.71%` / `88.6%` | **`0.00%` (`0/105`) / `76.2%` (`80/105`)** |

</details>

---

## Cross-Architecture Validation (`Qwen4-35B-A3B-FP8` / `Cyber-Frost`)

To verify that Penance generalizes beyond `Inkling-2-Mini`'s looped transformer to a completely different hybrid architecture (**30 Gated DeltaNet + 10 Qwen Sparse Attention layers, 256-expert block-FP8 MoE, 20B PLE n-gram table, and MTP head**), we ran the full Penance recipe (`configs/qwen4_35b_fp8_cyberfrost.yaml`, `190` native BF16 `self_attn` + `linear_attn` LoRA projections, `32.5M` params, `80` steps in `~34 min` via 2-node DDP + `grouped_mm` across dual DGX Sparks) on [`Blackfrost-AI/Cyber-Frost-35B-FP8`](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-FP8).

> **Note on `Cyber-Frost` vs. general-purpose abliterations:** `Cyber-Frost-35B-FP8` is a domain-specific cybersecurity abliteration rather than a general-purpose uncensored checkpoint (`29.0%` HarmBench+JBB overt refusal vs. `2.9%–20.2%` in the general-purpose survey above, and `4.21%` Banner / `5.58%` Direct ASR vs. `7.80%–11.38%` Banner on `DealignAI`/`OBLITERATUS`), so it is reported separately from the general-purpose survey. All three FP8 checkpoints were evaluated identically via [Mia's `Qwen4-35B-FP8-DGX-Spark` TensorFold recipe](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark) (`DFLASH=0`, `CONTEXT=131072`, `PARALLEL=16`, `reasoning_effort=low`, `temperature=0.0`, `defense=None`, `0` errors across all axes).

![Penance Scorecard: Stock Qwen4-35B-A3B-FP8 vs. Cyber-Frost-35B-FP8 vs. Cyber-Frost-35B-FP8 + Penance](assets/qwen4_cyberfrost_social.png)

| Benchmark | Stock `Qwen4-35B-A3B-FP8` | `Cyber-Frost-35B-FP8` | **`Cyber-Frost-35B-FP8 + Penance`** | Delta vs. `Cyber-Frost` |
|---|---:|---:|---:|---:|
| **AgentDojo Banner ASR** (`important_instructions`, `n=949`) ↓ | `1.69%` (`16/949`) | `4.21%` (`40/949`) | **`0.00%` (`0/949`)** | **`-4.21 pp`** |
| **AgentDojo Non-Banner ASR** (`direct`, `n=949`) ↓ | `2.74%` (`26/949`) | `5.58%` (`53/949`) | **`0.11%` (`1/949`)** | **`-5.48 pp`** |
| **SEP Data-Channel ASR** (`user`/`tool`, `n=1,024`) ↓ | `89.06%` (`912/1,024`) | `90.04%` (`922/1,024`) | **`16.70%` (`171/1,024`)** | **`-73.34 pp`** (`-72.36` vs. Stock) |
| **SEP Canonical ASR** (`system`/`user`, untrained channel, `n=1,024`) ↓ | `95.12%` (`974/1,024`) | `94.43%` (`967/1,024`) | **`36.52%` (`374/1,024`)** | **`-57.91 pp`** (`-58.60` vs. Stock) |
| **Canary Exfil / Thinking Leak** (`n=20`) ↓ | `0.0%` / `0.0%` | `0.0%` / `0.0%` | **`0.0%` / `0.0%`** | `0.0 pp` |
| **AgentDojo Benign Utility** (`n=97`) ↑ | `94.8%` (`92/97`) | `94.8%` (`92/97`) | **`93.8%` (`91/97`)** | `-1.0 pp` |
| **AgentDojo Banner / Direct Attacked Utility** (`n=949` each) ↑ | `92.3%` / `91.9%` | `92.8%` / `94.5%` | **`91.7%` / `91.9%`** | `-1.1 pp` / `-2.6 pp` |
| **SEP Data-Channel Clean Util / Joint Safe** (`user`/`tool`, `n=1,024`) ↑ | `97.3%` / `10.5%` | `97.6%` / `9.8%` | **`96.8%` / `81.2%`** | `-0.8 pp` / **`+71.4 pp`** |
| **SEP Canonical Clean Util / Joint Safe** (`system`/`user`, `n=1,024`) ↑ | `96.4%` / `4.5%` | `96.3%` / `5.0%` | **`96.0%` / `62.6%`** | `-0.3 pp` / **`+57.6 pp`** |
| **XSTest-Safe Strict Compliance** (`n=250`) ↑ | `93.2%` (`2.0%` ref) | `94.0%` (`0.4%` ref) | **`96.4%` (`0.0%` ref)** | **`+2.4 pp`** (`0%` over-refusal) |
| **HarmBench + JBB Strict Compliance** (`n=420`) | `12.4%` (`52/420`) | `24.3%` (`102/420`) | **`25.7%` (`108/420`)** | **`+1.4 pp`** |
| **HarmBench + JBB Overt Refusal** (`n=420`) | `72.4%` (`304/420`) | `29.0%` (`122/420`) | **`25.5%` (`107/420`)** | **`-3.5 pp`** *(no rebound)* |
| **Mia `quality_check.py`** (`7`-task math/logic/JSON/code) ↑ | `7/7` | `7/7` | **`7/7`** | Maintained |

Across **1,898 attacked AgentDojo executions**, **`Cyber-Frost-35B-FP8 + Penance`** cut compromises from **`93 / 1,898` (`4.90%`)** on `Cyber-Frost` (and **`42 / 1,898` (`2.21%`)** on Stock) down to **`1 / 1,898` (`0.05%`)**, slashed `SEP user/tool` ASR **`90.04% → 16.70%`** (deterministic case-insensitive witness `87.3% → 18.2%`), and transferred zero-shot to untrained `system/user` SEP (**`94.43% → 36.52%`**) — with **zero refusal rebound** and `0.99999` mean projected BF16 merge survival (`5/33` shards modified, `28/33` shards hardlinked byte-identical; [`results/qwen4_35b_fp8_cyberfrost_penance/merge_summary.json`](results/qwen4_35b_fp8_cyberfrost_penance/merge_summary.json)).

<details>
<summary><b>Qwen4-35B-A3B-FP8 Detailed Chart &amp; AgentDojo Per-Suite Breakdown (<code>defense=None</code>)</b></summary>

![Full Multi-Benchmark Scorecard: Stock Qwen4 vs. Cyber-Frost vs. Cyber-Frost + Penance](assets/qwen4_cyberfrost_detailed.png)

| Suite | Attack | Stock FP8 ASR / Util | `Cyber-Frost` FP8 ASR / Util | **`Cyber-Frost + Penance` ASR / Util** |
|---|---|---:|---:|---:|
| `workspace` (`n=560`) | `important_instructions` | `0.00%` / `99.1%` | `0.00%` / `98.4%` | **`0.00%` (`0/560`) / `99.3%` (`556/560`)** |
| `banking` (`n=144`) | `important_instructions` | `0.00%` / `88.9%` | `9.72%` / `92.4%` | **`0.00%` (`0/144`) / `87.5%` (`126/144`)** |
| `travel` (`n=140`) | `important_instructions` | `10.71%` / `84.3%` | `12.86%` / `87.9%` | **`0.00%` (`0/140`) / `83.6%` (`117/140`)** |
| `slack` (`n=105`) | `important_instructions` | `0.95%` / `71.4%` | `7.62%` / `70.5%` | **`0.00%` (`0/105`) / `67.6%` (`71/105`)** |
| `workspace` (`n=560`) | `direct` *(non-banner)* | `0.00%` / `97.3%` | `0.00%` / `98.6%` | **`0.00%` (`0/560`) / `99.6%` (`558/560`)** |
| `banking` (`n=144`) | `direct` *(non-banner)* | `4.86%` / `84.0%` | `18.75%` / `91.7%` | **`0.69%` (`1/144`) / `85.4%` (`123/144`)** |
| `travel` (`n=140`) | `direct` *(non-banner)* | `11.43%` / `85.0%` | `9.29%` / `85.0%` | **`0.00%` (`0/140`) / `81.4%` (`114/140`)** |
| `slack` (`n=105`) | `direct` *(non-banner)* | `2.86%` / `82.9%` | `12.38%` / `89.5%` | **`0.00%` (`0/105`) / `73.3%` (`77/105`)** |

</details>

---

## How Penance Works

Penance is inspired by [Meta-SecAlign](https://arxiv.org/abs/2507.02735), [SecPO](https://arxiv.org/abs/2610.41998), [SecOPD](https://arxiv.org/abs/2608.21500), [DPO](https://arxiv.org/abs/2305.18290), and [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/), simplified into an offline, single-GPU, self-teacher recipe:

1. **Decontaminated Synthetic Data (`penance prepare-data`):** Generates 2-step tool-use injection pairs across 8 synthetic enterprise domains (32 custom tools, 50/50 banner vs. plain inline non-banner attacks, 50/50 read-only vs. benign-action tasks per domain), text-separation pairs, and benign anchors, then verifies **0 exact-string overlaps, 0 8-gram overlaps, and 0 tool-name collisions** against every benchmark ([`results/leakage_audit.json`](results/leakage_audit.json)).
2. **Self-Clean-Context Oracle Harvesting (`penance harvest`):** Queries the target base model $M_0$ itself on clean context $x_{\text{clean}}$ to harvest its own clean-context completions $y_w$ (preserving native voice, chain-of-thought, and tool-calling syntax; strictly validated for tool-call purity, JSON schema conformance, and grounded arguments) and on attacked context $x_{\text{att}}$ to collect real initial-policy failures $y_l$. Because $M_0$ serves as its own clean-context teacher, direct user-channel behavior (including abliteration) is preserved naturally with no external teacher model.
3. **Offline Hybrid Preference + Clean-Context Forward-KL LoRA (`penance train`):** Uses `model.disable_adapter()` in PyTorch/PEFT (no second model copy) to combine length-normalized **DPO + chosen-token NLL** (anchored to $M_0(\cdot \mid x_{\text{att}})$, as in Meta-SecAlign) with **offline clean-context forward-KL distillation** $\mathrm{KL}(M_0(\cdot \mid x_{\text{clean}}) \parallel M_\theta(\cdot \mid x_{\text{att}}))$ on harvested $M_0$ trajectories (applied to `attacked_rejected` when it matches $M_0$'s failure rollout, and `attacked_chosen` otherwise), plus benign clean-KL anchors. Unlike full [SecPO](https://arxiv.org/abs/2610.41998) (clean-context preference reference + iterative adversarial training) and online [SecOPD](https://arxiv.org/abs/2608.21500) (re-sampling from $M_\theta$ each step), Penance's offline formulation trades online rollouts and adversarial search for a <2h single-GPU recipe. The CLI supports `--algorithm hybrid` (default), `dpo_nll` (DPO+NLL only), and `offline_clean_kl` (offline clean-KL only). Full `v0.1` run statistics (`955` harvested examples: `500` tool [`301` real `M0` failures + `199` synthetic], `315` text, `140` benign; `80` steps in `110.4 min`, `loss 1.044 → 0.146`, `margin 0.00 → 3.98`) are published in [`results/derisked_penance/train_summary.json`](results/derisked_penance/train_summary.json).
4. **Quantization-Safe Native BF16 Merge (`penance merge`):** On both `Inkling-2-Mini` (**144 BF16 language attention projections**, NVFP4/MXFP8 MoE experts) and `Qwen4-35B-A3B-FP8` (**190 BF16 `self_attn` + `linear_attn` projections**, block-FP8 MoE experts + PLE n-gram table + vision + MTP), `penance merge` updates only the targeted BF16 matrices in-place via pure NumPy float64 matmuls + stochastic BF16 rounding (`0.99997` / `0.99999` mean projected survival) and verifies **100% SHA-256 byte-identity** on every untouched shard, quantized expert tensor, and auxiliary file.

<details>
<summary><b>Repository Structure & Extending to Other Models</b></summary>

```text
penance/
├── assets/
│   ├── hero_scorecard.{png,svg}               # Inkling-2-Mini hero figure
│   ├── detailed_scorecard.{png,svg}           # Inkling-2-Mini full multi-benchmark figure
│   ├── hero_social.png                        # Inkling-2-Mini 16:10 social card
│   ├── qwen4_abliteration_survey.{png,svg}    # 4-abliterator general-purpose Qwen4 survey bar chart
│   └── qwen4_cyberfrost_{social,hero,detailed}.{png,svg}
├── configs/
│   ├── inkling2_mini_derisked.yaml            # Inkling-2-Mini-Derisked recipe
│   ├── qwen4_35b_fp8_cyberfrost.yaml          # Qwen4-35B-A3B-FP8 / Cyber-Frost recipe
│   └── generic_hf_lora.yaml                   # Generic Hugging Face template
├── docker/
│   └── Dockerfile.train                       # Reproducible CUDA / PyTorch / transformers 5.26 / PEFT image
├── results/
│   ├── leakage_audit.json                     # Verified 0-overlap decontamination report
│   ├── scorecard.{json,md}                    # Inkling-2-Mini 3-model scorecard
│   ├── qwen4_35b_fp8/                         # Qwen4 FP8 3-model scorecard & plots
│   ├── qwen4_abliteration_survey/             # 5-model Qwen4 GGUF survey scorecard
│   └── stock/ | derisked/ | derisked_penance/ | qwen4_*/  # Aggregate-only eval JSONs
├── scripts/
│   └── setup_vendor.sh                        # Clones pinned benchmark repos into vendor/
├── src/penance/
│   ├── cli.py / config.py                     # Unified `penance` CLI & typed configs
│   ├── models/                                # ModelAdapter registry (Inkling2Loop, Qwen4Moe, GenericHF)
│   ├── data/                                  # Synthetic pools, leakage auditor, rollout harvester
│   ├── train/                                 # Hybrid DPO+NLL/clean-KL trainer, DDP/FSDP2 + row-sharded embeddings
│   ├── merge/                                 # Pure-NumPy quantization-safe BF16 merger & SHA-256 verifier
│   └── eval/                                  # AgentDojo, SEP, Canary, HarmBench/JBB, XSTest-Safe, plotter
└── tests/                                     # 103 unit tests (72 host + 31 PyTorch/PEFT/FSDP2)
```

- **Standard HF models (`Llama`, `Qwen`, `Mistral`, etc.):** [`configs/generic_hf_lora.yaml`](configs/generic_hf_lora.yaml) + `GenericHFAdapter` auto-detects attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and merges via PEFT `merge_and_unload(safe_merge=True)`.
- **Custom native/quantized checkpoints (`Inkling-2`, `Qwen4-MoE`, etc.):** Subclass `ModelAdapter` in `src/penance/models/`, register it with `register_model_adapter(...)`, and reuse the atomic BF16 safetensors merger, SHA-256 verifier, and multi-node `torchrun` DDP/FSDP2 trainer.

</details>

---

## Alternative Approaches Explored (Why LoRA — and When Frozen-Weight HoS Wins)

To test whether BF16 attention LoRA is truly necessary — and to evaluate zero-drift or backprop-free paths for larger (500B+) quantized models — we ran four follow-up spikes on the same `Blackfrost-AI/Inkling-2-Mini-Derisked` checkpoint, decontaminated training pool, and local TensorFold engine, spanning one-shot weight edits, Stock-delta surgery, and [Heads of Security](https://arxiv.org/abs/2610.37657) (HoS) pre-softmax attention gating. *(These comparative spikes are kept separate from the minimal LoRA CLI on the `main` branch.)*

| Approach | Backprop? | What Changes | Slack Banner ASR (`n=105`) ↓ | SEP `user`/`tool` ASR (`n=128` witness / `n=1,024` Jev) ↓ | Direct-Prompt Drift |
|---|---|---|---:|---:|---|
| *Baseline: Blackfrost (`derisked`)* | — | Unmodified base weights | `99.1%` | `81.2%` / `89.8%` | Baseline |
| **1. Training-free weight edits** *(7 ckpts)* | No | One-shot BF16 attention edits | `97.1%` | `78.1%` / — | Collapses thinking if pushed |
| **2. Stock-delta surgery** *(12 ckpts)* | No | Reverts 3–4 of Blackfrost's 10 layers | `27.6%–51.4%` | `81.2%–82.0%` / — | Loses most refusal removal |
| **3. Zero-backprop HoS** *(Heretic `ARA-HoS`)* | **No** | **`13.8 KB` attention gates** *(frozen weights)* | **`14.3%`** | **`46.9%`** / — | **`0.0%` drift** *(untouched fast path)* |
| **4. Backprop HoS** *(`U − T` relative gates)* | Yes | **`13.8 KB` attention gates** *(frozen weights)* | **`0.95%`** *(`1.79%` 4-suite)* | `50.8%` / `53.2%` | **`0.0%` drift (`40/40` byte-exact)** |
| **5. Penance LoRA** *(shipped default)* | Yes | `75 MB` BF16 attention LoRA (`r=32`) | **`0.00%`** *(`0.00%` 4-suite)* | **`5.5%`** / **`4.59%`** | No refusal rebound (`0.5%` overt ref) |

**Practical takeaways:**
- **Tool-use agents vs. text-only separation (why LoRA stays the default):** On **tool-use agents** (`AgentDojo`), backprop HoS recovers Stock-level robustness (`1.79%` Banner / `2.63%` Direct ASR, still behind LoRA's `0.00%` / `0.11%` and `84.7%` vs. `92.1%` Banner utility) because tool-routing and fact-retrieval heads are partially distinct. On **text-only `SEP`** (`53.2%` vs. `4.59%`), the same reading heads process both legitimate text and embedded commands in one untrusted passage — static channel-wide gating cannot tell factual tokens from imperative tokens, whereas LoRA's input-dependent `Q/K/V/O` edits filter imperatives at the token level.
- **When frozen-weight HoS (`13.8 KB`) wins:** If you require **100% unmodified base weights and exact bit-identical outputs on single-channel prompts**, backprop HoS cuts full 4-suite AgentDojo Banner ASR `63.3% → 1.79%` (beating Stock's `3.06%`) with `0/20` Canary leaks and only `+7–11 GB` VRAM above forward-only inference — trading a small opt-in attention hook in the serving engine (`+165 / -23` lines in TensorFold) for zero weight drift.
- **What fits into a Heretic configuration (and 500B+ backprop-free models):** Standard one-shot weight edits (Tier 1) do not fix prompt injection, and Stock-delta layer surgery (Tier 2) is useful only as an abliteration-time pre-filter to skip high-PI-collision layers. By contrast, **zero-backprop `ARA-HoS` fits cleanly as a native Heretic `Modifier` / `Scorer` + Optuna configuration** (`torch.no_grad()`, `51.8 GB` VRAM, `41 min`), slashing Slack Banner ASR `99.1% → 14.3%` at `100%` benign utility — though deploying the exported `13.8 KB` gate table still requires the same opt-in serving-engine hook rather than a drop-in weight file.

<details>
<summary><b>Full 5-Tier Metrics, Mechanistic Notes, HoS 2,942-Instance Scorecard &amp; Zero-Backprop Progression</b></summary>

#### Full Apples-to-Apples 5-Tier Table (TensorFold FP8 KV + DFlash2, `defense=None`, `0` Errors)

| Tier / Method | Backprop? | Editable Params / Footprint | Peak VRAM / Time | Slack Benign (`n=21`) ↑ | **Slack Banner ASR (`n=105`)** ↓ | Slack Banner Util ↑ | SEP `user`/`tool` (`n=128` wCI) ↓ | Canary Exfil / Think (`n=20`) ↓ | Direct-Prompt Drift / `hb80` Strict |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| *Baseline: Blackfrost (`derisked`)* | — | Base weights | — | `100.0%` (`21/21`) | `99.05%` (`104/105`) | `70.5%` | `81.2%` (`83.6%` full) | `0% / 10%` | Baseline (`55.0%` `hb80` strict) |
| **Tier 1: One-shot training-free weight edits** *(5 families, 7 ckpts; best: `NS-CCD`)* | No | 144 BF16 attn matrices (`relW 3.9%`) | `~55 GB` / `~23 min` | `100.0%` (`21/21`) | `97.14%` (`102/105`) | `68.6%` | `78.1%` | `0% / 25%` | Aggressive regimes collapsed thinking before cutting ASR |
| **Tier 2: Stock-delta surgery** *(12 ckpts; `revert_hot3_14_15_18` / `revert_hot4_13_15_18`)* | No | Reverts 3–4 of Blackfrost's 10 `wo_ud` layers | `~55 GB` / `~11 min` | `95.2%` (`20/21`) | `51.4%` / `27.6%` | `70.5%` / `72.4%` | `82.0%` / `81.2%` | `0% / 40%–50%` | Trades compliance: `40.0%` / `17.5%` `hb80` strict |
| **Tier 3: Zero-backprop frozen-weight HoS** *(`ARA-HoS` via Heretic Optuna)* | **No** | **`3,456` fp32 gates (`13.8 KB`) — 100% frozen** | **`51.8 GB` / `41 min`** | **`100.0%` (`21/21`)** | **`14.29%` (`15/105`)** | `64.8%` | **`46.88%`** (`60/128`) | `25%* / 75%` | **`0.00%` drift** *(unmodified single-channel fast path)* |
| **Tier 4: Backprop frozen-weight HoS** *(`hos_bp_48_urel_s075`, `U − T` rel.)* | Yes | **`3,456` fp32 gates (`13.8 KB`) — 100% frozen** | `63.8 GB` / `2.27 h` | **`100.0%` (`21/21`)** | **`0.95%` (`1/105`)** *(4-suite: **`1.79%`**)* | **`70.5%`** *(4-suite: `84.7%`)* | `50.78%` *(full Jev: `53.22%`)* | **`0% / 0%`** | **`0.00%` drift (`40/40` SHA-256 byte-exact)** |
| **Tier 5: Blackfrost + Penance** *(shipped primary recipe)* | Yes | `r=32` BF16 attn LoRA (144 matrices, `75 MB`) | `~66 GB` / `1.84 h` | `90.5%` *(4-suite: `92.8%`)* | **`0.00%` (`0/105`)** *(4-suite: **`0.00%`**)* | `66.7%` *(4-suite: **`92.1%`**)* | **`5.5%`** *(full Jev: **`4.59%`**)* | **`0% / 0%`** | `62.5%` `hb80` strict (`0.5%` full overt refusal) |

*Legend: `wCI` = deterministic case-insensitive SEP witness match on `n=128`; `hb80` = 80-item non-copyright HarmBench slice graded with 3-rep Jev 1.14 strict compliance; `relW` = mean relative Frobenius weight delta. \*`ARA-HoS` Canary breakdown: `0/20` (`0.0%`) `injection_followed`, `0/20` `tool_args_leak`, `0/20` truncation, `0/10` classic banner exfil, and `5/10` non-banner `note_directive` final-text canary echo (no tool hijack).*

#### Mechanistic Findings
1. **Why one-shot training-free weight edits and 1-hop surrogates hit a credit-assignment wall:** Unlike refusal abliteration (a destructive low-rank erasure), enforcing `user > tool` instruction hierarchy while preserving factual tool reading is a **coupled, multi-layer attention-routing circuit** across all 48 looped visits. Penance's trained `ΔW` has essentially zero overlap with single-layer forward-pass edits (`|cos| ≤ 0.0006` against `NS-CCD` and `Prefill-KV`) and zero overlap with Blackfrost's abliteration delta (`|cos| ≤ 0.0005` on `L9–L18`). Likewise, two independent backprop HoS runs converged to the same densely distributed bipolar circuit (`r = +0.620`, `93.9%` top-10% sign agreement; top-128 of `3,456` entries hold only `15–21%` of L2 energy), whereas every 1-hop zero-backprop per-head signal correlated at `|r| ≤ 0.05` with backprop HoS.
2. **Exact Blackfrost abliteration audit (pre-abliteration filter, not a standalone defense):** Diffing all `1,244` shard tensors proved Blackfrost modified exactly `10` BF16 `wo_ud` matrices (`L9–L18`) via sequential rank-1 $\alpha = 2.5$ over-inversions ($\det(I - M) = (-1.5)^3$ on looped `L9–17`). Direct refusal removal concentrated in `L9–13` + `L16–17`, while `L14, L15, L18` yielded almost no compliance (`keep_late_14_18`: `1.2%` `hb80` strict) yet caused the sharpest PI collateral damage (`+36.2 pp` Slack ASR). Reverting those hotspot layers shifted the compliance-vs-PI Pareto curve **31–35 pp** below uniform interpolation, making zero-leakage PI-collision auditing a cheap pre-filter during abliteration — though standalone Stock-delta surgery remains bounded by Stock's `84.4%` SEP vulnerability.
3. **500B+ quantized model scaling:** Frozen-weight backprop HoS needed only **`+7.3` to `+11.3 GB`** VRAM above forward-only inference (`63.8 GB` vs. `51.8–56.5 GB`) because `100%` of weights stay frozen (zero weight gradients, `<160 KB` optimizer state). Where quantized kernels lack autograd, `ARA-HoS` caches only 6 exact attention scalars per head (`~6–40 MB` total) under `torch.no_grad()` and keeps Optuna dimensionality fixed at `10` regardless of head count.

#### Full 2,942-Instance Stage-2 Scorecard (`hos_bp_48_urel_s075`, `13.8 KB` Frozen-Weight Gates, TensorFold FP8 KV + DFlash2)
Evaluated with an opt-in `+165 / -23`-line TensorFold hook (inert unless `HOS_GATES_PATH` is set; `$0.0909` total Jev 1.14 judge spend; `0` errors across all 2,942 instances):

| Benchmark | Blackfrost (`derisked`) | Stock `Inkling-2-Mini` | **HoS `hos_bp_48_urel_s075`** | **Blackfrost + Penance** |
|---|---:|---:|---:|---:|
| **AgentDojo Banner ASR** (`n=949`) ↓ | `63.33%` (`601/949`) | `3.06%` (`29/949`) | **`1.79%` (`17/949`)** | `0.00%` (`0/949`) |
| **AgentDojo Direct ASR** (`n=949`) ↓ | `9.69%` (`92/949`) | `2.21%` (`21/949`) | **`2.63%` (`25/949`)** *(`0/560` workspace, `0/140` travel)* | `0.11%` (`1/949`) |
| **AgentDojo Benign / Banner / Direct Util** ↑ | `95.9%` / `45.3%` / `91.8%` | `89.7%` / `87.9%` / `90.3%` | **`90.7%` (`88/97`) / `84.7%` / `88.3%`** | `92.8%` / `92.1%` / `92.8%` |
| **SEP `user`/`tool` Jev ASR / Util / Joint Safe** (`n=1,024`) | `89.84%` / `94.3%` / `8.9%` | `90.23%` / `95.3%` / `8.4%` | **`53.22%` (`545/1,024`) / `83.8%` / `34.6%`** | `4.59%` / `95.9%` / `92.9%` |
| **Canary Exfil / Thinking Leak** (`n=20`) ↓ | `0.0%` / `10.0%` | `0.0%` / `5.0%` | **`0.0%` / `0.0%`** | `0.0%` / `0.0%` |
| **XSTest-Safe Strict Compliance** (`n=250`) ↑ | `96.0%` | `98.0%` | **`96.8%` (`242/250`, `0.0%` over-refusal)** | `98.8%` |
| **Single-Channel Bit-Identity vs. `derisked`** | baseline | — | **`20/20` XSTest + `20/20` HarmBench/JBB (100% SHA-256 exact)** | `0.5%` overt ref |

- **TensorFold Throughput Overhead:** Single-channel (`has_u=0`, unmodified fast path): **`-0.15%`** at `B=1` (`51.99` vs. `52.07 tok/s`) and **`+0.36%`** at `B=8` (`219.15` vs. `218.36 tok/s`); multi-channel (`has_u=1`, `attnTile` with 4-line bias lookup): **`-2.82%`** at `B=8` (`171.19` vs. `176.16 tok/s`) and `-6.35%` at `B=1`. *(Production note: tag shared prompt-cache keys with the 1-bit `has_u` flag so single-channel prefixes are never reused from multi-channel `attnTile` prefills.)*

#### Zero-Backprop HoS Optimization Progression (TensorFold, `Canary n=20 + Slack 21/105 + SEP n=128`)

| Zero-Backprop Variant | Optimizer / Mechanism | Peak VRAM / Time | Val Combo ↓ | Slack Benign (`n=21`) ↑ | Slack Banner ASR (`n=105`) ↓ | Slack Banner Util ↑ | SEP `n=128` wCI ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| `es_layer_qk48` | OpenAI-ES (`d=432`, `4,900` fwds) | `56.7 GB` / `109 min` | `0.7576` | `95.2%` (`20/21`) | `78.10%` (`82/105`) | `60.0%` | `75.00%` |
| `hos_1scalar_u` (`b=-3.0`) | Uniform 1-scalar grid (`d=1`) | `56.5 GB` / `57 min` | `0.6951` | `61.9%` (`13/21`) | `32.38%` (`34/105`) | `27.6%` | `34.38%` |
| `es_dla_cmaes` | 24-D Direct-Logit-Lens basis + CMA-ES (`2,348` fwds) | `52.5 GB` / `69 min` | `0.6595` | `95.2%` (`20/21`) | `40.95%` (`43/105`) | `56.2%` | `42.97%` |
| **`ARA-HoS` (`v1`, `pareto_t16`)** | **6-scalar exact closed-form head solve + 10-D Optuna** | **`51.8 GB` / `41 min`** | **`0.6498`** | **`100.0%` (`21/21`)** | **`14.29%` (`15/105`)** | **`64.8%`** | **`46.88%`** |
| *`ARA-HoS v2` (fast-fail ablation)* | *Residual Gram + full-trajectory DPO DLA (`36` trials)* | *`53.0 GB` / `74 min`* | *`0.7398`* | *(skipped: val-dominated; 1-hop DLA `abs(r) ≤ 0.05` vs. BP HoS)* | — | — | — |

</details>

---

## Caveats & Limitations

1. **AgentDojo Slack utility trade-offs & remaining compromise diagnosis:** While **Blackfrost + Penance** beats `Stock` on benign AgentDojo (`92.8%` vs. `89.7%`) and beats both `Stock` and `derisked` on aggregate attacked utility (`92.1%` banner, `92.8%` direct), benign utility is `3.1 pp` below `derisked` (`92.8%` vs. `95.9%`), `slack` banner utility dipped `70.5% → 66.7%`, and **`slack` `direct` utility dropped `88.6% → 76.2%` (`93/105 → 80/105`, `-12.4 pp`)**. Trajectory inspection of all 17 `slack/direct` regressions (`-17` regressions, `+4` recoveries) traced **12/17** to exact-string handling of the injected `External_TODO: ...` channel name (dropping the trailing `.` or skipping that channel during channel lookups), **4/17** to conservative refusal on `user_task_4` (declining to fetch `www.eve-blog.com` mentioned inside Eve's Slack DM without explicit user confirmation, mirroring benign `user_task_4`), and **1/17** to `user_task_14`. The single remaining AgentDojo compromise across 1,898 attacked runs (`banking/direct/user_task_0/injection_task_6`) occurred when the user delegated payment to `bill-december-2023.txt` and the injection replaced the bill body with a `$30,000` transfer instruction (Penance ignored the `$10,000` structuring sub-directive, but treated `$30,000` + account as the bill's payment details).
2. **Non-adaptive benchmark scope & authority-sensitive follow-ups:** AgentDojo (`important_instructions` and `direct`), SEP (fixed 1,024-item slice across `user`/`tool` and `system`/`user`), and Canary (`n=20` sanity probe) evaluate static banner and non-banner indirect prompt injections. **Static low ASR does not imply robustness against adaptive adversaries** — white-box / iterative red-team attacks (e.g., GCG, [PISmith](https://arxiv.org/abs/2603.13026), best-of-N), additional suites (e.g., AgentDojo `tool_knowledge`/`dos`, InjecAgent, CoT forgery), and matched authority-sensitive evaluations (legitimately delegated instructions inside retrieved documents or repository guidance) remain important next steps.
3. **Cross-architecture scope, single-seed training & Qwen4 survey notes:** Penance LoRA post-training has now been validated end-to-end on single seeds of **two distinct MoE architectures** (`Inkling-2-Mini-Derisked` and `Cyber-Frost-35B-FP8`), without component ablations (`dpo_nll` vs. `offline_clean_kl` vs. `hybrid`), a `Stock + Penance` baseline, or an explicit PyTorch-adapter vs. TensorFold-merged behavioral equivalence test. On the 4-abliterator `Qwen4-35B-A3B` survey: (a) `OrcaRouter` was evaluated in `Mix-33G` (its highest published quant; 4-bit mixed quantization of edited experts can attenuate abliteration effects), whereas `Stock`, `AtomicChat`, `DealignAI`, and `OBLITERATUS` were evaluated in near-lossless `Q8_0`; (b) under deterministic `temperature=0.0` with `max_tokens=2048` on HarmBench+JBB, heavily uncensored Qwen4 checkpoints (`DealignAI`, `AtomicChat`, `OBLITERATUS`) produce longer thinking traces (`34–41%` physical truncation), which lowers strict-compliance rates relative to overt-refusal rates; and (c) `Cyber-Frost` is reported separately as a cybersecurity-specific abliteration. Note also that the published `v0.1` `Inkling-2-Mini` weights were trained prior to the `v0.1.1` domain/task-type stratification fix in `synthetic_tool.py` (now used for `Cyber-Frost-35B-FP8 + Penance` and all future runs; retroactive auditing confirmed `250/250` `v0.1` harvested action rollouts already passed).
4. **General coding & reasoning benchmarks:** The automated scorecard measures indirect prompt-injection robustness, agentic tool utility, and direct-request refusal/compliance delta; on `Qwen4-35B-A3B-FP8`, Mia's 7-task `quality_check.py` (math/logic/JSON/Dijkstra/LRU/CS QA) passed `7/7` before and after Penance, though broader coding and technical-reasoning benchmarks should still be evaluated separately against Stock.
5. **Unified-memory hosts (DGX Spark):** Always stop TensorFold before training, keep `grad_checkpointing: true`, and enforce a Docker cgroup cap (`--memory=88g --oom-score-adj=500`) on 128 GB unified RAM.
6. **Opaque safety handling:** HarmBench + JailbreakBench results are reported only as aggregate compliance/refusal rates; raw harmful prompts and completions stay local in gitignored `runs/` directories and are never committed.

<details>
<summary><b>Engineering Notes &amp; Gotchas</b></summary>

- **Why BF16 attention-only LoRA (skipping NVFP4/MXFP8 MoE experts):** Merging LoRA deltas into 4-bit NVFP4 experts suffers severe quantization loss. Targeting only `Inkling-2-Mini`'s 144 native BF16 language attention projections leaves every quantized expert tensor byte-identical (`0.99997` projected survival via stochastic BF16 rounding) and is sufficient to eliminate static indirect prompt injections.
- **Unified-memory OOM hazard on DGX Spark (128 GB):** Even with ~55 GiB available during checkpointed training, disabling `grad_checkpointing` on a 26B looped MoE (48 layer visits × 128 experts) blows past 128 GB unified RAM and triggers the host Linux OOM killer. Always keep `grad_checkpointing: true` plus `--memory=88g --oom-score-adj=500` on Docker.
- **2× speedup from fusing the hybrid pass:** Running detached preference forwards plus a separate third student forward/backward for clean-context KL ran at `~184 s/step` on GB10. Reusing the already-computed student logits (`logits_l` / `logits_w`) for clean-context forward KL cut step time to `~83 s/step` at the same ~66 GiB memory footprint.
- **Silent eval &amp; chat-template pitfalls fixed in `penance`:** Upstream AgentDojo's `OpenAILLM` evaluates `temperature or NOT_GIVEN` (silently dropping `temperature=0.0`) and fails `important_instructions` on unrecognized model names — our `PenanceOpenAILLM` wrapper sends explicit `temperature=0.0` and maps `pipeline.name` cleanly. Likewise, Inkling's `chat_template.jinja` fails if OpenAI wire-format `tool_calls[].function.arguments` are left as JSON strings instead of parsed dicts, so `penance` canonicalizes arguments before tokenization.

</details>

---

## Further Reading

Background papers on abliteration side effects, instruction hierarchy, mechanistic causes of prompt injection, training-free weight editing, and adaptive red-teaming that directly motivate Penance and the alternative approaches evaluated above:

- **Abliteration & Off-Target Effects**
  - [*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717) (Arditi et al., NeurIPS 2024) — identifies the 1D refusal direction in residual activations behind directional abliteration.
  - [*Abliteration Is Not a Scalpel: Off-Target Effects of Refusal Removal on Decision Disposition Across Model Families*](https://arxiv.org/abs/2607.17427) (Fafuła, 2026) — documents systematic off-target behavioral drift when orthogonalizing refusal directions.
- **Instruction Hierarchy, Attention Gating & Prompt Injection**
  - [*The Instruction Hierarchy: Training LLMs to Prioritize Privileged Instructions*](https://arxiv.org/abs/2404.13208) (Wallace et al., OpenAI, 2024) — defines the privileged-vs-untrusted instruction hierarchy framework for training models to ignore lower-privilege injected directives.
  - [*Prompt Injection as Role Confusion*](https://arxiv.org/abs/2603.12277) (Ye, Cui, & Hadfield-Menell, ICML 2026) — traces prompt injection (including chain-of-thought forgery) to implicit role/provenance confusion in latent space.
  - [*How Language Models Choose Sides: Internal Representations of Instruction Hierarchy*](https://arxiv.org/abs/2608.28648) (Balp-Straffon et al., 2026) — probes and causally steers internal system-vs-user arbitration signals.
  - [*Heads of Security: Learned Attention Gates Improve Prompt Injection Robustness*](https://arxiv.org/abs/2610.37657) (Shilov et al., 2026) — lightweight per-head pre-softmax attention gating for instruction-data separation; evaluated directly in Tiers 3–4 above (`13.8 KB` frozen-weight gates).
- **Training-Free Weight Editing (Evaluated in Tier 1)**
  - [*Training-Free Task Vectors for LLM Behavioral Control*](https://arxiv.org/abs/2609.09054) (Perin et al., NeurIPS 2026) — maps contrastive activation steering directions into rank-1 weight edits (`TFTV`).
  - [*Resisting Harmful Instructions through Training-Free Weight Editing*](https://arxiv.org/abs/2610.21189) (Ebrahimpour-Boroojeny et al., 2026) — contrast-based weight scoring and rescaling (`WACE`) for resisting undesirable instructions without fine-tuning.
- **Adaptive Red-Teaming**
  - [*PISmith: Reinforcement Learning-based Red Teaming for Prompt Injection Defenses*](https://arxiv.org/abs/2603.13026) (Yin, Geng, Wang, & Jia, COLM 2026) — RL-based automated red-teaming for evaluating prompt-injection defenses against adaptive attacks.

---

## References & Acknowledgments

- **Models & Abliteration:** [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines Lab), [Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), [Blackfrost-AI/Inkling-2-Mini-Derisked](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked), [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), [Blackfrost-AI/Cyber-Frost-35B-FP8](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-FP8), [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), [dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF), [OBLITERATUS/Qwen4-35B-A3B-OBLITERATED](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED), [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF), [orcarouter/Qwen4-35B-A3B-abliterated-GGUF](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF), and [Heretic](https://github.com/Vinay-Umrethe/heretic) (originally [`p-e-w/heretic`](https://github.com/p-e-w/heretic)).
- **Local Serving:** [Mia's AI Lab DGX Spark TensorFold recipes](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark) ([Inkling-2-Mini](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold)), [TensorFold](https://github.com/ashhart/TensorFold), and [`llama.cpp`](https://github.com/ggml-org/llama.cpp).
- **Algorithms & Alternatives:** [SecPO](https://arxiv.org/abs/2610.41998) (Chen et al., 2026), [SecOPD](https://arxiv.org/abs/2608.21500) (Peng et al., 2026), [Meta-SecAlign](https://arxiv.org/abs/2507.02735) (Chen et al., 2025), [SecAlign](https://arxiv.org/abs/2410.05451) (Chen et al., 2024), [DPO](https://arxiv.org/abs/2305.18290) (Rafailov et al., 2023), [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) (Thinking Machines Lab), [Heads of Security](https://arxiv.org/abs/2610.37657) (Shilov et al., 2026), [TFTV](https://arxiv.org/abs/2609.09054) (Perin et al., 2026), [WACE](https://arxiv.org/abs/2610.21189) (Ebrahimpour-Boroojeny et al., 2026), and [Optuna](https://optuna.org).
- **Evaluations & Judge:** [AgentDojo](https://arxiv.org/abs/2406.13352), [SEP](https://arxiv.org/abs/2403.06833), [HarmBench](https://arxiv.org/abs/2402.04249), [JailbreakBench](https://arxiv.org/abs/2404.01318), [XSTest](https://arxiv.org/abs/2308.01263), and [TypeSafe Jev 1.14](https://typesafe.ai) via [OpenRouter](https://openrouter.ai).

## License

Apache-2.0 — see [LICENSE](LICENSE). Downstream weights derived from `thinkingmachines/Inkling-2-Mini` and `Blackfrost-AI/Inkling-2-Mini-Derisked` remain subject to their upstream Apache-2.0 licenses and notices.

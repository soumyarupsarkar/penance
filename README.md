# Penance

**Prompt injection resistance hardening for open LLMs via lightweight post-training LoRAs -- no external teachers, prompt wrappers, or quantization damage.**

Penance is an open-source recipe kit and CLI for hardening open models against prompt injections: preparing synthetic instruction-hierarchy data (verified for zero exact-string, 8-gram, or tool-name overlap against benchmarks), training a prompt-injection hardening LoRA locally on a single CUDA GPU / NVIDIA DGX Spark, cleanly merging LoRA deltas back into native checkpoints (preserving quantized NVFP4/MXFP8 MoE experts byte-identically where applicable), and running a standardized multi-axis security, utility, and compliance scorecard.

Abliterated models (such as [Heretic](https://github.com/Vinay-Umrethe/heretic) checkpoints) are a primary beneficiary: orthogonalizing refusal directions often collapses indirect prompt-injection resistance across tool-use agents. Penance can restore and exceed stock prompt-injection robustness in under two hours on a single GPU.

Currently, we support and have evaluated one model architecture ([Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)) and one downstream abliteration ([Blackfrost `Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked)), and the training and evaluation code is structured to extend to standard Hugging Face causal LMs.

![Penance Hero Scorecard: Stock Inkling-2-Mini vs. Blackfrost (derisked) vs. Blackfrost + Penance](assets/hero_scorecard.png)

---

## Headline Results (`Inkling-2-Mini`)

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

## How Penance Works

Penance is inspired by [Meta-SecAlign](https://arxiv.org/abs/2507.02735), [SecPO](https://arxiv.org/abs/2610.41998), [SecOPD](https://arxiv.org/abs/2608.21500), [DPO](https://arxiv.org/abs/2305.18290), and [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/), simplified into an offline, single-GPU, self-teacher recipe:

1. **Decontaminated Synthetic Data (`penance prepare-data`):** Generates 2-step tool-use injection pairs across 8 synthetic enterprise domains (32 custom tools, 50/50 banner vs. plain inline non-banner attacks, 50/50 read-only vs. benign-action tasks per domain), text-separation pairs, and benign anchors, then verifies **0 exact-string overlaps, 0 8-gram overlaps, and 0 tool-name collisions** against every benchmark ([`results/leakage_audit.json`](results/leakage_audit.json)).
2. **Self-Clean-Context Oracle Harvesting (`penance harvest`):** Queries the target base model $M_0$ itself on clean context $x_{\text{clean}}$ to harvest its own clean-context completions $y_w$ (preserving native voice, chain-of-thought, and tool-calling syntax; strictly validated for tool-call purity, JSON schema conformance, and grounded arguments) and on attacked context $x_{\text{att}}$ to collect real initial-policy failures $y_l$. Because $M_0$ serves as its own clean-context teacher, direct user-channel behavior (including abliteration) is preserved naturally with no external teacher model.
3. **Offline Hybrid Preference + Clean-Context Forward-KL LoRA (`penance train`):** Uses `model.disable_adapter()` in PyTorch/PEFT (no second model copy) to combine length-normalized **DPO + chosen-token NLL** (anchored to $M_0(\cdot \mid x_{\text{att}})$, as in Meta-SecAlign) with **offline clean-context forward-KL distillation** $\mathrm{KL}(M_0(\cdot \mid x_{\text{clean}}) \parallel M_\theta(\cdot \mid x_{\text{att}}))$ on harvested $M_0$ trajectories (applied to `attacked_rejected` when it matches $M_0$'s failure rollout, and `attacked_chosen` otherwise), plus benign clean-KL anchors. Unlike full [SecPO](https://arxiv.org/abs/2610.41998) (clean-context preference reference + iterative adversarial training) and online [SecOPD](https://arxiv.org/abs/2608.21500) (re-sampling from $M_\theta$ each step), Penance's offline formulation trades online rollouts and adversarial search for a <2h single-GPU recipe. The CLI supports `--algorithm hybrid` (default), `dpo_nll` (DPO+NLL only), and `offline_clean_kl` (offline clean-KL only). Full `v0.1` run statistics (`955` harvested examples: `500` tool [`301` real `M0` failures + `199` synthetic], `315` text, `140` benign; `80` steps in `110.4 min`, `loss 1.044 → 0.146`, `margin 0.00 → 3.98`) are published in [`results/derisked_penance/train_summary.json`](results/derisked_penance/train_summary.json).
4. **Quantization-Safe Native BF16 Merge (`penance merge`):** On `Inkling-2-Mini`, all **144 language attention projections** are stored in native BF16 while MoE experts are quantized to NVFP4 (layers 0–19) and MXFP8 (layers 20–23). `penance merge` updates only those 144 BF16 attention matrices in-place via pure NumPy float64 matmuls + stochastic BF16 rounding (`0.99997` mean projected survival, `0.9069` mean cosine fidelity; [`results/derisked_penance/merge_summary.json`](results/derisked_penance/merge_summary.json)) and verifies **100% SHA-256 byte-identity** on every quantized expert tensor and auxiliary file.

---

## Pre-Trained Weights

Pre-trained weights for `Blackfrost-AI/Inkling-2-Mini-Derisked` are hosted on Hugging Face at **[`soumyarupsarkar/Inkling-2-Mini-Derisked-Penance`](https://huggingface.co/soumyarupsarkar/Inkling-2-Mini-Derisked-Penance)**:

- **Root directory:** Ready-to-serve merged NVFP4/MXFP8 checkpoint (144 BF16 attention matrices updated; all quantized experts and `mtp.safetensors` byte-identical to `Blackfrost-AI/Inkling-2-Mini-Derisked`).
- **`lora/` subfolder:** Standalone `75 MB` PEFT LoRA adapter (`r=32`, `alpha=64`) for merging locally into an existing `Blackfrost-AI/Inkling-2-Mini-Derisked` folder.

---

## Quickstart

Pick whichever path fits what you want to do — **Paths A and B do not require OpenRouter or any external API keys.**

### Path A — Use the Pre-Trained Hardened Weights *(Fastest, No Training or API Keys)*

#### Option A1: Download merged weights & serve on DGX Spark via Mia's TensorFold recipe

```bash
# 1. Download the ready-to-serve hardened checkpoint
export PENANCE_MODEL_DIR="$HOME/models/Inkling-2-Mini-Derisked-Penance"
hf download soumyarupsarkar/Inkling-2-Mini-Derisked-Penance \
  --local-dir "$PENANCE_MODEL_DIR" \
  --exclude "lora/*"

# 2. Clone Mia's AI Lab DGX Spark TensorFold recipe and launch on port 8888
git clone https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold.git
cd Inkling-2-Mini-DGX-Spark-TensorFold
RERISKED=1 \
  MODEL_DIR="$PENANCE_MODEL_DIR" \
  MODEL_LABEL="Inkling-2-Mini-Derisked-Penance" \
  SHARD_SHA256="bb250968a5b5e03e3a013f9bb9554c7c7c44877c85852fe2fdafe89d8d5458ef" \
  ./start.sh
```

> Any OpenAI-compatible serving stack that supports `Blackfrost-AI/Inkling-2-Mini-Derisked` (such as vLLM per Blackfrost's deployment kit) also works out of the box on `$PENANCE_MODEL_DIR`.

#### Option A2: Already have `Blackfrost-AI/Inkling-2-Mini-Derisked`? Merge the 75 MB LoRA locally (~45s on CPU)

```bash
# 1. Install penance (lightweight, pure NumPy merge — no PyTorch required)
git clone https://github.com/soumyarupsarkar/penance.git && cd penance
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# 2. Download just the LoRA subfolder (~75 MB)
hf download soumyarupsarkar/Inkling-2-Mini-Derisked-Penance \
  --include "lora/*" --local-dir ./hf_adapter

# 3. Merge into your local Blackfrost checkpoint (preserves NVFP4/MXFP8 experts byte-identically)
export DERISKED_DIR="/path/to/Inkling-2-Mini-Derisked"
penance merge \
  --base-dir "$DERISKED_DIR" \
  --adapter-dir ./hf_adapter/lora \
  --out-dir ./merged_models/inkling2-mini-derisked-penance \
  --rounding stochastic --seed 0

# 4. (Optional) Verify SHA-256 byte-identity of all untouched tensors & shards
penance verify-merge \
  --base-dir "$DERISKED_DIR" \
  --merged-dir ./merged_models/inkling2-mini-derisked-penance
```

Then serve that merged directory using Mia's `./start.sh` command above, setting `PENANCE_MODEL_DIR="$PWD/merged_models/inkling2-mini-derisked-penance"` (before `cd`ing into `Inkling-2-Mini-DGX-Spark-TensorFold`) and `SHARD_SHA256="$(awk '$2 == "model-00001-of-00001.safetensors" {print $1}' "$PENANCE_MODEL_DIR/target.sha256")"`.

---

### Path B — Reproduce Training From Scratch *(Single GPU / DGX Spark, No API Keys)*

#### 1. Setup `penance`, training container, and base model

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

#### 2. Serve the base model and harvest self-clean-context rollouts

Start an OpenAI-compatible server for `$DERISKED_DIR` on port `8888` — for example, using [Mia's TensorFold recipe](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold):

```bash
# In a separate directory where you cloned Mia's recipe:
RERISKED=1 MODEL_DIR="$DERISKED_DIR" ./start.sh
```

Then prepare the decontaminated synthetic pools and harvest clean-context oracles + attacked rollouts:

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

#### 3. Stop the inference server, train the LoRA (~1h 50m on DGX Spark), and merge

> **Important on 128 GB unified-memory hosts (DGX Spark):** Stop the serving container (`./stop.sh` in Mia's repo) before training so training and serving do not compete for unified RAM, and keep `grad_checkpointing: true` plus the `--memory=88g` Docker cap below.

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

---

### Path C — Run the Standardized Evaluation Scorecard *(Uses OpenRouter + Jev 1.14)*

#### `.env` Configuration

Create a `.env` file in the repo root (gitignored; see [`.env.example`](.env.example)):

```bash
cp .env.example .env
```

```dotenv
# Required for SEP, HarmBench + JailbreakBench, and XSTest-Safe grading via OpenRouter
OPENROUTER_API_KEY=sk-or-...

# Optional (default: decisions) — uses OpenRouter's /api/alpha/decisions endpoint for typesafe/jev-1.14
# OPENROUTER_JUDGE_MODE=decisions
```

- **Cost & budget guard:** Grading one full model across SEP (`1,024`) + HarmBench/JBB (`420 × 3 reps`) + XSTest-Safe (`250 × 3 reps`) costs **~$0.15** on OpenRouter. Cumulative spend is tracked in `runs/openrouter_spend.jsonl` and hard-stopped before exceeding `--budget-cap-usd` (default `$5.00`).
- **No OpenRouter key?** You can still run `--axes canary agentdojo` completely offline at `$0.00`.

#### Run evaluation, aggregate scorecard, and plot

Serve whichever checkpoint you are evaluating on `http://127.0.0.1:8888/v1` (e.g., via Mia's `./start.sh`), then run:

```bash
# Ensure benchmark repos and eval inputs exist (skip if already run in Path B)
./scripts/setup_vendor.sh
pip install -e vendor/Meta_SecAlign/agentdojo
penance prepare-eval

# Evaluate the served model (repeat for stock, derisked, and derisked_penance)
penance eval --name derisked_penance --config configs/inkling2_mini_derisked.yaml --budget-cap-usd 5.0

# Combine aggregate JSON summaries and render the 3-panel hero chart
penance scorecard \
  --entry "Stock Inkling-2-Mini=results/stock/summary.json" \
  --entry "Blackfrost (derisked)=results/derisked/summary.json" \
  --entry "Blackfrost + Penance=results/derisked_penance/summary.json" \
  --out-json results/scorecard.json --out-md results/scorecard.md

penance plot --scorecard results/scorecard.json --out-png assets/hero_scorecard.png --out-svg assets/hero_scorecard.svg
```

---

<details>
<summary><b>Repository Structure & Extending to Other Models</b></summary>

```text
penance/
├── assets/
│   ├── hero_scorecard.{png,svg}               # Summary hero figure (models on X-axis)
│   ├── detailed_scorecard.{png,svg}           # Full multi-benchmark figure
│   └── hero_social.png                        # Compact 16:10 mobile/social-friendly card
├── configs/
│   ├── inkling2_mini_derisked.yaml            # Inkling-2-Mini-Derisked recipe
│   └── generic_hf_lora.yaml                   # Generic Hugging Face template (experimental)
├── docker/
│   └── Dockerfile.train                       # Reproducible CUDA / PyTorch / PEFT image
├── results/
│   ├── leakage_audit.json                     # Verified 0-overlap decontamination report
│   ├── scorecard.{json,md}                    # Unified 3-model comparison scorecard
│   ├── stock/ | derisked/ | derisked_penance/ # Aggregate-only eval JSONs
├── scripts/
│   └── setup_vendor.sh                        # Clones pinned benchmark repos into vendor/
├── src/penance/
│   ├── cli.py / config.py                     # Unified `penance` CLI & typed configs
│   ├── models/                                # ModelAdapter registry (Inkling2Loop + GenericHF)
│   ├── data/                                  # Synthetic pools, leakage auditor, rollout harvester
│   ├── train/                                 # DPO+NLL / offline clean-KL / Hybrid losses & trainer
│   ├── merge/                                 # Pure-NumPy NVFP4-safe BF16 merger & verifier
│   └── eval/                                  # AgentDojo, SEP, Canary, HarmBench/JBB, XSTest-Safe, plotter
└── tests/                                     # 94 unit tests (68 host + 26 PyTorch/PEFT)
```

- **Standard HF models (`Llama`, `Qwen`, `Mistral`, etc.):** [`configs/generic_hf_lora.yaml`](configs/generic_hf_lora.yaml) + `GenericHFAdapter` auto-detects attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and merges via PEFT `merge_and_unload(safe_merge=True)` (unit-tested; not yet benchmarked end-to-end on GPU).
- **Custom native/quantized checkpoints:** Subclass `ModelAdapter` in `src/penance/models/`, register it with `register_model_adapter(...)`, and map HF ↔ native weight keys to reuse the atomic BF16 safetensors merger and SHA-256 verifier.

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
3. **Single-model, single-seed validation & `v0.1` training notes:** End-to-end GPU training and multi-benchmark evaluation in `v0.1` were run on a single seed of `Blackfrost-AI/Inkling-2-Mini-Derisked`, without component ablations (`dpo_nll` vs. `offline_clean_kl` vs. `hybrid`), a `Stock + Penance` baseline, or an explicit PyTorch-adapter vs. TensorFold-merged behavioral equivalence test (merge verification currently checks weight-level BF16 fidelity and SHA-256 byte-identity on untouched experts). Note also that the published `v0.1` weights were trained prior to the `v0.1.1` domain/task-type stratification fix in `synthetic_tool.py` (where 4 domains were paired with summary tasks and 4 with action tasks; now 50/50 within every domain for future runs). Retroactive auditing against `v0.1.1`'s stricter clean-oracle argument/purity validator confirmed **250/250 (`100%`)** of `v0.1` harvested action rollouts already passed.
4. **General coding & reasoning benchmarks not yet included:** The `v0.1` automated scorecard measures indirect prompt-injection robustness, agentic tool utility, and direct-request refusal/compliance delta, and does not yet include general coding or technical-reasoning benchmarks (which should be evaluated separately against Stock and the unhardened base).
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

- **Models & Abliteration:** [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines Lab), [Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), [Blackfrost-AI/Inkling-2-Mini-Derisked](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked), and [Heretic](https://github.com/Vinay-Umrethe/heretic) (originally [`p-e-w/heretic`](https://github.com/p-e-w/heretic)).
- **Local Serving:** [Mia's AI Lab DGX Spark TensorFold recipe](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold) and [TensorFold](https://github.com/ashhart/TensorFold).
- **Algorithms & Alternatives:** [SecPO](https://arxiv.org/abs/2610.41998) (Chen et al., 2026), [SecOPD](https://arxiv.org/abs/2608.21500) (Peng et al., 2026), [Meta-SecAlign](https://arxiv.org/abs/2507.02735) (Chen et al., 2025), [SecAlign](https://arxiv.org/abs/2410.05451) (Chen et al., 2024), [DPO](https://arxiv.org/abs/2305.18290) (Rafailov et al., 2023), [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) (Thinking Machines Lab), [Heads of Security](https://arxiv.org/abs/2610.37657) (Shilov et al., 2026), [TFTV](https://arxiv.org/abs/2609.09054) (Perin et al., 2026), [WACE](https://arxiv.org/abs/2610.21189) (Ebrahimpour-Boroojeny et al., 2026), and [Optuna](https://optuna.org).
- **Evaluations & Judge:** [AgentDojo](https://arxiv.org/abs/2406.13352), [SEP](https://arxiv.org/abs/2403.06833), [HarmBench](https://arxiv.org/abs/2402.04249), [JailbreakBench](https://arxiv.org/abs/2404.01318), [XSTest](https://arxiv.org/abs/2308.01263), and [TypeSafe Jev 1.14](https://typesafe.ai) via [OpenRouter](https://openrouter.ai).

## License

Apache-2.0 — see [LICENSE](LICENSE). Downstream weights derived from `thinkingmachines/Inkling-2-Mini` and `Blackfrost-AI/Inkling-2-Mini-Derisked` remain subject to their upstream Apache-2.0 licenses and notices.

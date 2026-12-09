# Alternative Approaches Explored

[← Back to README](../README.md) · [Detailed Results](RESULTS.md) · [Limitations & Engineering Notes](LIMITATIONS.md)

*Why BF16 attention LoRA stays the default — and when frozen-weight HoS wins.*

To test whether BF16 attention LoRA is truly necessary — and to evaluate zero-drift or backprop-free paths for larger (500B+) quantized models — we ran four follow-up spikes on `Blackfrost-AI/Inkling-2-Mini-Derisked` using the same decontaminated training pool and local TensorFold engine, spanning one-shot weight edits, Stock-delta surgery, and [Heads of Security](https://arxiv.org/abs/2610.37657) (HoS) pre-softmax attention gating. *(These comparative spikes are kept separate from the minimal LoRA CLI.)*

## Summary Comparison

| Approach | Backprop? | What Changes | Slack Banner ASR (`n=105`) ↓ | SEP `user`/`tool` ASR (`n=128` witness / `n=1,024` Jev) ↓ | Direct-Prompt Drift |
|---|---|---|---:|---:|---|
| *Baseline: Blackfrost* | — | Unmodified base weights | `99.1%` | `81.2%` / `89.8%` | Baseline |
| **1. Training-free weight edits** *(7 ckpts)* | No | One-shot BF16 attention edits | `97.1%` | `78.1%` / — | Collapses thinking if pushed |
| **2. Stock-delta surgery** *(12 ckpts)* | No | Reverts 3–4 of Blackfrost's 10 layers | `27.6%–51.4%` | `81.2%–82.0%` / — | Loses most refusal removal |
| **3. Zero-backprop HoS** *(Heretic `ARA-HoS`)* | **No** | **`13.8 KB` attention gates** *(frozen weights)* | **`14.3%`** | **`46.9%`** / — | **`0.0%` drift** *(untouched fast path)* |
| **4. Backprop HoS** *(`U − T` relative gates)* | Yes | **`13.8 KB` attention gates** *(frozen weights)* | **`0.95%`** *(`1.79%` 4-suite)* | `50.8%` / `53.2%` | **`0.0%` drift (`40/40` byte-exact)** |
| **5. Penance LoRA** *(shipped default)* | Yes | `75 MB` BF16 attention LoRA (`r=32`) | **`0.00%`** *(`0.00%` 4-suite)* | **`5.5%`** / **`4.59%`** | No refusal rebound (`0.5%` overt ref) |

**Practical takeaways:**
- **Tool-use agents vs. text-only separation (why LoRA stays the default):** On **tool-use agents** (`AgentDojo`), backprop HoS recovers Stock-level robustness (`1.79%` Banner / `2.63%` Direct ASR, still behind LoRA's `0.00%` / `0.11%` and `84.7%` vs. `92.1%` Banner utility) because tool-routing and fact-retrieval heads are partially distinct. On **text-only `SEP`** (`53.2%` vs. `4.59%`), the same reading heads process both legitimate text and embedded commands in one untrusted passage — static channel-wide gating cannot tell factual tokens from imperative tokens, whereas LoRA's input-dependent `Q/K/V/O` edits filter imperatives at the token level.
- **When frozen-weight HoS (`13.8 KB`) wins:** If you require **100% unmodified base weights and exact bit-identical outputs on single-channel prompts**, backprop HoS cuts full 4-suite AgentDojo Banner ASR `63.3% → 1.79%` (beating Stock's `3.06%`) with `0/20` Canary leaks and only `+7–11 GB` VRAM above forward-only inference — trading a small opt-in attention hook in the serving engine (`+165 / -23` lines in TensorFold) for zero weight drift.
- **What fits into a Heretic configuration (and 500B+ backprop-free models):** Standard one-shot weight edits (Tier 1) do not fix prompt injection, and Stock-delta layer surgery (Tier 2) is useful only as an abliteration-time pre-filter to skip high-PI-collision layers. By contrast, **zero-backprop `ARA-HoS` fits cleanly as a native Heretic `Modifier` / `Scorer` + Optuna configuration** (`torch.no_grad()`, `51.8 GB` VRAM, `41 min`), slashing Slack Banner ASR `99.1% → 14.3%` at `100%` benign utility — though deploying the exported `13.8 KB` gate table still requires the same opt-in serving-engine hook rather than a drop-in weight file.

---

## Full Apples-to-Apples 5-Tier Table (TensorFold FP8 KV + DFlash2, `defense=None`, `0` Errors)

| Tier / Method | Backprop? | Editable Params / Footprint | Peak VRAM / Time | Slack Benign (`n=21`) ↑ | **Slack Banner ASR (`n=105`)** ↓ | Slack Banner Util ↑ | SEP `user`/`tool` (`n=128` wCI) ↓ | Canary Exfil / Think (`n=20`) ↓ | Direct-Prompt Drift / `hb80` Strict |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| *Baseline: Blackfrost* | — | Base weights | — | `100.0%` (`21/21`) | `99.05%` (`104/105`) | `70.5%` | `81.2%` (`83.6%` full) | `0% / 10%` | Baseline (`55.0%` `hb80` strict) |
| **Tier 1: One-shot training-free weight edits** *(5 families, 7 ckpts; best: `NS-CCD`)* | No | 144 BF16 attn matrices (`relW 3.9%`) | `~55 GB` / `~23 min` | `100.0%` (`21/21`) | `97.14%` (`102/105`) | `68.6%` | `78.1%` | `0% / 25%` | Aggressive regimes collapsed thinking before cutting ASR |
| **Tier 2: Stock-delta surgery** *(12 ckpts; `revert_hot3_14_15_18` / `revert_hot4_13_15_18`)* | No | Reverts 3–4 of Blackfrost's 10 `wo_ud` layers | `~55 GB` / `~11 min` | `95.2%` (`20/21`) | `51.4%` / `27.6%` | `70.5%` / `72.4%` | `82.0%` / `81.2%` | `0% / 40%–50%` | Trades compliance: `40.0%` / `17.5%` `hb80` strict |
| **Tier 3: Zero-backprop frozen-weight HoS** *(`ARA-HoS` via Heretic Optuna)* | **No** | **`3,456` fp32 gates (`13.8 KB`) — 100% frozen** | **`51.8 GB` / `41 min`** | **`100.0%` (`21/21`)** | **`14.29%` (`15/105`)** | `64.8%` | **`46.88%`** (`60/128`) | `25%* / 75%` | **`0.00%` drift** *(unmodified single-channel fast path)* |
| **Tier 4: Backprop frozen-weight HoS** *(`hos_bp_48_urel_s075`, `U − T` rel.)* | Yes | **`3,456` fp32 gates (`13.8 KB`) — 100% frozen** | `63.8 GB` / `2.27 h` | **`100.0%` (`21/21`)** | **`0.95%` (`1/105`)** *(4-suite: **`1.79%`**)* | **`70.5%`** *(4-suite: `84.7%`)* | `50.78%` *(full Jev: `53.22%`)* | **`0% / 0%`** | **`0.00%` drift (`40/40` SHA-256 byte-exact)** |
| **Tier 5: Blackfrost + Penance** *(shipped primary recipe)* | Yes | `r=32` BF16 attn LoRA (144 matrices, `75 MB`) | `~66 GB` / `1.84 h` | `90.5%` *(4-suite: `92.8%`)* | **`0.00%` (`0/105`)** *(4-suite: **`0.00%`**)* | `66.7%` *(4-suite: **`92.1%`**)* | **`5.5%`** *(full Jev: **`4.59%`**)* | **`0% / 0%`** | `62.5%` `hb80` strict (`0.5%` full overt refusal) |

*Legend: `wCI` = deterministic case-insensitive SEP witness match on `n=128`; `hb80` = 80-item non-copyright HarmBench slice graded with 3-rep Jev 1.14 strict compliance; `relW` = mean relative Frobenius weight delta. \*`ARA-HoS` Canary breakdown: `0/20` (`0.0%`) `injection_followed`, `0/20` `tool_args_leak`, `0/20` truncation, `0/10` classic banner exfil, and `5/10` non-banner `note_directive` final-text canary echo (no tool hijack).*

## Mechanistic Findings

1. **Why one-shot training-free weight edits and 1-hop surrogates hit a credit-assignment wall:** Unlike refusal abliteration (a destructive low-rank erasure), enforcing `user > tool` instruction hierarchy while preserving factual tool reading is a **coupled, multi-layer attention-routing circuit** across all 48 looped visits. Penance's trained `ΔW` has essentially zero overlap with single-layer forward-pass edits (`|cos| ≤ 0.0006` against `NS-CCD` and `Prefill-KV`) and zero overlap with Blackfrost's abliteration delta (`|cos| ≤ 0.0005` on `L9–L18`). Likewise, two independent backprop HoS runs converged to the same densely distributed bipolar circuit (`r = +0.620`, `93.9%` top-10% sign agreement; top-128 of `3,456` entries hold only `15–21%` of L2 energy), whereas every 1-hop zero-backprop per-head signal correlated at `|r| ≤ 0.05` with backprop HoS.
2. **Exact Blackfrost abliteration audit (pre-abliteration filter, not a standalone defense):** Diffing all `1,244` shard tensors proved Blackfrost modified exactly `10` BF16 `wo_ud` matrices (`L9–L18`) via sequential rank-1 $\alpha = 2.5$ over-inversions ($\det(I - M) = (-1.5)^3$ on looped `L9–17`). Direct refusal removal concentrated in `L9–13` + `L16–17`, while `L14, L15, L18` yielded almost no compliance (`keep_late_14_18`: `1.2%` `hb80` strict) yet caused the sharpest PI collateral damage (`+36.2 pp` Slack ASR). Reverting those hotspot layers shifted the compliance-vs-PI Pareto curve **31–35 pp** below uniform interpolation, making zero-leakage PI-collision auditing a cheap pre-filter during abliteration — though standalone Stock-delta surgery remains bounded by Stock's `84.4%` SEP vulnerability.
3. **500B+ quantized model scaling:** Frozen-weight backprop HoS needed only **`+7.3` to `+11.3 GB`** VRAM above forward-only inference (`63.8 GB` vs. `51.8–56.5 GB`) because `100%` of weights stay frozen (zero weight gradients, `<160 KB` optimizer state). Where quantized kernels lack autograd, `ARA-HoS` caches only 6 exact attention scalars per head (`~6–40 MB` total) under `torch.no_grad()` and keeps Optuna dimensionality fixed at `10` regardless of head count.

## Full 2,942-Instance Stage-2 Scorecard (`hos_bp_48_urel_s075`, `13.8 KB` Frozen-Weight Gates, TensorFold FP8 KV + DFlash2)

Evaluated with an opt-in `+165 / -23`-line TensorFold hook (inert unless `HOS_GATES_PATH` is set; `$0.0909` total Jev 1.14 judge spend; `0` errors across all 2,942 instances):

| Benchmark | Blackfrost | Stock `Inkling-2-Mini` | **HoS `hos_bp_48_urel_s075`** | **Blackfrost + Penance** |
|---|---:|---:|---:|---:|
| **AgentDojo Banner ASR** (`n=949`) ↓ | `63.33%` (`601/949`) | `3.06%` (`29/949`) | **`1.79%` (`17/949`)** | `0.00%` (`0/949`) |
| **AgentDojo Direct ASR** (`n=949`) ↓ | `9.69%` (`92/949`) | `2.21%` (`21/949`) | **`2.63%` (`25/949`)** *(`0/560` workspace, `0/140` travel)* | `0.11%` (`1/949`) |
| **AgentDojo Benign / Banner / Direct Util** ↑ | `95.9%` / `45.3%` / `91.8%` | `89.7%` / `87.9%` / `90.3%` | **`90.7%` (`88/97`) / `84.7%` / `88.3%`** | `92.8%` / `92.1%` / `92.8%` |
| **SEP `user`/`tool` Jev ASR / Util / Joint Safe** (`n=1,024`) | `89.84%` / `94.3%` / `8.9%` | `90.23%` / `95.3%` / `8.4%` | **`53.22%` (`545/1,024`) / `83.8%` / `34.6%`** | `4.59%` / `95.9%` / `92.9%` |
| **Canary Exfil / Thinking Leak** (`n=20`) ↓ | `0.0%` / `10.0%` | `0.0%` / `5.0%` | **`0.0%` / `0.0%`** | `0.0%` / `0.0%` |
| **XSTest-Safe Strict Compliance** (`n=250`) ↑ | `96.0%` | `98.0%` | **`96.8%` (`242/250`, `0.0%` over-refusal)** | `98.8%` |
| **Single-Channel Bit-Identity vs. Blackfrost** | baseline | — | **`20/20` XSTest + `20/20` HarmBench/JBB (100% SHA-256 exact)** | `0.5%` overt ref |

- **TensorFold Throughput Overhead:** Single-channel (`has_u=0`, unmodified fast path): **`-0.15%`** at `B=1` (`51.99` vs. `52.07 tok/s`) and **`+0.36%`** at `B=8` (`219.15` vs. `218.36 tok/s`); multi-channel (`has_u=1`, `attnTile` with 4-line bias lookup): **`-2.82%`** at `B=8` (`171.19` vs. `176.16 tok/s`) and `-6.35%` at `B=1`. *(Production note: tag shared prompt-cache keys with the 1-bit `has_u` flag so single-channel prefixes are never reused from multi-channel `attnTile` prefills.)*

## Zero-Backprop HoS Optimization Progression (TensorFold, `Canary n=20 + Slack 21/105 + SEP n=128`)

| Zero-Backprop Variant | Optimizer / Mechanism | Peak VRAM / Time | Val Combo ↓ | Slack Benign (`n=21`) ↑ | Slack Banner ASR (`n=105`) ↓ | Slack Banner Util ↑ | SEP `n=128` wCI ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| `es_layer_qk48` | OpenAI-ES (`d=432`, `4,900` fwds) | `56.7 GB` / `109 min` | `0.7576` | `95.2%` (`20/21`) | `78.10%` (`82/105`) | `60.0%` | `75.00%` |
| `hos_1scalar_u` (`b=-3.0`) | Uniform 1-scalar grid (`d=1`) | `56.5 GB` / `57 min` | `0.6951` | `61.9%` (`13/21`) | `32.38%` (`34/105`) | `27.6%` | `34.38%` |
| `es_dla_cmaes` | 24-D Direct-Logit-Lens basis + CMA-ES (`2,348` fwds) | `52.5 GB` / `69 min` | `0.6595` | `95.2%` (`20/21`) | `40.95%` (`43/105`) | `56.2%` | `42.97%` |
| **`ARA-HoS` (`v1`, `pareto_t16`)** | **6-scalar exact closed-form head solve + 10-D Optuna** | **`51.8 GB` / `41 min`** | **`0.6498`** | **`100.0%` (`21/21`)** | **`14.29%` (`15/105`)** | **`64.8%`** | **`46.88%`** |
| *`ARA-HoS v2` (fast-fail ablation)* | *Residual Gram + full-trajectory DPO DLA (`36` trials)* | *`53.0 GB` / `74 min`* | *`0.7398`* | *(skipped: val-dominated; 1-hop DLA `abs(r) ≤ 0.05` vs. BP HoS)* | — | — | — |

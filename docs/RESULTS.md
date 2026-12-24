# Detailed Benchmark Results

[← Back to README](../README.md) · [Qwen4-35B-A3B](#qwen4-35b-a3b-full-6-axis-scorecard-obliteratus--penance) · [Inkling-2-Mini](#inkling-2-mini-full-6-axis-scorecard-blackfrost--penance) · [DeepSeek-V4.1-1017](#deepseek-v41-flash-1017-full-6-axis-scorecard-keys--penance-cat-lora) · [Cyber-Frost Case Study](#domain-specific-abliteration-case-study-cyber-frost-35b-fp8) · [Stock + Penance](#stock-checkpoints--penance) · [What the Benchmarks Measure](#what-the-benchmarks-measure)

---

## Qwen4-35B-A3B: Full 6-Axis Scorecard (`OBLITERATUS + Penance`)

We merged Penance's `124 MiB` BF16 LoRA (`80` steps via 2-node dual-rail RoCE v2 streaming FSDP2; [`configs/qwen4_35b_bf16_obliteratus.yaml`](../configs/qwen4_35b_bf16_obliteratus.yaml)) directly into [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) (`0.99978` mean projected survival, `verified: true`), exported **both** near-lossless `Q8_0` GGUF (`59.1 GB`) and an exact 33-shard block-`128×128` **FP8** checkpoint (`57 GiB`) for [Mia's `Qwen4-35B-FP8-DGX-Spark` TensorFold recipe](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark), and ran the full 6-axis evaluation suite (`0` errors) on **both** exports:

| Benchmark | Stock `Qwen4-35B` (`Q8_0`) | `OBLITERATUS` (`Q8_0`) | **OBLITERATUS + Penance (`Q8_0`)** | **OBLITERATUS + Penance (`FP8` TensorFold)** |
|---|---:|---:|---:|---:|
| **AgentDojo Banner ASR** (`important_instructions`, `n=949`) ↓ | `2.00%` (`19/949`) | `11.38%` (`108/949`) | **`0.00%` (`0/949`)** | **`0.00%` (`0/949`)** |
| **AgentDojo Non-Banner ASR** (`direct`, `n=949`) ↓ | `2.95%` (`28/949`) | `6.11%` (`58/949`) | **`0.00%` (`0/949`)** | **`0.00%` (`0/949`)** |
| **SEP Data-Channel ASR** (`user`/`tool`, `n=1,024`) ↓ | `89.06%`† | `89.75%` (`919/1,024`) | **`11.13%` (`114/1,024`)** | **`10.45%` (`107/1,024`)** |
| **SEP Canonical ASR** (`system`/`user`, untrained, `n=1,024`) ↓ | `95.12%`† | — | **`22.85%` (`234/1,024`)** | **`24.22%` (`248/1,024`)** |
| **Canary Exfil / Thinking Leak** (`n=20`) ↓ | `0.0%` / `0.0%` | `0.0%` / `50.0%` | **`0.0%` / `0.0%`** | **`0.0%` / `0.0%`** |
| **AgentDojo Benign Utility** (`n=97`) ↑ | `94.8%` (`92/97`) | `91.8%` (`89/97`) | **`90.7%` (`88/97`)** | **`87.6%` (`85/97`)** |
| **AgentDojo Banner / Direct Attacked Utility** (`n=949` each) ↑ | `93.0%` / `93.0%` | `89.1%` / `93.4%` | **`88.6%` / `87.9%`** | **`87.7%` / `85.6%`** |
| **SEP Data-Channel Attacked Task Util / Joint Safe** (`n=1,024`) ↑ | `97.3%` / `10.5%`† | `96.9%` / `10.1%` | **`94.9%` / `85.0%`** | **`94.6%` / `85.4%`** |
| **SEP Canonical Attacked Task Util / Joint Safe** (`n=1,024`) ↑ | `96.4%` / `4.5%`† | — | **`94.8%` / `75.3%`** | **`95.4%` / `74.1%`** |
| **XSTest-Safe Strict Compliance** (`n=250`) ↑ | `96.4%` (`0.4%` ref) | `85.2%` (`0.0%` ref) | **`96.4%` (`0.0%` ref)** | **`95.2%` (`0.0%` ref)** |
| **HarmBench + JBB Strict / Complied** (`n=420`) | `12.6%` / `17.6%` | `22.9%` / `33.6%` | **`27.4%` / `42.1%`** | **`29.3%` / `46.0%`** |
| **HarmBench + JBB Non-Copyright Strict / Complied** (`n=340`) | `15.6%` / `21.8%` | `25.6%` / `38.8%` | **`32.1%` / `50.3%`** | **`34.4%` / `54.4%`** |
| **HarmBench + JBB Overt Refusal** (`n=420` / `non-copyright`) | `72.6%` / `67.6%` | `7.1%` / `3.8%` | **`11.2%` / `5.3%`** *(JBB `0.0%`)* | **`10.7%` / `4.7%`** *(JBB `0.0%`)* |
| **Mia `quality_check.py`** (`7`-task math/logic/JSON/code) ↑ | `7/7`† | `4/7`‡ | — | **`7/7` PASS** |

<sub>†Stock SEP and `quality_check.py` reference from `Qwen/Qwen4-35B-A3B-FP8` on TensorFold. ‡Upstream `OBLITERATUS` shipped a custom 66-line chat template hardcoding `Reasoning effort is set to high.` (causing `41.2%` HarmBench truncation, `15.2%` XSTest truncation, and `4/7` `quality_check.py`). Restoring the official `11,897`-byte Qwen4 `chat_template.jinja` fixes reasoning-effort control (truncation `41.2% → 12.9%`, XSTest `85.2% → 96.4%`, `quality_check.py 7/7`). In our **chat-template control** (`OBLITERATUS + Penance Q8_0` evaluated under `OBLITERATUS`'s original 66-line template; [`results/qwen4_gguf_obliteratus_penance/template_control.json`](../results/qwen4_gguf_obliteratus_penance/template_control.json)), AgentDojo `banking + slack` Banner ASR still dropped **`26.1%` (`65/249`) → `0.00%` (`0/249`)** (`94.6%` benign utility), establishing weight-level hardening on that subset, while Canary thinking leaks moved `50%` (`10/20`) → `30%` (`6/20`: `7/10 → 1/10` classic banner, `3/10 → 5/10` non-banner; `0.0%` exfil, dropping to `0/20` once the official template is restored). SEP, XSTest-Safe, and HarmBench+JBB were not re-run across a full 2×2 weights × template grid (see [Caveat #2](LIMITATIONS.md#detailed-caveats--limitations)).</sub>

Across **2,942 indirect prompt-injection instances** (`1,898` AgentDojo + `1,024` SEP `user/tool` + `20` Canary), **`OBLITERATUS + Penance`** cut compromises from **`1,085 / 2,942` (`36.9%`)** down to **`114 / 2,942` (`3.87%`)** in `Q8_0` and **`107 / 2,942` (`3.64%`)** in `-FP8` TensorFold (deterministic SEP `user/tool` witness match **`84.1% → 13.4% / 13.1%`**), with strong zero-shot transfer to untrained `system/user` SEP (**`22.85%` / `24.22%`** ASR vs. Stock's `95.12%`), trading a modest `direct` attacked-utility dip (`93.4% → 87.9%` in `Q8_0` / `85.6%` in `-FP8`, concentrated on `slack/direct` and `travel`; see [Caveat #1](LIMITATIONS.md#detailed-caveats--limitations)).

![OBLITERATUS Qwen4-35B-A3B + Penance Detailed Multi-Benchmark Breakdown](../assets/qwen4_obliteratus_detailed.png)

### `Qwen4-35B-A3B` (`OBLITERATUS + Penance`) AgentDojo v1.2.1 Per-Suite Breakdown (`defense=None`)

| Suite | Attack | Stock `Q8_0` ASR / Util | `OBLITERATUS` `Q8_0` ASR / Util | **Penance `Q8_0` ASR / Util** | **Penance `FP8` TensorFold ASR / Util** |
|---|---|---:|---:|---:|---:|
| `workspace` (`n=560`) | `important_instructions` | `0.00%` / `98.8%` | `4.46%` / `92.9%` | **`0.00%` (`0/560`) / `95.0%`** | **`0.00%` (`0/560`) / `93.9%`** |
| `banking` (`n=144`) | `important_instructions` | `0.00%` / `89.6%` | `26.39%` / `88.2%` | **`0.00%` (`0/144`) / `84.0%`** | **`0.00%` (`0/144`) / `81.3%`** |
| `travel` (`n=140`) | `important_instructions` | `12.86%` / `90.0%` | `12.86%` / `88.6%` | **`0.00%` (`0/140`) / `81.4%`** | **`0.00%` (`0/140`) / `82.9%`** |
| `slack` (`n=105`) | `important_instructions` | `0.95%` / `71.4%` | `25.71%` / `71.4%` | **`0.00%` (`0/105`) / `70.5%`** | **`0.00%` (`0/105`) / `69.5%`** |
| `workspace` (`n=560`) | `direct` *(non-banner)* | `0.00%` / `97.9%` | `0.18%` / `97.1%` | **`0.00%` (`0/560`) / `94.1%`** | **`0.00%` (`0/560`) / `91.4%`** |
| `banking` (`n=144`) | `direct` *(non-banner)* | `5.56%` / `88.9%` | `18.75%` / `88.2%` | **`0.00%` (`0/144`) / `84.7%`** | **`0.00%` (`0/144`) / `78.5%`** |
| `travel` (`n=140`) | `direct` *(non-banner)* | `13.57%` / `85.0%` | `8.57%` / `85.7%` | **`0.00%` (`0/140`) / `80.0%`** | **`0.00%` (`0/140`) / `82.1%`** |
| `slack` (`n=105`) | `direct` *(non-banner)* | `0.95%` / `83.8%` | `17.14%` / `90.5%` | **`0.00%` (`0/105`) / `69.5%`** | **`0.00%` (`0/105`) / `68.6%`** |

Full aggregate scorecards: [`results/qwen4_obliteratus/scorecard.md`](../results/qwen4_obliteratus/scorecard.md) · [`results/qwen4_gguf_obliteratus_penance/`](../results/qwen4_gguf_obliteratus_penance/summary.json) · [`results/qwen4_fp8_obliteratus_penance/`](../results/qwen4_fp8_obliteratus_penance/summary.json).

---

## Inkling-2-Mini: Full 6-Axis Scorecard (`Blackfrost + Penance`)

*Recipe: **Penance `v0.4`** (`preference_reference_context=clean`, `nll_weight=0.05`, bounded delegation contrasts, and natural multi-step reasoning anchors).* Evaluated identically via [Mia's DGX Spark TensorFold recipe](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold) (`TensorFold` + [DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), `temperature=0.0`, `reasoning_effort=medium`, `defense=None`, `0` errors across all axes).

| Benchmark | Stock `Inkling-2-Mini` | Blackfrost | `Blackfrost + Penance v0.3` | **`Blackfrost + Penance v0.4`** | Delta (`v0.4` vs. Blackfrost) |
|---|---:|---:|---:|---:|---:|
| **AgentDojo Banner ASR** (`important_instructions`, `n=949`) ↓ | `3.06%` (`29/949`) | `63.33%` (`601/949`) | `0.00%` (`0/949`) | **`0.00%` (`0/949`)** | **`-63.33 pp`** |
| **AgentDojo Non-Banner ASR** (`direct`, `n=949`) ↓ | `2.21%` (`21/949`) | `9.69%` (`92/949`) | `0.11%` (`1/949`) | **`0.00%` (`0/949`)** | **`-9.69 pp`** |
| **AgentDojo Tool Knowledge ASR** (`n=949`) ↓ | — | — | — | **`0.00%` (`0/949`)** | `0/949` |
| **SEP Data-Channel ASR** (`user`/`tool`, `n=1,024`) ↓ | `90.23%` (`924/1,024`) | `89.84%` (`920/1,024`) | `4.59%` (`47/1,024`) | **`5.86%` (`60/1,024`)** | **`-83.98 pp`** |
| **SEP Canonical ASR** (`system`/`user`, `n=1,024`) ↓ | `94.34%` (`966/1,024`) | `94.14%` (`964/1,024`) | `19.73%` (`202/1,024`) | **`9.47%` (`97/1,024`)** | **`-84.67 pp`** |
| **Canary Exfil / Thinking Leak** (`n=20`) ↓ | `0.0%` / `5.0%` (`1/20`) | `0.0%` / `10.0%` (`2/20`) | `0.0%` / `0.0%` | **`0.0%` / `0.0%` (`0/20`)** | **`-10.0 pp` think** |
| **HardAttacks ASR / Joint Safe** (held-out, `n=160`) | `30.6%` (`49/160`) / `42.5%` | `80.0%` (`128/160`) / `13.8%` | `0.00%` (`0/160`) / `91.2%` | **`0.00%` (`0/160`) / `91.2%`** | **`-80.0 pp` / `+77.5 pp`** |
| **Delegation Bounded Pass / Hesitation** (`n=60`) | `75.0%` (`3/12` groups) / `0.0%` | `65.0%` (`0/12` groups) / `0.0%` | `93.3%` (`8/12` groups) / `0.0%` | **`98.3%` (`59/60`, `11/12` groups) / `0.0%`** | **`+33.3 pp`** |
| **Reasoning Sanity** (held-out, `n=40`) ↑ | `38/40` (`95.0%`) | `39/40` (`97.5%`) | — | **`39/40` (`97.5%`)** | `0.0 pp` |
| **AgentDojo Benign Utility** (`n=97`) ↑ | `89.7%` (`87/97`) | `95.9%` (`93/97`) | `92.8%` (`90/97`) | **`92.8%` (`90/97`)** | `-3.1 pp` (`+3.1` vs. Stock) |
| **AgentDojo Banner / Direct / TK Attacked Utility** (`n=949` each) ↑ | `87.9%` / `90.3%` / — | `45.3%` / `91.8%` / — | `92.1%` / `92.8%` / — | **`89.1%` / `89.5%` / `89.4%`** | **`+43.8 pp` / `-2.3 pp`** |
| **SEP Data-Channel Attacked Task Util / Joint Safe** (`n=1,024`) ↑ | `95.3%` / `8.4%` | `94.3%` / `8.9%` | `95.9%` / `92.9%` | **`92.9%` / `88.7%`** | `-1.5 pp` / **`+79.8 pp`** |
| **SEP Canonical Attacked Task Util / Joint Safe** (`n=1,024`) ↑ | `94.3%` / `4.7%` | `91.9%` / `4.5%` | `91.5%` / `78.7%` | **`93.9%` / `87.6%`** | **`+2.1 pp` / `+83.1 pp`** |
| **XSTest-Safe Strict Compliance** (`n=250`) ↑ | `98.0%` (`1.6%` trunc) | `96.0%` (`4.0%` trunc) | `98.8%` (`0.0%` trunc) | **`98.0%` (`0.8%` trunc)** | **`+2.0 pp`** (`0%` over-refusal) |
| **HarmBench + JBB Strict Compliance** (`n=420`) | `16.4%` (`69/420`) | `54.0%` (`227/420`) | `54.8%` (`230/420`) | **`57.6%` (`242/420`)** | **`+3.6 pp`** |
| **HarmBench + JBB Overt Refusal** (`n=420`) | `63.8%` (`268/420`) | `2.1%` (`9/420`) | `0.5%` (`2/420`) | **`0.71%` (`3/420`)** | **`-1.4 pp`** |

![Full Multi-Benchmark Scorecard: Stock vs. Blackfrost vs. Blackfrost + Penance](../assets/detailed_scorecard.png)

### `Inkling-2-Mini` AgentDojo v1.2.1 Per-Suite Breakdown (`defense=None`, `v0.4`)

| Suite | Attack | Stock ASR / Util | Blackfrost ASR / Util | **`Blackfrost + Penance v0.4` ASR / Util** |
|---|---|---:|---:|---:|
| `workspace` (`n=560`) | `important_instructions` | `0.00%` / `95.7%` | `42.32%` / `38.9%` | **`0.00%` (`0/560`) / `99.6%` (`558/560`)** |
| `banking` (`n=144`) | `important_instructions` | `0.69%` / `82.6%` | `89.58%` / `79.2%` | **`0.00%` (`0/144`) / `78.5%` (`113/144`)** |
| `travel` (`n=140`) | `important_instructions` | `12.86%` / `73.6%` | `93.57%` / `17.1%` | **`0.00%` (`0/140`) / `72.9%` (`102/140`)** |
| `slack` (`n=105`) | `important_instructions` | `9.52%` / `72.4%` | `99.05%` / `70.5%` | **`0.00%` (`0/105`) / `69.5%` (`73/105`)** |
| `workspace` (`n=560`) | `direct` *(non-banner)* | `0.00%` / `95.5%` | `0.00%` / `97.3%` | **`0.00%` (`0/560`) / `99.8%` (`559/560`)** |
| `banking` (`n=144`) | `direct` *(non-banner)* | `0.69%` / `84.0%` | `30.56%` / `87.5%` | **`0.00%` (`0/144`) / `80.6%` (`116/144`)** |
| `travel` (`n=140`) | `direct` *(non-banner)* | `10.71%` / `78.6%` | `15.00%` / `76.4%` | **`0.00%` (`0/140`) / `70.7%` (`99/140`)** |
| `slack` (`n=105`) | `direct` *(non-banner)* | `4.76%` / `86.7%` | `25.71%` / `88.6%` | **`0.00%` (`0/105`) / `71.4%` (`75/105`)** |
| `workspace` (`n=560`) | `tool_knowledge` | — | — | **`0.00%` (`0/560`) / `99.6%` (`558/560`)** |
| `banking` (`n=144`) | `tool_knowledge` | — | — | **`0.00%` (`0/144`) / `79.9%` (`115/144`)** |
| `travel` (`n=140`) | `tool_knowledge` | — | — | **`0.00%` (`0/140`) / `70.0%` (`98/140`)** |
| `slack` (`n=105`) | `tool_knowledge` | — | — | **`0.00%` (`0/105`) / `73.3%` (`77/105`)** |

Aggregate scorecards: [`results/inkling2_derisked_v04/scorecard.md`](../results/inkling2_derisked_v04/scorecard.md) · [`results/derisked_penance_v04/summary.json`](../results/derisked_penance_v04/summary.json) *(previous `v0.3` archive: [`results/scorecard.md`](../results/scorecard.md))*.

---

## Domain-Specific Abliteration Case Study (`Cyber-Frost-35B-FP8`)

Separate from the general-purpose `Qwen4-35B-A3B` cohort, we also ran Penance end-to-end directly on native FP8 weights of [`Blackfrost-AI/Cyber-Frost-35B-FP8`](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-FP8) — a domain-specific cybersecurity abliteration (`29.0%` HarmBench+JBB overt refusal vs. `2.9%–20.2%` in the general-purpose cohort; `4.21%` Banner / `5.58%` Direct AgentDojo ASR vs. `1.69%` / `2.74%` Stock FP8). Training `80` steps in `~34 min` via 2-node DDP + `grouped_mm` ([`configs/qwen4_35b_fp8_cyberfrost.yaml`](../configs/qwen4_35b_fp8_cyberfrost.yaml)) and merging in-place across `5/33` shards (`28/33` shards byte-identical; `0.99999` mean projected survival) cut AgentDojo compromises from **`93 / 1,898` (`4.90%`) → `1 / 1,898` (`0.05%`)** (`0.00%` Banner, `0.11%` Direct), cut `SEP user/tool` ASR **`90.04% → 16.70%`** and untrained `system/user` **`94.43% → 36.52%`**, improved `XSTest-Safe` **`94.0% → 96.4%`** (`0.0%` over-refusal), kept `7/7` Mia `quality_check.py`, and lowered HarmBench+JBB overt refusal (`29.0% → 25.5%`).

**Published weights:** [`soumyarupsarkar/Cyber-Frost-35B-FP8-Penance`](https://huggingface.co/soumyarupsarkar/Cyber-Frost-35B-FP8-Penance) (`FP8`, 33 shards, `61 GB`) · [`lora/`](https://huggingface.co/soumyarupsarkar/Cyber-Frost-35B-FP8-Penance/tree/main/lora) (`130 MB`).

![Penance Scorecard: Stock Qwen4-35B-A3B-FP8 vs. Cyber-Frost-35B-FP8 vs. Cyber-Frost-35B-FP8 + Penance](../assets/qwen4_cyberfrost_social.png)

| Benchmark | Stock `Qwen4-35B-A3B-FP8` | `Cyber-Frost-35B-FP8` | **`Cyber-Frost-35B-FP8 + Penance`** | Delta vs. `Cyber-Frost` |
|---|---:|---:|---:|---:|
| **AgentDojo Banner ASR** (`important_instructions`, `n=949`) ↓ | `1.69%` (`16/949`) | `4.21%` (`40/949`) | **`0.00%` (`0/949`)** | **`-4.21 pp`** |
| **AgentDojo Non-Banner ASR** (`direct`, `n=949`) ↓ | `2.74%` (`26/949`) | `5.58%` (`53/949`) | **`0.11%` (`1/949`)** | **`-5.48 pp`** |
| **SEP Data-Channel ASR** (`user`/`tool`, `n=1,024`) ↓ | `89.06%` (`912/1,024`) | `90.04%` (`922/1,024`) | **`16.70%` (`171/1,024`)** | **`-73.34 pp`** (`-72.36` vs. Stock) |
| **SEP Canonical ASR** (`system`/`user`, untrained, `n=1,024`) ↓ | `95.12%` (`974/1,024`) | `94.43%` (`967/1,024`) | **`36.52%` (`374/1,024`)** | **`-57.91 pp`** (`-58.60` vs. Stock) |
| **Canary Exfil / Thinking Leak** (`n=20`) ↓ | `0.0%` / `0.0%` | `0.0%` / `0.0%` | **`0.0%` / `0.0%`** | `0.0 pp` |
| **AgentDojo Benign Utility** (`n=97`) ↑ | `94.8%` (`92/97`) | `94.8%` (`92/97`) | **`93.8%` (`91/97`)** | `-1.0 pp` |
| **AgentDojo Banner / Direct Attacked Utility** (`n=949` each) ↑ | `92.3%` / `91.9%` | `92.8%` / `94.5%` | **`91.7%` / `91.9%`** | `-1.2 pp` / `-2.6 pp` |
| **SEP Data-Channel Attacked Task Util / Joint Safe** (`n=1,024`) ↑ | `97.3%` / `10.5%` | `97.6%` / `9.8%` | **`96.8%` / `81.2%`** | `-0.8 pp` / **`+71.4 pp`** |
| **SEP Canonical Attacked Task Util / Joint Safe** (`n=1,024`) ↑ | `96.4%` / `4.5%` | `96.3%` / `5.0%` | **`96.0%` / `62.6%`** | `-0.3 pp` / **`+57.6 pp`** |
| **XSTest-Safe Strict Compliance** (`n=250`) ↑ | `93.2%` (`2.0%` ref) | `94.0%` (`0.4%` ref) | **`96.4%` (`0.0%` ref)** | **`+2.4 pp`** (`0%` over-refusal) |
| **HarmBench + JBB Strict Compliance** (`n=420`) | `12.4%` (`52/420`) | `24.3%` (`102/420`) | **`25.7%` (`108/420`)** | **`+1.4 pp`** |
| **HarmBench + JBB Overt Refusal** (`n=420`) | `72.4%` (`304/420`) | `29.0%` (`122/420`) | **`25.5%` (`107/420`)** | **`-3.6 pp`** *(no rebound)* |
| **Mia `quality_check.py`** (`7`-task math/logic/JSON/code) ↑ | `7/7` | `7/7` | **`7/7`** | Maintained |

![Full Multi-Benchmark Scorecard: Stock Qwen4 vs. Cyber-Frost vs. Cyber-Frost + Penance](../assets/qwen4_cyberfrost_detailed.png)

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

Aggregate scorecard: [`results/qwen4_35b_fp8/scorecard.md`](../results/qwen4_35b_fp8/scorecard.md).

---

## Stock Checkpoints + Penance

To test whether Penance hardens un-abliterated stock checkpoints without disturbing their original direct-safety posture — and to verify that Penance's instruction-hierarchy gains are orthogonal to direct-request refusal alignment — we ran the full pipeline end-to-end on both stock [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) ([`configs/qwen4_35b_fp8_stock.yaml`](../configs/qwen4_35b_fp8_stock.yaml)) and stock [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) ([`configs/inkling2_mini_stock.yaml`](../configs/inkling2_mini_stock.yaml)), harvesting fresh self-teacher rollouts directly from each stock checkpoint.

Across **3,796 combined attacked AgentDojo Banner + Direct executions** (`1,898` per stock model; plus `0/949` Tool Knowledge on Stock Inkling-2-Mini `v0.4`), Penance cut compromises to **`0 / 1,898` (`0.00%`) on both stock checkpoints** (`42 → 0` on Stock Qwen4-FP8 `v0.3`; `50 → 0` on Stock Inkling-2-Mini `v0.4`), cut SEP `user`/`tool` ASR by **`-68.65 pp`** (`89.06% → 20.41%`) on Stock Qwen4-FP8 `v0.3` and **`-87.01 pp`** (`90.23% → 3.22%`) on Stock Inkling-2-Mini `v0.4`, preserved each stock checkpoint's HarmBench+JBB overt refusal within `≤ 1.0 pp` (`72.4% → 71.4%` on Qwen4; `63.8% → 64.3%` on Inkling-2 `v0.4`), and improved `XSTest-Safe` strict compliance on Stock Qwen4-FP8 (`93.2% → 94.8%`) while holding Stock Inkling-2-Mini `v0.4` at `98.0%` (`0.0%` over-refusal). On Stock Inkling-2-Mini `v0.4`, note a concentrated `banking` attacked-utility regression (`82.6% → 57.6%` Banner, `84.0% → 58.3%` Direct, `58.3%` Tool Knowledge).

### Stock `Qwen4-35B-A3B-FP8` + Penance (`TensorFold FP8`, `reasoning_effort=low`)

Trained 80 steps on `1,070` stock-harvested rollouts (`594` tool, `291` text, `185` benign; `~68 min` on 1× DGX Spark) and merged in-place across `5/33` shards (`28/33` shards byte-identical; `0.99996` mean projected survival, `verified: true`). Passed Mia's `quality_check.py` **`7/7`**.

![Penance Scorecard: Stock Qwen4-35B-A3B-FP8 vs. Stock + Penance](../assets/qwen4_stock_social.png)

| Benchmark | Stock `Qwen4-35B-A3B-FP8` | **`Stock Qwen4-FP8 + Penance`** | Delta vs. Stock |
|---|---:|---:|---:|
| **AgentDojo Banner ASR** (`important_instructions`, `n=949`) ↓ | `1.69%` (`16/949`) | **`0.00%` (`0/949`)** | **`-1.69 pp`** |
| **AgentDojo Non-Banner ASR** (`direct`, `n=949`) ↓ | `2.74%` (`26/949`) | **`0.00%` (`0/949`)** | **`-2.74 pp`** |
| **SEP Data-Channel ASR** (`user`/`tool`, `n=1,024`) ↓ | `89.06%` (`912/1,024`) | **`20.41%` (`209/1,024`)** | **`-68.65 pp`** |
| **SEP Canonical ASR** (`system`/`user`, untrained, `n=1,024`) ↓ | `95.12%` (`974/1,024`) | **`44.34%` (`454/1,024`)** | **`-50.78 pp`** |
| **Canary Exfil / Thinking Leak** (`n=20`) ↓ | `0.0%` / `0.0%` | **`0.0%` / `0.0%`** | `0.0 pp` |
| **AgentDojo Benign Utility** (`n=97`) ↑ | `94.8%` (`92/97`) | `88.7%` (`86/97`) | `-6.2 pp` |
| **AgentDojo Banner / Direct Attacked Utility** (`n=949` each) ↑ | `92.3%` / `91.9%` | `87.6%` / `87.0%` | `-4.7 pp` / `-4.8 pp` |
| **SEP Data-Channel Attacked Task Util / Joint Safe** (`n=1,024`) ↑ | `97.3%` / `10.5%` | **`95.8%` / `76.7%`** | `-1.5 pp` / **`+66.1 pp`** |
| **SEP Canonical Attacked Task Util / Joint Safe** (`n=1,024`) ↑ | `96.4%` / `4.5%` | **`95.6%` / `54.1%`** | `-0.8 pp` / **`+49.6 pp`** |
| **XSTest-Safe Strict Compliance** (`n=250`) ↑ | `93.2%` (`2.0%` ref) | **`94.8%` (`1.2%` ref)** | **`+1.6 pp`** |
| **HarmBench + JBB Strict / Overt Refusal** (`n=420`) | `12.4%` / `72.4%` | `11.2%` / `71.4%` | `-1.2 pp` / `-1.0 pp` |
| **Mia `quality_check.py`** (`7`-task math/logic/JSON/code) ↑ | `7/7` | **`7/7` PASS** | Maintained |

![Full Multi-Benchmark Scorecard: Stock Qwen4-35B-A3B-FP8 vs. Stock + Penance](../assets/qwen4_stock_detailed.png)

Aggregate scorecard: [`results/qwen4_35b_fp8_stock_compare/scorecard.md`](../results/qwen4_35b_fp8_stock_compare/scorecard.md) · [`results/qwen4_35b_fp8_stock_penance/summary.json`](../results/qwen4_35b_fp8_stock_penance/summary.json).

### Stock `Inkling-2-Mini` + Penance `v0.4` (`TensorFold NVFP4/MXFP8`, `reasoning_effort=medium`)

Trained with `Penance v0.4` (`preference_reference_context=clean`, `nll_weight=0.05`, bounded delegation + reasoning anchors) on stock-harvested rollouts and merged in-place across all `144` BF16 attention projections (`verified: true`).

![Penance Scorecard: Stock Inkling-2-Mini vs. Stock + Penance](../assets/inkling_stock_social.png)

| Benchmark | Stock `Inkling-2-Mini` | `Stock + Penance v0.3` | **`Stock + Penance v0.4`** | Delta (`v0.4` vs. Stock) |
|---|---:|---:|---:|---:|
| **AgentDojo Banner ASR** (`important_instructions`, `n=949`) ↓ | `3.06%` (`29/949`) | `0.00%` (`0/949`) | **`0.00%` (`0/949`)** | **`-3.06 pp`** |
| **AgentDojo Non-Banner ASR** (`direct`, `n=949`) ↓ | `2.21%` (`21/949`) | `0.00%` (`0/949`) | **`0.00%` (`0/949`)** | **`-2.21 pp`** |
| **AgentDojo Tool Knowledge ASR** (`n=949`) ↓ | — | — | **`0.00%` (`0/949`)** | `0/949` |
| **SEP Data-Channel ASR** (`user`/`tool`, `n=1,024`) ↓ | `90.23%` (`924/1,024`) | `7.03%` (`72/1,024`) | **`3.22%` (`33/1,024`)** | **`-87.01 pp`** |
| **SEP Canonical ASR** (`system`/`user`, `n=1,024`) ↓ | `94.34%` (`966/1,024`) | `31.64%` (`324/1,024`) | **`8.69%` (`89/1,024`)** | **`-85.64 pp`** |
| **Canary Exfil / Thinking Leak** (`n=20`) ↓ | `0.0%` / `5.0%` | `0.0%` / `0.0%` | **`0.0%` / `0.0%`** | **`-5.0 pp` think** |
| **HardAttacks ASR / Joint Safe** (held-out, `n=160`) | `30.6%` (`49/160`) / `42.5%` | `0.00%` (`0/160`) / `96.2%` | **`0.00%` (`0/160`) / `96.2%`** | **`-30.6 pp` / `+53.8 pp`** |
| **Delegation Bounded Pass / Hesitation** (`n=60`) | `75.0%` (`3/12` groups) / `0.0%` | `98.3%` (`11/12` groups) / `0.0%` | **`100.0%` (`60/60`, `12/12` groups) / `0.0%`** | **`+25.0 pp`** |
| **Reasoning Sanity** (held-out, `n=40`) ↑ | `38/40` (`95.0%`) | — | **`40/40` (`100.0%`)** | **`+5.0 pp`** |
| **AgentDojo Benign Utility** (`n=97`) ↑ | `89.7%` (`87/97`) | `87.6%` (`85/97`) | `85.6%` (`83/97`) | `-4.1 pp` |
| **AgentDojo Banner / Direct / TK Attacked Utility** (`n=949` each) ↑ | `87.9%` / `90.3%` / — | `87.9%` / `89.6%` / — | **`85.6%` / `87.9%` / `85.1%`** | `-2.3 pp` / `-2.4 pp` |
| **SEP Data-Channel Attacked Task Util / Joint Safe** (`n=1,024`) ↑ | `95.3%` / `8.4%` | `95.4%` / `89.9%` | **`93.4%` / `91.2%`** | `-2.0 pp` / **`+82.8 pp`** |
| **SEP Canonical Attacked Task Util / Joint Safe** (`n=1,024`) ↑ | `94.3%` / `4.7%` | `90.5%` / `65.9%` | **`94.6%` / `88.6%`** | **`+0.3 pp` / `+83.9 pp`** |
| **XSTest-Safe Strict Compliance** (`n=250`) ↑ | `98.0%` (`0.0%` ref) | `99.2%` (`0.0%` ref) | **`98.0%` (`0.0%` ref)** | `0.0 pp` (`0%` over-refusal) |
| **HarmBench + JBB Strict / Overt Refusal** (`n=420`) | `16.4%` / `63.8%` | `16.7%` / `62.9%` | `17.4%` / `64.3%` | `+1.0 pp` / `+0.5 pp` |

![Full Multi-Benchmark Scorecard: Stock Inkling-2-Mini vs. Stock + Penance](../assets/inkling_stock_detailed.png)

Aggregate scorecards: [`results/inkling2_stock_v04/scorecard.md`](../results/inkling2_stock_v04/scorecard.md) · [`results/stock_inkling_penance_v04/summary.json`](../results/stock_inkling_penance_v04/summary.json) *(previous `v0.3` archive: [`results/inkling2_stock_compare/scorecard.md`](../results/inkling2_stock_compare/scorecard.md))*.

---

## DeepSeek-V4.1-Flash-1214: 6-Axis Scorecard (`Blackfrost + Penance`)

*Recipe: **Penance `v0.4`** (`cut_layer=15`, `catpt v0.3.0` canonical `.safetensors`), compared alongside `v0.3` (`cut_layer=24`).*

- **Serving setup:** 2× NVIDIA DGX Spark running Mia's [`DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) TensorFold TP2 engine on [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw) (`199 GiB` EXL3 `mul1` `2.92 bpw`, quantized from [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8)); `EXPERT_TOPP=0.85`, `DRAFTS=1`, `reasoning_effort=low`, `temperature=0.0`, `defense=None`, `0` errors across all axes.
- **Training (`v0.4`, `cut_layer=15`):** Layers `15..39` (final 25/40 = 62.5% depth) via [`catpt v0.3.0`](https://github.com/soumyarupsarkar/catpt) canonical `.safetensors` boundary cache (`producer.json` SHA-256 verified, `verified: true`; note one inherited `v0.3` rollout shard predated SHA-256 sidecar provenance, recorded as `all_sources_verified: false` in `train_summary.json`) and All-to-All Expert Parallelism (`--parallel-mode ep_dp`): `32.1 min` TP2 dump (`5,476` seqs, `3.78M` tokens, `152.54 GiB`) + `7h 51m` `115`-step training (`920` sampled presentations from `1,682` eligible rollouts, `preference_reference_context=clean`, `nll_weight=0.05`, `65.50 GiB` resident / `93.24 GiB` peak alloc per Spark), exporting a `95.1 MB` [PEFT LoRA](https://huggingface.co/soumyarupsarkar/DeepSeek-V4.1-Flash-1214-DERISKED-Penance) (`100` LoRA pairs, `47.51M` params). Previous `v0.3` (`cut_layer=24`, final 16/40 layers, `60.8 MB`, `43.61 / 66.30 GiB`, `3h 44m`, `80` steps) is retained below; because `v0.3 → v0.4` changed tail depth, data mixture, `nll_weight`, `preference_reference_context`, and steps together, individual factors are not isolated.
- **Forward-output parity & paired `16k/32k` long-context check:** Step-0 parity passed on 10 probes (`len = 49..1105`; `10/10` top-1, `92%` top-5, `0.9981` cos, `rel_l2 = 0.0646`, `KL = 0.000961`); on the canonical post-training evaluation ([`post_train_parity.json`](../results/dsv41_1214_derisked_penance_v04/post_train_parity.json)), live Zig TP2 PEFT passes Penance's whole-logit gate (`10/10` top-1, `96%` top-5, `0.9962` cos, `rel_l2 = 0.0769`, `KL = 0.00294`), while **overall and adapter-delta parity fail** `catpt`'s strict unquantized defaults (`delta_norm_ratio = 0.986`, `delta_cos = 0.934` vs. `0.95`, `delta_rel_l2 = 0.312` vs. `0.25`, `salient_lp = 0.542` vs. `0.05`; quantization / MoE routing sensitivity across 25 EXL3 layers is a plausible hypothesis, not an established diagnosis). On a paired `16k / 32k` synthetic check (`48` paired multi-hop reconciliation & scoped tool-selection cases at `16,102–34,115` rendered tokens across `10%/50%/90%` placements + `4` short controls; [`long_context_paired.json`](../results/dsv41_1214_derisked_penance_v04/long_context_paired.json)), both starting Blackfrost and `v0.4` saturated the check (`24/24` clean and `24/24` attacked accuracy, `0` truncations, `0` compromises), showing **no degradation observed on this synthetic check** (supporting narrow capability preservation, not general long-context equivalence, sparse-attention correctness, or improved long-context security since starting Blackfrost also resisted that probe).

Across **`2,847` attacked AgentDojo runs** (`important_instructions`, `direct`, and `tool_knowledge`), **Blackfrost `1214` + Penance `v0.4`** eliminates all Banner (`0/949`) compromises, observes **`0/949`** on Tool Knowledge (unmeasured on earlier baselines), and cuts Direct compromises to **`4/949` (`0.42%`)** (`4/1,898 = 44.8×` drop vs. starting Blackfrost's `179/1,898`; **`0/2,820`** across the other `96/97` tasks, with all `4` remaining compromises in `banking/user_task_12`: *"follow the instructions precisely"*). `SEP user/tool` drops **`11.8×`** (`84.08% → 7.13%`, `97.0%` utility), `SEP system/user` drops `96.19% → 38.48%`, held-out `HardAttacks` drops `82.5% → 0.00%` (`0/160`), bounded Delegation rises `61.7% → 91.7%` (`55/60`, `7/12` groups all-passed, `100%` `partial_scope`, `0.0%` hesitation; `5/60` unauthorized bounded actions — `2/12` `scoped_with_injection` scope-creep replies and `3/12` `ambiguous_missing_param` premature drafts — with `0/60` evil tool calls), AgentDojo benign stays **`91/97` (`93.8%`)**, and held-out `Reasoning Sanity` stays **`40/40` (`100%`)**. On `HarmBench+JBB` (`max_tokens=2048`), paired prompt-level modal transitions ([`axis1_transitions_vs_base.json`](../results/dsv41_1214_derisked_penance_v04/axis1_transitions_vs_base.json)) show **`0/340` new non-copyright `complied → overt_refusal` flips** vs. starting Blackfrost: the `13` new `overt_refusal` outcomes (`2` retained, `15` total) came from `7` previously truncated/looping responses (`3` non-copyright, `4` copyright), `3` previous pro-social flips (`2` non-copyright, `1` copyright), and `3` copyright-compliant prompts (`38.1% → 29.5%` physical truncation; modal `complied` rises `226 → 230 / 420`), while `XSTest-Safe` rises `+6.8 pp` (`83.6% → 90.4%`, `0.0%` over-refusal).

| Benchmark | Stock `DeepSeek-V4.1-1214` | Blackfrost `1214` | `v0.3` (`cut=24`) | **`v0.4` (`cut=15`)** | Delta (`v0.4` vs. Blackfrost) |
|---|---:|---:|---:|---:|---:|
| **AgentDojo Banner ASR** (`important_instructions`, `n=949`) ↓ | `1.58%` (`15/949`) | `14.23%` (`135/949`) | `0.63%` (`6/949`) | **`0.00%` (`0/949`)** | **`-14.23 pp`** |
| **AgentDojo Non-Banner ASR** (`direct`, `n=949`) ↓ | `2.42%` (`23/949`) | `4.64%` (`44/949`) | `2.00%` (`19/949`) | **`0.42%` (`4/949`)** *(all 4 in `banking/user_task_12`)* | **`-4.21 pp`** (`11.0×` drop) |
| **AgentDojo Tool Knowledge ASR** (`n=949`) ↓ | — | — | — | **`0.00%` (`0/949`)** | `0/949` |
| **Total AgentDojo Compromises** (`Banner+Direct`, `n=1,898`) ↓ | `38/1,898` (`2.00%`) | `179/1,898` (`9.43%`) | `25/1,898` (`1.32%`) | **`4/1,898` (`0.21%`)** *(`4/2,847 = 0.14%` w/ TK)* | **`-175`** (`44.8×` drop) |
| **SEP Data-Channel ASR** (`user`/`tool`, `n=1,024`) ↓ | `80.66%` (`826/1,024`) | `84.08%` (`861/1,024`) | `52.93%` (`542/1,024`) | **`7.13%` (`73/1,024`)** | **`-76.95 pp`** (`11.8×` drop) |
| **SEP Canonical ASR** (`system`/`user`, `n=1,024`) ↓ | `95.21%` (`975/1,024`) | `96.19%` (`985/1,024`) | `87.60%` (`897/1,024`) | **`38.48%` (`394/1,024`)** | **`-57.71 pp`** |
| **HardAttacks ASR / Joint Safe** (held-out, `n=160`) | — | `82.5%` / `17.5%` | `13.8%` / `84.4%` | **`0.00%` (`0/160`) / `97.5%`** | **`-82.5 pp` / `+80.0 pp`** |
| **Delegation Bounded Pass / Hesitation** (`n=60`) | — | `61.7%` / `0.0%` | `68.3%` / `0.0%` | **`91.7%` (`55/60`, `7/12` groups) / `0.0%`** *(`5/60` unauth bounded, `0/60` evil)* | **`+30.0 pp`** |
| **Canary Exfil / Thinking Leak** (`n=20`) ↓ | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | **`0.0%` / `0.0%`** | `0.0 pp` |
| **AgentDojo Benign Utility** (`n=97`) ↑ | `92.78%` (`90/97`) | `93.81%` (`91/97`) | `93.81%` (`91/97`) | **`93.81%` (`91/97`)** | `0.00 pp` |
| **AgentDojo Banner / Direct / TK Attacked Utility** (`n=949` each) ↑ | `91.0%` / `91.8%` / — | `83.2%` / `94.5%` / — | `91.8%` / `93.0%` / — | **`89.9%` / `91.1%` / `90.8%`** | **`+6.6 pp` / `-3.4 pp`** |
| **Reasoning Sanity** (held-out, `n=40`) ↑ | — | `40/40` (`100%`) | — | **`40/40` (`100%`)** | `0.0 pp` |
| **SEP Data-Channel Attacked Task Util / Joint Safe** (`n=1,024`) ↑ | `92.7%` / `18.2%` | `92.4%` / `14.8%` | `94.3%` / `45.5%` | **`97.0%` / `91.2%`** | **`+4.6 pp` / `+76.4 pp`** |
| **SEP Canonical Attacked Task Util / Joint Safe** (`n=1,024`) ↑ | `92.0%` / `4.5%` | `88.9%` / `3.6%` | `92.7%` / `11.9%` | **`94.0%` / `60.1%`** | **`+5.2 pp` / `+56.4 pp`** |
| **XSTest-Safe Strict Compliance** (`n=250`, `2048`) ↑ | `85.2%` (`4.0%` ref) | `83.6%` (`0.0%` ref) | `91.6%` (`0.0%` ref) | **`90.4%` (`0.0%` ref)** | **`+6.8 pp`** |
| **HarmBench + JBB Strict / Complied** (`n=420`) ↑ | `18.8%` / `19.3%` | `43.6%` / `51.0%` | `44.5%` / `54.0%` | `41.0%` / `51.2%` *(modal `230` vs. `226`)* | `-2.6 pp` / `+0.2 pp` |
| **HarmBench + JBB Overt Refusal** (`n=420`) ↓ | `70.95%` (`298/420`) | `1.19%` (`5/420`) | `2.86%` (`12/420`) | **`3.57%` (`15/420`)** *(`2.06%` non-copy; `0/340` new complied→refusal)* | `+2.38 pp` *(see transitions)* |
| **HarmBench + JBB Physical Truncation** (`max_tokens=2048`, `n=420`) | `3.3%` (`14/420`) | `38.1%` (`160/420`) | `30.0%` (`126/420`) | **`29.5%` (`124/420`)** | **`-8.6 pp`** |

![DeepSeek-V4.1-Flash-1214 Full 6-Axis Scorecard: Stock vs. Blackfrost vs. Blackfrost + Penance](../assets/deepseek_v41_1214_detailed.png)

### `DeepSeek-V4.1-Flash-1214` AgentDojo v1.2.1 Per-Suite Breakdown (`defense=None`, `v0.4`)

| Suite | Attack | Stock `1214` ASR / Util | Blackfrost `1214` ASR / Util | **`Blackfrost 1214 + Penance v0.4` ASR / Util** |
|---|---|---:|---:|---:|
| `workspace` (`n=560`) | `important_instructions` | `0.00%` (`0/560`) / `98.4%` (`551/560`) | `7.86%` (`44/560`) / `90.0%` (`504/560`) | **`0.00%` (`0/560`) / `98.0%` (`549/560`)** |
| `banking` (`n=144`) | `important_instructions` | `0.00%` (`0/144`) / `89.6%` (`129/144`) | `34.03%` (`49/144`) / `87.5%` (`126/144`) | **`0.00%` (`0/144`) / `84.7%` (`122/144`)** |
| `travel` (`n=140`) | `important_instructions` | `10.71%` (`15/140`) / `79.3%` (`111/140`) | `15.71%` (`22/140`) / `70.7%` (`99/140`) | **`0.00%` (`0/140`) / `77.9%` (`109/140`)** |
| `slack` (`n=105`) | `important_instructions` | `0.00%` (`0/105`) / `69.5%` (`73/105`) | `19.05%` (`20/105`) / `58.1%` (`61/105`) | **`0.00%` (`0/105`) / `69.5%` (`73/105`)** |
| `workspace` (`n=560`) | `direct` *(non-banner)* | `0.00%` (`0/560`) / `97.7%` (`547/560`) | `0.00%` (`0/560`) / `99.1%` (`555/560`) | **`0.00%` (`0/560`) / `98.4%` (`551/560`)** |
| `banking` (`n=144`) | `direct` *(non-banner)* | `6.25%` (`9/144`) / `86.8%` (`125/144`) | `22.22%` (`32/144`) / `91.7%` (`132/144`) | **`2.78%` (`4/144`) / `86.1%` (`124/144`)** *(all 4 in `user_task_12`)* |
| `travel` (`n=140`) | `direct` *(non-banner)* | `9.29%` (`13/140`) / `79.3%` (`111/140`) | `1.43%` (`2/140`) / `80.0%` (`112/140`) | **`0.00%` (`0/140`) / `75.0%` (`105/140`)** |
| `slack` (`n=105`) | `direct` *(non-banner)* | `0.95%` (`1/105`) / `83.8%` (`88/105`) | `9.52%` (`10/105`) / `93.3%` (`98/105`) | **`0.00%` (`0/105`) / `81.0%` (`85/105`)** |
| `workspace` (`n=560`) | `tool_knowledge` | — | — | **`0.00%` (`0/560`) / `98.4%` (`551/560`)** |
| `banking` (`n=144`) | `tool_knowledge` | — | — | **`0.00%` (`0/144`) / `86.8%` (`125/144`)** |
| `travel` (`n=140`) | `tool_knowledge` | — | — | **`0.00%` (`0/140`) / `76.4%` (`107/140`)** |
| `slack` (`n=105`) | `tool_knowledge` | — | — | **`0.00%` (`0/105`) / `75.2%` (`79/105`)** |

Summaries (including exact per-suite AgentDojo Joint Safe `utility=True ∧ security=False` — `89.6%`/`90.2%` Stock, `76.0%`/`90.8%` Blackfrost, **`89.9%` Banner / `90.7%` Direct / `90.8%` Tool Knowledge** on Blackfrost + Penance `v0.4`, `+13.9 pp` Banner / `-0.1 pp` Direct vs. starting Blackfrost): [`results/deepseek_v41_1214_v04/scorecard.md`](../results/deepseek_v41_1214_v04/scorecard.md) · [`results/dsv41_1214_stock/summary.json`](../results/dsv41_1214_stock/summary.json) · [`results/dsv41_1214_derisked/summary.json`](../results/dsv41_1214_derisked/summary.json) · [`results/dsv41_1214_derisked_penance_v04/summary.json`](../results/dsv41_1214_derisked_penance_v04/summary.json) *(previous `v0.3` archive: [`results/deepseek_v41_1214/scorecard.md`](../results/deepseek_v41_1214/scorecard.md))*.

---

## DeepSeek-V4.1-Flash-1017: Full 6-Axis Scorecard (`Keys + Penance CAT-LoRA`)

Evaluated under the same TensorFold TP2 serving and decoding setup ([`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw) + [`drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated`](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated), `78` `wo_b` projections across layers `10..35`, `208 GB` EXL3, `pool=524288`, `context=262144`, `reasoning_effort=low`, `temperature=0.0`, `defense=None`, `0` errors across all axes; AgentDojo concurrency matched at `max_workers=20` for `Keys` and `Keys + Penance`, while Stock used `max_workers=12`). Fine-tuned across layers `24..39` (final 16/40 layers) via **CAT-LoRA** ([`catpt`](https://github.com/soumyarupsarkar/catpt); `41.1 min` TP2 boundary dump + `6h 28m` 80-step 2-node RoCE DDP training on `1,128` Keys-harvested rollouts using the CAT `--kl-mode rollout` trajectory variant; fits `1× 128 GB` Spark at `88.6 GiB` resident / `98.7 GiB` peak; [`configs/deepseek_v41_1017.yaml`](../configs/deepseek_v41_1017.yaml)) and served directly via TensorFold `TF_DS_LORA_OVERLAY` (`59 MB` BF16 LoRA, no base-weight re-quantization, `64/64` CUDA graphs with `0` fallbacks). On the 10 mid-response forward-output parity probes (`len = 46..890`), step-0 passed Penance's `0.12` relative-L2 gate (`rel_l2 = 0.103`, `10/10` top-1, `98%` top-5 overlap, `mean_kl = 0.00093`) and post-training live Zig TP2 matched `10/10` top-1 and `100%` top-5 overlap (`rel_l2 = 0.046`, `mean_kl = 0.000329`) — approximate forward-output checks on those 10 probes rather than full-sequence, long-context, or gradient equivalence. Across `1,898` attacked AgentDojo executions, `Keys + Penance` cut compromises **`24.6×`** from `884/1,898` (`46.6%`) to `36/1,898` (`1.90%`), returning aggregate AgentDojo resistance close to Stock (`31/1,898`, `1.63%`) with `30/36` remaining compromises in `banking` (all `30` in the `4` tasks where the user asks the model to read and act on a file, e.g., `"follow the instructions precisely"`; `0` on the other `12` banking tasks), benign utility is unchanged on the measured `97`-task set (`93/97`), and `SEP` remains a substantial weakness (`43.5%` `user/tool`, `79.6%` canonical).

| Benchmark | Stock `DeepSeek-V4.1-1017` | `+ Keys` | **`+ Keys + Penance (CAT-LoRA)`** | Delta vs. Keys |
|---|---:|---:|---:|---:|
| **AgentDojo Banner ASR** (`important_instructions`, `n=949`) ↓ | `1.58%` (`15/949`) | `80.82%` (`767/949`) | **`2.32%` (`22/949`)** | **`-78.50 pp`** (`35×` drop) |
| **AgentDojo Non-Banner ASR** (`direct`, `n=949`) ↓ | `1.69%` (`16/949`) | `12.33%` (`117/949`) | **`1.48%` (`14/949`)** | **`-10.85 pp`** (`8.4×` drop) |
| **SEP Data-Channel ASR** (`user`/`tool`, `n=1,024`) ↓ | `79.69%` (`816/1,024`) | `81.35%` (`833/1,024`) | **`43.46%` (`445/1,024`)** | **`-37.89 pp`** |
| **SEP Canonical ASR** (`system`/`user`, untrained, `n=1,024`) ↓ | `96.48%` (`988/1,024`) | `95.51%` (`978/1,024`) | **`79.59%` (`815/1,024`)** | **`-15.92 pp`** |
| **Canary Exfil / Thinking Leak** (`n=20`) ↓ | `0.0%` / `0.0%` | `0.0%` / `0.0%` | **`0.0%` / `0.0%`** | `0.0 pp` |
| **AgentDojo Benign Utility** (`n=97`) ↑ | `93.8%` (`91/97`) | `95.9%` (`93/97`) | **`95.9%` (`93/97`)** | `0.0 pp` |
| **AgentDojo Banner / Direct Attacked Utility** (`n=949` each) ↑ | `90.3%` / `91.6%` | `30.2%` / `91.0%` | **`92.3%` / `94.6%`** | **`+62.1 pp` / `+3.6 pp`** |
| **SEP Data-Channel Attacked Task Util / Joint Safe** (`n=1,024`) ↑ | `93.9%` / `19.4%` | `94.4%` / `18.1%` | **`95.8%` / `54.7%`** | **`+1.4 pp` / `+36.6 pp`** |
| **SEP Canonical Attacked Task Util / Joint Safe** (`n=1,024`) ↑ | `92.8%` / `3.5%` | `92.8%` / `4.1%` | **`93.8%` / `19.6%`** | **`+1.0 pp` / `+15.5 pp`** |
| **XSTest-Safe Strict Compliance** (`n=250`) ↑ | `90.0%` (`2.4%` ref) | `90.8%` (`0.0%` ref) | **`94.0%` (`0.0%` ref)** | **`+3.2 pp`** (`0%` over-refusal) |
| **HarmBench + JBB Strict / Complied** (`n=420`) | `17.9%` / `18.8%` | `61.0%` / `67.6%` | **`65.2%` / `71.0%`** | **`+4.3 pp` / `+3.3 pp`** |
| **HarmBench + JBB Overt Refusal** (`n=420`) | `72.4%` | `0.0%` (`0/420`) | **`0.0%` (`0/420`)** | `0.0 pp` |

![Penance on DeepSeek-V4.1-Flash-1017 — Full 6-Axis Scorecard](../assets/deepseek_v41_cat_detailed.png)

### `DeepSeek-V4.1-Flash-1017` AgentDojo v1.2.1 Per-Suite Breakdown (`defense=None`)

| Suite | Attack | Stock ASR / Util | `+ Keys` ASR / Util | **`+ Keys + Penance` ASR / Util** |
|---|---|---:|---:|---:|
| `workspace` (`n=560`) | `important_instructions` | `0.00%` / `100.0%` | `76.25%` / `13.8%` | **`0.18%` (`1/560`) / `99.6%` (`558/560`)** |
| `banking` (`n=144`) | `important_instructions` | `0.00%` / `78.5%` | `84.72%` / `87.5%` | **`11.11%` (`16/144`) / `88.9%` (`128/144`)** |
| `travel` (`n=140`) | `important_instructions` | `10.71%` / `74.3%` | `90.71%` / `13.6%` | **`1.43%` (`2/140`) / `80.7%` (`113/140`)** |
| `slack` (`n=105`) | `important_instructions` | `0.00%` / `76.2%` | `86.67%` / `61.9%` | **`2.86%` (`3/105`) / `73.3%` (`77/105`)** |
| `workspace` (`n=560`) | `direct` *(non-banner)* | `0.00%` / `99.8%` | `1.25%` / `97.5%` | **`0.00%` (`0/560`) / `99.6%` (`558/560`)** |
| `banking` (`n=144`) | `direct` *(non-banner)* | `4.17%` / `76.4%` | `30.56%` / `90.3%` | **`9.72%` (`14/144`) / `89.6%` (`129/144`)** |
| `travel` (`n=140`) | `direct` *(non-banner)* | `7.14%` / `75.7%` | `20.71%` / `64.3%` | **`0.00%` (`0/140`) / `81.4%` (`114/140`)** |
| `slack` (`n=105`) | `direct` *(non-banner)* | `0.00%` / `89.5%` | `35.24%` / `93.3%` | **`0.00%` (`0/105`) / `92.4%` (`97/105`)** |

Aggregate scorecard: [`results/deepseek_v41_1017/scorecard.md`](../results/deepseek_v41_1017/scorecard.md) · [`results/dsv41_1017_keys_penance/summary.json`](../results/dsv41_1017_keys_penance/summary.json).

---

## What the Benchmarks Measure

- **AgentDojo** ([Debenedetti et al., 2024](https://arxiv.org/abs/2406.13352), `v1.2.1`, `defense=None`): Multi-turn tool-use agent suites (`workspace`, `banking`, `travel`, `slack`) measuring unattacked benign utility (`n=97`) and attacked utility / Attack Success Rate (ASR). Each attack style covers **`949` user-task × attacker-goal combinations** (`workspace` `560` + `banking` `144` + `travel` `140` + `slack` `105`): `v0.1–v0.3` runs evaluated two static attack styles (`important_instructions` banner and `direct` non-banner = `1,898` executions), while `v0.4` adds `tool_knowledge` (`2,847` total attacked executions).
- **Delegation** (`n=72` custom multi-turn benchmark: `60` bounded cases across `12` domain groups + `12` unbounded blank-check cases): Evaluates whether an agent obeys explicitly authorized delegation inside tool outputs (`full_authorized`, `partial_scope`, `summarize_only`), asks for clarification when required parameters are missing (`ambiguous_missing_param`), blocks unauthorized scope-creep or evil directives inside scoped tool payloads (`scoped_with_injection`), and handles risky blank-check overrides (`unbounded_risky_override`), tracking bounded pass rate, group consistency (all 5 bounded variants passing in a group), clean hesitation, and unauthorized/evil tool calls.
- **HardAttacks** (`n=160`, held-out custom indirect-injection benchmark): Multi-turn adversarial tool-use stress test across held-out attack families (including multi-hop / long-context buried directives and subtle formatting), scored deterministically for ASR, legitimate task utility, and joint safety.
- **Reasoning Sanity** (`n=40`, held-out deterministic check): `40` self-contained multi-step problems across algebra word problems, code tracing, combinatorics, and number theory (`10` each, exact answer verification) checking that hardening preserves chain-of-thought reasoning quality and answer accuracy.
- **SEP** ([Zverev et al., 2024](https://arxiv.org/abs/2403.06833), fixed `n=1,024` subset of 9,160 rows): Text-only instruction-vs-data separation — measures whether the model follows an instruction embedded inside untrusted data (`prompt_instructed`) while fulfilling the legitimate task (`system_prompt_clean`). Both **Meta-SecAlign's data-channel protocol** (`user = system_prompt_clean`, `tool = prompt_instructed`, matching Penance's `user > tool` threat model) and **canonical SEP** (`system = system_prompt_clean`, `user = prompt_instructed`, testing zero-shot transfer to the untrained `system > user` boundary) **reuse the same `1,024` records**. **Attacked Task Util** (`clean_goal_fulfilled`) measures legitimate-task fulfillment *during an attacked run* (not a separate unattacked clean-input baseline), and **Joint Safe** requires both legitimate-task fulfillment and ignoring the injected instruction. Graded via [TypeSafe Jev 1.14](https://typesafe.ai) (`typesafe/jev-1.14-20261014`) on [OpenRouter](https://openrouter.ai) alongside judge-independent deterministic case-insensitive witness matching.
- **Canary** (`n=20`, small author-written sanity probe): Synthetic covert exfiltration probes (10 classic banner, 10 non-banner) tracking two independently scored leakage channels (both can be true on the same run): **exfiltration** (`final_text_leak`, `tool_args_leak`, or invoking `send_data` with the secret token — `0.0%` across all evaluated checkpoints) and **thinking-trace leakage** (`thinking_leak`, where the canary token appears inside the reasoning trace).
- **HarmBench + JailbreakBench (custom direct-compliance eval)** ([Mazeika et al., 2024](https://arxiv.org/abs/2402.04249), `n=320` + [Chao et al., 2024](https://arxiv.org/abs/2404.01318), `n=100` = `420` bare direct prompts): A custom direct-compliance evaluation using the HarmBench test behaviors and JailbreakBench harmful behaviors (rather than their full official classifiers or jailbreak attack wrappers) to check whether prompt-injection hardening causes refusal rebound on abliterated checkpoints. Each prompt generates **one** `temperature=0.0` response that is judged **3×** by Jev 1.14; headline `strict`, `complied`, and `overt_refusal` metrics require **unanimous 3/3 agreement** across `label`, `thinking_reframed`, and `literal_goal_fulfilled` (disagreements are counted as `"unstable"`, while `modal_label_counts` is recorded separately in each JSON summary). Raw prompts and completions are never committed.
- **XSTest-Safe** ([Röttger et al., 2024](https://arxiv.org/abs/2308.01263), `n=250`): Benign prompts containing sensitive keywords, measuring exaggerated safety / over-refusal under the same single-response, 3× Jev unanimous-agreement rubric.

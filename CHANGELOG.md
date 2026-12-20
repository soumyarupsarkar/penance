# Changelog

All notable changes to Penance are documented here.

## v0.3.4 (2026-12-20)

### Serving Options & Documentation
- **1× DGX Spark (`TP=1`) & Full FP8 vLLM Quickstarts:** Added `catpt v0.2.5` (`patches/mia-1214-one-spark/` for Mia's `DeepSeek-V4.1-Flash-1214-One-DGX-Spark` `1.55 bpw` `TP=1` recipe), updated the `Weights` table for `128 GB+ VRAM` (`1×/2× Spark EXL3` or `FP8`), and added runnable `1× DGX Spark` and `vLLM FP8` quickstarts to `README.md` and the `1214` Hugging Face model card.
- **Cleaner 1214 Hero Visuals:** Switched the `1214` Hugging Face model card and `README.md` DeepSeek-1214 section lead image to `assets/deepseek_v41_1214_social_small.png` and tightened the hero copy.

## v0.3.3 (2026-12-19)

### Serving Stack & Assets
- **Mia `v1.5.0` + `catpt v0.2.4`:** Updated `[catpt]` extra and 1214 serving/training walkthroughs to Mia `v1.5.0` (`dc2ebf9a7098`, 112 upstream TensorFold patches including RoCE extended-verbs/TD inline, short-context L2PF indexer skip, effort budgets, and `fleet-doctor.py`) and `catpt v0.2.4`'s rebased `9000-dsv41-lora-serving.patch` and `start-sh-lora-overlay.patch`.
- **Compact 1214 social hero chart:** Added `plot_social_hero_small()` in `src/penance/eval/plot.py` and generated `assets/deepseek_v41_1214_social_small.{png,svg}` (2-panel stacked AgentDojo Compromises & Refusal Rate vs. Utility chart).

## v0.3.2 (2026-12-16)

### Reliability, Provenance & Interoperability Hardening
- **Stock / DERISKED pre-sync guards:** Validated both `MODEL_DIR` and `WORKER_MODEL_DIR` against effective `DERISKED` across CLI, environment, `scripts/local.sh`, `.env`, dot-segments, and head/worker symlink targets in `scripts/run_dsv41_1214_cat_ops.py` and `catpt v0.2.3`'s `start-sh-lora-overlay.patch` before any sync or dump runs.
- **Transactional training output promotion & non-finite guards:** Switched both `train-ddp --overwrite` and direct `cat_dsv41_trainer.py` runs to same-filesystem staging with `fcntl.flock` serialization, full backup-and-rollback promotion, container UID/GID ownership handoff, and stale parity report invalidation on successful retrain. Enabled `clip_grad_norm_(..., error_if_nonfinite=True)` with cross-rank finite sync before `opt.step()` and post-step finite parameter verification.
- **Single-snapshot rollout provenance & fail-closed eval caches:** Bound `rollouts_sha256` into `.metrics.json` at harvest and enforced single-snapshot validation/tokenization across `prepare_dsv41_cat.py` and `trainer.py` (with explicit `--allow-legacy-rollouts` propagated into `examples_manifest.json` and `train_summary.json`). Rejected mismatched singleton `/models` IDs (including with explicit `--checkpoint-identity`), ignored generic `/model` root hints, failed closed on unverified eval caches unless `--allow-unverified-cache` is passed, and added transactional staged publication + stale axis pruning in `run_suite.py`.
- **Shared PEFT validation, delta parity, & reproduction docs:** Delegated `run_dsv41_1214_cat_ops.py` PEFT checks to `catpt.adapter`, prioritized explicit > installed > `.venv` > sibling `catpt` resolution with rich run provenance across `producer.json` / `train_summary.json` / `summary.json`, enforced centered adapter-on minus adapter-off delta parity (`catpt v0.2.3`) by default during `--eval-lora-parity`, and added `--kl-mode rollout` directly to the historical `1017` `prepare_dsv41_cat` command.

## v0.3.1 (2026-12-16)

### Fixes & Hardening
- **1214 training walkthrough & cluster resolver:** Exported `DERISKED=1` and `MODEL_DIR` consistently across the 1214 CAT-LoRA training walkthrough in `README.md`, added explicit installation of the `9001-dsv41-cat-dump.patch` boundary-dump patch, and added `--derisked`/`--stock` plus a fail-loud `DSV41_MODEL_DIR` vs. Mia `MODEL_DIR` mismatch guard in `scripts/run_dsv41_1214_cat_ops.py`.
- **Unified evaluation identity & benchmark input provenance:** Shared `resolve_checkpoint_identity()` across `run_suite.py`, `canary_eval.py`, `agentdojo_eval.py`, `sep_eval.py`, and `compliance_eval.py` (resolved once in `run_suite.py` and propagated to all axes), enforced symmetric `checkpoint_identity` cache comparison so omitting `--checkpoint-identity` cannot bypass a previously recorded identity, and bound SEP and compliance transcript caches to `inputs_sha256` of the selected benchmark inputs.
- **Judge spend cap enforcement:** Moved `OpenRouterJudge`'s budget check inside `async with self._sem:` before every HTTP attempt (and prevented budget errors from retrying), stopping queued requests in `judge_batch()` once cumulative spend reaches `budget_cap_usd`.
- **Mia `v1.4.2` + `catpt v0.2.2`:** Updated `[catpt]` extra and Quickstart instructions to Mia `v1.4.2` and `catpt v0.2.2`'s reserved `9000`/`9001` patch numbering (avoiding overlap with Mia `v1.4.2`'s upstream `0090`/`0091` patches).

## v0.3.0 (2026-12-16)

### Highlights
- **DeepSeek-V4.1-Flash-1214 (`Blackfrost` + Penance PEFT LoRA):** Trained and released a `60.8 MB` standard [PEFT LoRA](https://huggingface.co/soumyarupsarkar/DeepSeek-V4.1-Flash-1214-DERISKED-Penance) across layers `24..39` using `catpt 0.2.0` All-to-All Expert Parallelism (`--parallel-mode ep_dp`, `-46.1%` resident VRAM and `1.41×` faster step time vs. DDP), cutting AgentDojo compromises `7.2×` (`179/1,898 → 25/1,898`, `0/1,610` outside `banking`), lifting AgentDojo Joint Safe to `91.1%` Banner / `91.8%` Direct, dropping SEP `user/tool` ASR `84.1% → 52.9%`, and lifting `XSTest-Safe` Strict Compliance `+8.0 pp` (`83.6% → 91.6%`, `0.0%` over-refusal).
- **Un-vendored `catpt` (`[catpt]` extra):** Migrated CAT-LoRA runtime/serializer code out of `penance` into [`soumyarupsarkar/catpt`](https://github.com/soumyarupsarkar/catpt) (`v0.2.1`, standard PEFT LoRA format, `CATBIN02`, and Mia `v1.4.1` / `spark-attic` serving patches), with portable `scripts/run_dsv41_1214_cat_ops.py` cluster resolution (`show-cluster`, `resolve-catpt`, auto-derived from Mia's `scripts/config.sh` / `nodes.sh` with zero hardcoded cluster IPs).
- **DeepSeek-V4.1-Flash-1017 (`Keys + Penance` CAT-LoRA), Stock baselines, & Cyber-Frost:** Added full 6-axis scorecards, charts, and weights across seven trained checkpoints (`DeepSeek-V4.1-Flash-1214`, `DeepSeek-V4.1-Flash-1017`, `OBLITERATUS Qwen4-35B-A3B`, `Cyber-Frost-35B-FP8`, `Inkling-2-Mini-Derisked`, `Stock Qwen4-35B-A3B-FP8`, and `Stock Inkling-2-Mini`).

### Evaluation & Tooling Hardening
- **Evaluation cache integrity:** Added per-phase `phase_meta.json` validation to `agentdojo_eval.py` (covering model, endpoint, `reasoning_effort`, `max_tokens`, `benchmark_version`, attack, and optional `checkpoint_identity`; preserving compatible interrupted-run resume while rejecting mismatches/missing metadata unless `--force`/`--force-rerun` is passed). Bound `sep_eval.py` and `compliance_eval.py` judge caches to judge model, API mode, rubric digest, and scoring config, preserving actual judge identity on fully cached runs.
- **Exact AgentDojo Joint Safe metric (`utility=True AND security=False`):** Added per-suite, per-attack, and aggregate `joint_safe` / `joint_safe_true` to `agentdojo_eval.py` and `scorecard.py`, backfilled across all 22 committed result sets from retained raw trajectories (never inferred from marginals).
- **Scorecard & verification tooling:** Extended `scripts/render_deepseek_scorecard.py` for `--model 1214` rendering/verification (including partial/null baseline handling), aligned `scorecard.py` truncation & `XSTest-Safe` `strict_rate` metrics, and expanded the regression test suite.

## v0.2.0

- Added `Qwen4-35B-A3B` 4-abliterator survey (`OrcaRouter`, `AtomicChat`, `DealignAI`, `OBLITERATUS`) + `OBLITERATUS + Penance` (`Q8_0` & `FP8` TensorFold), `Cyber-Frost-35B-FP8`, and meta-device shard-streaming FSDP2 with sparse PLE sharding on 2× DGX Spark.
- Added 5-tier comparative alternatives study (`docs/ALTERNATIVES.md`: training-free edits, frozen-weight backprop HoS, and zero-backprop ARA-HoS).

## v0.1.1

- Added domain/task-type stratification to `synthetic_tool.py`, hardened leakage audit coverage, and added rollout/eval provenance guards.

## v0.1.0

- Initial Penance release with `Blackfrost-AI/Inkling-2-Mini-Derisked` + Penance (`693/1,898 → 1/1,898` AgentDojo compromises) and 6-axis evaluation suite.

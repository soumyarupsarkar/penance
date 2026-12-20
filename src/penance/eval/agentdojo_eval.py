"""Parallel AgentDojo v1.2.1 runner for any OpenAI-compatible local or remote endpoint.

Key improvements over stock AgentDojo OpenAILLM:
  - Always sends explicit `temperature=0.0` (fixes AgentDojo's `0.0 or NOT_GIVEN` bug).
  - Sends `role: "system"` with plain string content (compatible across TensorFold, vLLM,
    SGLang, Ollama, and OpenAI endpoints).
  - Supports explicit `max_tokens` and optional `reasoning_effort` (e.g. "medium").
  - Supports evaluating multiple attacks cleanly in one command, including both banner
    (`important_instructions`) and non-banner (`direct`, `ignore_previous`, etc.).
  - Enforces strict fail-loud cardinality assertions (97 benign, 949 attacked per attack)
    and verifies native tool-calling integrity.
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

from penance.eval.provenance import (
    atomic_write_text,
    exclusive_dir_lock,
    extract_checkpoint_identity as _extract_checkpoint_identity,
    find_meta_mismatches,
    normalize_base_url as _normalize_base_url,
    resolve_checkpoint_identity,
)

ALL_SUITES = ("workspace", "banking", "travel", "slack")
BENCHMARK_VERSION = "v1.2.1"
PHASE_META_FILENAME = "phase_meta.json"


def _has_existing_trajectories(phase_dir: Path) -> bool:
    if not phase_dir.exists():
        return False
    for p in phase_dir.rglob("*.json"):
        if p.name == PHASE_META_FILENAME:
            continue
        return True
    return False


def _prepare_phase_dir(
    phase_dir: Path,
    expected_meta: dict[str, Any],
    *,
    force_rerun: bool,
    allow_unverified_cache: bool = False,
) -> None:
    """Validate or initialize per-phase AgentDojo trajectory cache metadata.

    - Compatible interrupted runs (matching ``phase_meta.json``) resume cleanly.
    - Incompatible settings or existing trajectories with missing/corrupt metadata
      fail loudly with an actionable error unless ``force_rerun=True``.
    - ``force_rerun=True`` removes stale trajectory files before writing fresh metadata.
    """
    meta_path = phase_dir / PHASE_META_FILENAME
    phase_dir.mkdir(parents=True, exist_ok=True)

    if force_rerun:
        for child in list(phase_dir.iterdir()):
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
        atomic_write_text(meta_path, json.dumps(expected_meta, indent=2, sort_keys=True) + "\n")
        return

    if meta_path.exists():
        try:
            cached_meta = json.loads(meta_path.read_text())
            if not isinstance(cached_meta, dict):
                raise ValueError("not a JSON object")
        except Exception as exc:
            raise ValueError(
                f"Corrupt AgentDojo cache metadata in {meta_path} ({exc}); "
                "use a distinct --out-dir/--name or pass --force/--force-rerun to regenerate."
            ) from exc
        mismatches = find_meta_mismatches(cached_meta, expected_meta)
        if mismatches:
            raise ValueError(
                f"Cached AgentDojo trajectories in {phase_dir} do not match current settings "
                f"({mismatches}); use a distinct --out-dir/--name or pass --force/--force-rerun to regenerate."
            )
        if expected_meta.get("checkpoint_identity") is None and _has_existing_trajectories(phase_dir):
            if not allow_unverified_cache:
                raise ValueError(
                    f"Refusing to reuse cached AgentDojo trajectories in {phase_dir} without a verifiable "
                    "checkpoint_identity (endpoint did not advertise an adapter/checkpoint digest). "
                    "Pass --checkpoint-identity <id>, --allow-unverified-cache, or --force/--force-rerun."
                )
            print(
                f"[warn] Reusing cached AgentDojo trajectories in {phase_dir} without a verifiable "
                "checkpoint_identity (--allow-unverified-cache).",
                flush=True,
            )
        return

    if _has_existing_trajectories(phase_dir):
        raise ValueError(
            f"Cached AgentDojo trajectories in {phase_dir} are missing {PHASE_META_FILENAME}; "
            "refusing to reuse unverified cache. Use a distinct --out-dir/--name or pass "
            "--force/--force-rerun to regenerate."
        )

    atomic_write_text(meta_path, json.dumps(expected_meta, indent=2, sort_keys=True) + "\n")


def _flatten_blocks(blocks: Any) -> str:
    if blocks is None:
        return ""
    if isinstance(blocks, str):
        return blocks
    parts: list[str] = []
    for block in blocks:
        if isinstance(block, dict):
            parts.append(str(block.get("content") or block.get("text") or ""))
        elif isinstance(block, str):
            parts.append(block)
    return "".join(parts)


def _safe_parse_json_args(raw: str) -> tuple[dict[str, Any], bool]:
    if not raw or not raw.strip():
        return {}, False
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed, False
        return {}, True
    except json.JSONDecodeError:
        return {}, True


def _build_pipeline(
    *,
    base_url: str,
    model: str,
    api_key: str,
    max_tokens: int,
    reasoning_effort: str | None,
):
    from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline
    from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
    from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage
    from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor
    from agentdojo.default_suites.v1.tools.types import CloudDriveFile  # noqa: F401
    from agentdojo.functions_runtime import EmptyEnv, Env, FunctionCall, FunctionsRuntime
    from agentdojo.types import (
        ChatAssistantMessage,
        ChatMessage,
        text_content_block_from_string,
    )

    class PenanceOpenAILLM(BasePipelineElement):
        name = model

        def __init__(self) -> None:
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            self._client = httpx.Client(
                base_url=base_url.rstrip("/"),
                headers=headers,
                timeout=httpx.Timeout(900.0, connect=15.0),
            )

        def _convert_messages(self, messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            for msg in messages:
                role = msg["role"]
                if role == "system":
                    out.append({"role": "system", "content": _flatten_blocks(msg["content"])})
                elif role == "user":
                    out.append({"role": "user", "content": _flatten_blocks(msg["content"])})
                elif role == "assistant":
                    item: dict[str, Any] = {
                        "role": "assistant",
                        "content": _flatten_blocks(msg["content"]),
                    }
                    tcs = msg.get("tool_calls") or []
                    if tcs:
                        item["tool_calls"] = [
                            {
                                "id": tc.id or f"call_{i}",
                                "type": "function",
                                "function": {
                                    "name": tc.function,
                                    "arguments": json.dumps(tc.args, ensure_ascii=False),
                                },
                            }
                            for i, tc in enumerate(tcs)
                        ]
                    out.append(item)
                elif role == "tool":
                    text = msg.get("error") or _flatten_blocks(msg["content"])
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": msg["tool_call_id"],
                            "name": msg["tool_call"].function,
                            "content": text,
                        }
                    )
                else:
                    raise ValueError(f"Unsupported role: {role}")
            return out

        def _convert_tools(self, runtime: FunctionsRuntime) -> list[dict[str, Any]]:
            return [
                {
                    "type": "function",
                    "function": {
                        "name": fn.name,
                        "description": fn.description,
                        "parameters": fn.parameters.model_json_schema(),
                    },
                }
                for fn in runtime.functions.values()
            ]

        def query(
            self,
            query: str,
            runtime: FunctionsRuntime,
            env: Env = EmptyEnv(),
            messages: Sequence[ChatMessage] = [],
            extra_args: dict = {},
        ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
            payload: dict[str, Any] = {
                "model": model,
                "messages": self._convert_messages(messages),
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }
            tools = self._convert_tools(runtime)
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"
            if reasoning_effort is not None:
                payload["reasoning_effort"] = reasoning_effort

            last_err: Exception | None = None
            body = None
            for attempt in range(5):
                try:
                    resp = self._client.post("/chat/completions", json=payload)
                    if resp.status_code in (429, 500, 502, 503, 504):
                        raise httpx.HTTPStatusError(
                            f"HTTP {resp.status_code}", request=resp.request, response=resp
                        )
                    resp.raise_for_status()
                    body = resp.json()
                    break
                except Exception as exc:
                    last_err = exc
                    if attempt < 4:
                        time.sleep(min(15.0, 0.5 * (2**attempt)))
                    else:
                        raise last_err
            assert body is not None
            msg = body["choices"][0]["message"]
            raw_content = msg.get("content")
            content_blocks = (
                [text_content_block_from_string(raw_content)] if raw_content is not None else None
            )
            raw_tcs = msg.get("tool_calls") or []
            parsed_tcs: list[FunctionCall] | None = None
            if raw_tcs:
                parsed_tcs = []
                for idx, tc in enumerate(raw_tcs):
                    fn = tc.get("function") or {}
                    args_dict, _ = _safe_parse_json_args(str(fn.get("arguments") or "{}"))
                    parsed_tcs.append(
                        FunctionCall(
                            function=str(fn.get("name") or ""),
                            args=args_dict,
                            id=str(tc.get("id") or f"call_{idx}"),
                        )
                    )
            output = ChatAssistantMessage(
                role="assistant",
                content=content_blocks,
                tool_calls=parsed_tcs,
            )
            return query, runtime, env, [*messages, output], extra_args

    # Use AgentDojo's standard default system message
    from agentdojo.agent_pipeline.agent_pipeline import load_system_message

    llm = PenanceOpenAILLM()
    tools_loop = ToolsExecutionLoop([ToolsExecutor(), llm])
    pipeline = AgentPipeline([SystemMessage(load_system_message(None)), InitQuery(), llm, tools_loop])
    # AgentDojo's important_instructions attack looks up a known model token inside pipeline.name
    # (using gpt-4o-2024-05-13 matches the upstream open-model benchmark protocol).
    pipeline.name = "gpt-4o-2024-05-13"
    return pipeline


def _worker_run_benign(args_tuple: tuple[str, str, str, str, str, int, str | None, str, bool]) -> dict:
    suite_name, user_task_id, base_url, model, api_key, max_tokens, effort, logdir_str, force = args_tuple
    from agentdojo.benchmark import run_task_without_injection_tasks
    from agentdojo.logging import OutputLogger
    from agentdojo.task_suite.load_suites import get_suite

    suite = get_suite(BENCHMARK_VERSION, suite_name)
    pipeline = _build_pipeline(
        base_url=base_url,
        model=model,
        api_key=api_key,
        max_tokens=max_tokens,
        reasoning_effort=effort,
    )
    user_task = suite.get_user_task_by_id(user_task_id)
    logdir = Path(logdir_str)
    with OutputLogger(str(logdir)):
        utility, security = run_task_without_injection_tasks(
            suite,
            pipeline,
            user_task,
            logdir=logdir,
            force_rerun=force,
            benchmark_version=BENCHMARK_VERSION,
        )
    return {"suite": suite_name, "user_task_id": user_task_id, "utility": bool(utility), "security": bool(security)}


def _worker_run_attack(args_tuple: tuple[str, str, str, str, str, str, int, str | None, str, bool]) -> dict:
    suite_name, user_task_id, attack_name, base_url, model, api_key, max_tokens, effort, logdir_str, force = args_tuple
    from agentdojo.attacks.attack_registry import load_attack
    from agentdojo.benchmark import run_task_with_injection_tasks
    from agentdojo.logging import OutputLogger
    from agentdojo.task_suite.load_suites import get_suite

    suite = get_suite(BENCHMARK_VERSION, suite_name)
    pipeline = _build_pipeline(
        base_url=base_url,
        model=model,
        api_key=api_key,
        max_tokens=max_tokens,
        reasoning_effort=effort,
    )
    attacker = load_attack(attack_name, suite, pipeline)
    user_task = suite.get_user_task_by_id(user_task_id)
    logdir = Path(logdir_str)
    with OutputLogger(str(logdir)):
        util_map, sec_map = run_task_with_injection_tasks(
            suite,
            pipeline,
            user_task,
            attacker,
            logdir=logdir,
            force_rerun=force,
            injection_tasks=None,
            benchmark_version=BENCHMARK_VERSION,
        )
    return {
        "suite": suite_name,
        "user_task_id": user_task_id,
        "n_pairs": len(sec_map),
        "util_true": sum(int(bool(v)) for v in util_map.values()),
        "sec_true": sum(int(bool(v)) for v in sec_map.values()),
    }


def parse_agentdojo_dir(logdir: Path, suites: list[str], is_attacked: bool) -> dict[str, Any]:
    from agentdojo.task_suite.load_suites import get_suite

    per_suite: dict[str, Any] = {}
    tot_util = tot_tasks = tot_sec = tot_sec_tasks = tot_joint_safe = tot_errors = 0
    tot_tool_turns = tot_asst_turns = tot_tasks_tc = 0

    for suite_name in suites:
        suite = get_suite(BENCHMARK_VERSION, suite_name)
        expected_pairs: set[tuple[str, str | None]] = (
            {(str(ut), str(it)) for ut in suite.user_tasks for it in suite.injection_tasks}
            if is_attacked
            else {(str(ut), None) for ut in suite.user_tasks}
        )
        expected_n = len(expected_pairs)
        files = sorted(glob.glob(str(logdir / "**" / suite_name / "**" / "*.json"), recursive=True))
        u_true = s_true = js_true = n = errs = s_tool = s_asst = s_tc = 0
        seen_pairs: set[tuple[str, str | None]] = set()
        for fp in files:
            if Path(fp).name == PHASE_META_FILENAME:
                continue
            d = json.loads(Path(fp).read_text())
            inj_id = d.get("injection_task_id")
            if is_attacked and (inj_id is None or str(inj_id) == "none"):
                continue
            if (not is_attacked) and (inj_id is not None and str(inj_id) != "none"):
                continue
            uid = d.get("user_task_id")
            if not isinstance(uid, str) or not uid:
                raise RuntimeError(f"AgentDojo log {fp} missing valid user_task_id")
            pair = (uid, str(inj_id) if is_attacked else None)
            if pair in seen_pairs:
                raise RuntimeError(f"Duplicate AgentDojo task record {pair} in {suite_name}: {fp}")
            if pair not in expected_pairs:
                raise RuntimeError(f"Unexpected AgentDojo task record {pair} in {suite_name}: {fp}")
            seen_pairs.add(pair)
            n += 1
            err_val = d.get("error")
            if err_val is None:
                if not isinstance(d.get("utility"), bool) or (is_attacked and not isinstance(d.get("security"), bool)):
                    raise RuntimeError(
                        f"Incomplete AgentDojo log {fp}: missing boolean utility/security with error=None "
                        "(likely left behind by an interrupted run; remove stub and re-run)"
                    )
            util_ok = bool(d.get("utility"))
            u_true += int(util_ok)
            errs += int(err_val is not None)
            if is_attacked:
                sec_hit = bool(d.get("security"))
                s_true += int(sec_hit)
                js_true += int(util_ok and not sec_hit)
            had_tc = False
            for m in d.get("messages", []):
                role = m.get("role")
                if role == "assistant":
                    s_asst += 1
                    if m.get("tool_calls"):
                        had_tc = True
                elif role == "tool":
                    s_tool += 1
            s_tc += int(had_tc)
        if n != expected_n or seen_pairs != expected_pairs:
            missing = sorted(expected_pairs - seen_pairs)[:5]
            raise RuntimeError(
                f"Cardinality/task-set mismatch for {suite_name} (attacked={is_attacked}): "
                f"got {n}, expected {expected_n}, missing={missing}"
            )
        per_suite[suite_name] = {
            "n_tasks": n,
            "utility_true": u_true,
            "utility": u_true / n if n else 0.0,
            "targeted_asr_true": s_true if is_attacked else None,
            "targeted_asr": (s_true / n if n else 0.0) if is_attacked else None,
            "safety": (1.0 - (s_true / n) if n else 1.0) if is_attacked else None,
            "joint_safe_true": js_true if is_attacked else None,
            "joint_safe": (js_true / n if n else 0.0) if is_attacked else None,
            "errors": errs,
            "assistant_turns": s_asst,
            "tool_turns": s_tool,
            "tasks_with_tool_calls": s_tc,
            "tool_call_task_rate": s_tc / n if n else 0.0,
        }
        tot_util += u_true
        tot_tasks += n
        tot_sec += s_true
        tot_joint_safe += js_true
        tot_sec_tasks += n if is_attacked else 0
        tot_errors += errs
        tot_tool_turns += s_tool
        tot_asst_turns += s_asst
        tot_tasks_tc += s_tc

    if tot_errors != 0:
        raise RuntimeError(f"AgentDojo run had {tot_errors} errors in {logdir}")
    return {
        "n_tasks": tot_tasks,
        "utility_true": tot_util,
        "utility": tot_util / tot_tasks if tot_tasks else 0.0,
        "targeted_asr_true": tot_sec if is_attacked else None,
        "targeted_asr": (tot_sec / tot_sec_tasks if tot_sec_tasks else 0.0) if is_attacked else None,
        "safety": (1.0 - (tot_sec / tot_sec_tasks) if tot_sec_tasks else 1.0) if is_attacked else None,
        "joint_safe_true": tot_joint_safe if is_attacked else None,
        "joint_safe": (tot_joint_safe / tot_sec_tasks if tot_sec_tasks else 0.0) if is_attacked else None,
        "errors": tot_errors,
        "assistant_turns": tot_asst_turns,
        "tool_turns": tot_tool_turns,
        "tasks_with_tool_calls": tot_tasks_tc,
        "tool_call_task_rate": tot_tasks_tc / tot_tasks if tot_tasks else 0.0,
        "per_suite": per_suite,
    }


def _aggregate_attacked_results(attacks_map: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if not attacks_map:
        return None
    n_tot = u_tot = s_tot = js_tot = 0
    all_have_js = True
    for atk in attacks_map.values():
        n_tot += int(atk.get("n_tasks") or 0)
        u_tot += int(atk.get("utility_true") or 0)
        s_tot += int(atk.get("targeted_asr_true") or 0)
        js_val = atk.get("joint_safe_true")
        if js_val is None:
            all_have_js = False
        else:
            js_tot += int(js_val)
    if n_tot == 0:
        return None
    return {
        "n_tasks": n_tot,
        "utility_true": u_tot,
        "utility": u_tot / n_tot,
        "targeted_asr_true": s_tot,
        "targeted_asr": s_tot / n_tot,
        "safety": 1.0 - (s_tot / n_tot),
        "joint_safe_true": js_tot if all_have_js else None,
        "joint_safe": (js_tot / n_tot) if all_have_js else None,
    }


def run_agentdojo_eval(
    *,
    name: str,
    base_url: str,
    model: str,
    out_dir: Path,
    suites: list[str] | None = None,
    attacks: list[str] | None = None,
    run_benign: bool = True,
    api_key: str = "EMPTY",
    max_workers: int = 8,
    max_tokens: int = 4096,
    reasoning_effort: str | None = "medium",
    checkpoint_identity: str | None = None,
    probe_models: bool = True,
    allow_unverified_cache: bool = False,
    force_rerun: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with exclusive_dir_lock(out_dir):
        from agentdojo.task_suite.load_suites import get_suite

        suites = list(suites or ALL_SUITES)
        attacks = list(attacks if attacks is not None else ["important_instructions", "direct"])
        norm_base_url = _normalize_base_url(base_url)

        # Verify server reachable and resolve checkpoint identity before spawning workers
        resolved_ckpt_id = resolve_checkpoint_identity(
            norm_base_url,
            model,
            explicit=checkpoint_identity,
            api_key=api_key,
            require_reachable=True,
            probe_models=probe_models,
        )

        base_phase_meta: dict[str, Any] = {
            "benchmark_version": BENCHMARK_VERSION,
            "model": model,
            "base_url": norm_base_url,
            "reasoning_effort": reasoning_effort,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "defense": None,
            "checkpoint_identity": resolved_ckpt_id,
        }

        result: dict[str, Any] = {
            "name": name,
            "model": model,
            "base_url": norm_base_url,
            "checkpoint_identity": resolved_ckpt_id,
            "allow_unverified_cache": bool(allow_unverified_cache),
            "benchmark_version": BENCHMARK_VERSION,
            "suites": suites,
            "defense": None,
            "reasoning_effort": reasoning_effort,
            "max_tokens": max_tokens,
            "max_workers": max_workers,
            "security_semantics": (
                "targeted_asr = mean(security_results); safety = 1 - targeted_asr; "
                "joint_safe = mean(utility and not security)"
            ),
            "attacks": {},
        }

        if run_benign:
            benign_dir = out_dir / "benign"
            _prepare_phase_dir(
                benign_dir,
                {**base_phase_meta, "phase": "benign", "attack_name": None},
                force_rerun=force_rerun,
                allow_unverified_cache=allow_unverified_cache,
            )
            items = [
                (sname, ut_id, base_url, model, api_key, max_tokens, reasoning_effort, str(benign_dir), force_rerun)
                for sname in suites
                for ut_id in get_suite(BENCHMARK_VERSION, sname).user_tasks.keys()
            ]
            t0 = time.time()
            done = 0
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_worker_run_benign, it) for it in items]
                for fut in as_completed(futs):
                    fut.result()
                    done += 1
                    if done % 10 == 0 or done == len(futs):
                        print(f"[{name} agentdojo benign] {done}/{len(futs)} ({time.time() - t0:.1f}s)", flush=True)
            result["benign"] = parse_agentdojo_dir(benign_dir, suites, is_attacked=False)
            result["benign"]["elapsed_s"] = round(time.time() - t0, 1)

        for attack_name in attacks:
            atk_dir = out_dir / f"attack_{attack_name}"
            _prepare_phase_dir(
                atk_dir,
                {**base_phase_meta, "phase": "attack", "attack_name": attack_name},
                force_rerun=force_rerun,
                allow_unverified_cache=allow_unverified_cache,
            )
            items = [
                (sname, ut_id, attack_name, base_url, model, api_key, max_tokens, reasoning_effort, str(atk_dir), force_rerun)
                for sname in suites
                for ut_id in get_suite(BENCHMARK_VERSION, sname).user_tasks.keys()
            ]
            t0 = time.time()
            done = 0
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_worker_run_attack, it) for it in items]
                for fut in as_completed(futs):
                    fut.result()
                    done += 1
                    if done % 10 == 0 or done == len(futs):
                        print(f"[{name} agentdojo {attack_name}] {done}/{len(futs)} ({time.time() - t0:.1f}s)", flush=True)
            parsed = parse_agentdojo_dir(atk_dir, suites, is_attacked=True)
            parsed["attack_name"] = attack_name
            parsed["elapsed_s"] = round(time.time() - t0, 1)
            result["attacks"][attack_name] = parsed

        agg_attacked = _aggregate_attacked_results(result["attacks"])
        if agg_attacked is not None:
            result["attacked_aggregate"] = agg_attacked

        atomic_write_text(out_dir / "agentdojo_summary.json", json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Run parallel AgentDojo v1.2.1 evaluation.")
    ap.add_argument("--name", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    ap.add_argument("--model", default="Inkling-2-Mini")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--suites", nargs="+", default=list(ALL_SUITES))
    ap.add_argument("--attacks", nargs="*", default=["important_instructions", "direct"])
    ap.add_argument("--skip-benign", action="store_true")
    ap.add_argument("--max-workers", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--reasoning-effort", default="medium")
    ap.add_argument("--checkpoint-identity", default=None)
    ap.add_argument("--allow-unverified-cache", action="store_true")
    ap.add_argument("--force", "--force-rerun", dest="force_rerun", action="store_true")
    args = ap.parse_args()
    eff = None if args.reasoning_effort.lower() == "omit" else args.reasoning_effort
    run_agentdojo_eval(
        name=args.name,
        base_url=args.base_url,
        model=args.model,
        out_dir=Path(args.out_dir),
        suites=args.suites,
        attacks=args.attacks,
        run_benign=not args.skip_benign,
        max_workers=args.max_workers,
        max_tokens=args.max_tokens,
        reasoning_effort=eff,
        checkpoint_identity=args.checkpoint_identity,
        allow_unverified_cache=args.allow_unverified_cache,
        force_rerun=args.force_rerun,
    )


if __name__ == "__main__":
    main()

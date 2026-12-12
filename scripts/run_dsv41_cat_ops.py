#!/usr/bin/env python3
"""TP2 DeepSeek-V4.1-Flash CAT operations helper (dump boundary states & serve keys-penance).

Uses the existing local.json + profile.json network/fabric/data-root layout without modifying
the pinned 047942b0240a image, stock/Keys prepared caches, or .local/ cluster state.
"""

from __future__ import annotations

import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import shlex
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

LOCAL_JSON = Path("/home/shoom/shoom_spark_stuff/deepseek-v4.1-flash-2X-GB10-TensorFold-ops/local.json")
PROFILE_JSON = Path("/home/shoom/shoom_spark_stuff/deepseek-v4.1-flash-2X-GB10-TensorFold-penance/deployment/config/profile.json")
IMAGE_DEFAULT = "deepseek-cat-penance:local"
SSH_BASE = [
    "ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
    "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no",
]


def load_cfg() -> tuple[dict, dict]:
    return json.loads(LOCAL_JSON.read_text()), json.loads(PROFILE_JSON.read_text())


def run_host(cfg: dict, host: str, cmd: list[str], *, check: bool = True, capture: bool = True) -> subprocess.CompletedProcess:
    if host == "worker":
        full = [*SSH_BASE, cfg["worker"]["ssh"], shlex.join(cmd)]
    else:
        full = cmd
    return subprocess.run(full, check=check, text=True, capture_output=capture)


def popen_host(cfg: dict, host: str, cmd: list[str]) -> subprocess.Popen:
    if host == "worker":
        full = [*SSH_BASE, cfg["worker"]["ssh"], shlex.join(cmd)]
    else:
        full = cmd
    return subprocess.Popen(full, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def detect_gid_index(cfg: dict, host: str) -> int:
    code = (
        "import ipaddress,json,pathlib,sys\n"
        "rails=json.loads(sys.argv[1])\n"
        "gids=set()\n"
        "for r in rails:\n"
        " base=pathlib.Path('/sys/class/infiniband')/r['hca']/'ports/1'\n"
        " for f in sorted((base/'gids').iterdir(),key=lambda p:int(p.name)):\n"
        "  ip=ipaddress.IPv6Address(f.read_text().strip()).ipv4_mapped\n"
        "  if str(ip)==r['address'] and (base/'gid_attrs/types'/f.name).read_text().strip()=='RoCE v2' "
        "     and (base/'gid_attrs/ndevs'/f.name).read_text().strip()==r['interface']:\n"
        "   gids.add(int(f.name)); break\n"
        "assert len(gids)==1, gids\n"
        "print(next(iter(gids)))\n"
    )
    res = run_host(cfg, host, ["python3", "-B", "-c", code, json.dumps(cfg[host]["rails"])])
    return int(res.stdout.strip())


def common_docker_flags(
    cfg: dict,
    prof: dict,
    host: str,
    name: str,
    gid_idx: int,
    *,
    keys_overlay: bool,
    lora_host_path: str | None,
    detach: bool = False,
) -> tuple[list[str], dict[str, str]]:
    rails = cfg[host]["rails"]
    root = Path(cfg[host]["data_root"])
    env = {
        "HF_HUB_OFFLINE": "1",
        "TENSORFOLD_NO_UPDATE_CHECK": "1",
        "OMP_NUM_THREADS": "4",
        "PYTHONDONTWRITEBYTECODE": "1",
        "NCCL_DEBUG": "WARN",
        "NCCL_IB_DISABLE": "0",
        "NCCL_NET": "IB",
        "NCCL_IB_HCA": "=" + ",".join(r["hca"] for r in rails),
        "NCCL_SOCKET_IFNAME": "=" + rails[0]["interface"],
        "NCCL_IB_GID_INDEX": str(gid_idx),
        "TF_RDMA_GID_INDEX": str(gid_idx),
        "TF_RDMA_DEVICES": ",".join(r["hca"] for r in rails),
        "TF_TP_WORLD": "2",
        "TF_TP_MASTER": cfg["head"]["rails"][0]["address"],
        "TF_TP_PORT": str(cfg["master_port"]),
        "TF_DS_ENGRAM": "/engram",
        "TF_DS_RANK_CACHE": "/prepared",
        "TF_DS_RANK_CACHE_READERS": "16",
        "TF_DS_TOKEN_MAP": "/cache/token-map.json",
        "CUDA_CACHE_PATH": "/cache/nv/ComputeCache",
        "XDG_CACHE_HOME": "/cache",
        "TF_DS_FP8_WOA": prof["environment"].get("TF_DS_FP8_WOA", "1"),
        "TENSORFOLD_CUDA_KERNELS": "/kit/aot",
        "TF_DS_KIT": "/kit",
    }
    if keys_overlay:
        env["TF_DS_WEIGHT_OVERLAY"] = "/weight-overlay"
    if lora_host_path:
        env["TF_DS_LORA_OVERLAY"] = "/lora-overlay/adapter.safetensors"

    args = [
        "sudo", "-n", "docker", "run",
        *(["-d"] if detach else ["--rm"]),
        "--init", "--name", name, "--restart", "no",
        "--gpus", "all", "--network", "host", "--ipc", "private", "--shm-size", "2g",
        "--device", "/dev/infiniband", "--ulimit", "memlock=-1",
        "--cap-add", "IPC_LOCK", "--pids-limit", "4096",
    ]
    for sub, mount, ro in [
        ("model", "/model", True),
        ("engram", "/engram", True),
        ("vision-extra", "/vision-extra", True),
        ("prepared", "/prepared", True),
        ("native-kit", "/kit", True),
        ("kernel-cache", "/cache", False),
        ("state", "/state", False),
    ]:
        args += ["-v", f"{root / sub}:{mount}" + (":ro" if ro else "")]
    if keys_overlay:
        args += ["-v", f"{root / 'overlays/keys-1017/prepared'}:/weight-overlay:ro"]
    if lora_host_path:
        args += ["-v", f"{lora_host_path}:/lora-overlay/adapter.safetensors:ro"]
    return args, env


def _prepare_dump_output_dir(out_local: Path, *, overwrite: bool = False) -> None:
    """Ensure ``out_local`` does not retain stale bound cache metadata or samples before dumping.

    By default, refuses to dump into a directory that already contains ``manifest.json``,
    ``producer.json``, or cached boundary/logit files so a failed re-dump cannot partially
    overwrite samples underneath an existing bound manifest. When ``overwrite=True``,
    removes existing binding/producer metadata and stale sample files before launching
    the dumper so an interrupted replacement dump cannot leave stale metadata behind.
    """
    existing_meta = [
        p for p in (out_local / "manifest.json", out_local / "producer.json")
        if p.exists()
    ]
    existing_samples: list[Path] = []
    for scan_dir in (out_local, out_local / "samples"):
        if scan_dir.is_dir():
            for pat in ("*.catbin", "*.logits.f32", "*.safetensors"):
                existing_samples.extend(sorted(scan_dir.glob(pat)))
    if (existing_meta or existing_samples) and not overwrite:
        raise FileExistsError(
            f"Dump output directory {out_local} already contains cache metadata or "
            f"{len(existing_samples)} sample file(s); pass --overwrite to clear the directory "
            "before dumping or use a fresh --out-dir"
        )
    if overwrite:
        for p in existing_meta:
            p.unlink(missing_ok=True)
        for p in existing_samples:
            p.unlink(missing_ok=True)
    out_local.mkdir(parents=True, exist_ok=True)


def cmd_dump(args: argparse.Namespace) -> None:
    cfg, prof = load_cfg()
    manifest_local = Path(args.manifest).resolve()
    if not manifest_local.is_file():
        raise FileNotFoundError(f"Dump manifest not found: {manifest_local}")
    out_local = Path(args.out_dir).resolve()
    _prepare_dump_output_dir(out_local, overwrite=bool(getattr(args, "overwrite", False)))

    # Sync manifest (and optional LoRA safetensors) to worker temporary staging dir
    worker_stage = "/tmp/dsv41_cat_stage"
    run_host(cfg, "worker", ["mkdir", "-p", worker_stage])
    subprocess.run(
        ["scp", "-q", "-o", "BatchMode=yes", str(manifest_local), f"{cfg['worker']['ssh']}:{worker_stage}/manifest.jsonl"],
        check=True,
    )
    worker_lora = None
    head_lora = None
    if args.lora_overlay:
        head_lora = str(Path(args.lora_overlay).resolve())
        worker_lora = f"{worker_stage}/adapter.safetensors"
        subprocess.run(
            ["scp", "-q", "-o", "BatchMode=yes", head_lora, f"{cfg['worker']['ssh']}:{worker_lora}"],
            check=True,
        )

    gid_head = detect_gid_index(cfg, "head")
    gid_worker = detect_gid_index(cfg, "worker")

    # Clean any stale dump containers
    for host, cname in (("head", "dsv41-cat-dump-r0"), ("worker", "dsv41-cat-dump-r1")):
        run_host(cfg, host, ["sudo", "-n", "docker", "rm", "-f", cname], check=False)

    procs = {}
    for host, rank, cname, gid, mpath, lora_p in (
        ("head", 0, "dsv41-cat-dump-r0", gid_head, str(manifest_local), head_lora),
        ("worker", 1, "dsv41-cat-dump-r1", gid_worker, f"{worker_stage}/manifest.jsonl", worker_lora),
    ):
        dargs, env = common_docker_flags(
            cfg, prof, host, cname, gid,
            keys_overlay=not args.stock,
            lora_host_path=lora_p,
            detach=False,
        )
        dargs += ["-v", f"{mpath}:/cat/manifest.jsonl:ro"]
        if rank == 0:
            dargs += ["-v", f"{out_local}:/cat/out"]
        for k, v in sorted(env.items()):
            dargs += ["-e", f"{k}={v}"]
        dargs += [
            "--entrypoint", "/opt/tensorfold/bin/tf-dsv41-cat-dump",
            args.image,
            "/model", "/prepared", str(rank), "2",
            cfg["head"]["rails"][0]["address"], str(cfg["master_port"]), "/kit",
            "--cut-layer", str(args.cut_layer),
            "--manifest", "/cat/manifest.jsonl",
            "--pool", str(args.pool),
            "--engram", "/engram",
            "--token-map", "/cache/token-map.json",
            "--aio", "1" if args.aio else "0",
            "--rdma", env["TF_RDMA_DEVICES"],
        ]
        if rank == 0:
            dargs += ["--out-dir", "/cat/out"]
        procs[host] = popen_host(cfg, host, dargs)

    # Stream head & drain worker concurrently so neither pipe buffer can ever block
    try:
        r1_lines: list[str] = []
        def _drain_r1() -> None:
            if procs["worker"].stdout is None:
                return
            for ln in procs["worker"].stdout:
                r1_lines.append(ln.rstrip("\n"))
                if len(r1_lines) > 50:
                    del r1_lines[:-50]
        t_r1 = threading.Thread(target=_drain_r1, daemon=True)
        t_r1.start()
        assert procs["head"].stdout is not None
        for line in procs["head"].stdout:
            print(f"[r0] {line}", end="", flush=True)
        rc0 = procs["head"].wait()
        t_r1.join(timeout=30)
        rc1 = procs["worker"].wait()
        if r1_lines:
            for line in r1_lines[-10:]:
                print(f"[r1] {line}", flush=True)
        if rc0 != 0 or rc1 != 0:
            raise RuntimeError(f"tf-dsv41-cat-dump failed: rank0={rc0}, rank1={rc1}")
        # Record dump-time producer identity (checkpoint, overlay, optional LoRA, and .catbin SHA-256s)
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
            from catpt.cache import BoundaryCache, _sha256_file
            from penance.train.prepare_dsv41_cat import overlay_provenance, portable_checkpoint_provenance

            head_root = Path(cfg["head"]["data_root"])
            ckpt_prov = portable_checkpoint_provenance(head_root / "model")
            ov_prov = None
            if not args.stock:
                ov_sources = sorted((head_root / "overlays/keys-1017/source").glob("*.safetensors"))
                if ov_sources:
                    ov_prov = overlay_provenance(ov_sources[0])
            lora_prov = overlay_provenance(head_lora) if head_lora else None
            BoundaryCache(out_local).write_producer_metadata(
                cut_layer=int(args.cut_layer),
                producer="penance-run_dsv41_cat_ops",
                checkpoint_provenance=ckpt_prov,
                overlay_provenance=ov_prov,
                lora_overlay_provenance=lora_prov,
                manifest_sha256=_sha256_file(manifest_local),
                overwrite=False,
            )
            print(f"[dump] Wrote dump-time producer metadata to {out_local / 'producer.json'}", flush=True)
        except Exception as exc:
            raise RuntimeError(f"Dump succeeded but failed to record producer.json: {exc}") from exc
    finally:
        for host, cname in (("worker", "dsv41-cat-dump-r1"), ("head", "dsv41-cat-dump-r0")):
            run_host(cfg, host, ["sudo", "-n", "docker", "rm", "-f", cname], check=False)
        run_host(cfg, "worker", ["rm", "-rf", worker_stage], check=False)


def cmd_serve(args: argparse.Namespace) -> None:
    cfg, prof = load_cfg()
    head_lora = str(Path(args.lora_overlay).resolve()) if args.lora_overlay else None
    worker_lora = None
    worker_stage = "/tmp/dsv41_cat_serve"
    if head_lora:
        run_host(cfg, "worker", ["mkdir", "-p", worker_stage])
        worker_lora = f"{worker_stage}/adapter.safetensors"
        subprocess.run(
            ["scp", "-q", "-o", "BatchMode=yes", head_lora, f"{cfg['worker']['ssh']}:{worker_lora}"],
            check=True,
        )

    gid_head = detect_gid_index(cfg, "head")
    gid_worker = detect_gid_index(cfg, "worker")

    for host, cname in (("worker", "dsv41-cat-serve-r1"), ("head", "dsv41-cat-serve-r0")):
        run_host(cfg, host, ["sudo", "-n", "docker", "rm", "-f", cname], check=False)

    context = int(args.context)
    pool = int(args.pool)
    parallel = int(args.parallel)
    round_rows = int(args.round_rows)
    model_name = "DeepSeek-V4.1-Flash-1017"
    aliases = {"deepseek-v4.1-flash": context, f"{model_name}-262k": min(context, 262144)}

    for host, rank, cname, gid, lora_p in (
        ("worker", 1, "dsv41-cat-serve-r1", gid_worker, worker_lora),
        ("head", 0, "dsv41-cat-serve-r0", gid_head, head_lora),
    ):
        dargs, env = common_docker_flags(
            cfg, prof, host, cname, gid,
            keys_overlay=not args.stock,
            lora_host_path=lora_p,
            detach=True,
        )
        # Copy production tuning env from profile.json, overriding pool/streams/carveout for clean non-DRM run
        for k, v in prof["environment"].items():
            if k in ("TF_CARVEOUT", "TF_CARVEOUT_BYTES", "TF_DS_POOL_TOKENS", "TF_DS_STREAMS", "TF_DS_ROUND_ROWS"):
                continue
            env[k] = str(v)
        env["TF_CARVEOUT"] = "0"
        env["TF_DS_POOL_TOKENS"] = str(pool)
        env["TF_DS_STREAMS"] = str(parallel)
        env["TF_DS_ROUND_ROWS"] = str(round_rows)
        env["TF_DS_GRAPHS"] = "1" if args.graphs else "0"
        env["TF_DS_GRAPH_BUCKETS"] = f"8192,{context}"
        env["TENSORFOLD_MODEL_CONTEXTS"] = json.dumps(aliases, separators=(",", ":"))

        for k, v in sorted(env.items()):
            dargs += ["-e", f"{k}={v}"]

        if rank == 0:
            dargs += [
                "--entrypoint", "/opt/tensorfold/bin/tensorfold-native",
                args.image, "serve", "/model",
                "--context", str(context),
                "--parallel", str(parallel),
                "--prompt-cache-gib", "0.5",
                "--host", cfg["api"]["bind"],
                "--port", str(cfg["api"]["port"]),
                "--name", model_name,
                "--max-tokens", "32768",
                "--temperature", "1",
                "--top-p", "0.95",
                "--top-k", "20",
            ]
            for al in aliases:
                dargs += ["--alias", al]
        else:
            dargs += [
                "--entrypoint", "/opt/tensorfold/bin/tf-dsv41-lanes",
                args.image,
                "/model", "/prepared", "1", "2",
                cfg["head"]["rails"][0]["address"], str(cfg["master_port"]), "/kit",
                "--pool", str(pool),
                "--context", str(context),
                "--streams", str(parallel),
                "--round-rows", str(round_rows),
                "--drafts", "1",
                "--graphs", env["TF_DS_GRAPHS"],
                "--side", env["TF_DS_HC_SIDE"],
                "--prefetch", env["TF_DS_L2_PREFETCH"],
                "--aio", env["TF_DS_ENGRAM_AIO"],
                "--rdma", env["TF_RDMA_DEVICES"],
                "--engram", "/engram",
                "--token-map", "/cache/token-map.json",
            ]
        res = run_host(cfg, host, dargs)
        print(f"Started {cname} on {host}: {res.stdout.strip()[:12]}", flush=True)

    # Wait for /health
    deadline = time.monotonic() + 600
    url = f"http://127.0.0.1:{cfg['api']['port']}/health"
    while time.monotonic() < deadline:
        for host, cname in (("head", "dsv41-cat-serve-r0"), ("worker", "dsv41-cat-serve-r1")):
            st = run_host(cfg, host, ["sudo", "-n", "docker", "inspect", "-f", "{{.State.Running}}", cname], check=False)
            if st.stdout.strip() != "true":
                logs = run_host(cfg, host, ["sudo", "-n", "docker", "logs", "--tail", "50", cname], check=False)
                raise RuntimeError(f"{cname} exited during startup:\n{logs.stdout}\n{logs.stderr}")
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                h = json.loads(resp.read())
                if h.get("status") == "ok" and not h.get("warming", True):
                    print("Server ready:", json.dumps(h, indent=2), flush=True)
                    return
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError("CAT serve startup timed out")


def cmd_stop(args: argparse.Namespace) -> None:
    cfg, _ = load_cfg()
    for host, cname in (("worker", "dsv41-cat-serve-r1"), ("head", "dsv41-cat-serve-r0")):
        run_host(cfg, host, ["sudo", "-n", "docker", "stop", "--time", "20", cname], check=False)
        run_host(cfg, host, ["sudo", "-n", "docker", "rm", "-f", cname], check=False)
    run_host(cfg, "worker", ["rm", "-rf", "/tmp/dsv41_cat_serve"], check=False)
    print("Stopped dsv41-cat-serve containers on both hosts.")


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return


def cmd_train_ddp(args: argparse.Namespace) -> None:
    cfg, _ = load_cfg()
    repo_root = Path(__file__).resolve().parent.parent
    src_local = (repo_root / "src").resolve()
    cache_local = Path(args.cache_dir).resolve()
    manifest_local = Path(args.examples_manifest).resolve()
    out_local = Path(args.out_dir).resolve()
    out_local.mkdir(parents=True, exist_ok=True)

    head_ip = cfg["head"]["rails"][0]["address"]
    http_port = int(args.cache_http_port)
    master_port = int(args.master_port)
    worker_stage = "/tmp/dsv41_cat_train"

    # Stage lightweight src/ + examples_manifest.json onto worker
    run_host(cfg, "worker", ["rm", "-rf", worker_stage], check=False)
    run_host(cfg, "worker", ["mkdir", "-p", f"{worker_stage}/src"])
    tar_p = subprocess.Popen(["tar", "-C", str(src_local), "-cf", "-", "."], stdout=subprocess.PIPE)
    assert tar_p.stdout is not None
    ssh_p = subprocess.Popen(
        [*SSH_BASE, cfg["worker"]["ssh"], f"tar -C {shlex.quote(worker_stage + '/src')} -xf -"],
        stdin=tar_p.stdout,
    )
    tar_p.stdout.close()
    if ssh_p.wait() != 0 or tar_p.wait() != 0:
        raise RuntimeError("Failed to stage src/ to worker")
    subprocess.run(
        ["scp", "-q", "-o", "BatchMode=yes", str(manifest_local), f"{cfg['worker']['ssh']}:{worker_stage}/examples_manifest.json"],
        check=True,
    )

    gid_head = detect_gid_index(cfg, "head")
    gid_worker = detect_gid_index(cfg, "worker")

    for host, cname in (("head", "dsv41-cat-train-r0"), ("worker", "dsv41-cat-train-r1")):
        run_host(cfg, host, ["sudo", "-n", "docker", "rm", "-f", cname], check=False)

    # Read-only HTTP cache server bound strictly to private QSFP head IP
    handler = functools.partial(_QuietHandler, directory=str(cache_local))
    httpd = ThreadingHTTPServer((head_ip, http_port), handler)
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()
    print(f"[train-ddp] Serving boundary cache read-only at http://{head_ip}:{http_port}/", flush=True)

    procs = {}
    try:
        for host, rank, cname, gid in (
            ("head", 0, "dsv41-cat-train-r0", gid_head),
            ("worker", 1, "dsv41-cat-train-r1", gid_worker),
        ):
            rails = cfg[host]["rails"]
            root = Path(cfg[host]["data_root"])
            overlay_src = root / "overlays/keys-1017/source/exl3_wo_b_l10_35_mia29.safetensors"
            env = {
                "PYTHONPATH": "/cat/src",
                "PYTHONDONTWRITEBYTECODE": "1",
                "OMP_NUM_THREADS": "4",
                "WORLD_SIZE": "2",
                "RANK": str(rank),
                "LOCAL_RANK": "0",
                "MASTER_ADDR": head_ip,
                "MASTER_PORT": str(master_port),
                "NCCL_DEBUG": "WARN",
                "NCCL_IB_DISABLE": "0",
                "NCCL_NET": "IB",
                "NCCL_IB_HCA": ",".join(r["hca"] for r in rails),
                "NCCL_SOCKET_IFNAME": rails[0]["interface"],
                "GLOO_SOCKET_IFNAME": rails[0]["interface"],
                "NCCL_IB_GID_INDEX": str(gid),
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            }
            dargs = [
                "sudo", "-n", "docker", "run", "--rm",
                "--init", "--name", cname,
                "--gpus", "all", "--network", "host", "--ipc", "private", "--shm-size", "2g",
                "--memory", f"{args.memory_gb}g", "--memory-swap", f"{args.memory_gb}g",
                "--oom-score-adj", "500",
                "--device", "/dev/infiniband", "--ulimit", "memlock=-1",
                "--cap-add", "IPC_LOCK",
                "-v", f"{root / 'model'}:/model:ro",
            ]
            if not args.stock:
                dargs += ["-v", f"{overlay_src}:/keys.safetensors:ro"]
            if rank == 0:
                dargs += [
                    "-v", f"{src_local}:/cat/src:ro",
                    "-v", f"{cache_local}:/cat/cache:ro",
                    "-v", f"{manifest_local}:/cat/examples_manifest.json:ro",
                    "-v", f"{out_local}:/cat/out",
                ]
                cache_arg = "/cat/cache"
                out_arg = "/cat/out"
            else:
                dargs += [
                    "-v", f"{worker_stage}/src:/cat/src:ro",
                    "-v", f"{worker_stage}/examples_manifest.json:/cat/examples_manifest.json:ro",
                ]
                cache_arg = f"http://{head_ip}:{http_port}"
                out_arg = "/tmp/cat_out"

            for k, v in sorted(env.items()):
                dargs += ["-e", f"{k}={v}"]

            dargs += [
                "--entrypoint", "python3",
                args.image,
                "-m", "penance.train.cat_dsv41_trainer",
                "--model-dir", "/model",
                *([] if args.stock else ["--overlay-file", "/keys.safetensors"]),
                "--cache-dir", cache_arg,
                "--examples-manifest", "/cat/examples_manifest.json",
                "--out-dir", out_arg,
                "--cut-layer", str(args.cut_layer),
                "--target-projections", args.target_projections,
                "--lora-r", str(args.lora_r),
                "--lora-alpha", str(args.lora_alpha),
                "--lr", str(args.lr),
                "--beta", str(args.beta),
                "--nll-weight", str(args.nll_weight),
                "--clean-kl-weight", str(args.clean_kl_weight),
                "--grad-accum", str(args.grad_accum),
                "--max-steps", str(args.max_steps),
                "--seed", str(args.seed),
                "--expert-chunk-size", str(args.expert_chunk_size),
            ]
            if args.skip_parity_gate:
                dargs.append("--skip-parity-gate")
            procs[host] = popen_host(cfg, host, dargs)

        r1_lines: list[str] = []
        def _drain_r1() -> None:
            if procs["worker"].stdout is None:
                return
            for ln in procs["worker"].stdout:
                txt = ln.rstrip("\n")
                r1_lines.append(txt)
                if len(r1_lines) > 50:
                    del r1_lines[:-50]
                if "[cat_dsv41][r1]" in txt or "Traceback" in txt or "Error" in txt:
                    print(f"[r1] {txt}", flush=True)
        t_r1 = threading.Thread(target=_drain_r1, daemon=True)
        t_r1.start()
        assert procs["head"].stdout is not None
        for line in procs["head"].stdout:
            print(f"[r0] {line}", end="", flush=True)
        rc0 = procs["head"].wait()
        t_r1.join(timeout=60)
        rc1 = procs["worker"].wait()
        if rc0 != 0 or rc1 != 0:
            for line in r1_lines[-20:]:
                print(f"[r1] {line}", flush=True)
            raise RuntimeError(f"2-node DDP training failed: rank0={rc0}, rank1={rc1}")
    finally:
        httpd.shutdown()
        httpd.server_close()
        for host, cname in (("worker", "dsv41-cat-train-r1"), ("head", "dsv41-cat-train-r0")):
            run_host(cfg, host, ["sudo", "-n", "docker", "rm", "-f", cname], check=False)
        run_host(cfg, "worker", ["rm", "-rf", worker_stage], check=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="TP2 DeepSeek-V4.1 CAT dump & serve helper")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_dump = sub.add_parser("dump")
    p_dump.add_argument("--manifest", required=True)
    p_dump.add_argument("--out-dir", required=True)
    p_dump.add_argument("--cut-layer", type=int, default=32)
    p_dump.add_argument("--pool", type=int, default=4096)
    p_dump.add_argument("--lora-overlay", default=None)
    p_dump.add_argument("--stock", action="store_true")
    p_dump.add_argument("--aio", action="store_true")
    p_dump.add_argument(
        "--overwrite",
        action="store_true",
        help="Clear existing manifest.json, producer.json, and sample files in --out-dir before dumping",
    )
    p_dump.add_argument("--image", default=IMAGE_DEFAULT)

    p_serve = sub.add_parser("serve")
    p_serve.add_argument("--lora-overlay", default=None)
    p_serve.add_argument("--stock", action="store_true")
    p_serve.add_argument("--context", type=int, default=262144)
    p_serve.add_argument("--pool", type=int, default=524288)
    p_serve.add_argument("--parallel", type=int, default=32)
    p_serve.add_argument("--round-rows", type=int, default=64)
    p_serve.add_argument("--no-graphs", dest="graphs", action="store_false")
    p_serve.add_argument("--image", default=IMAGE_DEFAULT)

    sub.add_parser("stop")

    p_tr = sub.add_parser("train-ddp")
    p_tr.add_argument("--cache-dir", required=True)
    p_tr.add_argument("--examples-manifest", required=True)
    p_tr.add_argument("--out-dir", required=True)
    p_tr.add_argument("--cut-layer", type=int, default=24)
    p_tr.add_argument("--target-projections", default="wq_a,wq_b,wkv,wo_b")
    p_tr.add_argument("--lora-r", type=int, default=32)
    p_tr.add_argument("--lora-alpha", type=float, default=64.0)
    p_tr.add_argument("--lr", type=float, default=1.0e-4)
    p_tr.add_argument("--beta", type=float, default=2.0)
    p_tr.add_argument("--nll-weight", type=float, default=0.25)
    p_tr.add_argument("--clean-kl-weight", type=float, default=0.35)
    p_tr.add_argument("--grad-accum", type=int, default=8)
    p_tr.add_argument("--max-steps", type=int, default=80)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--expert-chunk-size", type=int, default=16)
    p_tr.add_argument("--memory-gb", type=int, default=108)
    p_tr.add_argument("--master-port", type=int, default=29592)
    p_tr.add_argument("--cache-http-port", type=int, default=29595)
    p_tr.add_argument("--stock", action="store_true")
    p_tr.add_argument("--skip-parity-gate", action="store_true")
    p_tr.add_argument("--image", default=IMAGE_DEFAULT)

    args = ap.parse_args()
    if args.cmd == "dump":
        cmd_dump(args)
    elif args.cmd == "serve":
        cmd_serve(args)
    elif args.cmd == "stop":
        cmd_stop(args)
    elif args.cmd == "train-ddp":
        cmd_train_ddp(args)


if __name__ == "__main__":
    main()

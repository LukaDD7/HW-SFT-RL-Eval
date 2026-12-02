"""Plan and run the contract benchmark suite against a Vision-OPD checkpoint."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from .thinking_adapter import (
    VALID_MODES,
    apply_environment,
    benchmark_for_task,
    mode_from_environment,
    protocol_record,
    validate_resume_protocol,
    verify_server_template,
)

# ---------------------------------------------------------------------------
# Per-process signal flag – set by the SIGTERM/SIGINT handler so the main
# loop can interrupt gracefully after the current benchmark finishes.
# ---------------------------------------------------------------------------
_interrupted = False


def _handle_interrupt(signum: int, _frame: Any) -> None:
    global _interrupted
    _interrupted = True
    # Re-install default handler so a second signal kills hard.
    signal.signal(signum, signal.SIG_DFL)


_ENV_DEFAULT_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)[:-]-(.*?)\}")

# Run/served names sometimes carry a stable checkpoint identity.  Those labels
# must not be attached to a different local checkpoint.  The rules below are
# deliberately tied to project-specific public run names, not to a particular
# node or NFS mount.
_CHECKPOINT_IDENTITY_RULES: tuple[tuple[str, str], ...] = (
    # The run-name marker is more specific than "PTDPO" because it also pins
    # revision r4 and step 390.
    ("ptdpo_r4_step390", "qwen3vl_ptdpo_r4_step390"),
    ("tailsft_mmf122k_1ep", "qwen3vl_sft_tailsft_mmf122k_1ep"),
    ("base_qwen3vl8b", "Qwen3-VL-8B-Instruct"),
    ("vision_opd_gs65", "Vision-OPD-Qwen3.5-4B/global_step_65"),
)


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        value = _ENV_DEFAULT_RE.sub(
            lambda match: os.environ.get(match.group(1), match.group(2)), value
        )
        return os.path.expandvars(value)
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    return value


def validate_checkpoint_identity(
    checkpoint: str | Path,
    *,
    run_name: str,
    served_model_name: str,
    previous_checkpoint: str | Path | None = None,
) -> str:
    """Return a canonical checkpoint path after checking project labels.

    An OpenAI-compatible endpoint exposes only its alias, not the underlying
    model directory.  The runner therefore checks the local checkpoint that the
    caller asks it to record and, for known project run names, refuses to
    attach a checkpoint identity to a different path.  Resume additionally
    requires the exact same canonical checkpoint as the original manifest.
    """
    canonical = str(Path(checkpoint).expanduser().resolve())
    normalized_checkpoint = canonical.lower().replace("\\", "/")
    identity_sources = f"{run_name} {served_model_name}".lower()

    for run_marker, checkpoint_marker in _CHECKPOINT_IDENTITY_RULES:
        if run_marker in identity_sources and checkpoint_marker.lower() not in normalized_checkpoint:
            raise ValueError(
                "checkpoint identity mismatch: run/served name contains "
                f"{run_marker!r}, but checkpoint {canonical!r} does not contain "
                f"{checkpoint_marker!r}. Set EVAL_CKPT to the intended HF model "
                "directory; never mix an old default checkpoint with a new run label."
            )

    if "ptdpo" in identity_sources and "ptdpo" not in normalized_checkpoint:
        raise ValueError(
            "checkpoint identity mismatch: PTD-PO run/served name requires a "
            f"PTD-PO checkpoint, got {canonical!r}"
        )
    if "tailsft" in identity_sources and "tailsft" not in normalized_checkpoint:
        raise ValueError(
            "checkpoint identity mismatch: TailSFT run/served name requires a "
            f"TailSFT checkpoint, got {canonical!r}"
        )

    if previous_checkpoint is not None:
        previous_canonical = str(Path(previous_checkpoint).expanduser().resolve())
        if canonical != previous_canonical:
            raise ValueError(
                "resume checkpoint mismatch: "
                f"current={canonical!r}, prior={previous_canonical!r}. "
                "Use the original checkpoint, or start a new run directory."
            )
    return canonical


@dataclass(frozen=True)
class BenchmarkSpec:
    benchmark_id: str
    contract_name: str
    category: str
    runner: str
    task: str | None
    source_file: str | None
    metric_tier: str
    scoring: str
    primary_metric: str | None
    max_new_tokens: int
    judge_required: bool
    note: str = ""

    @classmethod
    def from_mapping(cls, benchmark_id: str, value: Mapping[str, Any]) -> "BenchmarkSpec":
        required = ("contract_name", "category", "runner", "metric_tier", "scoring")
        missing = [key for key in required if key not in value]
        if missing:
            raise ValueError(f"benchmark {benchmark_id!r} missing fields: {', '.join(missing)}")
        runner = str(value["runner"])
        task = value.get("task")
        source_file = value.get("source_file")
        if runner == "lmms_eval" and not task:
            raise ValueError(f"benchmark {benchmark_id!r} requires task for lmms_eval")
        if runner == "replay_openai" and not source_file:
            raise ValueError(f"benchmark {benchmark_id!r} requires source_file for replay")
        return cls(
            benchmark_id=benchmark_id,
            contract_name=str(value["contract_name"]),
            category=str(value["category"]),
            runner=runner,
            task=str(task) if task else None,
            source_file=str(source_file) if source_file else None,
            metric_tier=str(value["metric_tier"]),
            scoring=str(value["scoring"]),
            primary_metric=(str(value["primary_metric"]) if value.get("primary_metric") else None),
            max_new_tokens=int(value.get("max_new_tokens", 1024)),
            judge_required=bool(value.get("judge_required", False)),
            note=str(value.get("note", "")),
        )


@dataclass(frozen=True)
class SuiteConfig:
    path: Path
    raw: dict[str, Any]
    defaults: dict[str, Any]
    backend: dict[str, Any]
    profiles: dict[str, list[str]]
    benchmarks: dict[str, BenchmarkSpec]


def load_suite(path: str | Path) -> SuiteConfig:
    config_path = Path(path).expanduser().resolve()
    raw_value = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw_value, dict):
        raise ValueError("suite config must be a mapping")
    raw = _expand_env(raw_value)
    defaults = dict(raw.get("defaults", {}))
    backend = dict(raw.get("backend", {}))
    profiles = {str(k): [str(item) for item in v] for k, v in raw.get("profiles", {}).items()}
    benchmarks = {
        str(key): BenchmarkSpec.from_mapping(str(key), value)
        for key, value in raw.get("benchmarks", {}).items()
    }
    for profile, ids in profiles.items():
        unknown = [item for item in ids if item not in benchmarks]
        if unknown:
            raise ValueError(f"profile {profile!r} has unknown benchmarks: {unknown}")
    return SuiteConfig(config_path, raw, defaults, backend, profiles, benchmarks)


def select_benchmarks(
    suite: SuiteConfig, profile: str, explicit: Sequence[str] | None = None
) -> list[BenchmarkSpec]:
    ids = list(explicit or ())
    if not ids:
        if profile not in suite.profiles:
            raise ValueError(f"unknown profile {profile!r}; choose from {sorted(suite.profiles)}")
        ids = suite.profiles[profile]
    unknown = [item for item in ids if item not in suite.benchmarks]
    if unknown:
        raise ValueError(f"unknown benchmark ids: {unknown}")
    return [suite.benchmarks[item] for item in ids]


def _model_args(
    *, backend: str, defaults: Mapping[str, Any], checkpoint: str, api_base: str
) -> str:
    if backend == "openai":
        values = {
            "model": defaults["served_model_name"],
            "base_url": api_base,
            "api_key": defaults.get("api_key", "EMPTY"),
            "timeout": 600,
            "num_concurrent": _client_workers(defaults),
            "httpx_trust_env": "false",
        }
        for key in ("prefix_aware_queue", "adaptive_max_concurrency"):
            if key in defaults:
                values[key] = str(defaults[key]).lower()
    elif backend == "async_openai":
        values = {
            "model": defaults["served_model_name"],
            "base_url": api_base,
            "api_key": defaults.get("api_key", "EMPTY"),
            "timeout": 600,
            "is_qwen3_vl": "true",
        }
        if system_instruction := os.environ.get("SFT_RL_SYSTEM_INSTRUCTION"):
            values["system_prompt"] = system_instruction
    elif backend == "vllm":
        values = {
            "model": checkpoint,
            "tensor_parallel_size": defaults.get("tensor_parallel_size", 1),
            "gpu_memory_utilization": defaults.get("gpu_memory_utilization", 0.85),
            "max_model_len": defaults.get("max_model_len", 65536),
            "reasoning_parser": "qwen3",
            "trust_remote_code": "true",
        }
    else:
        raise ValueError(f"unsupported inference backend: {backend}")
    return ",".join(f"{key}={value}" for key, value in values.items())


def _client_workers(defaults: Mapping[str, Any]) -> int:
    workers = int(os.environ.get("EVAL_CLIENT_WORKERS") or defaults.get("workers", 8))
    if workers < 1:
        raise ValueError("Evaluation request concurrency must be positive")
    return workers


def generation_budget(spec: BenchmarkSpec) -> int:
    """Resolve the same per-benchmark budget for every prompt mode and runner."""
    budget = int(os.environ.get("SFT_RL_MAX_NEW_TOKENS_OVERRIDE", "") or spec.max_new_tokens)
    if budget <= 0:
        raise ValueError(f"max_new_tokens must be positive, got {budget}")
    return budget


def validate_resume_budgets(previous: Mapping[str, int] | None, current: Mapping[str, int]) -> None:
    for benchmark_id, budget in current.items():
        if previous is None or previous.get(benchmark_id) != budget:
            raise ValueError(
                f"resume generation budget mismatch for {benchmark_id}: "
                f"current={budget}, prior={(previous or {}).get(benchmark_id)}. Use a new run directory."
            )


def validate_resume_benchmarks(
    previous: Mapping[str, Any], current: Sequence[str]
) -> None:
    """Prevent results from a different benchmark selection entering a resumed manifest."""
    current_ids = [str(benchmark_id) for benchmark_id in current]
    requested = previous.get("requested_benchmarks")
    if requested is not None:
        matches = (
            isinstance(requested, list)
            and len(requested) == len(current_ids)
            and {str(benchmark_id) for benchmark_id in requested} == set(current_ids)
        )
        if not matches:
            raise ValueError(
                "resume benchmark set mismatch: "
                f"current={current_ids}, prior requested={requested}. Use a new run directory."
            )
        return

    previous_ids = {
        str(record.get("benchmark_id"))
        for record in previous.get("runs", [])
    }
    unexpected = previous_ids - set(current_ids)
    if unexpected:
        raise ValueError(
            "resume benchmark set mismatch: "
            f"prior run contains benchmarks outside the current request: {sorted(unexpected)}. "
            "Use a new run directory."
        )


def build_command(
    spec: BenchmarkSpec,
    *,
    suite: SuiteConfig,
    run_dir: Path,
    python: str,
    inference_backend: str,
    checkpoint: str,
    api_base: str,
    limit: float | None,
    judge_policy: str,
    repeat_index: int = 0,
) -> list[str] | None:
    think_mode = mode_from_environment()
    if think_mode != "auto":
        benchmark_for_task(spec.benchmark_id)
        if inference_backend != "openai":
            raise ValueError("Think adapter requires --inference-backend openai")
    if spec.judge_required and judge_policy == "defer":
        return None
    defaults = suite.defaults
    repeat_count = int(defaults.get("repeat_count", 1))
    sampling_temperature = float(defaults.get("sampling_temperature", 0.0))
    if repeat_count < 1:
        raise ValueError(f"defaults.repeat_count must be >= 1, got {repeat_count}")
    if repeat_count > 1 and sampling_temperature <= 0:
        raise ValueError(
            "defaults.sampling_temperature must be > 0 when defaults.repeat_count > 1"
        )
    if repeat_index < 0 or repeat_index >= repeat_count:
        raise ValueError(f"repeat_index must be in [0, {repeat_count}), got {repeat_index}")

    if spec.runner == "lmms_eval":
        if think_mode == "auto" and os.environ.get("SFT_RL_SYSTEM_INSTRUCTION"):
            # Preserve the upstream opt-in path; explicit prompt modes use
            # the OpenAI chat adapter instead of comma-separated model args.
            inference_backend = "async_openai"
        max_new_tokens = generation_budget(spec)
        command = [
            python,
            "-m",
            "dual_track_opd.eval.lmms_thinking" if inference_backend == "openai" else "lmms_eval",
            "--model",
            inference_backend,
            "--model_args",
            _model_args(
                backend=inference_backend,
                defaults=defaults,
                checkpoint=checkpoint,
                api_base=api_base,
            ),
            "--tasks",
            str(spec.task),
            "--batch_size",
            str(defaults.get("batch_size", 1)),
            "--seed",
            str(int(defaults.get("seed", 42)) + repeat_index),
            "--gen_kwargs",
            f"temperature={sampling_temperature},max_new_tokens={max_new_tokens}",
            "--log_samples",
            "--log_samples_suffix",
            f"vision_opd_{spec.benchmark_id}",
            "--output_path",
            str(_repeat_output_dir(run_dir, "lmms", spec.benchmark_id, repeat_index, repeat_count)),
            "--use_cache",
            str(_repeat_output_dir(run_dir, "cache", "", repeat_index, repeat_count)),
            "--trust_remote_code",
            "--show_config",
        ]
        if limit is not None:
            command.extend(["--limit", str(limit)])
        include_task_path = defaults.get("include_task_path")
        if include_task_path:
            # Extra task directories (e.g. eval_tasks/opd_v2 overrides) are
            # indexed after the bundled lmms-eval tasks, so override tasks
            # must use fresh task names to survive conflict resolution.
            command.extend(["--include_path", str(include_task_path)])
        if spec.judge_required and judge_policy == "predict":
            command.append("--predict_only")
        return command

    if spec.runner == "replay_openai":
        if inference_backend != "openai":
            return None
        source = Path(str(defaults["prior_raw_root"])) / str(spec.source_file)
        command = [
            python,
            "-m",
            "dual_track_opd.eval.run_vlm_eval",
            "--input-jsonl",
            str(source),
            "--output-jsonl",
            str(_repeat_replay_path(run_dir, spec.benchmark_id, repeat_index, repeat_count)),
            "--dataset",
            spec.contract_name,
            "--dataset-root",
            str(defaults["dataset_root"]),
            "--api-base",
            api_base,
            "--api-key",
            str(defaults.get("api_key", "EMPTY")),
            "--model",
            str(defaults["served_model_name"]),
            "--max-tokens",
            str(generation_budget(spec)),
            "--temperature",
            str(sampling_temperature),
            "--seed",
            str(int(defaults.get("seed", 42)) + repeat_index),
            "--workers",
            str(_client_workers(defaults)),
            "--resume",
        ]
        if limit is not None:
            command.extend(["--limit", str(int(limit))])
        return command
    raise ValueError(f"unsupported runner {spec.runner!r} for {spec.benchmark_id}")


def _repeat_output_dir(
    run_dir: Path, parent: str, benchmark_id: str, repeat_index: int, repeat_count: int
) -> Path:
    path = run_dir / parent
    if benchmark_id:
        path /= benchmark_id
    return path / f"repeat_{repeat_index}" if repeat_count > 1 else path


def _repeat_replay_path(
    run_dir: Path, benchmark_id: str, repeat_index: int, repeat_count: int
) -> Path:
    path = run_dir / "replay"
    if repeat_count > 1:
        return path / f"{benchmark_id}.repeat_{repeat_index}.jsonl"
    return path / f"{benchmark_id}.jsonl"


def _expected_result_path(
    *, spec: BenchmarkSpec, run_dir: Path, repeat_index: int, repeat_count: int
) -> Path:
    if spec.runner == "replay_openai":
        return _repeat_replay_path(run_dir, spec.benchmark_id, repeat_index, repeat_count)
    return _repeat_output_dir(
        run_dir, "lmms", spec.benchmark_id, repeat_index, repeat_count
    )


def _repeat_has_results(
    *, spec: BenchmarkSpec, run_dir: Path, repeat_index: int, repeat_count: int
) -> bool:
    path = _expected_result_path(
        spec=spec, run_dir=run_dir, repeat_index=repeat_index, repeat_count=repeat_count
    )
    if spec.runner == "replay_openai":
        return path.is_file() and path.stat().st_size > 0
    return path.is_dir() and any(candidate.is_file() for candidate in path.rglob("*.json"))


def build_commands(
    spec: BenchmarkSpec,
    *,
    suite: SuiteConfig,
    run_dir: Path,
    python: str,
    inference_backend: str,
    checkpoint: str,
    api_base: str,
    limit: float | None,
    judge_policy: str,
) -> list[list[str]]:
    repeat_count = int(suite.defaults.get("repeat_count", 1))
    first = build_command(
        spec,
        suite=suite,
        run_dir=run_dir,
        python=python,
        inference_backend=inference_backend,
        checkpoint=checkpoint,
        api_base=api_base,
        limit=limit,
        judge_policy=judge_policy,
        repeat_index=0,
    )
    if first is None:
        return []
    commands = [first]
    for repeat_index in range(1, repeat_count):
        command = build_command(
            spec,
            suite=suite,
            run_dir=run_dir,
            python=python,
            inference_backend=inference_backend,
            checkpoint=checkpoint,
            api_base=api_base,
            limit=limit,
            judge_policy=judge_policy,
            repeat_index=repeat_index,
        )
        assert command is not None
        commands.append(command)
    return commands


def _git_state(repo: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        completed = subprocess.run(
            ["git", *args], cwd=repo, check=False, text=True, capture_output=True
        )
        return completed.stdout.strip()

    status = run("status", "--short")
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(status), "status": status}


def _dataset_manifest_hash(specs: Sequence[BenchmarkSpec], backend: Mapping[str, Any]) -> str:
    payload = {
        "backend_commit": backend.get("commit"),
        "datasets": [
            {
                "id": spec.benchmark_id,
                "task": spec.task,
                "source_file": spec.source_file,
                "scoring": spec.scoring,
            }
            for spec in specs
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _judge_environment() -> dict[str, str]:
    required = ("JUDGE_API_KEY", "JUDGE_API_URL", "JUDGE_MODEL")
    missing = [key for key in required if not os.environ.get(key)]
    if missing:
        raise ValueError(
            "judge scoring requires environment variables: " + ", ".join(missing)
        )
    env = os.environ.copy()
    env.update(
        {
            "OPENAI_API_KEY": os.environ["JUDGE_API_KEY"],
            "OPENAI_API_URL": os.environ["JUDGE_API_URL"],
            "MODEL_VERSION": os.environ["JUDGE_MODEL"],
            "API_TYPE": os.environ.get("JUDGE_API_TYPE", "openai"),
        }
    )
    return env


def _check_openai_endpoint(api_base: str, api_key: str) -> None:
    request = urllib.request.Request(
        f"{api_base.rstrip('/')}/models",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            if response.status != 200:
                raise RuntimeError(f"unexpected HTTP status {response.status}")
    except (OSError, urllib.error.URLError) as exc:
        raise RuntimeError(
            f"Vision-OPD endpoint is not ready at {api_base}; "
            "start scripts/eval/start_vision_opd_server.sh first"
        ) from exc


def _print_plan(
    rows: Sequence[tuple[BenchmarkSpec, list[list[str]]]],
    judge_policy: str,
    skip_ids: set[str] | None = None,
) -> None:
    skip_ids = skip_ids or set()
    print("id\tcategory\ttier\tscoring\tstatus")
    for spec, command in rows:
        if spec.benchmark_id in skip_ids:
            status = "skipped:resume"
        elif not command:
            if spec.judge_required and judge_policy == "defer":
                status = "deferred:judge"
            else:
                status = "deferred:requires_openai_endpoint"
        elif spec.judge_required and judge_policy == "predict":
            status = "predict_only"
        else:
            status = "ready"
        print(
            f"{spec.benchmark_id}\t{spec.category}\t{spec.metric_tier}\t"
            f"{spec.scoring}\t{status}"
        )
    print("\nCommands:")
    for spec, command in rows:
        for repeat_index, repeat_command in enumerate(command):
            print(f"\n# {spec.contract_name} (repeat {repeat_index})\n{shlex.join(repeat_command)}")


def _save_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    """Atomically write the run manifest so crashes never produce a partial file."""
    tmp = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(manifest_path)


def _adopt_completed_judged_sidecar(
    args: argparse.Namespace, *, output_root: Path, checkpoint: str,
) -> None:
    if args.resume_from or not args.run_name or os.environ.get("HW_EVAL_JUDGED_SIDECAR_WORKER") == "1":
        return
    run_dir = output_root / args.run_name
    state_dir = output_root / ".b6_sidecars" / args.run_name
    owner_path = state_dir / "owner.json"
    if not owner_path.exists() and not owner_path.is_symlink():
        return
    if state_dir.is_symlink() or owner_path.is_symlink() or not owner_path.is_file():
        raise ValueError(f"Unsafe judged-sidecar state: {state_dir}")
    owner = json.loads(owner_path.read_text(encoding="utf-8"))
    if (
        owner.get("kind") != "midterm_b6_judged_sidecar_owner"
        or owner.get("run_name") != args.run_name
        or Path(owner.get("run_dir", "")) != run_dir
    ):
        raise ValueError(f"Judged-sidecar owner does not match this run: {owner_path}")

    timeout = float(os.environ.get("HW_EVAL_SIDECAR_WAIT_SECONDS", "86400"))
    if not math.isfinite(timeout) or timeout < 0:
        raise ValueError("HW_EVAL_SIDECAR_WAIT_SECONDS must be finite and nonnegative")
    deadline = time.monotonic() + timeout
    with (state_dir / "sidecar.lock").open("a+b") as lock:
        while True:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for judged sidecar: {run_dir}")
                time.sleep(1.0)
        try:
            handoff_path = run_dir / "sidecar_handoff.json"
            manifest_path = run_dir / "run_manifest.json"
            if (
                run_dir.is_symlink()
                or handoff_path.is_symlink()
                or not handoff_path.is_file()
                or manifest_path.is_symlink()
                or not manifest_path.is_file()
            ):
                raise ValueError(f"Judged sidecar did not produce a complete handoff: {run_dir}")
            handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
            manifest_record = handoff.get("manifest", {})
            if (
                handoff.get("kind") != "midterm_b6_judged_sidecar_handoff"
                or handoff.get("status") != "PASS"
                or handoff.get("phase") != "full"
                or handoff.get("run_name") != args.run_name
                or Path(handoff.get("run_dir", "")) != run_dir
                or Path(handoff.get("checkpoint", "")) != Path(checkpoint)
                or manifest_record.get("path") != str(manifest_path)
                or manifest_record.get("bytes") != manifest_path.stat().st_size
                or manifest_record.get("sha256") != hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            ):
                raise ValueError(f"Judged-sidecar handoff failed identity checks: {handoff_path}")
            args.resume_from = str(run_dir)
            print(f"[sidecar] adopting audited judged results from {run_dir}", flush=True)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def run_suite(args: argparse.Namespace) -> int:
    global _interrupted

    apply_environment(os.environ, getattr(args, "think_mode", None))
    thinking_protocol = protocol_record()

    suite = load_suite(args.config)
    repeat_count = int(suite.defaults.get("repeat_count", 1))
    sampling_temperature = float(suite.defaults.get("sampling_temperature", 0.0))
    if repeat_count < 1:
        raise ValueError(f"defaults.repeat_count must be >= 1, got {repeat_count}")
    if repeat_count > 1 and sampling_temperature <= 0:
        raise ValueError(
            "defaults.sampling_temperature must be > 0 when defaults.repeat_count > 1"
        )
    explicit = [part for value in args.benchmarks for part in value.split(",") if part]
    specs = select_benchmarks(suite, args.profile, explicit or None)
    checkpoint = str(Path(args.checkpoint or suite.defaults["checkpoint"]).expanduser())
    api_base = str(args.api_base or suite.defaults["api_base"])
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%z")
    output_root = Path(os.path.abspath(os.path.expanduser(
        args.output_root or suite.defaults["output_root"]
    )))
    _adopt_completed_judged_sidecar(args, output_root=output_root, checkpoint=checkpoint)

    # ---- resume logic ---------------------------------------------------
    existing_manifest: dict[str, Any] | None = None
    completed_ids: set[str] = set()
    if args.resume_from:
        resume_path = Path(args.resume_from).expanduser()
        if not resume_path.is_dir():
            raise FileNotFoundError(f"resume run directory not found: {resume_path}")
        manifest_candidate = resume_path / "run_manifest.json"
        if not manifest_candidate.is_file():
            raise FileNotFoundError(f"manifest not found in resume directory: {manifest_candidate}")
        existing_manifest = json.loads(manifest_candidate.read_text(encoding="utf-8"))
        validate_resume_protocol(existing_manifest.get("thinking_protocol"), thinking_protocol)
        validate_resume_benchmarks(
            existing_manifest,
            [spec.benchmark_id for spec in specs],
        )
        validate_resume_budgets(
            existing_manifest.get("generation_budgets"),
            {spec.benchmark_id: generation_budget(spec) for spec in specs},
        )
        if int(existing_manifest.get("repeat_count", 1)) != repeat_count:
            raise ValueError(
                "resume protocol mismatch: expected "
                f"repeat_count={repeat_count}, prior repeat_count="
                f"{int(existing_manifest.get('repeat_count', 1))}. Use a new run directory."
            )
        checkpoint = validate_checkpoint_identity(
            checkpoint,
            run_name=str(existing_manifest.get("run_name", resume_path.name)),
            served_model_name=str(suite.defaults["served_model_name"]),
            previous_checkpoint=existing_manifest.get("checkpoint_path"),
        )
        for run_rec in existing_manifest.get("runs", []):
            if (
                run_rec.get("status") == "completed"
                and int(run_rec.get("repeat_count", 1)) == repeat_count
            ):
                completed_ids.add(run_rec["benchmark_id"])
        if completed_ids:
            print(f"[resume] {len(completed_ids)} benchmark(s) already completed: {sorted(completed_ids)}")

        # Re-use the existing run directory so cache and intermediate outputs
        # are picked up automatically.
        run_dir = resume_path
        run_name = existing_manifest.get("run_name", run_dir.name)
        output_root = run_dir.parent
    else:
        run_name = args.run_name or f"{args.profile}_{timestamp}"
        output_root = Path(args.output_root or suite.defaults["output_root"]).expanduser()
        run_dir = output_root / run_name
        checkpoint = validate_checkpoint_identity(
            checkpoint,
            run_name=run_name,
            served_model_name=str(suite.defaults["served_model_name"]),
        )

    rows = [
        (
            spec,
            build_commands(
                spec,
                suite=suite,
                run_dir=run_dir,
                python=args.python,
                inference_backend=args.inference_backend,
                checkpoint=checkpoint,
                api_base=api_base,
                limit=args.limit,
                judge_policy=args.judge_policy,
            ),
        )
        for spec in specs
    ]
    _print_plan(rows, args.judge_policy, completed_ids)
    if not args.execute:
        return 0

    if args.inference_backend == "vllm" and not Path(checkpoint).is_dir():
        raise FileNotFoundError(f"Vision-OPD checkpoint not found: {checkpoint}")

    # Only check the endpoint if there are actually benchmarks to run.
    pending = [
        (spec, commands) for spec, commands in rows
        if commands and spec.benchmark_id not in completed_ids
    ]
    if pending and args.inference_backend == "openai":
        _check_openai_endpoint(api_base, str(suite.defaults.get("api_key", "EMPTY")))
    prompt_check = None
    if pending and thinking_protocol["mode"] != "auto":
        prompt_check = verify_server_template(
            checkpoint, thinking_protocol["mode"], api_base,
            str(suite.defaults["served_model_name"]), str(suite.defaults.get("api_key", "EMPTY")),
        )
    for spec, commands in rows:
        if commands and spec.runner == "replay_openai" and spec.benchmark_id not in completed_ids:
            source = Path(str(suite.defaults["prior_raw_root"])) / str(spec.source_file)
            if not source.is_file():
                raise FileNotFoundError(f"prior raw replay source not found: {source}")
            dataset_root = Path(str(suite.defaults["dataset_root"]))
            if not dataset_root.is_dir():
                raise FileNotFoundError(f"dataset root not found: {dataset_root}")

    # ---- new run or resume ----------------------------------------------
    if existing_manifest is None:
        run_dir.mkdir(parents=True, exist_ok=False)
        repo_root = Path(__file__).resolve().parents[3]
        manifest: dict[str, Any] = {
            "suite": suite.raw.get("suite", {}),
            "profile": args.profile,
            "requested_benchmarks": [spec.benchmark_id for spec in specs],
            "run_name": run_name,
            "started_at": datetime.now().astimezone().isoformat(),
            "repo": _git_state(repo_root),
            "backend": suite.backend,
            "resolved_config": suite.raw,
            "dataset_manifest_hash": _dataset_manifest_hash(specs, suite.backend),
            "dataset_manifest_kind": "logical_task_registry",
            "checkpoint_path": checkpoint,
            "raw_output_path": str(run_dir),
            "inference_backend": args.inference_backend,
            "thinking_protocol": thinking_protocol,
            "generation_budgets": {
                spec.benchmark_id: generation_budget(spec) for spec in suite.benchmarks.values()
            },
            "api_base": api_base,
            "judge_policy": args.judge_policy,
            "repeat_count": repeat_count,
            "sampling_temperature": sampling_temperature,
            "protocol": f"avg@{repeat_count}" if repeat_count > 1 else "single-generation",
            "runs": [],
            "notes": "Raw outputs remain outside Git; judge-dependent metrics are explicitly classified.",
        }
    else:
        manifest = existing_manifest
        manifest.setdefault("notes", "")
        manifest["notes"] += (
            f" Resumed at {datetime.now().astimezone().isoformat()}; "
            f"{len(completed_ids)} benchmarks already complete."
        )

    manifest_path = run_dir / "run_manifest.json"
    if prompt_check is not None:
        _save_manifest(run_dir / "server_prompt_check.json", prompt_check)
    _save_manifest(manifest_path, manifest)

    # ---- signal handling ------------------------------------------------
    # Install handlers so the run can be interrupted gracefully.
    # After the current benchmark finishes the loop exits and the manifest
    # is flushed – no partial state is lost (cache preserves LM responses).
    signal.signal(signal.SIGTERM, _handle_interrupt)
    signal.signal(signal.SIGINT, _handle_interrupt)

    env = _judge_environment() if args.judge_policy == "score" else os.environ.copy()
    overall_rc = 0
    for spec, commands in rows:
        if _interrupted:
            print(f"\n[interrupted] stopping before {spec.contract_name}", flush=True)
            break

        # ---- skip already-completed benchmarks on resume ----------------
        if spec.benchmark_id in completed_ids:
            print(f"\n[skip] {spec.contract_name} (already completed in prior run)", flush=True)
            continue

        record: dict[str, Any] = {
            "benchmark_id": spec.benchmark_id,
            "contract_name": spec.contract_name,
            "category": spec.category,
            "metric_tier": spec.metric_tier,
            "scoring": spec.scoring,
            "primary_metric": spec.primary_metric,
            "command": commands,
            "repeat_count": repeat_count,
            "max_new_tokens": generation_budget(spec),
        }
        if not commands:
            record["status"] = "deferred"
            record["reason"] = (
                "judge required" if spec.judge_required else "OpenAI-compatible endpoint required"
            )
        else:
            all_succeeded = True
            for repeat_index, command in enumerate(commands):
                # Separate cache run IDs prevent an earlier repeat from being
                # reused as a different sample. Sampling temperature is > 0,
                # so lmms-eval also marks these generations non-cacheable.
                run_env = env.copy()
                apply_environment(run_env)
                mode_suffix = (
                    "" if thinking_protocol["mode"] == "auto"
                    else f"__{thinking_protocol['sha256']}"
                )
                run_env["LMMS_CACHE_RUN_ID"] = (
                    f"{manifest['run_name']}__{spec.benchmark_id}__repeat_{repeat_index}{mode_suffix}"
                )
                run_env["HW_EVAL_PROMPT_AUDIT_DIR"] = str(
                    _repeat_output_dir(run_dir, "prompt_previews", "", repeat_index, repeat_count)
                )

                print(f"\n[run] {spec.contract_name} (repeat {repeat_index})", flush=True)
                completed = subprocess.run(command, check=False, env=run_env)
                has_results = _repeat_has_results(
                    spec=spec,
                    run_dir=run_dir,
                    repeat_index=repeat_index,
                    repeat_count=repeat_count,
                )
                succeeded = completed.returncode == 0 and has_results
                record[f"returncode_repeat_{repeat_index}"] = completed.returncode
                if not succeeded:
                    all_succeeded = False
                    record["failed_repeat_index"] = repeat_index
                    record["failure_reason"] = (
                        f"{spec.runner}_returned_nonzero"
                        if completed.returncode != 0
                        else f"{spec.runner}_returned_no_result_files"
                    )
                    overall_rc = completed.returncode if completed.returncode != 0 else 1
                    break
            record["status"] = "completed" if all_succeeded else "failed"
            if not all_succeeded and not args.keep_going:
                manifest["runs"].append(record)
                _save_manifest(manifest_path, manifest)
                break
        manifest["runs"].append(record)
        _save_manifest(manifest_path, manifest)

    manifest["finished_at"] = datetime.now().astimezone().isoformat()
    manifest["returncode"] = overall_rc
    _save_manifest(manifest_path, manifest)

    if _interrupted:
        print("[interrupted] manifest saved — re-run with --resume-from to continue.", flush=True)
    return overall_rc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/eval/project_vision_opd.yaml", help="Suite YAML path."
    )
    parser.add_argument("--profile", default="acceptance_core")
    parser.add_argument(
        "--benchmarks", action="append", default=[], help="Comma-separated benchmark ids."
    )
    parser.add_argument("--checkpoint")
    parser.add_argument(
        "--think-mode", choices=VALID_MODES,
        help="B6 adapter mode; defaults to SFT_RL_THINK_MODE or auto.",
    )
    parser.add_argument("--api-base")
    parser.add_argument("--output-root")
    parser.add_argument("--run-name")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--inference-backend", choices=("openai", "vllm"), default="openai")
    parser.add_argument("--judge-policy", choices=("defer", "predict", "score"), default="defer")
    parser.add_argument("--limit", type=float)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument("--resume-from", help="Resume from a previous run directory (skip completed benchmarks).")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        raise SystemExit(run_suite(args))
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    main()

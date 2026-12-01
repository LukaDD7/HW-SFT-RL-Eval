"""Run five independent Project15 extension benchmarks beside active B6 work."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any, Mapping

from .gpu_resources import resolve_gpu_ids
from .midterm_b6_followup import (
    REPEATS,
    SEEDS,
    SMOKE_ROWS,
    _absolute,
    _audit_lmms_results,
    _audit_repeat_command,
    _evaluation_environment,
    _file_record,
    _file_sha256,
    _finite,
    _integer,
    _load_json,
    _required_file,
    _utc_now,
    _write_json,
)
from .midterm_b6_judged_sidecar import (
    JOB_KIND as SIDECAR_JOB_KIND,
    _verify_source,
    bind_source_job,
    completed_followup,
)
from .project_summary import summarize_run
from .thinking_adapter import VALID_MODES, formal_think_mode


JOB_KIND = "midterm_b15_extension"
LAUNCH_KIND = "midterm_b15_extension_launch"
STATUS_KIND = "midterm_b15_extension_status"
CONFIG = "configs/eval/project15_extension.yaml"
MV_MATH_FULL_ROWS = 2009
JUDGE_MODEL = "Qwen3-VL-32B-Instruct"
EXTENSION_BENCHMARKS = ("mmsi_bench", "blink", "mathvista", "mmvet", "mv_math")
BLINK_TASKS = (
    "blink_art_style_offline",
    "blink_counting_offline",
    "blink_forensic_detection_offline",
    "blink_functional_correspondence_offline",
    "blink_iq_test_offline",
    "blink_jigsaw_offline",
    "blink_multi_view_reasoning_offline",
    "blink_object_localization_offline",
    "blink_relative_depth_offline",
    "blink_relative_reflectance_offline",
    "blink_semantic_correspondence_offline",
    "blink_spatial_relation_offline",
    "blink_visual_correspondence_offline",
    "blink_visual_similarity_offline",
)
LMMS_TASKS = {
    "mmsi_bench": ("mmsi_bench_offline",),
    "blink": BLINK_TASKS,
    "mathvista": (
        "mathvista_testmini_cot_offline",
        "mathvista_testmini_solution_offline",
        "mathvista_testmini_format_offline",
    ),
    "mmvet": ("mmvet_offline",),
}
BLINK_FULL_ROWS = dict(zip(BLINK_TASKS, (117, 120, 132, 130, 150, 150, 133, 122, 124, 134, 139, 143, 172, 135)))
LMMS_PARENT_TASKS = {
    "blink": "blink_offline",
    "mathvista": "mathvista_testmini_offline",
}
LMMS_FULL_ROWS = {
    "mmsi_bench": {"mmsi_bench_offline": 1000},
    "blink": BLINK_FULL_ROWS,
    "mathvista": {task: 1000 for task in LMMS_TASKS["mathvista"]},
    "mmvet": {"mmvet_offline": 218},
}


@dataclass(frozen=True)
class GroupSpec:
    name: str
    suffix: str
    judge_policy: str
    benchmarks: tuple[str, ...]


@dataclass(frozen=True)
class WorkerSpec:
    name: str
    run_label: str
    resources: Mapping[str, str]
    groups: tuple[GroupSpec, ...]


def worker_specs(environment: Mapping[str, str], devices: tuple[str, ...] = ()) -> tuple[WorkerSpec, ...]:
    if devices:
        resources = {
            "EVAL_GPU_IDS": ",".join(devices),
            "EVAL_PORT": environment.get("EVAL_PORT", "8000"),
            "EVAL_JUDGE_PORT": environment.get("EVAL_JUDGE_PORT", "8001"),
            "EVAL_WORKERS_PER_GPU": environment.get("EVAL_WORKERS_PER_GPU", "8"),
        }
        if any(not value.isdigit() for key, value in resources.items() if key.endswith("_PORT")):
            raise ValueError("Extension endpoint ports must be nonnegative integers")
        return (WorkerSpec(
            "all", "all", resources,
            (
                GroupSpec("nojudge", "_nojudge", "defer", ("mv_math", "mmsi_bench", "blink")),
                GroupSpec("judged", "_judged", "score", ("mathvista", "mmvet")),
            ),
        ),)
    values = {
        key: str(environment.get(key, default))
        for key, default in (
            ("B15_A_GPU", "5"),
            ("B15_A_PORT", "8005"),
            ("B15_B_GPU", "6"),
            ("B15_B_PORT", "8006"),
            ("B15_JUDGE_GPU", "7"),
            ("B15_JUDGE_PORT", "8007"),
        )
    }
    if not all(value.isdigit() for value in values.values()):
        raise ValueError("Extension GPU and port values must be nonnegative integers")
    return (
        WorkerSpec(
            "mmsi_blink", "mmsi_blink",
            {"EVAL_GPU": values["B15_A_GPU"], "EVAL_PORT": values["B15_A_PORT"]},
            (GroupSpec("nojudge", "_nojudge", "defer", ("mmsi_bench", "blink")),),
        ),
        WorkerSpec(
            "math_judged", "math_judged",
            {
                "EVAL_GPU": values["B15_B_GPU"],
                "EVAL_PORT": values["B15_B_PORT"],
                "EVAL_JUDGE_GPU": values["B15_JUDGE_GPU"],
                "EVAL_JUDGE_PORT": values["B15_JUDGE_PORT"],
            },
            (
                GroupSpec("nojudge", "_nojudge", "defer", ("mv_math",)),
                GroupSpec("judged", "_judged", "score", ("mathvista", "mmvet")),
            ),
        ),
    )


def _progress(job_dir: Path, phase: str, **details: Any) -> None:
    _write_json(job_dir / "progress.json", {
        "kind": JOB_KIND, "phase": phase, "updated_at_utc": _utc_now(), **details,
    }, overwrite=True)


def _active_judged_resources(eval_root: Path, source_job_path: Path) -> list[dict[str, Any]]:
    occupied = []
    root = eval_root / "judged_sidecar_jobs"
    if not root.is_dir():
        return occupied
    for job_dir in sorted(root.iterdir()):
        if job_dir.is_symlink() or not job_dir.is_dir() or (job_dir / "status.json").exists():
            continue
        job_path = job_dir / "job.json"
        progress_path = job_dir / "progress.json"
        if not job_path.is_file() or not progress_path.is_file():
            continue
        job = _load_json(job_path)
        progress = _load_json(progress_path)
        if (
            job.get("kind") == SIDECAR_JOB_KIND
            and _absolute(job.get("source_job_path", "")) == source_job_path
            and progress.get("kind") == SIDECAR_JOB_KIND
            and progress.get("phase") == "RUNNING_JUDGED"
        ):
            occupied.append({"path": str(job_path), "resources": dict(job.get("resources", {}))})
    return occupied


def _resource_values(environment: Mapping[str, Any], keys: tuple[str, ...]) -> set[str]:
    return {part for key in keys for part in str(environment.get(key, "")).split(",") if part}


def output_directories(job: Mapping[str, Any], worker: WorkerSpec) -> list[Path]:
    root = _absolute(job["paths"]["output_root"])
    return [
        root / f"{job['workers'][worker.name]['run_name']}{suffix}{group.suffix}"
        for suffix in ("_smoke", "")
        for group in worker.groups
    ]


def phase_output_directories(job: Mapping[str, Any], worker: WorkerSpec, phase: str) -> list[Path]:
    if phase not in {"smoke", "full"}:
        raise ValueError(f"Unknown extension phase: {phase}")
    suffix = "_smoke" if phase == "smoke" else ""
    root = _absolute(job["paths"]["output_root"])
    return [
        root / f"{job['workers'][worker.name]['run_name']}{suffix}{group.suffix}"
        for group in worker.groups
    ]


def build_job(args: argparse.Namespace) -> dict[str, Any]:
    hw_root = _absolute(args.hw_root)
    eval_root = _absolute(args.eval_root)
    eval_env = _absolute(args.eval_env)
    devices = resolve_gpu_ids(args.environment)
    think_mode = formal_think_mode(args.environment, getattr(args, "think_mode", None))
    source_path, source_job = bind_source_job(
        eval_root, args.task, args.followup_job_dir, include_completed=bool(devices),
    )
    if _absolute(source_job["paths"]["hw_root"]) != hw_root:
        raise ValueError("Extension HWEval root differs from the bound follow-up")
    checkpoint = _absolute(_load_json(source_path.parent / "training_validation.json")["selected_checkpoint"])
    runner = hw_root / "scripts/eval/run_pinned_eval.sh"
    config = hw_root / CONFIG
    _required_file(runner, "Canonical evaluation runner")
    _required_file(config, "Project15 extension config")
    job_id = args.job_id or time.strftime(
        f"{args.task}_{source_job['role']}_b15_%Y%m%dT%H%M%SZ_{os.getpid()}", time.gmtime()
    )
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", job_id):
        raise ValueError(f"Unsafe extension job id: {job_id!r}")
    specs = worker_specs(args.environment, devices)
    source_environment = source_job["eval"]["environment"]
    occupied_gpus: set[str] = set()
    occupied_ports: set[str] = set()
    if not completed_followup(source_path.parent):
        if source_environment.get("EVAL_GPU_IDS"):
            occupied_gpus = _resource_values(source_environment, ("EVAL_GPU_IDS",))
        else:
            occupied_gpus = _resource_values(source_environment, ("EVAL_GPU", "EVAL_V2_SECOND_GPU", "EVAL_JUDGE_GPU"))
        occupied_ports = _resource_values(source_environment, ("EVAL_PORT", "EVAL_V2_SECOND_PORT", "EVAL_JUDGE_PORT"))
    for record in _active_judged_resources(eval_root, source_path):
        resources = record["resources"]
        occupied_gpus |= _resource_values(resources, ("EVAL_GPU", "EVAL_JUDGE_GPU"))
        occupied_ports |= _resource_values(resources, ("EVAL_PORT", "EVAL_JUDGE_PORT"))
    allocated_gpus = list(devices) if devices else [
        spec.resources[key] for spec in specs for key in spec.resources if key.endswith("_GPU")
    ]
    allocated_ports = [spec.resources[key] for spec in specs for key in spec.resources if key.endswith("_PORT")]
    if len(set(allocated_gpus)) != len(allocated_gpus) or set(allocated_gpus) & occupied_gpus:
        raise ValueError(f"Extension GPUs must be distinct unused devices: {allocated_gpus}")
    if len(set(allocated_ports)) != len(allocated_ports) or set(allocated_ports) & occupied_ports:
        raise ValueError(f"Extension endpoint ports must be distinct unused ports: {allocated_ports}")
    workers = {}
    mode_suffix = "" if think_mode == "auto" else f"_{think_mode}"
    for spec in specs:
        workers[spec.name] = {
            "run_name": f"midterm_{args.task.lower()}_grpo_full_{source_job['role']}_b15_{spec.run_label}_avg4{mode_suffix}",
            "resources": dict(spec.resources),
            "groups": [
                {
                    "name": group.name, "suffix": group.suffix,
                    "judge_policy": group.judge_policy, "benchmarks": list(group.benchmarks),
                }
                for group in spec.groups
            ],
        }
    job = {
        "schema_version": 1,
        "kind": JOB_KIND,
        "job_id": job_id,
        "job_dir": str(eval_root / "b15_extension_jobs" / job_id),
        "created_at_utc": _utc_now(),
        "task": args.task,
        "role": source_job["role"],
        "source_job_path": str(source_path),
        "source_job_sha256": _file_sha256(source_path),
        "source_job": source_job,
        "checkpoint": str(checkpoint),
        "protocol": "project15-extension",
        "think_mode": think_mode,
        "repeat_count": REPEATS,
        "seeds": list(SEEDS),
        "temperature": 1.0,
        "benchmarks": list(EXTENSION_BENCHMARKS),
        "excluded_benchmarks": ["vqav2"],
        "result_boundary": "independent_project15_extension_not_b6",
        "workers": workers,
        "paths": {
            "hw_root": str(hw_root), "eval_root": str(eval_root),
            "output_root": str(eval_root / "b15_extension"),
            "eval_env": str(eval_env), "runner": str(runner), "config": str(config),
        },
    }
    if args.resume_job_dir and not args.resume_smoke:
        raise ValueError("--resume-job-dir requires --resume-smoke")
    if args.resume_smoke:
        job["resume_smoke"] = _bind_resume_job(eval_root, job, args.resume_job_dir)
    return job


def _canonical_command(job: Mapping[str, Any]) -> list[str]:
    return [
        "bash", job["paths"]["runner"], "--protocol", "project15-extension", "--think-mode", job["think_mode"],
    ]


def _process_benchmark_environment(environment: Mapping[str, str]) -> dict[str, str | None]:
    return {
        key: environment.get(key) for key in (
            "EVAL_CKPT", "EVAL_RUN_NAME", "DTOPD_EVAL_ROOT", "EVAL_SMOKE", "SFT_RL_SMOKE",
            "EVAL_LIMIT", "SFT_RL_LIMIT", "SFT_RL_BENCHMARKS", "SFT_RL_JUDGE_BENCHMARKS",
            "SFT_RL_EVAL_CONFIG", "HF_HUB_OFFLINE", "HW_EVAL_JUDGED_SIDECAR_WORKER",
        )
    }


def _resume_source_candidates(eval_root: Path, job: Mapping[str, Any]) -> list[Path]:
    root = eval_root / "b15_extension_jobs"
    if not root.is_dir():
        return []
    candidates = []
    for source_dir in sorted(root.iterdir()):
        job_path = source_dir / "job.json"
        status_path = source_dir / "status.json"
        if source_dir.is_symlink() or not source_dir.is_dir() or not job_path.is_file() or not status_path.is_file():
            continue
        source = _load_json(job_path)
        status = _load_json(status_path)
        returncode = status.get("returncode")
        if (
            source.get("kind") == JOB_KIND
            and source.get("schema_version") == 1
            and not source.get("resume_smoke")
            and source.get("task") == job["task"]
            and source.get("source_job_path") == job["source_job_path"]
            and source.get("source_job_sha256") == job["source_job_sha256"]
            and _absolute(source.get("job_dir", "")) == source_dir
            and status.get("kind") == STATUS_KIND
            and status.get("status") == "exited"
            and _absolute(status.get("job_dir", "")) == source_dir
            and not isinstance(returncode, bool)
            and isinstance(returncode, int)
            and returncode != 0
        ):
            candidates.append(source_dir)
    return candidates


def _build_resume_binding(
    job: Mapping[str, Any], source_dir: Path, *, require_empty_full: bool = True,
) -> dict[str, Any]:
    eval_root = _absolute(job["paths"]["eval_root"])
    if source_dir != eval_root / "b15_extension_jobs" / source_dir.name:
        raise ValueError(f"Resume job is outside the expected output root: {source_dir}")
    source_path = source_dir / "job.json"
    status_path = source_dir / "status.json"
    source = _load_json(source_path)
    status = _load_json(status_path)
    returncode = status.get("returncode")
    if (
        source.get("kind") != JOB_KIND
        or source.get("schema_version") != 1
        or source.get("resume_smoke")
        or _absolute(source.get("job_dir", "")) != source_dir
        or status.get("kind") != STATUS_KIND
        or status.get("status") != "exited"
        or _absolute(status.get("job_dir", "")) != source_dir
        or isinstance(returncode, bool)
        or not isinstance(returncode, int)
        or returncode == 0
    ):
        raise ValueError(f"Resume source is not a terminal failed original B15 job: {source_dir}")
    for key in (
        "task", "role", "source_job_path", "source_job_sha256", "source_job", "checkpoint",
        "protocol", "think_mode", "repeat_count", "seeds", "temperature", "benchmarks",
        "excluded_benchmarks", "result_boundary", "workers", "paths",
    ):
        if source.get(key) != job.get(key):
            raise ValueError(f"Resume source differs in {key}: {source_dir}")
    workers = {}
    for name in job["workers"]:
        worker = _worker_spec(job, name)
        source_worker_dir = source_dir / "workers" / name
        process_path = source_worker_dir / "smoke_process.json"
        log_path = source_worker_dir / "smoke.log"
        validation_path = source_worker_dir / "smoke_validation.json"
        process = _load_json(process_path)
        validation = _load_json(validation_path)
        expected_environment = worker_environment(job, worker, "smoke")
        if (
            process.get("kind") != "midterm_b15_extension_process"
            or process.get("worker") != name
            or process.get("phase") != "smoke"
            or process.get("returncode") != 0
            or process.get("command") != _canonical_command(job)
            or _absolute(process.get("cwd", "")) != _absolute(job["paths"]["hw_root"])
            or process.get("resources") != dict(worker.resources)
            or process.get("benchmark_environment") != _process_benchmark_environment(expected_environment)
            or _absolute(process.get("log", "")) != log_path
            or validation.get("status") != "FAIL"
            or validation.get("kind") != "midterm_b15_extension_result_audit"
            or validation.get("worker") != name
            or validation.get("phase") != "smoke"
        ):
            raise ValueError(f"Resume smoke process/evidence does not match the current job: {process_path}")
        for path in phase_output_directories(job, worker, "smoke"):
            if path.is_symlink() or not path.is_dir():
                raise ValueError(f"Reused smoke output is missing or unsafe: {path}")
        for path in (
            *(phase_output_directories(job, worker, "full") if require_empty_full else []),
            source_worker_dir / "full_process.json",
            source_worker_dir / "full.log",
            source_worker_dir / "full_validation.json",
        ):
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Refusing to resume after full evaluation started: {path}")
        workers[name] = {
            "process": _file_record(process_path),
            "log": _file_record(log_path),
            "failed_validation": _file_record(validation_path),
        }
    return {
        "kind": "midterm_b15_extension_smoke_resume",
        "job_dir": str(source_dir),
        "job": _file_record(source_path),
        "status": _file_record(status_path),
        "workers": workers,
    }


def _bind_resume_job(
    eval_root: Path, job: Mapping[str, Any], explicit: str | None,
) -> dict[str, Any]:
    if explicit:
        source_dir = _absolute(explicit)
    else:
        candidates = _resume_source_candidates(eval_root, job)
        if len(candidates) != 1:
            raise ValueError(
                f"Expected exactly one failed original {job['task']} B15 smoke job for the bound source, "
                f"found {len(candidates)}; use --resume-job-dir to select it explicitly"
            )
        source_dir = candidates[0]
    return _build_resume_binding(job, source_dir)


def _validate_resume_smoke(job: Mapping[str, Any], worker_name: str | None = None) -> dict[str, Any]:
    binding = job.get("resume_smoke")
    if not isinstance(binding, dict) or binding.get("kind") != "midterm_b15_extension_smoke_resume":
        raise ValueError("Job has no valid smoke-resume binding")
    source_dir = _absolute(binding.get("job_dir", ""))
    expected = _build_resume_binding(job, source_dir, require_empty_full=worker_name is None)
    if binding != expected:
        raise ValueError(f"Reused smoke evidence or hashes changed: {source_dir}")
    names = job["workers"] if worker_name is None else (worker_name,)
    return {
        name: audit_worker_outputs(job, name, "smoke", job["checkpoint"])
        for name in names
    }


def _worker_spec(job: Mapping[str, Any], name: str) -> WorkerSpec:
    if name not in {"all", "mmsi_blink", "math_judged"} or name not in job["workers"]:
        raise ValueError(f"Unknown extension worker: {name}")
    record = job["workers"][name]
    return WorkerSpec(
        name, record["run_name"], record["resources"],
        tuple(
            GroupSpec(group["name"], group["suffix"], group["judge_policy"], tuple(group["benchmarks"]))
            for group in record["groups"]
        ),
    )


def plan_summary(job: Mapping[str, Any]) -> dict[str, Any]:
    result = {
        "status": "planned", "executed": False, "kind": JOB_KIND,
        "task": job["task"], "role": job["role"],
        "source_job": job["source_job_path"], "checkpoint": job["checkpoint"],
        "benchmarks": job["benchmarks"], "excluded_benchmarks": job["excluded_benchmarks"],
        "result_boundary": job["result_boundary"], "workers": job["workers"],
        "job_dir": job["job_dir"], "output_root": job["paths"]["output_root"],
        "resume_smoke": bool(job.get("resume_smoke")),
        "think_mode": job["think_mode"],
        "command": _canonical_command(job),
    }
    if job.get("resume_smoke"):
        result["resume_source_job"] = job["resume_smoke"]["job_dir"]
    return result


def launch_job(job: Mapping[str, Any]) -> dict[str, Any]:
    if job.get("kind") != JOB_KIND or job.get("schema_version") != 1:
        raise ValueError("Invalid extension job")
    job_dir = _absolute(job["job_dir"])
    if job_dir.exists() or job_dir.is_symlink():
        raise FileExistsError(f"Refusing to overwrite extension job: {job_dir}")
    output_root = _absolute(job["paths"]["output_root"])
    if job.get("resume_smoke"):
        _validate_resume_smoke(job)
    else:
        for name in job["workers"]:
            for path in output_directories(job, _worker_spec(job, name)):
                if path.exists() or path.is_symlink():
                    raise FileExistsError(f"Refusing to overwrite extension output: {path}")
    eval_root = _absolute(job["paths"]["eval_root"])
    eval_root.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(eval_root / "b15_extension.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another Project15 extension supervisor is running") from error
        if job.get("resume_smoke"):
            _validate_resume_smoke(job)
        job_dir.mkdir(parents=True, exist_ok=False)
        _write_json(job_dir / "job.json", job)
        command = [
            sys.executable, "-m", "dual_track_opd.eval.midterm_b15_extension",
            "supervise", "--job-dir", str(job_dir),
        ]
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        with (job_dir / "driver.log").open("x", encoding="utf-8") as log:
            process = subprocess.Popen(
                command, cwd=job["paths"]["hw_root"], env=environment,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, pass_fds=(lock_fd,),
            )
            try:
                _write_json(job_dir / "pid.json", {
                    "schema_version": 1, "kind": LAUNCH_KIND, "job_dir": str(job_dir),
                    "pid": process.pid, "session_id": process.pid, "command": command,
                    "launched_at_utc": _utc_now(), "log": str(job_dir / "driver.log"),
                    "status_path": str(job_dir / "status.json"), "lock_fd_inherited": True,
                })
            except BaseException:
                os.killpg(process.pid, signal.SIGTERM)
                raise
        time.sleep(float(os.environ.get("B15_STARTUP_SECONDS", "2")))
        returncode = process.poll()
        result = plan_summary(job)
        result.update({
            "status": "running" if returncode is None else "exited", "executed": True,
            "pid": process.pid, "supervisor_returncode": returncode,
            "log": str(job_dir / "driver.log"), "status_path": str(job_dir / "status.json"),
        })
        return result
    finally:
        os.close(lock_fd)


def worker_environment(job: Mapping[str, Any], worker: WorkerSpec, phase: str) -> dict[str, str]:
    source = _verify_source(job)
    environment = _evaluation_environment(source, phase, job["checkpoint"])
    nojudge = next((group.benchmarks for group in worker.groups if group.name == "nojudge"), ())
    judged = next((group.benchmarks for group in worker.groups if group.name == "judged"), ())
    environment.update(worker.resources)
    environment.update({
        "DTOPD_EVAL_ROOT": job["paths"]["output_root"],
        "EVAL_RUN_NAME": job["workers"][worker.name]["run_name"],
        "EVAL_THINK_MODE": job["think_mode"],
        "SFT_RL_THINK_MODE": job["think_mode"],
        "EVAL_GPU_IDS": worker.resources.get("EVAL_GPU_IDS", ""),
        "SFT_RL_EVAL_CONFIG": CONFIG,
        "SFT_RL_BENCHMARKS": ",".join(nojudge),
        "SFT_RL_JUDGE_BENCHMARKS": ",".join(judged),
        "HW_EVAL_LOG_DIR": str(Path(job["job_dir"]) / "workers" / worker.name / "server_logs"),
        "HW_EVAL_JUDGED_SIDECAR_WORKER": "1",
    })
    return environment


def _jsonl_rows(path: Path) -> int:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Replay JSONL is missing or unsafe: {path}")
    rows = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                if not isinstance(json.loads(line), dict):
                    raise ValueError(f"Replay row is not an object: {path}")
                rows += 1
    return rows


def _audit_mv_math(run_dir: Path, phase: str) -> dict[str, Any]:
    expected_rows = SMOKE_ROWS if phase == "smoke" else MV_MATH_FULL_ROWS
    values = []
    repeats = []
    for repeat in range(REPEATS):
        replay = run_dir / "replay" / f"mv_math.repeat_{repeat}.jsonl"
        rows = _jsonl_rows(replay)
        if rows != expected_rows:
            raise ValueError(f"MV-MATH {phase} replay has {rows}, expected {expected_rows}: {replay}")
        strict_path = run_dir / "replay" / f"mv_math.repeat_{repeat}.strict.json"
        strict = _load_json(strict_path)
        if (
            strict.get("protocol") != "strict_completed_answer_official_judge"
            or strict.get("judge_model") != JUDGE_MODEL
            or strict.get("rows") != rows
            or _absolute(strict.get("replay_jsonl", "")) != replay
        ):
            raise ValueError(f"MV-MATH strict result violates its replay/judge contract: {strict_path}")
        gated = _integer(strict.get("completion_gated_rows"), "MV-MATH completion-gated rows")
        unparsed = _integer(strict.get("judge_unparsed_or_unextracted"), "MV-MATH unparsed judge rows")
        if not 0 <= gated <= rows or not 0 <= unparsed <= rows:
            raise ValueError(f"MV-MATH validity counts are invalid: {strict_path}")
        values.append(_finite(strict.get("strict_weighted_accuracy"), "MV-MATH strict accuracy"))
        repeats.append({
            "repeat": repeat, "rows": rows, "strict_result": _file_record(strict_path),
            "completion_gated_rows": gated, "judge_unparsed_or_unextracted": unparsed,
        })
    aggregate_path = run_dir / "mv_math_avg4.json"
    aggregate = _load_json(aggregate_path)
    if (
        aggregate.get("metric") != "strict_weighted_accuracy"
        or aggregate.get("aggregation") != "mean"
        or aggregate.get("repeat_count") != REPEATS
        or not isinstance(aggregate.get("values"), list)
        or len(aggregate["values"]) != REPEATS
        or not isinstance(aggregate.get("result_jsons"), list)
        or len(aggregate["result_jsons"]) != REPEATS
    ):
        raise ValueError(f"MV-MATH aggregate is not strict avg@4: {aggregate_path}")
    for repeat, source in enumerate(aggregate["result_jsons"]):
        expected = run_dir / "replay" / f"mv_math.repeat_{repeat}.strict.json"
        if _absolute(source) != expected:
            raise ValueError(f"MV-MATH aggregate references the wrong strict result: {source}")
    aggregate_values = [_finite(value, "MV-MATH aggregate value") for value in aggregate["values"]]
    mean = _finite(aggregate.get("mean"), "MV-MATH aggregate mean")
    if aggregate_values != values or not math.isclose(mean, fmean(values), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"MV-MATH aggregate values/mean do not match strict repeats: {aggregate_path}")
    return {
        "protocol": "strict_completed_answer_official_judge", "judge_model": JUDGE_MODEL,
        "metric_tier": "internal_diagnostic", "row_counts": [row["rows"] for row in repeats],
        "values": values, "mean": mean, "repeats": repeats,
        "aggregate": _file_record(aggregate_path),
    }


def _direct_metric(value: Any, metric: str) -> float:
    if not isinstance(value, dict):
        raise ValueError(f"Missing metric object for {metric}")
    matches = [
        nested for key, nested in value.items()
        if (key == metric or key.startswith(metric + ",")) and isinstance(nested, (int, float))
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one numeric {metric}, found {len(matches)}")
    return _finite(matches[0], metric)


def _audit_group_aggregation(result: Mapping[str, Any], benchmark_id: str, path: Path) -> list[float]:
    children = LMMS_TASKS[benchmark_id]
    parent = LMMS_PARENT_TASKS[benchmark_id]
    results = result.get("results")
    if not isinstance(results, dict) or set(results) != {parent, *children}:
        raise ValueError(f"{benchmark_id} result does not contain exactly its declared parent and child tasks: {path}")
    group_subtasks = result.get("group_subtasks")
    if (
        not isinstance(group_subtasks, dict)
        or set(group_subtasks) != {parent}
        or group_subtasks[parent] != list(children)
    ):
        raise ValueError(f"{benchmark_id} group_subtasks differ from its declared ordered children: {path}")
    child_values = [_direct_metric(results.get(task), "blink_acc" if benchmark_id == "blink" else "llm_as_judge_eval") for task in children]
    if benchmark_id == "blink":
        groups = result.get("groups")
        if not isinstance(groups, dict) or set(groups) != {parent}:
            raise ValueError(f"BLINK macro group is missing or unexpected: {path}")
        macro = _direct_metric(groups[parent], "blink_acc")
        if not math.isclose(macro, fmean(child_values), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"BLINK group is not the equal-weight mean of its 14 subtasks: {path}")
    return child_values


def audit_worker_outputs(
    job: Mapping[str, Any], worker_name: str, phase: str, checkpoint: str,
) -> dict[str, Any]:
    from .benchmark_suite import load_suite

    if phase not in {"smoke", "full"}:
        raise ValueError(f"Unknown extension phase: {phase}")
    worker = _worker_spec(job, worker_name)
    suite = load_suite(job["paths"]["config"])
    suffix = "_smoke" if phase == "smoke" else ""
    root = _absolute(job["paths"]["output_root"])
    expected_checkpoint = _absolute(checkpoint)
    metrics = {}
    groups = []
    for group in worker.groups:
        run_dir = root / f"{job['workers'][worker.name]['run_name']}{suffix}{group.suffix}"
        manifest_path = run_dir / "run_manifest.json"
        manifest = _load_json(manifest_path)
        if (
            manifest.get("returncode") != 0
            or manifest.get("run_name") != run_dir.name
            or manifest.get("repeat_count") != REPEATS
            or manifest.get("sampling_temperature") != 1.0
            or manifest.get("protocol") != "avg@4"
            or manifest.get("judge_policy") != group.judge_policy
            or manifest.get("thinking_protocol", {}).get("mode") != job["think_mode"]
            or _absolute(manifest.get("checkpoint_path", "")) != expected_checkpoint
            or manifest.get("requested_benchmarks") != list(group.benchmarks)
        ):
            raise ValueError(f"Extension manifest violates its worker protocol: {manifest_path}")
        records = manifest.get("runs")
        if not isinstance(records, list) or len(records) != len(group.benchmarks):
            raise ValueError(f"Extension run records are incomplete: {manifest_path}")
        by_id = {record.get("benchmark_id"): record for record in records}
        if set(by_id) != set(group.benchmarks) or len(by_id) != len(records):
            raise ValueError(f"Extension benchmark records differ from the requested set: {manifest_path}")
        benchmark_audits = {}
        for benchmark_id in group.benchmarks:
            spec = suite.benchmarks[benchmark_id]
            record = by_id[benchmark_id]
            commands = record.get("command")
            if (
                record.get("status") != "completed" or record.get("repeat_count") != REPEATS
                or record.get("max_new_tokens") != spec.max_new_tokens
                or not isinstance(commands, list) or len(commands) != REPEATS
                or manifest.get("generation_budgets", {}).get(benchmark_id) != spec.max_new_tokens
            ):
                raise ValueError(f"Incomplete extension record for {benchmark_id}: {manifest_path}")
            for repeat, command in enumerate(commands):
                _audit_repeat_command(command, spec, repeat, phase)
                if record.get(f"returncode_repeat_{repeat}") != 0:
                    raise ValueError(f"Nonzero extension repeat return code: {benchmark_id}/{repeat}")
            if spec.runner == "lmms_eval":
                audit = _audit_lmms_results(
                    run_dir, spec, phase, expected_tasks=LMMS_TASKS[benchmark_id]
                )
                if phase == "full":
                    for sample in audit["samples"]:
                        for task_name, counts in sample["tasks"].items():
                            expected = LMMS_FULL_ROWS[benchmark_id][task_name]
                            if counts != {"original": expected, "effective": expected}:
                                raise ValueError(
                                    f"Full {benchmark_id}/{task_name} requires exactly {expected} "
                                    f"original and effective rows: {sample['result']}"
                                )
                if benchmark_id in {"blink", "mathvista"}:
                    from .project_summary import _result_jsons

                    paths = _result_jsons(run_dir / "lmms" / benchmark_id, REPEATS)
                    audit["child_metrics"] = [
                        _audit_group_aggregation(_load_json(path), benchmark_id, path) for path in paths
                    ]
                benchmark_audits[benchmark_id] = audit
        if "mv_math" in group.benchmarks:
            benchmark_audits["mv_math"] = _audit_mv_math(run_dir, phase)
        summary = summarize_run(run_dir, job["paths"]["config"])
        rows = summary.get("rows", [])
        if len(rows) != len(group.benchmarks) or {row.get("benchmark_id") for row in rows} != set(group.benchmarks):
            raise ValueError(f"Extension summary has the wrong benchmark rows: {run_dir}")
        for row in rows:
            metrics[row["benchmark_id"]] = _finite(row.get("value"), f"{row['benchmark_id']} summary metric")
        groups.append({
            "name": group.name, "run_dir": str(run_dir), "manifest": _file_record(manifest_path),
            "benchmarks": benchmark_audits,
        })
    expected = {benchmark for group in worker.groups for benchmark in group.benchmarks}
    if set(metrics) != expected:
        raise ValueError(f"Extension worker metrics do not match {sorted(expected)}")
    return {
        "status": "PASS", "kind": "midterm_b15_extension_result_audit",
        "worker": worker.name, "phase": phase, "validated_at_utc": _utc_now(),
        "checkpoint": str(expected_checkpoint), "protocol": "project15-extension",
        "think_mode": job["think_mode"], "repeat_count": REPEATS, "seeds": list(SEEDS),
        "temperature": 1.0, "aggregation": "avg@4", "groups": groups, "metrics": metrics,
        "formal_report_gate": "REQUIRES_SAMPLE_COMPLETENESS_TRUNCATION_AND_JUDGE_VALIDITY_REVIEW",
        "result_boundary": "independent_project15_extension_not_b6",
    }


def _run_worker_phase(job: Mapping[str, Any], worker: WorkerSpec, phase: str) -> dict[str, Any]:
    _verify_source(job)
    worker_dir = Path(job["job_dir"]) / "workers" / worker.name
    _progress(worker_dir, f"RUNNING_{phase.upper()}", checkpoint=job["checkpoint"])
    command = _canonical_command(job)
    environment = worker_environment(job, worker, phase)
    log_path = worker_dir / f"{phase}.log"
    started_at = _utc_now()
    print(f"B15_{worker.name}_{phase.upper()}_START {started_at}", flush=True)
    with log_path.open("x", encoding="utf-8") as log:
        completed = subprocess.run(
            command, cwd=job["paths"]["hw_root"], env=environment,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=False,
        )
    _write_json(worker_dir / f"{phase}_process.json", {
        "kind": "midterm_b15_extension_process", "worker": worker.name, "phase": phase,
        "command": command, "cwd": job["paths"]["hw_root"], "resources": dict(worker.resources),
        "benchmark_environment": _process_benchmark_environment(environment),
        "log": str(log_path), "started_at_utc": started_at, "finished_at_utc": _utc_now(),
        "returncode": completed.returncode,
    })
    if completed.returncode != 0:
        raise RuntimeError(f"Extension {worker.name}/{phase} failed ({completed.returncode}): {log_path}")
    try:
        audit = audit_worker_outputs(job, worker.name, phase, job["checkpoint"])
    except Exception as error:
        _write_json(worker_dir / f"{phase}_validation.json", {
            "status": "FAIL", "kind": "midterm_b15_extension_result_audit",
            "worker": worker.name, "phase": phase, "error": str(error), "validated_at_utc": _utc_now(),
        })
        raise
    _write_json(worker_dir / f"{phase}_validation.json", {
        **audit, "process": str(worker_dir / f"{phase}_process.json"), "log": _file_record(log_path),
    })
    print(f"B15_{worker.name}_{phase.upper()}_AUDIT=PASS", flush=True)
    return audit


def _reuse_worker_smoke(job: Mapping[str, Any], worker: WorkerSpec) -> dict[str, Any]:
    audits = _validate_resume_smoke(job, worker.name)
    audit = audits[worker.name]
    worker_dir = Path(job["job_dir"]) / "workers" / worker.name
    binding = job["resume_smoke"]
    source = binding["workers"][worker.name]
    _progress(
        worker_dir, "SMOKE_REUSED", checkpoint=job["checkpoint"],
        resume_source_job=binding["job_dir"],
    )
    _write_json(worker_dir / "smoke_validation.json", {
        **audit,
        "reused": True,
        "resume_source_job": binding["job"],
        "resume_source_status": binding["status"],
        "process": source["process"]["path"],
        "process_record": source["process"],
        "log": source["log"],
        "failed_validation": source["failed_validation"],
    })
    print(f"B15_{worker.name}_SMOKE_REUSED_AUDIT=PASS", flush=True)
    return audit


def run_worker(job: Mapping[str, Any], worker_name: str) -> dict[str, Any]:
    worker = _worker_spec(job, worker_name)
    if job.get("resume_smoke"):
        for path in phase_output_directories(job, worker, "full"):
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Refusing to mix with existing full extension output: {path}")
        smoke = _reuse_worker_smoke(job, worker)
    else:
        for path in output_directories(job, worker):
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Refusing to mix with existing extension output: {path}")
        smoke = _run_worker_phase(job, worker, "smoke")
    full = _run_worker_phase(job, worker, "full")
    _progress(Path(job["job_dir"]) / "workers" / worker.name, "COMPLETED", checkpoint=job["checkpoint"])
    return {
        "worker": worker.name, "smoke_metrics": smoke["metrics"], "full_metrics": full["metrics"],
        "full_validation": str(Path(job["job_dir"]) / "workers" / worker.name / "full_validation.json"),
    }


def run_job(job: Mapping[str, Any]) -> dict[str, Any]:
    if job.get("kind") != JOB_KIND or job.get("schema_version") != 1:
        raise ValueError("Invalid extension job")
    _verify_source(job)
    job_dir = _absolute(job["job_dir"])
    _progress(job_dir, "RUNNING_PARALLEL_WORKERS", checkpoint=job["checkpoint"], schedule="per-worker smoke gate then full")
    with ThreadPoolExecutor(max_workers=len(job["workers"]), thread_name_prefix="b15") as executor:
        futures = [executor.submit(run_worker, job, name) for name in job["workers"]]
        results = [future.result() for future in futures]
    _progress(job_dir, "COMPLETED", checkpoint=job["checkpoint"])
    metrics = {key: value for result in results for key, value in result["full_metrics"].items()}
    if set(metrics) != set(EXTENSION_BENCHMARKS):
        raise ValueError("The extension did not produce exactly five benchmark results")
    return {
        "status": "PASS", "task": job["task"], "role": job["role"],
        "checkpoint": job["checkpoint"], "benchmarks": list(EXTENSION_BENCHMARKS),
        "excluded_benchmarks": ["vqav2"], "metrics": metrics, "workers": results,
        "result_boundary": "independent_project15_extension_not_b6",
    }


def supervise_job(job_dir: Path) -> int:
    started_at = _utc_now()
    result = None
    error = None
    try:
        job = _load_json(job_dir / "job.json")
        result = run_job(job)
        returncode = 0
    except Exception as exc:
        returncode = 1
        error = f"{type(exc).__name__}: {exc}"
        print(f"B15_FATAL: {error}", file=sys.stderr, flush=True)
    _write_json(job_dir / "status.json", {
        "schema_version": 1, "kind": STATUS_KIND, "status": "exited",
        "pid": os.getpid(), "session_id": os.getsid(0), "job_dir": str(job_dir),
        "started_at_utc": started_at, "finished_at_utc": _utc_now(),
        "returncode": returncode, "error": error, "result": result,
    })
    print(f"B15_RETURNCODE={returncode}", flush=True)
    return returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    for action in ("plan", "launch"):
        subparser = subparsers.add_parser(action)
        subparser.add_argument("--task", required=True, choices=("T1", "T5"))
        subparser.add_argument("--think-mode", choices=VALID_MODES)
        subparser.add_argument("--hw-root", type=Path, required=True)
        subparser.add_argument("--eval-root", type=Path, required=True)
        subparser.add_argument("--eval-env", type=Path, required=True)
        subparser.add_argument("--followup-job-dir")
        subparser.add_argument("--job-id")
        subparser.add_argument("--resume-smoke", action="store_true")
        subparser.add_argument("--resume-job-dir")
    supervisor = subparsers.add_parser("supervise")
    supervisor.add_argument("--job-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.action == "supervise":
        return supervise_job(_absolute(args.job_dir))
    args.environment = os.environ
    try:
        job = build_job(args)
        result = plan_summary(job) if args.action == "plan" else launch_job(job)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return int(result.get("supervisor_returncode") or 0)
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError, subprocess.SubprocessError) as error:
        print(f"FATAL: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

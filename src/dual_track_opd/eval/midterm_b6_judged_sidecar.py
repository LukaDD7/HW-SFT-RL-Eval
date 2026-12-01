"""Run the judged B6 group alongside an active full no-judge evaluation."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

from .midterm_b6_followup import (
    JOB_KIND as FOLLOWUP_JOB_KIND,
    STATUS_KIND as FOLLOWUP_STATUS_KIND,
    _absolute,
    _evaluation_environment,
    _file_record,
    _file_sha256,
    _load_json,
    _utc_now,
    _write_json,
    audit_b6_outputs,
)


JOB_KIND = "midterm_b6_judged_sidecar"
LAUNCH_KIND = "midterm_b6_judged_sidecar_launch"
STATUS_KIND = "midterm_b6_judged_sidecar_status"
OWNER_KIND = "midterm_b6_judged_sidecar_owner"
HANDOFF_KIND = "midterm_b6_judged_sidecar_handoff"


def _progress(job_dir: Path, phase: str, **details: Any) -> None:
    _write_json(job_dir / "progress.json", {
        "kind": JOB_KIND, "phase": phase, "updated_at_utc": _utc_now(), **details,
    }, overwrite=True)


def completed_followup(job_dir: Path) -> bool:
    status_path = job_dir / "status.json"
    validation_path = job_dir / "full_validation.json"
    if not status_path.is_file() or not validation_path.is_file():
        return False
    status = _load_json(status_path)
    validation = _load_json(validation_path)
    return (
        status.get("kind") == FOLLOWUP_STATUS_KIND
        and status.get("status") == "exited"
        and type(status.get("returncode")) is int
        and status["returncode"] == 0
        and validation.get("kind") == "midterm_b6_result_audit"
        and validation.get("phase") == "full"
        and validation.get("status") == "PASS"
    )


def _available_followup(job_dir: Path, phase: str | None, include_completed: bool) -> bool:
    if phase == "RUNNING_FULL":
        return not (job_dir / "status.json").exists() and not (job_dir / "full_process.json").exists()
    return include_completed and phase == "COMPLETED" and completed_followup(job_dir)


def _candidate_source_jobs(eval_root: Path, task: str, *, include_completed: bool = False) -> list[Path]:
    candidates = []
    jobs_root = eval_root / "followup_jobs"
    if not jobs_root.is_dir():
        return candidates
    for job_dir in sorted(jobs_root.iterdir()):
        job_path = job_dir / "job.json"
        progress_path = job_dir / "progress.json"
        if job_dir.is_symlink() or not job_path.is_file() or not progress_path.is_file():
            continue
        job = _load_json(job_path)
        progress = _load_json(progress_path)
        if (
            job.get("kind") == FOLLOWUP_JOB_KIND
            and job.get("task") == task
            and job.get("mode") == "full"
            and _available_followup(job_dir, progress.get("phase"), include_completed)
        ):
            candidates.append(job_dir)
    return candidates


def bind_source_job(
    eval_root: Path, task: str, followup_job_dir: str | None, *, include_completed: bool = False,
) -> tuple[Path, dict[str, Any]]:
    if followup_job_dir:
        source_dir = _absolute(followup_job_dir)
    else:
        candidates = _candidate_source_jobs(eval_root, task, include_completed=include_completed)
        if len(candidates) != 1:
            raise ValueError(
                f"Expected exactly one eligible {task} full follow-up, found {len(candidates)}; "
                "use --followup-job-dir to select it explicitly"
            )
        source_dir = candidates[0]
    expected_dir = eval_root / "followup_jobs" / source_dir.name
    if source_dir != expected_dir:
        raise ValueError(f"Follow-up job is outside the expected output root: {source_dir}")
    source_path = source_dir / "job.json"
    job = _load_json(source_path)
    progress = _load_json(source_dir / "progress.json")
    if (
        job.get("kind") != FOLLOWUP_JOB_KIND
        or job.get("task") != task
        or job.get("mode") != "full"
        or _absolute(job.get("job_dir", "")) != source_dir
        or progress.get("kind") != FOLLOWUP_JOB_KIND
        or not _available_followup(source_dir, progress.get("phase"), include_completed)
    ):
        raise ValueError(f"Follow-up is not an eligible matching full B6 job: {source_dir}")
    training = _load_json(source_dir / "training_validation.json")
    smoke = _load_json(source_dir / "smoke_validation.json")
    checkpoint = _absolute(training.get("selected_checkpoint", ""))
    if (
        training.get("status") != "TRAINING_COMPLETION_VALIDATED"
        or training.get("selected_role") != job.get("role")
        or smoke.get("status") != "PASS"
        or smoke.get("phase") != "smoke"
        or _absolute(smoke.get("checkpoint", "")) != checkpoint
        or not checkpoint.is_dir()
    ):
        raise ValueError(f"Follow-up training/smoke validation is incomplete: {source_dir}")
    return source_path, job


def build_job(args: argparse.Namespace) -> dict[str, Any]:
    hw_root = _absolute(args.hw_root)
    eval_root = _absolute(args.eval_root)
    eval_env = _absolute(args.eval_env)
    source_path, source_job = bind_source_job(eval_root, args.task, args.followup_job_dir)
    if source_job["eval"]["environment"].get("EVAL_GPU_IDS"):
        raise ValueError("The source follow-up already schedules judging within its GPU allocation")
    if _absolute(source_job["paths"]["hw_root"]) != hw_root:
        raise ValueError("Sidecar HWEval root differs from the bound follow-up")
    training = _load_json(source_path.parent / "training_validation.json")
    checkpoint = _absolute(training["selected_checkpoint"])
    run_name = source_job["eval"]["run_name"]
    run_dir = eval_root / f"{run_name}_judged"
    state_dir = eval_root / ".b6_sidecars" / f"{run_name}_judged"
    job_id = args.job_id or time.strftime(
        f"{args.task}_{source_job['role']}_judged_%Y%m%dT%H%M%SZ_{os.getpid()}", time.gmtime()
    )
    job_dir = eval_root / "judged_sidecar_jobs" / job_id
    environment = args.environment
    resources = {
        key: str(environment.get(key, default))
        for key, default in (
            ("EVAL_GPU", "3"), ("EVAL_JUDGE_GPU", "4"),
            ("EVAL_PORT", "8003"), ("EVAL_JUDGE_PORT", "8004"),
        )
    }
    source_environment = source_job["eval"]["environment"]
    if resources["EVAL_GPU"] in {
        str(source_environment.get(key, ""))
        for key in ("EVAL_GPU", "EVAL_V2_SECOND_GPU", "EVAL_JUDGE_GPU")
    } or resources["EVAL_JUDGE_GPU"] in {
        str(source_environment.get(key, ""))
        for key in ("EVAL_GPU", "EVAL_V2_SECOND_GPU", "EVAL_JUDGE_GPU")
    }:
        raise ValueError("Sidecar GPUs must be disjoint from the source follow-up resources")
    source_ports = {
        str(source_environment.get(key, ""))
        for key in ("EVAL_PORT", "EVAL_V2_SECOND_PORT", "EVAL_JUDGE_PORT")
    }
    if resources["EVAL_PORT"] in source_ports or resources["EVAL_JUDGE_PORT"] in source_ports:
        raise ValueError("Sidecar endpoint ports overlap the source follow-up")
    if resources["EVAL_GPU"] == resources["EVAL_JUDGE_GPU"]:
        raise ValueError("Sidecar eval and judge require distinct GPUs")
    if resources["EVAL_PORT"] == resources["EVAL_JUDGE_PORT"]:
        raise ValueError("Sidecar eval and judge require distinct ports")
    runner = hw_root / "scripts/eval/run_target_benchmarks.sh"
    if runner.is_symlink() or not runner.is_file():
        raise ValueError(f"Canonical v1 runner is missing: {runner}")
    return {
        "schema_version": 1,
        "kind": JOB_KIND,
        "job_id": job_id,
        "job_dir": str(job_dir),
        "created_at_utc": _utc_now(),
        "task": args.task,
        "role": source_job["role"],
        "source_job_path": str(source_path),
        "source_job_sha256": _file_sha256(source_path),
        "source_job": source_job,
        "checkpoint": str(checkpoint),
        "run_name": run_name,
        "run_dir": str(run_dir),
        "state_dir": str(state_dir),
        "resources": resources,
        "paths": {
            "hw_root": str(hw_root), "eval_root": str(eval_root),
            "eval_env": str(eval_env), "runner": str(runner),
        },
    }


def _verify_source(job: Mapping[str, Any]) -> dict[str, Any]:
    source_path = _absolute(job["source_job_path"])
    source = _load_json(source_path)
    if _file_sha256(source_path) != job["source_job_sha256"] or source != job["source_job"]:
        raise ValueError(f"Bound source follow-up changed: {source_path}")
    return source


def sidecar_environment(job: Mapping[str, Any]) -> dict[str, str]:
    source = _verify_source(job)
    environment = _evaluation_environment(source, "full", job["checkpoint"])
    environment.update(job["resources"])
    environment.update({
        "SFT_RL_BENCHMARKS": "",
        "SFT_RL_JUDGE_BENCHMARKS": "mmbench,mathverse",
        "SFT_RL_EVAL_CONFIG": "configs/eval/project_vision_opd.yaml",
        "HW_EVAL_LOG_DIR": str(Path(job["job_dir"]) / "server_logs"),
        "HW_EVAL_JUDGED_SIDECAR_WORKER": "1",
    })
    return environment


def plan_summary(job: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "status": "planned",
        "executed": False,
        "kind": JOB_KIND,
        "source_job": job["source_job_path"],
        "checkpoint": job["checkpoint"],
        "benchmarks": ["mmbench", "mathverse"],
        "excluded_benchmarks": ["vqav2"],
        "resources": job["resources"],
        "run_dir": job["run_dir"],
        "job_dir": job["job_dir"],
        "command": ["bash", job["paths"]["runner"]],
    }


def _owner(job: Mapping[str, Any], status: str, **details: Any) -> dict[str, Any]:
    return {
        "kind": OWNER_KIND,
        "status": status,
        "run_name": Path(job["run_dir"]).name,
        "run_dir": job["run_dir"],
        "source_job_path": job["source_job_path"],
        "source_job_sha256": job["source_job_sha256"],
        "sidecar_job_dir": job["job_dir"],
        "updated_at_utc": _utc_now(),
        **details,
    }


def launch_job(job: Mapping[str, Any]) -> dict[str, Any]:
    job_dir = _absolute(job["job_dir"])
    run_dir = _absolute(job["run_dir"])
    state_dir = _absolute(job["state_dir"])
    eval_root = _absolute(job["paths"]["eval_root"])
    if job_dir.exists() or job_dir.is_symlink():
        raise FileExistsError(f"Refusing to overwrite sidecar job: {job_dir}")
    if run_dir.exists() or run_dir.is_symlink():
        raise FileExistsError(f"Judged output already exists: {run_dir}")
    if state_dir.exists() or state_dir.is_symlink():
        raise FileExistsError(f"Judged-sidecar state already exists: {state_dir}")
    eval_root.mkdir(parents=True, exist_ok=True)
    launch_fd = os.open(eval_root / "judged_sidecar.launch.lock", os.O_CREAT | os.O_RDWR, 0o600)
    state_fd = None
    process = None
    try:
        try:
            fcntl.flock(launch_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another judged-sidecar launch is in progress") from error
        job_dir.mkdir(parents=True, exist_ok=False)
        state_dir.mkdir(parents=True, exist_ok=False)
        state_fd = os.open(state_dir / "sidecar.lock", os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(state_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _write_json(state_dir / "owner.json", _owner(job, "RUNNING"))
        _write_json(job_dir / "job.json", job)
        command = [
            sys.executable, "-m", "dual_track_opd.eval.midterm_b6_judged_sidecar",
            "supervise", "--job-dir", str(job_dir), "--lock-fd", str(state_fd),
        ]
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        with (job_dir / "driver.log").open("x", encoding="utf-8") as log:
            process = subprocess.Popen(
                command,
                cwd=job["paths"]["hw_root"],
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(state_fd,),
            )
        _write_json(job_dir / "pid.json", {
            "schema_version": 1,
            "kind": LAUNCH_KIND,
            "job_dir": str(job_dir),
            "source_job_path": job["source_job_path"],
            "pid": process.pid,
            "session_id": process.pid,
            "command": command,
            "launched_at_utc": _utc_now(),
            "status_path": str(job_dir / "status.json"),
            "log": str(job_dir / "driver.log"),
        })
        time.sleep(float(os.environ.get("SIDECAR_STARTUP_SECONDS", "2")))
        returncode = process.poll()
        result = plan_summary(job)
        result.update({
            "status": "running" if returncode is None else "exited",
            "executed": True,
            "pid": process.pid,
            "supervisor_returncode": returncode,
            "status_path": str(job_dir / "status.json"),
            "log": str(job_dir / "driver.log"),
        })
        return result
    finally:
        os.close(launch_fd)
        if state_fd is not None:
            os.close(state_fd)


def run_sidecar(job: Mapping[str, Any]) -> dict[str, Any]:
    if job.get("kind") != JOB_KIND or job.get("schema_version") != 1:
        raise ValueError("Invalid judged-sidecar job")
    source = _verify_source(job)
    job_dir = _absolute(job["job_dir"])
    run_dir = _absolute(job["run_dir"])
    _progress(job_dir, "RUNNING_JUDGED", checkpoint=job["checkpoint"])
    environment = sidecar_environment(job)
    command = ["bash", job["paths"]["runner"]]
    log_path = job_dir / "judged.log"
    started_at = _utc_now()
    with log_path.open("x", encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            cwd=job["paths"]["hw_root"],
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    _write_json(job_dir / "process.json", {
        "kind": "midterm_b6_judged_sidecar_process",
        "command": command,
        "resources": job["resources"],
        "started_at_utc": started_at,
        "finished_at_utc": _utc_now(),
        "returncode": completed.returncode,
        "log": str(log_path),
    })
    if completed.returncode != 0:
        raise RuntimeError(f"Judged sidecar failed with return code {completed.returncode}: {log_path}")
    audit = audit_b6_outputs(source, "full", job["checkpoint"], only_group="judged")
    _write_json(job_dir / "validation.json", {
        **audit, "process": str(job_dir / "process.json"), "log": _file_record(log_path),
    })
    manifest_path = run_dir / "run_manifest.json"
    handoff_path = run_dir / "sidecar_handoff.json"
    _write_json(handoff_path, {
        "kind": HANDOFF_KIND,
        "status": "PASS",
        "phase": "full",
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "checkpoint": job["checkpoint"],
        "source_job_path": job["source_job_path"],
        "source_job_sha256": job["source_job_sha256"],
        "sidecar_job_dir": str(job_dir),
        "manifest": _file_record(manifest_path),
        "validation": _file_record(job_dir / "validation.json"),
        "completed_at_utc": _utc_now(),
    })
    _write_json(_absolute(job["state_dir"]) / "owner.json", _owner(
        job, "COMPLETED", handoff=_file_record(handoff_path),
    ), overwrite=True)
    _progress(job_dir, "COMPLETED", checkpoint=job["checkpoint"], handoff=str(handoff_path))
    print(f"SIDECAR_HANDOFF=READY {handoff_path}", flush=True)
    return {
        "status": "PASS",
        "benchmarks": ["mmbench", "mathverse"],
        "metrics": audit["metrics"],
        "handoff": str(handoff_path),
    }


def supervise_job(job_dir: Path) -> int:
    started_at = _utc_now()
    result = None
    error = None
    job = None
    try:
        job = _load_json(job_dir / "job.json")
        result = run_sidecar(job)
        returncode = 0
    except Exception as exc:
        returncode = 1
        error = f"{type(exc).__name__}: {exc}"
        print(f"SIDECAR_FATAL: {error}", file=sys.stderr, flush=True)
        if job is not None:
            _write_json(_absolute(job["state_dir"]) / "owner.json", _owner(
                job, "FAILED", error=error,
            ), overwrite=True)
    status = {
        "schema_version": 1,
        "kind": STATUS_KIND,
        "status": "exited",
        "pid": os.getpid(),
        "session_id": os.getsid(0),
        "job_dir": str(job_dir),
        "started_at_utc": started_at,
        "finished_at_utc": _utc_now(),
        "returncode": returncode,
        "error": error,
        "result": result,
    }
    _write_json(job_dir / "status.json", status)
    print(f"SIDECAR_RETURNCODE={returncode}", flush=True)
    return returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    for action in ("plan", "launch"):
        subparser = subparsers.add_parser(action)
        subparser.add_argument("--task", required=True, choices=("T1", "T5"))
        subparser.add_argument("--hw-root", type=Path, required=True)
        subparser.add_argument("--eval-root", type=Path, required=True)
        subparser.add_argument("--eval-env", type=Path, required=True)
        subparser.add_argument("--followup-job-dir")
        subparser.add_argument("--job-id")
    supervisor = subparsers.add_parser("supervise")
    supervisor.add_argument("--job-dir", type=Path, required=True)
    supervisor.add_argument("--lock-fd", type=int, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.action == "supervise":
        lock_fd = args.lock_fd
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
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

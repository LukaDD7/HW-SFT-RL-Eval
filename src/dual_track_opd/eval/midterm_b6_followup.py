"""Wait for aligned full GRPO, then gate canonical B6 full evaluation on smoke."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any, Mapping

from .gpu_resources import resolve_gpu_ids
from .project_summary import _result_jsons, summarize_run
from .thinking_adapter import VALID_MODES, formal_think_mode


JOB_KIND = "midterm_b6_eval_followup"
LAUNCH_KIND = "midterm_b6_eval_followup_launch"
STATUS_KIND = "midterm_b6_eval_followup_status"
COMPLETION_MARKER = "MIDTERM_B6_COMPLETION_JSON="
ALIGNED_FULL_STEPS = 400
REPEATS = 4
SEEDS = (42, 43, 44, 45)
SMOKE_ROWS = 8
REMI_FULL_ROWS = 2600

VALIDATOR_CODE = r'''
import json
import sys
from dual_track_opd.midterm_rl.config import load_experiment
from dual_track_opd.midterm_rl.orchestration import validate_stage_completion
experiment = load_experiment(sys.argv[1])
completion = validate_stage_completion(experiment, "grpo", "full")
print("MIDTERM_B6_COMPLETION_JSON=" + json.dumps(completion, sort_keys=True))
'''


@dataclass(frozen=True)
class EvalGroup:
    name: str
    suffix: str
    config: str
    benchmarks: tuple[str, ...]
    judge_policy: str


GROUPS = (
    EvalGroup(
        "v2", "", "configs/eval/project_vision_opd_v2.yaml",
        ("gqa", "mmmu_pro"), "defer",
    ),
    EvalGroup(
        "nojudge", "_nojudge", "configs/eval/project_vision_opd.yaml",
        ("remi", "scienceqa", "mindcube"), "defer",
    ),
    EvalGroup(
        "judged", "_judged", "configs/eval/project_vision_opd.yaml",
        ("mmbench", "mathverse"), "score",
    ),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _absolute(path: str | Path) -> Path:
    if not isinstance(path, (str, os.PathLike)) or not os.fspath(path):
        raise ValueError(f"Expected a nonempty filesystem path, got {path!r}")
    return Path(os.path.abspath(os.path.expanduser(os.fspath(path))))


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": _file_sha256(path),
    }


def _load_json(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"JSON file is missing or unsafe: {source}")
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {source}")
    return value


def _write_json(path: Path, value: Mapping[str, Any], *, overwrite: bool = False) -> None:
    if path.is_symlink() or (path.exists() and not overwrite):
        raise FileExistsError(f"Refusing to overwrite JSON artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"Refusing to overwrite temporary artifact: {temporary}")
    encoded = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _progress(job_dir: Path, phase: str, **details: Any) -> None:
    _write_json(
        job_dir / "progress.json",
        {"kind": JOB_KIND, "phase": phase, "updated_at_utc": _utc_now(), **details},
        overwrite=True,
    )


def _required_file(path: Path, description: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{description} is missing or unsafe: {path}")


def _required_executable(path: Path, description: str) -> None:
    if not path.is_file():
        raise ValueError(f"{description} is missing: {path}")
    if not os.access(path, os.X_OK):
        raise ValueError(f"{description} is not executable: {path}")


def _option(command: list[str], option: str) -> str:
    if command.count(option) != 1:
        raise ValueError(f"Evaluation command must contain {option} exactly once: {command}")
    index = command.index(option)
    if index + 1 >= len(command):
        raise ValueError(f"Evaluation command has no value after {option}")
    return command[index + 1]


def _integer(value: Any, description: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{description} must be an integer, got {value!r}")
    return value


def _finite(value: Any, description: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{description} must be numeric, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{description} must be finite")
    return number


def _binding_argument(command: list[str], option: str) -> str:
    return _option(command, option)


def bind_training_supervisor(
    run_root: Path,
    task: str,
    config_path: Path,
    explicit: str | Path | None = None,
) -> dict[str, Any]:
    if explicit is not None:
        supervisor = _absolute(explicit)
    else:
        background = run_root / task / "background"
        candidates = sorted(
            (
                path for path in background.glob(f"{task}_grpo_full_*")
                if path.is_dir() and not path.is_symlink()
            ),
            key=lambda path: path.name,
        )
        if not candidates:
            raise ValueError(f"No detached full-GRPO supervisor found under {background}")
        supervisor = candidates[-1]
    receipt_path = supervisor / "pid.json"
    receipt = _load_json(receipt_path)
    if receipt.get("kind") != "midterm_background_launch":
        raise ValueError(f"Not a midterm training supervisor receipt: {receipt_path}")
    command = receipt.get("command")
    if not isinstance(command, list) or not all(isinstance(part, str) for part in command):
        raise ValueError(f"Training supervisor command is invalid: {receipt_path}")
    runner_indices = [
        index for index, part in enumerate(command) if Path(part).name == "run_midterm.py"
    ]
    if (
        len(runner_indices) != 1
        or runner_indices[0] + 1 >= len(command)
        or command[runner_indices[0] + 1] != "run"
        or _absolute(command[runner_indices[0]]) != config_path.parents[2] / "scripts/sft_rl/run_midterm.py"
        or _absolute(_binding_argument(command, "--config")) != config_path
        or _binding_argument(command, "--stage") != "grpo"
        or _binding_argument(command, "--mode") != "full"
        or "--execute" not in command
        or "--restart" in command
    ):
        raise ValueError(f"Supervisor is not the requested aligned full-GRPO run: {receipt_path}")
    status_path = _absolute(receipt.get("status_path", ""))
    if status_path != supervisor / "status.json":
        raise ValueError(f"Supervisor status path does not match its receipt: {receipt_path}")
    pid = _integer(receipt.get("pid"), "Training supervisor pid")
    session_id = _integer(receipt.get("session_id"), "Training supervisor session_id")
    if pid <= 0 or session_id != pid:
        raise ValueError(f"Training supervisor is not a detached session: {receipt_path}")
    return {
        "path": str(supervisor),
        "pid_receipt": _file_record(receipt_path),
        "status_path": str(status_path),
        "pid": pid,
        "session_id": session_id,
        "command": command,
    }


def _runtime_environment(
    environment: Mapping[str, str],
    *,
    hw_root: Path,
    dual_root: Path,
    run_root: Path,
    eval_root: Path,
    eval_env: Path,
) -> dict[str, str]:
    values = {key: str(environment[key]) for key in (
        "EVAL_CUDA_TOOLCHAIN",
        "DTOPD_DATASET_ROOT",
        "EVAL_HF_CACHE",
        "SFT_RL_JUDGE_HF",
        "EVAL_WORKERS_PER_GPU",
        "EVAL_GPU",
        "EVAL_V2_SECOND_GPU",
        "EVAL_JUDGE_GPU",
        "EVAL_PORT",
        "EVAL_V2_SECOND_PORT",
        "EVAL_JUDGE_PORT",
    ) if key in environment}
    defaults = {
        "HW_EVAL_ROOT": str(hw_root),
        "HW_EVAL_ENV": str(eval_env),
        "SFT_RL_EVAL_ENV": str(eval_env),
        "DTOPD_EVAL_ROOT": str(eval_root),
        "EVAL_GPU": "0",
        "EVAL_V2_SECOND_GPU": "1",
        "EVAL_JUDGE_GPU": "2",
        "EVAL_PORT": "8000",
        "EVAL_V2_SECOND_PORT": "8001",
        "EVAL_JUDGE_PORT": "8002",
        "EVAL_V2_PARALLEL": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    values = {**defaults, **values}
    values["EVAL_GPU_IDS"] = ",".join(resolve_gpu_ids(environment))
    if values["EVAL_GPU_IDS"]:
        values["EVAL_V2_PARALLEL"] = "0"
    values["SFT_RL_CUDA_TOOLCHAIN"] = values.get("EVAL_CUDA_TOOLCHAIN", "")
    values["HF_HOME"] = str(environment.get("HF_HOME", values.get("EVAL_HF_CACHE", "")))
    values["SFT_RL_HF_CACHE"] = values.get("EVAL_HF_CACHE", values["HF_HOME"])
    values["PYTHONPATH"] = str(hw_root / "src")
    if not values["DTOPD_DATASET_ROOT"] or not values["EVAL_HF_CACHE"]:
        raise ValueError("DTOPD_DATASET_ROOT and EVAL_HF_CACHE are required")
    if not values["SFT_RL_JUDGE_HF"] or not values["EVAL_CUDA_TOOLCHAIN"]:
        raise ValueError("SFT_RL_JUDGE_HF and EVAL_CUDA_TOOLCHAIN are required")
    gpu_keys = ("EVAL_GPU", "EVAL_V2_SECOND_GPU", "EVAL_JUDGE_GPU")
    port_keys = ("EVAL_PORT", "EVAL_V2_SECOND_PORT", "EVAL_JUDGE_PORT")
    if len({values[key] for key in gpu_keys}) != 3:
        raise ValueError("Eval, second-v2 and judge GPUs must be distinct")
    if len({values[key] for key in port_keys}) != 3:
        raise ValueError("Eval, second-v2 and judge ports must be distinct")
    for key in (*gpu_keys, *port_keys):
        if not values[key].isdigit():
            raise ValueError(f"{key} must be a nonnegative integer")
    if not values["HF_HOME"]:
        raise ValueError("HF_HOME or EVAL_HF_CACHE is required")
    if eval_root == hw_root or hw_root in eval_root.parents or eval_root == dual_root or dual_root in eval_root.parents:
        raise ValueError(f"Evaluation output must be outside both Git repositories: {eval_root}")
    if not run_root.is_dir():
        raise ValueError(f"Training run root does not exist: {run_root}")
    return values


def build_job(args: argparse.Namespace) -> dict[str, Any]:
    task = args.task.upper()
    if task not in {"T1", "T5"} or args.role not in {"final", "best"}:
        raise ValueError("Task must be T1/T5 and role must be final/best")
    hw_root = _absolute(args.hw_root)
    dual_root = _absolute(args.dual_root)
    run_root = _absolute(args.run_root)
    eval_root = _absolute(args.eval_root)
    config_path = _absolute(args.training_config)
    train_python = _absolute(args.train_python)
    eval_env = _absolute(args.eval_env)
    runner = hw_root / "scripts/eval/run_pinned_eval.sh"
    _required_file(runner, "Canonical evaluation runner")
    _required_file(config_path, "Aligned training config")
    _required_executable(train_python, "Training Python")
    _required_executable(eval_env / "bin/python", "Evaluation Python")
    _required_executable(eval_env / "bin/vllm", "Evaluation vLLM")
    settings = args.environment if args.environment is not None else os.environ
    think_mode = formal_think_mode(settings, getattr(args, "think_mode", None))
    environment = _runtime_environment(
        settings,
        hw_root=hw_root, dual_root=dual_root, run_root=run_root,
        eval_root=eval_root, eval_env=eval_env,
    )
    _required_executable(Path(environment["EVAL_CUDA_TOOLCHAIN"]) / "bin/nvcc", "CUDA nvcc")
    _required_file(Path(environment["SFT_RL_JUDGE_HF"]) / "config.json", "Judge config")
    for key in ("DTOPD_DATASET_ROOT", "EVAL_HF_CACHE", "HF_HOME"):
        if not Path(environment[key]).is_dir():
            raise ValueError(f"{key} directory does not exist: {environment[key]}")
    for group in GROUPS:
        _required_file(hw_root / group.config, f"{group.name} eval config")
    supervisor = bind_training_supervisor(
        run_root, task, config_path, args.train_supervisor_dir,
    )
    if args.poll_seconds <= 0 or args.startup_seconds < 0:
        raise ValueError("poll seconds must be positive and startup seconds nonnegative")
    job_id = args.job_id or (
        f"{task}_{args.role}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{os.getpid()}"
    )
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", job_id):
        raise ValueError(f"Unsafe follow-up job id: {job_id!r}")
    run_name = f"midterm_{task.lower()}_grpo_full_{args.role}_b6_avg4"
    if think_mode != "auto":
        run_name += f"_{think_mode}"
    return {
        "schema_version": 1,
        "kind": JOB_KIND,
        "created_at_utc": _utc_now(),
        "task": task,
        "stage": "grpo",
        "mode": "full",
        "role": args.role,
        "resume_smoke": bool(args.resume_smoke),
        "expected_final_step": ALIGNED_FULL_STEPS,
        "job_id": job_id,
        "job_dir": str(eval_root / "followup_jobs" / job_id),
        "paths": {
            "hw_root": str(hw_root),
            "dual_root": str(dual_root),
            "run_root": str(run_root),
            "eval_root": str(eval_root),
            "training_config": str(config_path),
            "train_python": str(train_python),
            "eval_env": str(eval_env),
            "canonical_runner": str(runner),
        },
        "training_supervisor": supervisor,
        "poll_seconds": float(args.poll_seconds),
        "startup_seconds": float(args.startup_seconds),
        "eval": {
            "protocol": "b6-mixed",
            "think_mode": think_mode,
            "run_name": run_name,
            "repeat_count": REPEATS,
            "seeds": list(SEEDS),
            "temperature": 1.0,
            "smoke_limit": SMOKE_ROWS,
            "remi_full_rows": REMI_FULL_ROWS,
            "environment": environment,
        },
    }


def plan_summary(job: Mapping[str, Any]) -> dict[str, Any]:
    base = job["eval"]["run_name"]
    command = [
        "bash", job["paths"]["canonical_runner"],
        "--protocol", "b6-mixed", "--think-mode", job["eval"].get("think_mode", "auto"),
    ]
    return {
        "kind": JOB_KIND,
        "status": "planned",
        "executed": False,
        "task": job["task"],
        "role": job["role"],
        "resume_smoke": job["resume_smoke"],
        "think_mode": job["eval"].get("think_mode", "auto"),
        "training_supervisor": job["training_supervisor"]["path"],
        "training_status_path": job["training_supervisor"]["status_path"],
        "job_dir": job["job_dir"],
        "run_name": base,
        "smoke_command": command,
        "full_command": command,
        "smoke_run_names": [path.name for path in evaluation_directories(job, "smoke")],
        "full_run_names": [path.name for path in evaluation_directories(job, "full")],
        "resources": {
            key: job["eval"]["environment"].get(key)
            for key in (
                "EVAL_GPU", "EVAL_V2_SECOND_GPU", "EVAL_JUDGE_GPU",
                "EVAL_PORT", "EVAL_V2_SECOND_PORT", "EVAL_JUDGE_PORT",
                "EVAL_GPU_IDS", "EVAL_WORKERS_PER_GPU",
            )
        },
        "gates": [
            "bound_training_supervisor_returncode_zero",
            "dual_validate_stage_completion",
            "final_and_best_hf_checkpoints",
            "seven_task_smoke_result_audit",
            "seven_task_full_result_audit",
        ],
    }


def launch_job(job: Mapping[str, Any]) -> dict[str, Any]:
    if job.get("kind") != JOB_KIND:
        raise ValueError("Invalid follow-up job")
    job_dir = _absolute(job["job_dir"])
    if job_dir.exists() or job_dir.is_symlink():
        raise FileExistsError(f"Refusing to overwrite follow-up job directory: {job_dir}")
    eval_root = _absolute(job["paths"]["eval_root"])
    eval_root.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(eval_root / "followup.lock", os.O_CREAT | os.O_RDWR, 0o600)
    process = None
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another midterm B6 follow-up is running: {eval_root / 'followup.lock'}") from error
        job_dir.mkdir(parents=True, exist_ok=False)
        for name in ("job.json", "pid.json", "driver.log", "status.json"):
            if (job_dir / name).exists() or (job_dir / name).is_symlink():
                raise FileExistsError(f"Refusing to overwrite follow-up artifact: {job_dir / name}")
        _write_json(job_dir / "job.json", job)
        supervisor_command = [
            sys.executable, "-m", "dual_track_opd.eval.midterm_b6_followup",
            "supervise", "--job-dir", str(job_dir),
        ]
        supervisor_environment = os.environ.copy()
        supervisor_environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        with (job_dir / "driver.log").open("x", encoding="utf-8") as log:
            process = subprocess.Popen(
                supervisor_command,
                cwd=job["paths"]["hw_root"],
                env=supervisor_environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(lock_fd,),
            )
            receipt = {
                "schema_version": 1,
                "kind": LAUNCH_KIND,
                "status": "launched",
                "launched_at_utc": _utc_now(),
                "pid": process.pid,
                "session_id": process.pid,
                "command": supervisor_command,
                "job_dir": str(job_dir),
                "log": str(job_dir / "driver.log"),
                "status_path": str(job_dir / "status.json"),
                "lock_fd_inherited": True,
            }
            try:
                _write_json(job_dir / "pid.json", receipt)
            except BaseException:
                os.killpg(process.pid, signal.SIGTERM)
                raise
        time.sleep(float(job["startup_seconds"]))
        returncode = process.poll()
        result = {**receipt, "supervisor_returncode": returncode}
        result["status"] = "running" if returncode is None else "exited"
        return result
    finally:
        os.close(lock_fd)


def _verify_bound_receipt(job: Mapping[str, Any]) -> None:
    binding = job["training_supervisor"]
    path = Path(binding["pid_receipt"]["path"])
    receipt = _load_json(path)
    if (
        _file_sha256(path) != binding["pid_receipt"]["sha256"]
        or receipt.get("command") != binding["command"]
        or receipt.get("pid") != binding["pid"]
    ):
        raise ValueError(f"Bound training supervisor receipt changed: {path}")


def wait_for_training(job: Mapping[str, Any]) -> dict[str, Any]:
    binding = job["training_supervisor"]
    status_path = Path(binding["status_path"])
    while True:
        _verify_bound_receipt(job)
        if status_path.is_symlink():
            raise ValueError(f"Training status is an unsafe symlink: {status_path}")
        if status_path.is_file():
            status = _load_json(status_path)
            if (
                status.get("kind") != "midterm_background_status"
                or status.get("status") != "exited"
                or status.get("command") != binding["command"]
                or status.get("pid") != binding["pid"]
            ):
                raise ValueError(f"Training status does not match the bound supervisor: {status_path}")
            returncode = _integer(status.get("returncode"), "Training returncode")
            if returncode != 0:
                raise RuntimeError(
                    f"Training failed with return code {returncode}; evaluation was not started: {status_path}"
                )
            return status
        time.sleep(float(job["poll_seconds"]))


def _validate_hf_model(model: Path) -> dict[str, Any]:
    if model.is_symlink() or not model.is_dir():
        raise ValueError(f"Selected HF model is missing or a symlink: {model}")
    for name in ("config.json", "tokenizer_config.json", "preprocessor_config.json"):
        _required_file(model / name, "HF model metadata")
        if (model / name).stat().st_size <= 0:
            raise ValueError(f"HF model metadata is empty: {model / name}")
    config = _load_json(model / "config.json")
    if not config.get("architectures"):
        raise ValueError(f"HF config has no architectures: {model}")
    single = model / "model.safetensors"
    index = model / "model.safetensors.index.json"
    if single.is_file() and not single.is_symlink():
        weights = [single]
    elif index.is_file() and not index.is_symlink():
        weight_map = _load_json(index).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"HF weight index is empty or invalid: {index}")
        names = sorted(set(weight_map.values()))
        if not all(isinstance(name, str) and name and not Path(name).is_absolute() for name in names):
            raise ValueError(f"HF weight index contains an unsafe path: {index}")
        weights = [model / name for name in names]
    else:
        raise ValueError(f"HF weights/index are missing or unsafe: {model}")
    for weight in weights:
        _required_file(weight, "HF weight")
        if weight.stat().st_size <= 0:
            raise ValueError(f"HF weight is empty: {weight}")
    return {
        "checkpoint_root": str(model.parent.parent),
        "huggingface_path": str(model),
        "config_sha256": _file_sha256(model / "config.json"),
        "weight_files": len(weights),
        "weights": [{"path": str(weight), "bytes": weight.stat().st_size} for weight in weights],
    }


def validate_training_completion(job: Mapping[str, Any]) -> dict[str, Any]:
    paths = job["paths"]
    command = [paths["train_python"], "-c", VALIDATOR_CODE, paths["training_config"]]
    environment = os.environ.copy()
    environment.update({
        "PYTHONPATH": str(Path(paths["dual_root"]) / "src"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    completed = subprocess.run(
        command, cwd=paths["dual_root"], env=environment,
        stdin=subprocess.DEVNULL, text=True, capture_output=True, check=False, timeout=600,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Dual strict stage-completion validation failed; evaluation was not started: "
            + (completed.stderr or completed.stdout)[-4000:]
        )
    marked = [line for line in completed.stdout.splitlines() if line.startswith(COMPLETION_MARKER)]
    if len(marked) != 1:
        raise ValueError("Training validator did not return exactly one completion receipt")
    completion = json.loads(marked[0][len(COMPLETION_MARKER):])
    if not isinstance(completion, dict):
        raise ValueError("Training validator returned an invalid completion receipt")
    config_path = Path(paths["training_config"])
    if completion.get("config") != {"path": str(config_path), "sha256": _file_sha256(config_path)}:
        raise ValueError("Training completion config identity differs from the follow-up binding")
    if completion.get("task") != job["task"] or completion.get("stage") != "grpo" or completion.get("mode") != "full":
        raise ValueError("Training completion task/stage/mode differs from the follow-up")
    checkpoints = completion.get("checkpoints")
    if not isinstance(checkpoints, dict):
        raise ValueError("Training completion has no checkpoints")
    output = Path(paths["run_root"]) / job["task"] / "grpo_full"
    final_root = _absolute(checkpoints.get("final_checkpoint", ""))
    expected_final = output / f"global_step_{job['expected_final_step']}"
    if final_root != expected_final:
        raise ValueError(f"Final checkpoint is not the aligned step-{job['expected_final_step']} output: {final_root}")
    best_step = _integer(checkpoints.get("best_step"), "Best checkpoint step")
    if not 1 <= best_step <= job["expected_final_step"]:
        raise ValueError(f"Best checkpoint step is outside the aligned full run: {best_step}")
    best_root = _absolute(checkpoints.get("best_checkpoint", ""))
    expected_best = output.parent / "protected_runs" / output.name / f"global_step_{best_step}"
    if best_root != expected_best:
        raise ValueError(f"Best checkpoint is not the protected validation-best path: {best_root}")
    _finite(checkpoints.get("best_validation_score"), "Best validation score")
    models = {}
    for role, root in (("final", final_root), ("best", best_root)):
        if root.is_symlink() or not root.is_dir():
            raise ValueError(f"{role} checkpoint root is missing or unsafe: {root}")
        models[role] = _validate_hf_model(root / "actor/huggingface")
    completion_path = output / "completion_receipt.json"
    return {
        "status": "TRAINING_COMPLETION_VALIDATED",
        "validated_at_utc": _utc_now(),
        "validator_command": command,
        "validator_returncode": completed.returncode,
        "completion_receipt": _file_record(completion_path),
        "selected_role": job["role"],
        "selected_checkpoint": models[job["role"]]["huggingface_path"],
        "models": models,
        "best_step": best_step,
        "best_validation_score": checkpoints["best_validation_score"],
    }


def evaluation_directories(job: Mapping[str, Any], phase: str) -> list[Path]:
    if phase not in {"smoke", "full"}:
        raise ValueError(f"Unknown eval phase: {phase}")
    base = job["eval"]["run_name"]
    suffix = "_smoke" if phase == "smoke" else ""
    root = Path(job["paths"]["eval_root"])
    paths = [
        root / f"{base}{suffix}",
        root / f"{base}{suffix}_nojudge",
        root / f"{base}{suffix}_judged",
    ]
    if not job["eval"]["environment"].get("EVAL_GPU_IDS"):
        paths.extend((root / f"{base}_v2a{suffix}", root / f"{base}_v2b{suffix}"))
    return paths


def _evaluation_environment(job: Mapping[str, Any], phase: str, checkpoint: str) -> dict[str, str]:
    environment = os.environ.copy()
    environment.update(job["eval"]["environment"])
    for key in (
        "EVAL_LIMIT", "SFT_RL_LIMIT", "EVAL_SMOKE", "SFT_RL_SMOKE",
        "SFT_RL_MAX_NEW_TOKENS_OVERRIDE", "EVAL_CLIENT_WORKERS", "EVAL_DATA_PARALLEL_SIZE",
        "SFT_RL_PARALLEL_GROUPS",
    ):
        environment.pop(key, None)
    if phase == "smoke":
        environment["EVAL_SMOKE"] = "1"
        environment["SFT_RL_SMOKE"] = "1"
    elif phase != "full":
        raise ValueError(f"Unknown eval phase: {phase}")
    environment.update({
        "EVAL_CKPT": checkpoint,
        "EVAL_RUN_NAME": job["eval"]["run_name"],
        "EVAL_SERVED_MODEL": f"midterm-{job['task'].lower()}-grpo-full-{job['role']}",
        "EVAL_THINK_MODE": job["eval"].get("think_mode", "auto"),
        "SFT_RL_THINK_MODE": job["eval"].get("think_mode", "auto"),
        "EVAL_GPU_IDS": job["eval"]["environment"].get("EVAL_GPU_IDS", ""),
        "DTOPD_EVAL_ROOT": job["paths"]["eval_root"],
        "PYTHONPATH": str(Path(job["paths"]["hw_root"]) / "src"),
        "HF_HUB_OFFLINE": "1",
    })
    return environment


def _generation_arguments(value: Any) -> dict[str, str]:
    if isinstance(value, dict):
        return {str(key): str(nested) for key, nested in value.items()}
    if not isinstance(value, str):
        raise ValueError(f"Invalid lmms gen_kwargs: {value!r}")
    result = {}
    for item in value.split(","):
        key, separator, nested = item.strip().partition("=")
        if not separator:
            raise ValueError(f"Invalid lmms gen_kwargs item: {item!r}")
        result[key] = nested
    return result


def _audit_repeat_command(command: Any, spec: Any, repeat: int, phase: str) -> None:
    if not isinstance(command, list) or not all(isinstance(part, str) for part in command):
        raise ValueError(f"Invalid command for {spec.benchmark_id} repeat {repeat}")
    if int(_option(command, "--seed")) != SEEDS[repeat]:
        raise ValueError(f"Wrong seed for {spec.benchmark_id} repeat {repeat}")
    limits = [command[index + 1] for index, part in enumerate(command[:-1]) if part == "--limit"]
    if phase == "smoke":
        try:
            smoke_limit = float(limits[0]) if len(limits) == 1 else None
        except ValueError:
            smoke_limit = None
        if smoke_limit != SMOKE_ROWS:
            raise ValueError(f"Smoke command does not have exactly --limit 8: {command}")
    elif limits:
        raise ValueError(f"Full command retains a sample limit: {command}")
    if spec.runner == "lmms_eval":
        if _option(command, "--tasks") != spec.task:
            raise ValueError(f"Wrong lmms task for {spec.benchmark_id}")
        generation = _generation_arguments(_option(command, "--gen_kwargs"))
        if _finite(float(generation.get("temperature")), "Command temperature") != 1.0:
            raise ValueError(f"Wrong sampling temperature for {spec.benchmark_id}")
        if int(generation.get("max_new_tokens", 0)) != spec.max_new_tokens:
            raise ValueError(f"Wrong generation budget for {spec.benchmark_id}")
    else:
        if _option(command, "--dataset") != spec.contract_name:
            raise ValueError(f"Wrong replay dataset for {spec.benchmark_id}")
        if _finite(float(_option(command, "--temperature")), "Replay temperature") != 1.0:
            raise ValueError(f"Wrong replay temperature for {spec.benchmark_id}")
        if int(_option(command, "--max-tokens")) != spec.max_new_tokens:
            raise ValueError(f"Wrong replay generation budget for {spec.benchmark_id}")


def _audit_lmms_results(
    run_dir: Path,
    spec: Any,
    phase: str,
    *,
    expected_tasks: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    task_names = expected_tasks or ((spec.task,) if spec.task else ())
    if not task_names or len(set(task_names)) != len(task_names):
        raise ValueError(f"Invalid expected lmms tasks for {spec.benchmark_id}: {task_names}")
    paths = _result_jsons(run_dir / "lmms" / spec.benchmark_id, REPEATS)
    if len(paths) != REPEATS:
        raise ValueError(
            f"{spec.benchmark_id} has {len(paths)}/{REPEATS} selected result files: {run_dir}"
        )
    samples = []
    for repeat, path in enumerate(paths):
        result = _load_json(path)
        if not isinstance(result.get("results"), dict):
            raise ValueError(f"lmms result has no results object: {path}")
        config = result.get("config")
        counts = result.get("n-samples")
        if not isinstance(config, dict) or not isinstance(counts, dict):
            raise ValueError(f"lmms result lacks config/n-samples: {path}")
        if set(counts) != set(task_names):
            raise ValueError(f"lmms result has unexpected n-samples tasks for {spec.benchmark_id}: {path}")
        task_samples = {}
        for task_name in task_names:
            task_counts = counts.get(task_name)
            if not isinstance(task_counts, dict):
                raise ValueError(f"lmms result lacks n-samples for {task_name}: {path}")
            original = _integer(task_counts.get("original"), "lmms original samples")
            effective = _integer(task_counts.get("effective"), "lmms effective samples")
            if original < 0 or effective < 0:
                raise ValueError(f"lmms sample counts cannot be negative: {path}")
            limit = config.get("limit")
            if phase == "smoke":
                if limit is None or int(limit) != SMOKE_ROWS or effective != SMOKE_ROWS:
                    raise ValueError(f"Smoke result is not exactly eight rows per task: {path}")
            else:
                if limit not in (None, "") or effective <= SMOKE_ROWS:
                    raise ValueError(f"Full result is limited or smoke-sized: {path}")
            task_samples[task_name] = {"original": original, "effective": effective}
        if _integer(config.get("random_seed"), "lmms random_seed") != SEEDS[repeat]:
            raise ValueError(f"lmms result has wrong random seed: {path}")
        generation = _generation_arguments(config.get("gen_kwargs"))
        if _finite(float(generation.get("temperature")), "Result temperature") != 1.0:
            raise ValueError(f"lmms result has wrong temperature: {path}")
        if int(generation.get("max_new_tokens", 0)) != spec.max_new_tokens:
            raise ValueError(f"lmms result has wrong max_new_tokens: {path}")
        if expected_tasks is None:
            samples.append({**task_samples[spec.task], "result": str(path)})
        else:
            samples.append({"tasks": task_samples, "result": str(path)})
    if phase == "full":
        if expected_tasks is None:
            count_sets = {(row["original"], row["effective"]) for row in samples}
        else:
            count_sets = {
                tuple((name, row["tasks"][name]["original"], row["tasks"][name]["effective"]) for name in task_names)
                for row in samples
            }
        if len(count_sets) != 1:
            raise ValueError(f"Full sample counts differ across repeats for {spec.benchmark_id}")
    return {"samples": samples}


def _audit_remi(run_dir: Path, phase: str) -> dict[str, Any]:
    path = run_dir / "remi_avg4.json"
    value = _load_json(path)
    if (
        value.get("mode") != "exact"
        or value.get("metric") != "exact_accuracy_full_denominator"
        or value.get("aggregation") != "mean"
        or value.get("repeat_count") != REPEATS
    ):
        raise ValueError(f"ReMI is not exact full-denominator avg@4: {path}")
    expected_rows = SMOKE_ROWS if phase == "smoke" else REMI_FULL_ROWS
    if value.get("row_counts") != [expected_rows] * REPEATS:
        raise ValueError(f"ReMI {phase} requires {expected_rows} rows per repeat: {path}")
    values = value.get("values")
    correct = value.get("correct_counts")
    jsonls = value.get("jsonls")
    if not isinstance(values, list) or not isinstance(correct, list) or not isinstance(jsonls, list):
        raise ValueError(f"ReMI avg@4 arrays are missing: {path}")
    if len(values) != REPEATS or len(correct) != REPEATS or len(jsonls) != REPEATS:
        raise ValueError(f"ReMI avg@4 requires four repeats: {path}")
    replay_rows = []
    for repeat in range(REPEATS):
        replay = run_dir / "replay" / f"remi.repeat_{repeat}.jsonl"
        if _absolute(jsonls[repeat]) != _absolute(replay):
            raise ValueError(f"ReMI sidecar references an unexpected replay: {jsonls[repeat]}")
        rows = 0
        with replay.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    if not isinstance(json.loads(line), dict):
                        raise ValueError(f"ReMI replay row is not an object: {replay}")
                    rows += 1
        if rows != expected_rows:
            raise ValueError(f"ReMI replay has {rows} instead of {expected_rows} rows: {replay}")
        correct_count = _integer(correct[repeat], "ReMI correct count")
        if not 0 <= correct_count <= expected_rows:
            raise ValueError(f"ReMI correct count is invalid: {correct_count}")
        score = _finite(values[repeat], "ReMI repeat score")
        if not math.isclose(score, correct_count / expected_rows, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"ReMI repeat score does not use the full denominator: {path}")
        replay_rows.append(rows)
    mean = _finite(value.get("mean"), "ReMI mean")
    if not math.isclose(mean, fmean(values), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"ReMI mean is not avg@4: {path}")
    return {"mode": "exact", "row_counts": replay_rows, "mean": mean}


def audit_b6_outputs(
    job: Mapping[str, Any], phase: str, checkpoint: str, *, only_group: str | None = None,
) -> dict[str, Any]:
    selected_groups = GROUPS
    if only_group is not None:
        selected_groups = tuple(group for group in GROUPS if group.name == only_group)
        if not selected_groups:
            raise ValueError(f"Unknown B6 evaluation group: {only_group}")
    base = job["eval"]["run_name"] + ("_smoke" if phase == "smoke" else "")
    root = Path(job["paths"]["eval_root"])
    expected_checkpoint = _absolute(checkpoint)
    groups = []
    all_metrics = {}
    for group in selected_groups:
        from .benchmark_suite import load_suite

        config_path = Path(job["paths"]["hw_root"]) / group.config
        suite = load_suite(config_path)
        run_dir = root / f"{base}{group.suffix}"
        manifest_path = run_dir / "run_manifest.json"
        manifest = _load_json(manifest_path)
        if (
            manifest.get("returncode") != 0
            or manifest.get("repeat_count") != REPEATS
            or manifest.get("sampling_temperature") != 1.0
            or manifest.get("protocol") != "avg@4"
            or manifest.get("judge_policy") != group.judge_policy
            or manifest.get("thinking_protocol", {}).get("mode") != job["eval"].get("think_mode", "auto")
            or _absolute(manifest.get("checkpoint_path", "")) != expected_checkpoint
        ):
            raise ValueError(f"{phase} {group.name} manifest violates the B6 protocol: {manifest_path}")
        requested = manifest.get("requested_benchmarks")
        if not isinstance(requested, list) or len(requested) != len(group.benchmarks) or set(requested) != set(group.benchmarks):
            raise ValueError(f"{phase} {group.name} has the wrong benchmark set: {requested}")
        records = manifest.get("runs")
        resume = phase == "smoke" and job.get("resume_smoke") is True
        if (
            not isinstance(records, list)
            or len(records) < len(group.benchmarks)
            or (not resume and len(records) != len(group.benchmarks))
        ):
            raise ValueError(f"{phase} {group.name} has incomplete run records: {manifest_path}")
        by_id = {}
        for record in records:
            benchmark_id = record.get("benchmark_id")
            if benchmark_id in by_id:
                if not resume or by_id[benchmark_id].get("status") != "failed":
                    raise ValueError(f"Duplicate benchmark record: {benchmark_id}")
            by_id[benchmark_id] = record
        if set(by_id) != set(group.benchmarks):
            raise ValueError(f"{phase} {group.name} run records do not match requested benchmarks")
        benchmark_audits = {}
        for benchmark_id in group.benchmarks:
            spec = suite.benchmarks[benchmark_id]
            record = by_id[benchmark_id]
            commands = record.get("command")
            if (
                record.get("status") != "completed"
                or record.get("repeat_count") != REPEATS
                or record.get("max_new_tokens") != spec.max_new_tokens
                or not isinstance(commands, list)
                or len(commands) != REPEATS
            ):
                raise ValueError(f"Incomplete {phase} record for {benchmark_id}: {manifest_path}")
            if manifest.get("generation_budgets", {}).get(benchmark_id) != spec.max_new_tokens:
                raise ValueError(f"Wrong manifest generation budget for {benchmark_id}")
            for repeat, command in enumerate(commands):
                _audit_repeat_command(command, spec, repeat, phase)
                if record.get(f"returncode_repeat_{repeat}") != 0:
                    raise ValueError(f"Nonzero repeat return code for {benchmark_id}: {repeat}")
            if spec.runner == "lmms_eval":
                benchmark_audits[benchmark_id] = _audit_lmms_results(run_dir, spec, phase)
        if "remi" in group.benchmarks:
            benchmark_audits["remi"] = _audit_remi(run_dir, phase)
        summary = summarize_run(run_dir, config_path)
        rows = summary.get("rows", [])
        if len(rows) != len(group.benchmarks) or {row.get("benchmark_id") for row in rows} != set(group.benchmarks):
            raise ValueError(f"Summary does not cover every {group.name} benchmark: {run_dir}")
        for row in rows:
            value = _finite(row.get("value"), f"{row.get('benchmark_id')} summary metric")
            all_metrics[row["benchmark_id"]] = value
        groups.append({
            "name": group.name,
            "run_dir": str(run_dir),
            "manifest": _file_record(manifest_path),
            "benchmarks": benchmark_audits,
        })
    if set(all_metrics) != {benchmark for group in selected_groups for benchmark in group.benchmarks}:
        raise ValueError(f"Not all requested B6 metrics were produced: {sorted(all_metrics)}")
    return {
        "status": "PASS",
        "kind": "midterm_b6_result_audit",
        "phase": phase,
        "validated_at_utc": _utc_now(),
        "checkpoint": str(expected_checkpoint),
        "protocol": "b6-mixed",
        "think_mode": job["eval"].get("think_mode", "auto"),
        "repeat_count": REPEATS,
        "seeds": list(SEEDS),
        "temperature": 1.0,
        "aggregation": "avg@4",
        "groups": groups,
        "metrics": all_metrics,
        "formal_report_gate": "REQUIRES_SAMPLE_COMPLETENESS_AND_TRUNCATION_REVIEW",
    }


def _run_evaluation(job: Mapping[str, Any], phase: str, checkpoint: str) -> dict[str, Any]:
    job_dir = Path(job["job_dir"])
    outputs = evaluation_directories(job, phase)
    existing = [path for path in outputs if path.exists() or path.is_symlink()]
    resume = phase == "smoke" and job.get("resume_smoke") is True
    if resume and not existing:
        raise FileNotFoundError("No existing smoke output is available for --resume-smoke")
    if existing and not resume:
        raise FileExistsError(f"Refusing to mix with an existing {phase} output: {existing[0]}")
    if resume:
        resume_manifests = []
        for group in GROUPS:
            base = job["eval"]["run_name"] + "_smoke"
            run_dir = Path(job["paths"]["eval_root"]) / f"{base}{group.suffix}"
            manifest_path = run_dir / "run_manifest.json"
            if not manifest_path.exists() and not manifest_path.is_symlink():
                continue
            manifest = _load_json(manifest_path)
            requested = manifest.get("requested_benchmarks")
            if (
                manifest.get("run_name") != run_dir.name
                or _absolute(manifest.get("checkpoint_path", "")) != _absolute(checkpoint)
                or not isinstance(requested, list)
                or len(requested) != len(group.benchmarks)
                or set(requested) != set(group.benchmarks)
                or manifest.get("repeat_count") != REPEATS
                or manifest.get("sampling_temperature") != 1.0
                or manifest.get("protocol") != "avg@4"
                or manifest.get("thinking_protocol", {}).get("mode") != job["eval"].get("think_mode", "auto")
            ):
                raise ValueError(f"Smoke resume identity mismatch: {manifest_path}")
            resume_manifests.append(_file_record(manifest_path))
        if not resume_manifests:
            raise ValueError("No bound smoke manifest is available for --resume-smoke")
        _write_json(job_dir / "smoke_resume.json", {
            "status": "PASS", "checkpoint": checkpoint, "manifests": resume_manifests,
            "validated_at_utc": _utc_now(),
        })
    command = [
        "bash", job["paths"]["canonical_runner"],
        "--protocol", "b6-mixed", "--think-mode", job["eval"].get("think_mode", "auto"),
    ]
    environment = _evaluation_environment(job, phase, checkpoint)
    log_path = job_dir / f"{phase}.log"
    started_at = _utc_now()
    print(f"FOLLOWUP_{phase.upper()}_START {started_at} {checkpoint}", flush=True)
    with log_path.open("x", encoding="utf-8") as log:
        completed = subprocess.run(
            command, cwd=job["paths"]["hw_root"], env=environment,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=False,
        )
    process_record = {
        "kind": "midterm_b6_eval_process",
        "phase": phase,
        "resume": resume,
        "command": command,
        "cwd": job["paths"]["hw_root"],
        "environment": {
            key: environment.get(key) for key in (
                "EVAL_CKPT", "EVAL_RUN_NAME", "DTOPD_EVAL_ROOT",
                "EVAL_SMOKE", "SFT_RL_SMOKE", "EVAL_LIMIT", "SFT_RL_LIMIT",
                "EVAL_THINK_MODE", "SFT_RL_THINK_MODE", "HF_HUB_OFFLINE",
                "EVAL_GPU", "EVAL_V2_SECOND_GPU", "EVAL_JUDGE_GPU",
                "EVAL_PORT", "EVAL_V2_SECOND_PORT", "EVAL_JUDGE_PORT",
                "EVAL_GPU_IDS", "EVAL_WORKERS_PER_GPU",
            )
        },
        "log": str(log_path),
        "started_at_utc": started_at,
        "finished_at_utc": _utc_now(),
        "returncode": completed.returncode,
    }
    _write_json(job_dir / f"{phase}_process.json", process_record)
    if completed.returncode != 0:
        raise RuntimeError(
            f"B6 {phase} failed with return code {completed.returncode}; "
            f"full will not start after a smoke failure. Log: {log_path}"
        )
    try:
        audit = audit_b6_outputs(job, phase, checkpoint)
    except Exception as error:
        _write_json(job_dir / f"{phase}_validation.json", {
            "status": "FAIL", "kind": "midterm_b6_result_audit",
            "phase": phase, "error": str(error), "validated_at_utc": _utc_now(),
        })
        raise
    _write_json(job_dir / f"{phase}_validation.json", {
        **audit,
        "process": str(job_dir / f"{phase}_process.json"),
        "log": _file_record(log_path),
    })
    print(f"FOLLOWUP_{phase.upper()}_AUDIT=PASS", flush=True)
    return audit


def run_job(job: Mapping[str, Any]) -> dict[str, Any]:
    if job.get("kind") != JOB_KIND or job.get("schema_version") != 1:
        raise ValueError("Invalid midterm B6 follow-up job")
    job_dir = _absolute(job["job_dir"])
    if job_dir != _absolute(Path(job["paths"]["eval_root"]) / "followup_jobs" / job["job_id"]):
        raise ValueError("Follow-up job directory does not match its id/output root")
    _progress(job_dir, "WAITING_FOR_TRAINING", training_status=job["training_supervisor"]["status_path"])
    training_status = wait_for_training(job)
    _progress(job_dir, "VALIDATING_TRAINING")
    validation = validate_training_completion(job)
    _write_json(job_dir / "training_validation.json", {
        **validation, "training_status": _file_record(Path(job["training_supervisor"]["status_path"])),
    })
    checkpoint = validation["selected_checkpoint"]
    _progress(job_dir, "RUNNING_SMOKE", checkpoint=checkpoint)
    _run_evaluation(job, "smoke", checkpoint)
    _progress(job_dir, "RUNNING_FULL", checkpoint=checkpoint)
    _run_evaluation(job, "full", checkpoint)
    _progress(job_dir, "COMPLETED", checkpoint=checkpoint)
    return {
        "task": job["task"],
        "role": job["role"],
        "selected_checkpoint": checkpoint,
        "run_name": job["eval"]["run_name"],
        "training_returncode": training_status["returncode"],
        "receipts": {
            "training": str(job_dir / "training_validation.json"),
            "smoke": str(job_dir / "smoke_validation.json"),
            "full": str(job_dir / "full_validation.json"),
        },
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
        print(f"FOLLOWUP_FATAL: {error}", file=sys.stderr, flush=True)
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
    print(f"FOLLOWUP_RETURNCODE={returncode}", flush=True)
    return returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    for action in ("plan", "launch"):
        subparser = subparsers.add_parser(action)
        subparser.add_argument("--task", required=True, choices=("T1", "T5"))
        subparser.add_argument("--role", choices=("final", "best"), default="final")
        subparser.add_argument("--think-mode", choices=VALID_MODES)
        subparser.add_argument("--resume-smoke", action="store_true")
        subparser.add_argument("--hw-root", type=Path, required=True)
        subparser.add_argument("--dual-root", type=Path, required=True)
        subparser.add_argument("--run-root", type=Path, required=True)
        subparser.add_argument("--eval-root", type=Path, required=True)
        subparser.add_argument("--training-config", type=Path, required=True)
        subparser.add_argument("--train-python", type=Path, required=True)
        subparser.add_argument("--eval-env", type=Path, required=True)
        subparser.add_argument("--train-supervisor-dir")
        subparser.add_argument("--job-id")
        subparser.add_argument("--poll-seconds", type=float, default=30.0)
        subparser.add_argument("--startup-seconds", type=float, default=2.0)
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

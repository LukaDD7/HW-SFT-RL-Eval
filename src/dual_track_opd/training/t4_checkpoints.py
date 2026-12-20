"""Serialize veRL rank writes and roll verified checkpoints on the project volume."""

from __future__ import annotations

import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

TRACKER = "latest_checkpointed_iteration.txt"
BEST = "best_validation.json"
STEP_DIR = re.compile(r"global_step_([1-9][0-9]*)")
STAGING_DIR = re.compile(r"\.saving_step_([1-9][0-9]*)")


def save_rank_archive(state, filename):
    """Lock only serialization. FSDP state collection can involve all ranks."""
    import torch

    path = Path(filename)
    with (path.parent / ".rank-write.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # A Python file exposes the original write error, including errno, to the trainer.
        with path.open("wb", buffering=16 * 1024**2) as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_atomic(path, text):
    temp = path.with_name(f".{path.name}.tmp")
    with temp.open("w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)
    _sync_directory(path.parent)


def write_json(path, record):
    _write_atomic(path, json.dumps(record, indent=2) + "\n")


def latest_step(root):
    path = root / TRACKER
    if path.is_file():
        step = int(path.read_text())
        if step <= 0:
            raise ValueError(f"Invalid checkpoint step in {path}")
        return step
    return None


def best_validation(root):
    path = root / BEST
    return json.loads(path.read_text()) if path.is_file() else None


def verify_training_state(folder, ranks):
    from .t4_launch import validate_checkpoint_metadata

    actor = folder / "actor"
    archives = [actor / f"{kind}_world_size_{ranks}_rank_{rank}.pt"
                for kind in ("model", "optim", "extra_state") for rank in range(ranks)]
    archives.append(folder / "data.pt")
    for path in archives:
        try:
            with zipfile.ZipFile(path) as archive:
                if not any(name.count("/") == 1 and name.endswith("/data.pkl")
                           for name in archive.namelist()):
                    raise ValueError(f"Missing Torch archive metadata: {path}")
        except (OSError, zipfile.BadZipFile) as exc:
            raise ValueError(f"Incomplete Torch archive: {path}") from exc
    if json.loads((actor / "fsdp_config.json").read_text())["world_size"] != ranks:
        raise ValueError(f"FSDP world size differs in {actor}")
    validate_checkpoint_metadata(actor / "huggingface")


def _export_directory(folder):
    actor = folder / "actor"
    merged = actor / "huggingface_merged"
    return merged if merged.is_dir() else actor / "huggingface"


def export_checkpoint(folder):
    """Publish the evaluation export from the verified FSDP model shards."""
    from .t4_launch import checkpoint_record

    existing = _export_directory(folder)
    if (existing / "model.safetensors").is_file() or (existing / "model.safetensors.index.json").is_file():
        return checkpoint_record(existing, verify_tensors=True)

    actor = folder / "actor"
    stage = actor / ".exporting_hf"
    destination = actor / "huggingface_merged"
    stage.mkdir()
    try:
        subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                        "--local_dir", str(actor), "--target_dir", str(stage)], check=True)
        record = checkpoint_record(stage, verify_tensors=True)
        _sync_tree(stage)
        stage.rename(destination)
        _sync_directory(actor)
    finally:
        if stage.is_dir():
            shutil.rmtree(stage)
    return {**record, "path": str(destination)}


def _prune(root):
    best = best_validation(root)
    latest = latest_step(root)
    best_step = best["step"] if best else None
    for path in root.iterdir():
        match = STEP_DIR.fullmatch(path.name)
        if not match or int(match[1]) == latest:
            continue
        if int(match[1]) == best_step:
            from .t4_launch import checkpoint_record

            checkpoint_record(_export_directory(path), verify_tensors=True)
            for archive in (path / "actor").glob("*.pt"):
                archive.unlink()
            (path / "data.pt").unlink(missing_ok=True)
        else:
            shutil.rmtree(path)


def prepare_resume(root, ranks):
    """Repair a missing tracker update after rename and remove interrupted saves."""
    latest = latest_step(root)
    best = best_validation(root)
    if latest is not None:
        verify_training_state(root / f"global_step_{latest}", ranks)
    if best:
        from .t4_launch import checkpoint_record

        checkpoint_record(_export_directory(root / f"global_step_{best['step']}"), verify_tensors=True)

    published = []
    for path in root.iterdir():
        if match := STEP_DIR.fullmatch(path.name):
            published.append((int(match[1]), path))
            stage = path / "actor" / ".exporting_hf"
            if stage.is_dir():
                shutil.rmtree(stage)
        elif STAGING_DIR.fullmatch(path.name):
            shutil.rmtree(path)
    for step, path in sorted(published):
        if latest is None or step > latest:
            verify_training_state(path, ranks)
            _write_atomic(root / TRACKER, f"{step}\n")
            latest = step
    _prune(root)
    return latest


def begin_checkpoint(root, step):
    stage = root / f".saving_step_{step}"
    stage.mkdir()
    return stage


def _sync_tree(root):
    for directory, _, filenames in os.walk(root, topdown=False):
        directory = Path(directory)
        for filename in filenames:
            with (directory / filename).open("rb") as stream:
                os.fsync(stream.fileno())
        _sync_directory(directory)


def publish_checkpoint(root, stage, step, ranks):
    verify_training_state(stage, ranks)
    _sync_tree(stage)
    final = root / f"global_step_{step}"
    if final.exists():
        raise FileExistsError(final)
    stage.rename(final)
    _sync_directory(root)
    _write_atomic(root / TRACKER, f"{step}\n")
    _prune(root)
    print(f"Verified project checkpoint step={step} path={final}", flush=True)


def record_validation(root, step, metrics, *, interval, final_step):
    if step <= 0 or (step % interval != 0 and step != final_step):
        return
    if latest_step(root) != step:
        raise ValueError(f"Validation step {step} has no published checkpoint in {root}")
    math_reward = float(metrics["val-aux/t4_math/reward/mean@1"])
    comprehensive = float(metrics["val-aux/t4_comprehensive/reward/mean@1"])
    if not all(math.isfinite(score) and 0 <= score <= 1 for score in (math_reward, comprehensive)):
        raise ValueError(f"Invalid validation rewards at step {step}")
    score = (math_reward + comprehensive) / 2
    previous = best_validation(root)
    if previous is None or score > previous["score"]:
        export = export_checkpoint(root / f"global_step_{step}")
        record = {"step": step, "score": score, "math_reward": math_reward,
                  "comprehensive_reward": comprehensive, "export": export["path"]}
        write_json(root / BEST, record)
        _prune(root)
        print(f"Validation best step={step} score={score:.6f}", flush=True)


def prepare_backend(source, run_root, patch):
    """Make a checked, run-specific veRL overlay without changing the installed checkout."""
    from .t4_exclusions import file_sha256

    paths = ("trainer/ppo/v1/trainer_base.py", "utils/checkpoint/fsdp_checkpoint_manager.py")
    identity = {"patch": file_sha256(patch), "source": str(source),
                "files": {name: file_sha256(source / name) for name in paths}}
    overlay = run_root / "verl-project-checkpoints"
    run_root.mkdir(parents=True, exist_ok=True)
    with (run_root / ".verl-overlay.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = overlay / "identity.json"
        if overlay.exists():
            if json.loads(receipt.read_text()) != identity:
                raise ValueError(f"Checkpoint backend inputs changed: {overlay}")
            return overlay
        with tempfile.TemporaryDirectory(dir=run_root, prefix=".verl-build-") as temp:
            stage = Path(temp) / "overlay"
            shutil.copytree(source, stage / "verl", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            subprocess.run(["git", "apply", str(patch)], cwd=stage, check=True)
            (stage / receipt.name).write_text(json.dumps(identity, indent=2) + "\n")
            stage.rename(overlay)
    return overlay

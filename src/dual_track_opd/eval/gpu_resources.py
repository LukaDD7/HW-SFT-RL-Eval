"""Resolve the single-node GPU allocation for canonical evaluations."""

import os
import re
import subprocess
from collections.abc import Mapping


def _parse_devices(value: str) -> tuple[str, ...]:
    devices = tuple(part.strip() for part in value.split(","))
    if len(set(devices)) != len(devices) or any(
        not re.fullmatch(r"0|[1-9][0-9]*|(?:GPU|MIG)-[A-Za-z0-9/-]+", device)
        for device in devices
    ):
        raise ValueError(f"Expected a comma-separated list of distinct CUDA devices, got {value!r}")
    return devices


def resolve_gpu_ids(environment: Mapping[str, str]) -> tuple[str, ...]:
    """Use an explicit allocation, the scheduler mask, or an entire 8-GPU node."""
    requested = environment.get("EVAL_GPU_IDS")
    if requested == "":
        return ()
    mask = environment.get("CUDA_VISIBLE_DEVICES")
    visible = _parse_devices(mask) if mask not in (None, "", "-1", "NoDevFiles") else ()
    if requested is not None:
        devices = _parse_devices(requested)
        if len(devices) < 2:
            raise ValueError("EVAL_GPU_IDS requires at least two GPUs")
        if mask is not None and set(devices) - set(visible):
            raise ValueError("EVAL_GPU_IDS must be a subset of CUDA_VISIBLE_DEVICES")
        return devices
    if mask is not None:
        # An explicit scheduler mask is authoritative even on a partitioned node.
        if len(visible) < 2:
            raise ValueError("Canonical B6/B15 requires at least two visible GPUs for generation and judging")
        return visible
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            check=True, capture_output=True, text=True, timeout=4,
        )
    except (OSError, subprocess.SubprocessError):
        return ()
    indexes = result.stdout.split()
    return _parse_devices(",".join(indexes)) if len(indexes) >= 8 else ()


if __name__ == "__main__":
    try:
        print(",".join(resolve_gpu_ids(os.environ)))
    except ValueError as error:
        raise SystemExit(f"FATAL: {error}") from error

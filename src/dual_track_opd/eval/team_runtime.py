"""Process and utilization monitoring for one H200 evaluation allocation."""
from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from threading import Event


class PauseEvaluation(RuntimeError):
    """An interrupted worker can resume using its existing output directory."""


@contextlib.contextmanager
def process(command, log: Path, *, env, cwd):
    with log.open("ab") as stream:
        child = subprocess.Popen(command, env=env, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        try:
            yield child
        finally:
            if child.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGKILL)
                    child.wait()


def wait_for_server(child, url, log, stop: Event, *, alias):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + 900
    while not stop.is_set() and child.poll() is None and time.monotonic() < deadline:
        try:
            with opener.open(f"{url}/models", timeout=4) as response:
                models = json.load(response)["data"]
                if any(row.get("id") == alias for row in models):
                    return
        except (OSError, KeyError, ValueError):
            pass
        stop.wait(3)
    if stop.is_set():
        raise PauseEvaluation("Evaluation interrupted during model startup")
    raise RuntimeError(f"vLLM endpoint {url} failed to start. See {log}")


class UtilizationWatch:
    """Use a local heuristic to save work ahead of the platform's recycle window."""

    def __init__(self):
        self.low_since = None
        self.last_progress = None
        self.warned = False

    def poll(self, now, mean, progress):
        if progress != self.last_progress or self.last_progress is None:
            self.last_progress = progress
            self.changed_at = now
            self.warned = False
        if mean is not None:
            if mean >= 10:
                self.low_since = None
                self.warned = False
            elif self.low_since is None:
                self.low_since = now
        if self.low_since is None or mean is None:
            return None
        low_duration = now - self.low_since
        stuck_duration = now - max(self.low_since, self.changed_at)
        if low_duration >= 90 * 60 or stuck_duration >= 30 * 60:
            return "pause"
        if not self.warned and stuck_duration >= 15 * 60:
            self.warned = True
            return "warn"
        return None


def visible_h200(devices):
    if len(devices) != 8:
        raise ValueError(f"The team profile requires eight allocated GPUs, got {len(devices)}")
    result = subprocess.check_output(
        ["nvidia-smi", "-i", ",".join(devices), "--query-gpu=name", "--format=csv,noheader"],
        text=True, timeout=10,
    ).splitlines()
    if len(result) != 8 or any("H200" not in name for name in result):
        raise ValueError(f"The team profile requires eight visible H200 devices, got {result!r}")


def monitor(devices, stop, progress, event):
    watch = UtilizationWatch()
    while not stop.is_set():
        mean = None
        try:
            values = subprocess.check_output(
                ["nvidia-smi", "-i", ",".join(devices), "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                text=True, timeout=10,
            )
            utilization = [int(value) for value in values.splitlines()]
            if len(utilization) != len(devices):
                raise ValueError("GPU utilization sample did not cover the allocation")
            mean = sum(utilization) / len(utilization)
            event("gpu_sample", utilization=utilization, mean=mean)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            event("gpu_sample_error", detail=str(exc))
        action = watch.poll(time.monotonic(), mean, progress())
        if action:
            event(f"utilization_{action}", mean=mean)
        if action == "pause":
            stop.set()
        stop.wait(30)

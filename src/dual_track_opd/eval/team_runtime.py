"""Process management for one H200 evaluation allocation."""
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


def visible_h200(devices):
    if len(devices) != 8:
        raise ValueError(f"The team profile requires eight allocated GPUs, got {len(devices)}")
    result = subprocess.check_output(
        ["nvidia-smi", "-i", ",".join(devices), "--query-gpu=name", "--format=csv,noheader"],
        text=True, timeout=10,
    ).splitlines()
    if len(result) != 8 or any("H200" not in name for name in result):
        raise ValueError(f"The team profile requires eight visible H200 devices, got {result!r}")

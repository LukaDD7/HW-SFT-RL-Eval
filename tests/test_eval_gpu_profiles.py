import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from dual_track_opd.eval.gpu_comparison import _engine_tokens, _sample_evidence
from dual_track_opd.eval.gpu_resources import resolve_gpu_ids


ROOT = Path(__file__).resolve().parents[1]
FAKE_PROGRAM = r'''
import json
import os
import signal
import sys
import time
from pathlib import Path

role, *args = sys.argv[1:]
if role == "python" and args[:2] == ["-m", "dual_track_opd.eval.gpu_resources"]:
    os.execv(sys.executable, [sys.executable, *args])
record = {
    "role": role, "args": args, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "workers": os.environ.get("EVAL_CLIENT_WORKERS"), "mode": os.environ.get("SFT_RL_THINK_MODE"),
}
with Path(os.environ["TEST_GPU_TRACE"]).open("a", encoding="utf-8") as handle:
    handle.write(json.dumps(record) + "\n")
if role == "vllm":
    signal.pause()
if role == "python" and "dual_track_opd.eval.benchmark_suite" in args and "--judge-policy" in args:
    if Path(args[args.index("--config") + 1]).name != "project_vision_opd_v2.yaml":
        barrier = Path(os.environ["TEST_GPU_BARRIER"])
        barrier.mkdir(exist_ok=True)
        (barrier / args[args.index("--judge-policy") + 1]).touch()
        deadline = time.monotonic() + 3
        while len(list(barrier.iterdir())) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(list(barrier.iterdir())) == 2, "v1 generation and judging clients did not overlap"
'''


def test_gpu_profiles_respect_scheduler_mask():
    devices = "2,4,7,8,10,11,14,19"
    assert resolve_gpu_ids({"CUDA_VISIBLE_DEVICES": devices}) == tuple(devices.split(","))
    assert resolve_gpu_ids({"CUDA_VISIBLE_DEVICES": devices, "EVAL_GPU_IDS": "2,19"}) == ("2", "19")
    assert resolve_gpu_ids({"CUDA_VISIBLE_DEVICES": devices, "EVAL_GPU_IDS": ""}) == ()
    with pytest.raises(ValueError, match="subset"):
        resolve_gpu_ids({"CUDA_VISIBLE_DEVICES": devices, "EVAL_GPU_IDS": "0,19"})
    with pytest.raises(ValueError, match="distinct"):
        resolve_gpu_ids({"EVAL_GPU_IDS": "2,2"})


def test_eight_gpu_launch_passes_real_server_arguments_and_overlaps_v1(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "src").symlink_to(ROOT / "src")
    for relative in (
        "scripts/eval/run_pinned_eval.sh",
        "scripts/eval/run_target_benchmarks.sh",
        "scripts/eval/run_target_benchmarks_v2.sh",
        "scripts/sft_rl/run_sftrl_benchmarks.sh",
    ):
        destination = repo / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)
    (repo / "scripts/eval/apply_mmbench_patch.sh").write_text("#!/bin/sh\nexit 0\n")

    helper = tmp_path / "fake.py"
    helper.write_text(FAKE_PROGRAM)
    trace = tmp_path / "trace.jsonl"
    bin_dir = tmp_path / "env/bin"
    bin_dir.mkdir(parents=True)
    for name in ("python", "vllm"):
        path = bin_dir / name
        path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{helper}" {name} "$@"\n')
        path.chmod(0o755)
    curl = bin_dir / "curl"
    curl.write_text("#!/bin/sh\nsleep 0.1\nexit 0\n")
    curl.chmod(0o755)
    nvcc = bin_dir / "nvcc"
    nvcc.touch()
    nvcc.chmod(0o755)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").touch()
    (tmp_path / "hf/datasets").mkdir(parents=True)
    environment = dict(
        os.environ, PATH=f"{bin_dir}:/usr/bin:/bin",
        HW_EVAL_ROOT=str(repo), HW_EVAL_ENV=str(bin_dir.parent), SFT_RL_EVAL_ENV=str(bin_dir.parent),
        EVAL_CKPT=str(checkpoint), SFT_RL_JUDGE_HF=str(checkpoint),
        EVAL_CUDA_TOOLCHAIN=str(bin_dir.parent), EVAL_HF_CACHE=str(tmp_path / "hf"),
        SFT_RL_HF_CACHE=str(tmp_path / "hf"), DTOPD_EVAL_ROOT=str(tmp_path / "outputs"),
        HW_EVAL_LOG_DIR=str(tmp_path / "logs"), TEST_GPU_TRACE=str(trace),
        TEST_GPU_BARRIER=str(tmp_path / "barrier"), CUDA_VISIBLE_DEVICES="2,3,4,5,6,7,8,9",
        EVAL_GPU_IDS="2,3,4,5,6,7,8,9", EVAL_WORKERS_PER_GPU="8",
    )
    environment.pop("EVAL_THINK_MODE", None)
    environment.pop("SFT_RL_THINK_MODE", None)
    result = subprocess.run(
        ["bash", str(repo / "scripts/eval/run_pinned_eval.sh"), "--protocol", "b6-mixed"],
        env=environment, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    records = [json.loads(line) for line in trace.read_text().splitlines()]
    servers = {record["gpu"]: record["args"] for record in records if record["role"] == "vllm"}
    assert set(servers) == {"2,3,4,5,6,7,8,9", "2,3,4,5,6,7,8", "9"}
    for devices, count in (("2,3,4,5,6,7,8,9", "8"), ("2,3,4,5,6,7,8", "7")):
        args = servers[devices]
        assert args[args.index("--data-parallel-size") + 1] == count
        assert "--chat-template" in args
    assert "--chat-template" not in servers["9"]
    clients = [record for record in records if "dual_track_opd.eval.benchmark_suite" in record["args"]]
    assert len(clients) == 3
    assert {record["workers"] for record in clients} == {"56", "64"}
    assert all(record["mode"] == "think" for record in clients)


def test_comparison_counts_samples_and_rejects_duplicates(tmp_path):
    file = tmp_path / "samples.jsonl"
    rows = [{"doc_id": index, "token_counts": [{"output_tokens": count}]} for index, count in [(2, 400), (5, 1024)]]
    file.write_text("\n".join(map(json.dumps, rows)))
    evidence = _sample_evidence(file, "doc_id", 2, 1024)
    assert evidence["samples"] == 2 and evidence["truncated_or_at_cap"] == 1
    file.write_text("\n".join(map(json.dumps, rows[::-1])))
    assert _sample_evidence(file, "doc_id", 2, 1024) == evidence
    with file.open("a") as handle:
        handle.write("\n" + json.dumps(rows[0]))
    with pytest.raises(ValueError, match="duplicate sample ID"):
        _sample_evidence(file, "doc_id", 3, 1024)


def test_comparison_uses_per_engine_generation_counters(tmp_path):
    metrics = tmp_path / "vllm.metrics"
    metrics.write_text(
        'vllm:generation_tokens_total{engine="0",model_name="student"} 2.6e2\n'
        'vllm:generation_tokens_total{engine="2",model_name="student"} 85.0\n'
        'vllm:prompt_tokens_total{engine="1",model_name="student"} 60.0\n'
    )
    assert _engine_tokens(metrics, ("2", "4", "6")) == {"2": 260, "4": 0, "6": 85}

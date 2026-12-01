import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from dual_track_opd.eval.benchmark_suite import _adopt_completed_judged_sidecar, run_suite
from dual_track_opd.eval.midterm_b6_followup import (
    JOB_KIND,
    _audit_repeat_command,
    STATUS_KIND,
    audit_b6_outputs,
    build_job,
    launch_job,
    run_job,
)
from dual_track_opd.eval.midterm_b6_judged_sidecar import (
    build_job as build_sidecar_job,
)


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/hpc/run_midterm_grpo_eval_followup.sh"
SIDECAR_SCRIPT = ROOT / "scripts/hpc/run_midterm_b6_judged_sidecar.sh"


FAKE_RUNNER = r'''
import hashlib
import json
import os
from pathlib import Path
import sys

phase = "smoke" if os.environ.get("EVAL_SMOKE") == "1" else "full"
trace = Path(os.environ["FAKE_RUNNER_TRACE"])
record = {
    "args": sys.argv[1:],
    "phase": phase,
    "env": {
        key: os.environ.get(key)
        for key in (
            "EVAL_CKPT", "EVAL_RUN_NAME", "DTOPD_EVAL_ROOT", "EVAL_SMOKE",
            "SFT_RL_SMOKE", "EVAL_LIMIT", "SFT_RL_LIMIT", "EVAL_THINK_MODE",
            "SFT_RL_THINK_MODE", "HF_HUB_OFFLINE", "EVAL_GPU",
            "EVAL_V2_SECOND_GPU", "EVAL_JUDGE_GPU", "EVAL_PORT",
            "EVAL_V2_SECOND_PORT", "EVAL_JUDGE_PORT", "SFT_RL_BENCHMARKS",
            "SFT_RL_JUDGE_BENCHMARKS", "HW_EVAL_LOG_DIR", "HW_EVAL_JUDGED_SIDECAR_WORKER",
        )
    },
}
with trace.open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(record) + "\n")
if os.environ.get("FAKE_RUNNER_FAIL_PHASE") == phase:
    raise SystemExit(17)
if sys.argv[1:]:
    assert sys.argv[1:] == ["--protocol", "b6-mixed", "--think-mode", os.environ["EVAL_THINK_MODE"]]
    assert os.environ["EVAL_THINK_MODE"] == os.environ["SFT_RL_THINK_MODE"]
else:
    assert os.environ.get("SFT_RL_BENCHMARKS") == ""
    assert os.environ.get("SFT_RL_JUDGE_BENCHMARKS") == "mmbench,mathverse"
assert (os.environ.get("SFT_RL_SMOKE") == "1") == (phase == "smoke")
if phase == "full":
    assert os.environ.get("EVAL_SMOKE") is None
    assert os.environ.get("SFT_RL_SMOKE") is None
    assert os.environ.get("EVAL_LIMIT") is None
    assert os.environ.get("SFT_RL_LIMIT") is None

specs = {
    "gqa": ("gqa_v2", "exact_match", 8192, "lmms", "GQA"),
    "mmmu_pro": ("mmmu_pro_standard_v2", "mmmu_acc", 16384, "lmms", "MMMU-Pro"),
    "remi": (None, None, 16384, "replay", "ReMI"),
    "scienceqa": ("scienceqa_img_offline", "exact_match", 1024, "lmms", "ScienceQA"),
    "mindcube": ("mindcube_full_offline", "overall_accuracy", 1024, "lmms", "MindCube"),
    "mmbench": ("mmbench_en_dev_offline", "gpt_eval_score", 8192, "lmms", "MMBench"),
    "mathverse": ("mathverse_testmini_offline", "gpt_eval_score", 4096, "lmms", "MathVerse"),
}
groups = (
    ("", ("gqa", "mmmu_pro"), "defer"),
    ("_nojudge", ("remi", "scienceqa", "mindcube"), "defer"),
    ("_judged", ("mmbench", "mathverse"), "score"),
)
suffix = "_smoke" if phase == "smoke" else ""
base = os.environ["EVAL_RUN_NAME"] + suffix
root = Path(os.environ["DTOPD_EVAL_ROOT"])
for group_suffix, benchmark_ids, judge_policy in groups:
    run_dir = root / (base + group_suffix)
    run_dir.mkdir(parents=True, exist_ok=True)
    records = []
    budgets = {}
    for benchmark_id in benchmark_ids:
        task, metric, budget, runner, contract = specs[benchmark_id]
        budgets[benchmark_id] = budget
        commands = []
        for repeat in range(4):
            if runner == "lmms":
                command = [
                    "python", "-m", "lmms_eval", "--tasks", task,
                    "--seed", str(42 + repeat),
                    "--gen_kwargs", f"temperature=1.0,max_new_tokens={budget}",
                ]
            else:
                command = [
                    "python", "-m", "replay", "--dataset", contract,
                    "--seed", str(42 + repeat), "--temperature", "1.0",
                    "--max-tokens", str(budget),
                ]
            if phase == "smoke":
                command += ["--limit", "8.0"]
            commands.append(command)
            record = {
                "benchmark_id": benchmark_id, "status": "completed",
                "repeat_count": 4, "max_new_tokens": budget,
                "command": commands,
                **{f"returncode_repeat_{index}": 0 for index in range(4)},
            }
            if runner == "lmms":
                if phase == "smoke" and benchmark_id == "mmmu_pro" and os.environ.get("FAKE_MISSING_SMOKE_RESULT") == "1":
                    continue
                count = 8 if phase == "smoke" else 32
                result_dir = run_dir / "lmms" / benchmark_id / f"repeat_{repeat}"
                result_dir.mkdir(parents=True, exist_ok=True)
                result = {
                    "results": {task: {metric + ",none": 0.5}},
                    "n-samples": {task: {"original": count, "effective": count}},
                    "config": {
                        "limit": 8 if phase == "smoke" else None,
                        "random_seed": 42 + repeat,
                        "gen_kwargs": f"temperature=1.0,max_new_tokens={budget}",
                    },
                }
                (result_dir / "results.json").write_text(json.dumps(result), encoding="utf-8")
        records.append(record)
    if "remi" in benchmark_ids:
        if phase == "smoke":
            rows = int(os.environ.get("FAKE_REMI_SMOKE_ROWS", "8"))
        else:
            rows = int(os.environ.get("FAKE_REMI_FULL_ROWS", "2600"))
        replay_dir = run_dir / "replay"
        replay_dir.mkdir(exist_ok=True)
        jsonls = []
        for repeat in range(4):
            replay = replay_dir / f"remi.repeat_{repeat}.jsonl"
            replay.write_text('{"prediction":"1"}\n' * rows, encoding="utf-8")
            jsonls.append(str(replay))
        values = [0.25] * 4
        (run_dir / "remi_avg4.json").write_text(json.dumps({
            "mode": "exact", "metric": "exact_accuracy_full_denominator",
            "aggregation": "mean", "repeat_count": 4, "values": values,
            "mean": 0.25, "row_counts": [rows] * 4,
            "correct_counts": [rows // 4] * 4, "jsonls": jsonls,
        }), encoding="utf-8")
    thinking_protocol = {
        "mode": os.environ["EVAL_THINK_MODE"], "version": None, "system_prompt": None,
        "math_instruction": None, "assistant_prefill": "",
        "generation_budget_policy": "benchmark_config", "suffix_policy": "native",
    }
    thinking_protocol["sha256"] = hashlib.sha256(
        json.dumps(thinking_protocol, sort_keys=True).encode()
    ).hexdigest()
    manifest = {
        "run_name": run_dir.name,
        "checkpoint_path": os.environ["EVAL_CKPT"],
        "requested_benchmarks": list(benchmark_ids),
        "thinking_protocol": thinking_protocol,
        "generation_budgets": budgets,
        "repeat_count": 4, "sampling_temperature": 1.0,
        "protocol": "avg@4", "judge_policy": judge_policy,
        "returncode": 0, "runs": records,
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
'''


FAKE_TRAIN_PYTHON = r'''
import json
import os
from pathlib import Path
import sys

trace = os.environ.get("FAKE_TRAIN_TRACE")
if trace:
    with Path(trace).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"argv": sys.argv[1:], "pythonpath": os.environ.get("PYTHONPATH")}) + "\n")
completion = json.loads(Path(os.environ["FAKE_COMPLETION"]).read_text(encoding="utf-8"))
print("MIDTERM_B6_COMPLETION_JSON=" + json.dumps(completion, sort_keys=True))
'''


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def make_model(root: Path) -> None:
    model = root / "actor/huggingface"
    model.mkdir(parents=True, exist_ok=True)
    write_json(model / "config.json", {"architectures": ["FakeVL"]})
    write_json(model / "tokenizer_config.json", {"tokenizer_class": "Fake"})
    write_json(model / "preprocessor_config.json", {"processor_class": "Fake"})
    (model / "model.safetensors").write_bytes(b"nonempty-test-weight")


class FollowupAssets:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = tmp_path
        self.dual = tmp_path / "dual"
        self.hw = tmp_path / "hw"
        self.run_root = tmp_path / "runs"
        self.eval_root = tmp_path / "eval"
        self.eval_env = tmp_path / "eval-env"
        self.cuda = tmp_path / "cuda"
        self.dataset = tmp_path / "dataset"
        self.hf_cache = tmp_path / "hf-cache"
        self.judge = tmp_path / "judge"
        self.train_python = tmp_path / "train-python"
        self.config = self.dual / "configs/experiment/midterm_t1_base_grpo_aligned_v2.yaml"
        self.trace = tmp_path / "eval-trace.jsonl"
        self.train_trace = tmp_path / "train-trace.jsonl"
        self.dataset.mkdir()
        self.hf_cache.mkdir()
        write_json(self.judge / "config.json", {"model_type": "fake"})
        self.eval_env.joinpath("bin").mkdir(parents=True)
        self.eval_env.joinpath("bin/python").symlink_to(sys.executable)
        self.eval_env.joinpath("bin/vllm").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        self.eval_env.joinpath("bin/vllm").chmod(0o755)
        self.cuda.joinpath("bin").mkdir(parents=True)
        self.cuda.joinpath("bin/nvcc").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        self.cuda.joinpath("bin/nvcc").chmod(0o755)
        self.config.parent.mkdir(parents=True)
        self.config.write_text("task: T1\n", encoding="utf-8")
        runner_source = self.dual / "scripts/sft_rl/run_midterm.py"
        runner_source.parent.mkdir(parents=True)
        runner_source.write_text("# test placeholder\n", encoding="utf-8")
        self.train_python.write_text(f"#!{sys.executable}\n{FAKE_TRAIN_PYTHON}", encoding="utf-8")
        self.train_python.chmod(0o755)
        for config in ("project_vision_opd.yaml", "project_vision_opd_v2.yaml"):
            target = self.hw / "configs/eval" / config
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text((ROOT / "configs/eval" / config).read_text(encoding="utf-8"), encoding="utf-8")
        canonical = self.hw / "scripts/eval/run_pinned_eval.sh"
        canonical.parent.mkdir(parents=True)
        fake_runner = self.hw / "fake_runner.py"
        fake_runner.write_text(FAKE_RUNNER, encoding="utf-8")
        canonical.write_text(
            f"#!/bin/sh\nexec \"{sys.executable}\" \"{fake_runner}\" \"$@\"\n",
            encoding="utf-8",
        )
        canonical.chmod(0o755)
        self.completion_path = self.run_root / "T1/grpo_full/completion_receipt.json"
        self.write_training_supervisor()
        self.write_completion()
        monkeypatch.setenv("FAKE_COMPLETION", str(self.completion_path))
        monkeypatch.setenv("FAKE_RUNNER_TRACE", str(self.trace))
        monkeypatch.setenv("FAKE_TRAIN_TRACE", str(self.train_trace))

    @property
    def supervisor(self) -> Path:
        return self.run_root / "T1/background/T1_grpo_full_20261129T134731Z_757748"

    def command(self) -> list[str]:
        return [
            str(self.train_python),
            str(self.dual / "scripts/sft_rl/run_midterm.py"),
            "run", "--config", str(self.config), "--stage", "grpo",
            "--mode", "full", "--resume", "--execute",
        ]

    def write_training_supervisor(
        self, *, supervisor: Path | None = None, returncode: int | None = 0,
    ) -> None:
        supervisor = supervisor or self.supervisor
        command = self.command()
        write_json(supervisor / "pid.json", {
            "kind": "midterm_background_launch", "command": command,
            "pid": 12345, "session_id": 12345,
            "status_path": str(supervisor / "status.json"),
        })
        if returncode is not None:
            write_json(supervisor / "status.json", {
                "kind": "midterm_background_status", "status": "exited",
                "pid": 12345, "session_id": 12345, "command": command,
                "returncode": returncode,
            })

    def write_completion(self) -> None:
        output = self.run_root / "T1/grpo_full"
        best = self.run_root / "T1/protected_runs/grpo_full/global_step_200"
        final = output / "global_step_400"
        make_model(best)
        make_model(final)
        write_json(self.completion_path, {
            "kind": "midterm_training_completion",
            "status": "PROCESS_ZERO_AND_CHECKPOINTS_VERIFIED",
            "task": "T1", "stage": "grpo", "mode": "full",
            "process_returncode": 0, "best_protector_returncode": 0,
            "config": {
                "path": str(self.config),
                "sha256": hashlib.sha256(self.config.read_bytes()).hexdigest(),
            },
            "checkpoints": {
                "final_checkpoint": str(final), "best_checkpoint": str(best),
                "best_step": 200, "best_validation_score": 0.75,
            },
        })

    def job(self, *, role: str = "final", job_id: str = "test-job", hw_root: Path | None = None,
            think_mode: str | None = None) -> dict:
        args = SimpleNamespace(
            task="T1", role=role, hw_root=hw_root or self.hw,
            dual_root=self.dual, run_root=self.run_root, eval_root=self.eval_root,
            training_config=self.config, train_python=self.train_python,
            eval_env=self.eval_env, train_supervisor_dir=str(self.supervisor),
            job_id=job_id, poll_seconds=0.01, startup_seconds=0.05, resume_smoke=False,
            think_mode=think_mode,
            environment={
                "EVAL_CUDA_TOOLCHAIN": str(self.cuda),
                "DTOPD_DATASET_ROOT": str(self.dataset),
                "EVAL_HF_CACHE": str(self.hf_cache),
                "SFT_RL_JUDGE_HF": str(self.judge),
            },
        )
        result = build_job(args)
        assert result["kind"] == JOB_KIND
        return result

    def traces(self) -> list[dict]:
        if not self.trace.exists():
            return []
        return [json.loads(line) for line in self.trace.read_text().splitlines()]


@pytest.fixture
def assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FollowupAssets:
    return FollowupAssets(tmp_path, monkeypatch)


def test_success_runs_canonical_smoke_then_full_with_clean_full_environment(assets: FollowupAssets) -> None:
    job = assets.job()
    result = run_job(job)
    assert result["selected_checkpoint"].endswith("grpo_full/global_step_400/actor/huggingface")
    calls = assets.traces()
    assert [call["phase"] for call in calls] == ["smoke", "full"]
    assert all(call["args"] == ["--protocol", "b6-mixed", "--think-mode", "think"] for call in calls)
    assert calls[0]["env"]["EVAL_SMOKE"] == calls[0]["env"]["SFT_RL_SMOKE"] == "1"
    assert calls[1]["env"]["EVAL_SMOKE"] is None and calls[1]["env"]["SFT_RL_SMOKE"] is None
    assert calls[1]["env"]["EVAL_LIMIT"] is None and calls[1]["env"]["SFT_RL_LIMIT"] is None
    assert all(call["env"]["HF_HUB_OFFLINE"] == "1" for call in calls)
    assert set(json.loads((Path(job["job_dir"]) / "full_validation.json").read_text())["metrics"]) == {
        "gqa", "mmmu_pro", "remi", "scienceqa", "mindcube", "mmbench", "mathverse",
    }
    train_call = json.loads(assets.train_trace.read_text().splitlines()[0])
    assert train_call["pythonpath"] == str(assets.dual / "src")


def test_explicit_best_uses_protected_model_and_distinct_run_name(assets: FollowupAssets) -> None:
    job = assets.job(role="best", job_id="best-job")
    result = run_job(job)
    assert "protected_runs/grpo_full/global_step_200/actor/huggingface" in result["selected_checkpoint"]
    assert result["run_name"] == "midterm_t1_grpo_full_best_b6_avg4_think"
    assert all(call["env"]["EVAL_RUN_NAME"] == result["run_name"] for call in assets.traces())
    assert all(call["env"]["EVAL_CKPT"] == result["selected_checkpoint"] for call in assets.traces())


def test_training_nonzero_exit_never_invokes_eval(assets: FollowupAssets) -> None:
    assets.write_training_supervisor(returncode=9)
    with pytest.raises(RuntimeError, match="Training failed with return code 9"):
        run_job(assets.job())
    assert assets.traces() == []


def test_bad_completion_config_and_missing_weight_fail_closed(assets: FollowupAssets) -> None:
    completion = json.loads(assets.completion_path.read_text())
    completion["config"]["sha256"] = "0" * 64
    write_json(assets.completion_path, completion)
    with pytest.raises(ValueError, match="config identity"):
        run_job(assets.job(job_id="bad-config"))
    assert assets.traces() == []

    assets.write_completion()
    final = Path(completion["checkpoints"]["final_checkpoint"])
    (final / "actor/huggingface/model.safetensors").unlink()
    with pytest.raises(ValueError, match="weights/index"):
        run_job(assets.job(job_id="bad-model"))
    assert assets.traces() == []


def test_zero_smoke_with_missing_result_blocks_full(assets: FollowupAssets, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_MISSING_SMOKE_RESULT", "1")
    job = assets.job()
    with pytest.raises(ValueError, match="0/4 selected result files"):
        run_job(job)
    assert [call["phase"] for call in assets.traces()] == ["smoke"]
    receipt = json.loads((Path(job["job_dir"]) / "smoke_validation.json").read_text())
    assert receipt["status"] == "FAIL"
    assert not (Path(job["job_dir"]) / "full_process.json").exists()


def test_nonzero_smoke_blocks_full(assets: FollowupAssets, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_RUNNER_FAIL_PHASE", "smoke")
    with pytest.raises(RuntimeError, match="return code 17"):
        run_job(assets.job())
    assert [call["phase"] for call in assets.traces()] == ["smoke"]


def test_explicit_resume_smoke_reuses_partial_outputs(
    assets: FollowupAssets, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_MISSING_SMOKE_RESULT", "1")
    with pytest.raises(ValueError, match="0/4 selected result files"):
        run_job(assets.job(job_id="partial"))
    monkeypatch.delenv("FAKE_MISSING_SMOKE_RESULT")

    with pytest.raises(FileExistsError, match="Refusing to mix"):
        run_job(assets.job(job_id="not-resume"))
    assert [call["phase"] for call in assets.traces()] == ["smoke"]

    job = assets.job(job_id="resume")
    job["resume_smoke"] = True
    result = run_job(job)
    assert [call["phase"] for call in assets.traces()] == ["smoke", "smoke", "full"]
    process = json.loads((Path(job["job_dir"]) / "smoke_process.json").read_text())
    assert process["resume"] is True
    assert (Path(job["job_dir"]) / "smoke_resume.json").is_file()

    manifest_path = assets.eval_root / "midterm_t1_grpo_full_final_b6_avg4_think_smoke_nojudge/run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    scienceqa = next(record for record in manifest["runs"] if record["benchmark_id"] == "scienceqa")
    failed = json.loads(json.dumps(scienceqa))
    failed["status"] = "failed"
    manifest["runs"].remove(scienceqa)
    manifest["runs"].extend([failed, scienceqa])
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    audit_b6_outputs(job, "smoke", result["selected_checkpoint"])
    with pytest.raises(ValueError, match="incomplete run records"):
        audit_b6_outputs(assets.job(job_id="audit-without-resume"), "smoke", result["selected_checkpoint"])


@pytest.mark.parametrize("changed_field", ["checkpoint_path", "thinking_protocol"])
def test_resume_smoke_rejects_identity_mismatch(
    assets: FollowupAssets, monkeypatch: pytest.MonkeyPatch, changed_field: str,
) -> None:
    monkeypatch.setenv("FAKE_MISSING_SMOKE_RESULT", "1")
    with pytest.raises(ValueError):
        run_job(assets.job(job_id="partial"))
    monkeypatch.delenv("FAKE_MISSING_SMOKE_RESULT")
    manifest_path = assets.eval_root / "midterm_t1_grpo_full_final_b6_avg4_think_smoke/run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest[changed_field] = "/different/model" if changed_field == "checkpoint_path" else {"mode": "auto"}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    job = assets.job(job_id="unsafe-resume")
    job["resume_smoke"] = True
    with pytest.raises(ValueError, match="resume identity mismatch"):
        run_job(job)
    assert [call["phase"] for call in assets.traces()] == ["smoke"]


@pytest.mark.parametrize(
    ("limits", "valid"),
    [
        (["8"], True),
        (["8.0"], True),
        (["8e0"], True),
        ([], False),
        (["7"], False),
        (["8.5"], False),
        (["nan"], False),
        (["inf"], False),
        (["not-a-number"], False),
        (["8", "8.0"], False),
    ],
)
def test_smoke_command_limit_requires_numeric_eight(limits: list[str], valid: bool) -> None:
    command = [
        "python", "-m", "lmms_eval", "--tasks", "gqa_v2", "--seed", "42",
        "--gen_kwargs", "temperature=1.0,max_new_tokens=8192",
    ]
    for limit in limits:
        command.extend(["--limit", limit])
    spec = SimpleNamespace(
        benchmark_id="gqa", runner="lmms_eval", task="gqa_v2", max_new_tokens=8192,
    )
    if valid:
        _audit_repeat_command(command, spec, 0, "smoke")
    else:
        with pytest.raises(ValueError, match="exactly --limit 8"):
            _audit_repeat_command(command, spec, 0, "smoke")


@pytest.mark.parametrize(
    ("phase", "variable", "rows"),
    [("smoke", "FAKE_REMI_SMOKE_ROWS", 2600), ("full", "FAKE_REMI_FULL_ROWS", 8)],
)
def test_remi_smoke_and_full_denominators_are_distinct(
    assets: FollowupAssets, monkeypatch: pytest.MonkeyPatch, phase: str, variable: str, rows: int,
) -> None:
    monkeypatch.setenv(variable, str(rows))
    with pytest.raises(ValueError, match=f"ReMI {phase} requires"):
        run_job(assets.job())
    expected_calls = ["smoke"] if phase == "smoke" else ["smoke", "full"]
    assert [call["phase"] for call in assets.traces()] == expected_calls


def test_full_limit_and_inconsistent_sample_counts_fail_audit(assets: FollowupAssets) -> None:
    job = assets.job()
    run_dir = assets.eval_root / "midterm_t1_grpo_full_final_b6_avg4_think"
    with pytest.raises(ValueError):
        audit_b6_outputs(job, "full", "missing")
    run_job(job)
    result_path = run_dir / "lmms/gqa/repeat_0/results.json"
    result = json.loads(result_path.read_text())
    result["config"]["limit"] = 8
    result_path.write_text(json.dumps(result), encoding="utf-8")
    checkpoint = job["paths"]["run_root"] + "/T1/grpo_full/global_step_400/actor/huggingface"
    with pytest.raises(ValueError, match="Full result is limited"):
        audit_b6_outputs(job, "full", checkpoint)

    result["config"]["limit"] = None
    result_path.write_text(json.dumps(result), encoding="utf-8")
    other_path = run_dir / "lmms/gqa/repeat_1/results.json"
    other = json.loads(other_path.read_text())
    other["n-samples"]["gqa_v2"]["effective"] = 31
    other_path.write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(ValueError, match="sample counts differ"):
        audit_b6_outputs(job, "full", checkpoint)


def test_supervisor_is_bound_once_and_newer_directory_is_ignored(assets: FollowupAssets) -> None:
    job = assets.job()
    newer = assets.run_root / "T1/background/T1_grpo_full_20261130T000000Z_999999"
    assets.write_training_supervisor(supervisor=newer, returncode=0)
    assets.write_training_supervisor(returncode=6)
    with pytest.raises(RuntimeError, match="return code 6"):
        run_job(job)
    assert job["training_supervisor"]["path"] == str(assets.supervisor)
    assert assets.traces() == []


def wait_for_status(job_dir: Path, timeout: float = 10) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        path = job_dir / "status.json"
        if path.is_file():
            value = json.loads(path.read_text())
            assert value["kind"] == STATUS_KIND
            return value
        time.sleep(0.05)
    raise AssertionError(f"Detached follow-up did not finish: {job_dir}")


def test_real_detached_launch_lock_and_no_overwrite(assets: FollowupAssets) -> None:
    assets.supervisor.joinpath("status.json").unlink()
    first = assets.job(job_id="detached-one")
    receipt = launch_job(first)
    assert receipt["status"] == "running" and receipt["lock_fd_inherited"] is True
    try:
        with pytest.raises(ValueError, match="Another midterm B6 follow-up"):
            launch_job(assets.job(job_id="detached-two"))
    finally:
        assets.write_training_supervisor(returncode=12)
    status = wait_for_status(Path(first["job_dir"]))
    assert status["returncode"] == 1 and "return code 12" in status["error"]
    assert assets.traces() == []
    with pytest.raises(FileExistsError):
        launch_job(first)


def shell_environment(assets: FollowupAssets) -> dict[str, str]:
    env = os.environ.copy()
    for key in ("FOLLOWUP_JOB_ID", "TRAIN_SUPERVISOR_DIR", "EVAL_SMOKE", "SFT_RL_SMOKE", "EVAL_LIMIT", "SFT_RL_LIMIT"):
        env.pop(key, None)
    env.update({
        "DUAL_ROOT": str(assets.dual), "RUN_ROOT": str(assets.run_root),
        "HW_EVAL_ROOT": str(assets.hw),
        "EVAL_OUT": str(assets.eval_root), "HW_EVAL_ENV": str(assets.eval_env),
        "CONTROL_PYTHON": str(assets.eval_env / "bin/python"),
        "TRAIN_PYTHON": str(assets.train_python),
        "EVAL_CUDA_TOOLCHAIN": str(assets.cuda),
        "DTOPD_DATASET_ROOT": str(assets.dataset),
        "EVAL_HF_CACHE": str(assets.hf_cache), "HF_HOME": str(assets.hf_cache),
        "SFT_RL_JUDGE_HF": str(assets.judge),
        "TRAIN_SUPERVISOR_DIR": str(assets.supervisor),
        "FOLLOWUP_POLL_SECONDS": "0.01", "FOLLOWUP_STARTUP_SECONDS": "0.05",
    })
    return env


def test_one_bash_shell_execute_is_detached_and_preserves_failure(assets: FollowupAssets) -> None:
    assets.supervisor.joinpath("status.json").unlink()
    env = shell_environment(assets)
    env["FOLLOWUP_JOB_ID"] = "shell-detached"
    result = subprocess.run(
        ["bash", str(SCRIPT), "T1", "--execute"], cwd=ROOT, env=env,
        text=True, capture_output=True, check=False, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    launch = json.loads(result.stdout)
    assert launch["status"] == "running" and launch["lock_fd_inherited"] is True
    try:
        assets.write_training_supervisor(returncode=23)
        status = wait_for_status(Path(launch["job_dir"]))
    finally:
        if not Path(launch["status_path"]).exists():
            assets.write_training_supervisor(returncode=23)
            wait_for_status(Path(launch["job_dir"]))
    assert status["returncode"] == 1 and "return code 23" in status["error"]
    assert assets.traces() == []


def test_one_bash_shell_plan_help_and_syntax(assets: FollowupAssets) -> None:
    assert subprocess.run(["bash", "-n", str(SCRIPT)], check=False).returncode == 0
    help_result = subprocess.run(["bash", str(SCRIPT), "--help"], text=True, capture_output=True, check=False)
    assert help_result.returncode == 0 and "T1 --role best --execute" in help_result.stdout
    result = subprocess.run(
        ["bash", str(SCRIPT), "T1"], cwd=ROOT, env=shell_environment(assets),
        text=True, capture_output=True, check=False, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    plan = json.loads(result.stdout)
    assert plan["executed"] is False and plan["role"] == "final"
    assert plan["training_supervisor"] == str(assets.supervisor)
    assert plan["resume_smoke"] is False
    assert not Path(plan["job_dir"]).exists()

    resume_result = subprocess.run(
        ["bash", str(SCRIPT), "T1", "--resume-smoke"], cwd=ROOT, env=shell_environment(assets),
        text=True, capture_output=True, check=False, timeout=30,
    )
    assert resume_result.returncode == 0, resume_result.stdout + resume_result.stderr
    assert json.loads(resume_result.stdout)["resume_smoke"] is True


def make_active_followup(assets: FollowupAssets) -> tuple[dict, str]:
    (assets.hw / "src").symlink_to(ROOT / "src", target_is_directory=True)
    source = assets.job(job_id="active-sidecar-source", think_mode="auto")
    source_dir = Path(source["job_dir"])
    checkpoint = str(
        assets.run_root / "T1/grpo_full/global_step_400/actor/huggingface"
    )
    write_json(source_dir / "job.json", source)
    write_json(source_dir / "progress.json", {
        "kind": JOB_KIND, "phase": "RUNNING_FULL", "checkpoint": checkpoint,
    })
    write_json(source_dir / "training_validation.json", {
        "status": "TRAINING_COMPLETION_VALIDATED", "selected_role": "final",
        "selected_checkpoint": checkpoint,
    })
    write_json(source_dir / "smoke_validation.json", {
        "status": "PASS", "phase": "smoke", "checkpoint": checkpoint,
    })
    runner = assets.hw / "scripts/eval/run_target_benchmarks.sh"
    runner.write_text(
        f"#!/bin/sh\nexec \"{sys.executable}\" \"{assets.hw / 'fake_runner.py'}\"\n",
        encoding="utf-8",
    )
    runner.chmod(0o755)
    return source, checkpoint


def sidecar_job(assets: FollowupAssets, *, job_id: str = "judged-sidecar") -> dict:
    return build_sidecar_job(SimpleNamespace(
        task="T1", hw_root=assets.hw, eval_root=assets.eval_root, eval_env=assets.eval_env,
        followup_job_dir=str(assets.eval_root / "followup_jobs/active-sidecar-source"),
        job_id=job_id,
        environment={
            "EVAL_GPU": "3", "EVAL_JUDGE_GPU": "4",
            "EVAL_PORT": "8003", "EVAL_JUDGE_PORT": "8004",
        },
    ))


def test_detached_judged_sidecar_is_audited_and_adopted_without_regeneration(
    assets: FollowupAssets, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, checkpoint = make_active_followup(assets)
    monkeypatch.setenv("SIDECAR_STARTUP_SECONDS", "0.05")
    monkeypatch.setenv("HW_EVAL_SIDECAR_WAIT_SECONDS", "5")
    monkeypatch.setenv("JUDGE_API_URL", "http://127.0.0.1:8004/v1")
    monkeypatch.setenv("JUDGE_API_KEY", "EMPTY")
    monkeypatch.setenv("JUDGE_MODEL", "Qwen3-VL-32B-Instruct")
    job = sidecar_job(assets)
    env = shell_environment(assets)
    env.update({
        "EVAL_GPU": "3", "EVAL_JUDGE_GPU": "4",
        "EVAL_PORT": "8003", "EVAL_JUDGE_PORT": "8004",
    })
    plan_result = subprocess.run(
        ["bash", str(SIDECAR_SCRIPT), "T1", "--job-id", "plan-only"],
        cwd=ROOT, env=env, text=True, capture_output=True, check=False, timeout=30,
    )
    assert plan_result.returncode == 0, plan_result.stdout + plan_result.stderr
    plan = json.loads(plan_result.stdout)
    assert plan["executed"] is False and plan["excluded_benchmarks"] == ["vqav2"]
    assert not Path(plan["job_dir"]).exists()
    launch_result = subprocess.run(
        ["bash", str(SIDECAR_SCRIPT), "T1", "--execute", "--job-id", "judged-sidecar"],
        cwd=ROOT, env=env, text=True, capture_output=True, check=False, timeout=30,
    )
    assert launch_result.returncode == 0, launch_result.stdout + launch_result.stderr
    launch = json.loads(launch_result.stdout)
    assert launch["executed"] is True and launch["resources"]["EVAL_GPU"] == "3"
    status_path = Path(launch["status_path"])
    deadline = time.monotonic() + 10
    while not status_path.is_file() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert status_path.is_file(), Path(launch["log"]).read_text()
    status = json.loads(status_path.read_text())
    assert status["returncode"] == 0, status
    handoff = Path(job["run_dir"]) / "sidecar_handoff.json"
    assert handoff.is_file()
    trace = assets.traces()
    assert len(trace) == 1
    assert trace[0]["env"]["EVAL_GPU"] == "3"
    assert trace[0]["env"]["EVAL_JUDGE_GPU"] == "4"
    assert trace[0]["env"]["SFT_RL_BENCHMARKS"] == ""
    assert trace[0]["env"]["SFT_RL_JUDGE_BENCHMARKS"] == "mmbench,mathverse"
    assert trace[0]["env"]["SFT_RL_LIMIT"] is None
    assert trace[0]["env"]["HW_EVAL_JUDGED_SIDECAR_WORKER"] == "1"
    judged_audit = audit_b6_outputs(source, "full", checkpoint, only_group="judged")
    assert set(judged_audit["metrics"]) == {"mmbench", "mathverse"}

    worker_args = SimpleNamespace(
        resume_from=None, run_name=f"{source['eval']['run_name']}_judged",
    )
    monkeypatch.setenv("HW_EVAL_JUDGED_SIDECAR_WORKER", "1")
    _adopt_completed_judged_sidecar(
        worker_args, output_root=assets.eval_root, checkpoint=checkpoint,
    )
    assert worker_args.resume_from is None
    monkeypatch.delenv("HW_EVAL_JUDGED_SIDECAR_WORKER")

    args = SimpleNamespace(
        config=str(assets.hw / "configs/eval/project_vision_opd.yaml"),
        profile="target_benchmarks", benchmarks=["mmbench,mathverse"],
        checkpoint=checkpoint, think_mode="auto", api_base="http://127.0.0.1:8004/v1",
        output_root=str(assets.eval_root), run_name=f"{source['eval']['run_name']}_judged",
        python=sys.executable, inference_backend="openai", judge_policy="score",
        limit=None, execute=True, keep_going=False, resume_from=None,
    )
    assert run_suite(args) == 0
    assert args.resume_from == job["run_dir"]
    assert len(assets.traces()) == 1
    assert set(audit_b6_outputs(source, "full", checkpoint)["metrics"]) == {
        "gqa", "mmmu_pro", "remi", "scienceqa", "mindcube", "mmbench", "mathverse",
    }


def test_sidecar_requires_active_bound_source_and_disjoint_resources(assets: FollowupAssets) -> None:
    with pytest.raises(ValueError, match="JSON file is missing"):
        sidecar_job(assets)
    make_active_followup(assets)
    args = SimpleNamespace(
        task="T1", hw_root=assets.hw, eval_root=assets.eval_root, eval_env=assets.eval_env,
        followup_job_dir=str(assets.eval_root / "followup_jobs/active-sidecar-source"),
        job_id="overlap", environment={
            "EVAL_GPU": "0", "EVAL_JUDGE_GPU": "4",
            "EVAL_PORT": "8003", "EVAL_JUDGE_PORT": "8004",
        },
    )
    with pytest.raises(ValueError, match="disjoint"):
        build_sidecar_job(args)

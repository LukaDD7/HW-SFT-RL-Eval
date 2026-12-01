import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from lmms_eval import utils as lmms_utils

import dual_track_opd.eval.midterm_b15_extension as extension
from dual_track_opd.eval.midterm_b15_extension import (
    BLINK_TASKS,
    EXTENSION_BENCHMARKS,
    JOB_KIND,
    LMMS_TASKS,
    _audit_group_aggregation,
    audit_worker_outputs,
    build_job,
    launch_job,
    run_worker,
)
from dual_track_opd.eval.benchmark_suite import load_suite
from test_midterm_b6_followup import (
    FollowupAssets,
    assets,
    make_active_followup,
    shell_environment,
    write_json,
)
from test_midterm_b6_protocol import _task_semantics, read_trace, trace_runtime


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/hpc/run_midterm_b15_extension.sh"

FAKE_RUNNER = r'''
import json
import os
from pathlib import Path
from statistics import fmean
import sys
import time

phase = "smoke" if os.environ.get("EVAL_SMOKE") == "1" else "full"
run_name = os.environ["EVAL_RUN_NAME"]
worker = "all" if os.environ.get("EVAL_GPU_IDS") else "mmsi_blink" if "mmsi_blink" in run_name else "math_judged"
record = {
    "args": sys.argv[1:], "phase": phase, "worker": worker,
    "env": {key: os.environ.get(key) for key in (
        "EVAL_CKPT", "EVAL_RUN_NAME", "DTOPD_EVAL_ROOT", "EVAL_SMOKE", "SFT_RL_SMOKE",
        "EVAL_LIMIT", "SFT_RL_LIMIT", "EVAL_GPU", "EVAL_PORT", "EVAL_JUDGE_GPU",
        "EVAL_JUDGE_PORT", "SFT_RL_BENCHMARKS", "SFT_RL_JUDGE_BENCHMARKS",
        "SFT_RL_EVAL_CONFIG", "HF_HUB_OFFLINE", "HW_EVAL_JUDGED_SIDECAR_WORKER",
        "EVAL_GPU_IDS", "EVAL_THINK_MODE",
    )},
}
with Path(os.environ["FAKE_RUNNER_TRACE"]).open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(record) + "\n")
assert record["args"] == ["--protocol", "project15-extension", "--think-mode", os.environ["EVAL_THINK_MODE"]]
assert os.environ["EVAL_THINK_MODE"] == os.environ["SFT_RL_THINK_MODE"]
assert "vqa" not in (os.environ.get("SFT_RL_BENCHMARKS", "") + os.environ.get("SFT_RL_JUDGE_BENCHMARKS", ""))
if phase == "full":
    assert os.environ.get("EVAL_SMOKE") is None and os.environ.get("SFT_RL_SMOKE") is None
    assert os.environ.get("EVAL_LIMIT") is None and os.environ.get("SFT_RL_LIMIT") is None
if phase == "smoke" and os.environ.get("FAKE_REQUIRE_BARRIER") == "1":
    barrier = Path(os.environ["FAKE_BARRIER"])
    barrier.mkdir(parents=True, exist_ok=True)
    (barrier / worker).write_text("started", encoding="utf-8")
    deadline = time.monotonic() + 5
    while len(list(barrier.iterdir())) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(list(barrier.iterdir())) == 2, "extension workers did not overlap"
if os.environ.get("FAKE_FAIL_WORKER") == worker and phase == "smoke":
    raise SystemExit(17)

blink = [
    "art_style", "counting", "forensic_detection", "functional_correspondence",
    "iq_test", "jigsaw", "multi_view_reasoning", "object_localization",
    "relative_depth", "relative_reflectance", "semantic_correspondence",
    "spatial_relation", "visual_correspondence", "visual_similarity",
]
blink = [f"blink_{name}_offline" for name in blink]
mathvista = [
    "mathvista_testmini_cot_offline", "mathvista_testmini_solution_offline",
    "mathvista_testmini_format_offline",
]
specs = {
    "mmsi_bench": (("mmsi_bench_offline",), "average", 2048, "lmms", "MMSI-Bench"),
    "blink": (tuple(blink), "blink_acc", 2048, "lmms", "BLINK"),
    "mathvista": (tuple(mathvista), "llm_as_judge_eval", 4096, "lmms", "MathVista"),
    "mmvet": (("mmvet_offline",), "gpt_eval_score", 2048, "lmms", "MMVet"),
    "mv_math": ((), None, 4096, "replay", "MV-MATH"),
}
groups = tuple(tuple(selection.split(",")) for selection in (
    os.environ["SFT_RL_BENCHMARKS"], os.environ["SFT_RL_JUDGE_BENCHMARKS"],
) if selection)
full_counts = {
    "mmsi_bench": [1000],
    "blink": [117, 120, 132, 130, 150, 150, 133, 122, 124, 134, 139, 143, 172, 135],
    "mathvista": [1000, 1000, 1000],
    "mmvet": [218],
}
base = run_name + ("_smoke" if phase == "smoke" else "")
root = Path(os.environ["DTOPD_EVAL_ROOT"])
for group_index, benchmark_ids in enumerate(groups):
    run_dir = root / (base + ("_nojudge" if group_index == 0 else "_judged"))
    run_dir.mkdir(parents=True, exist_ok=True)
    records = []
    budgets = {}
    for benchmark_id in benchmark_ids:
        tasks, metric, budget, runner, contract = specs[benchmark_id]
        budgets[benchmark_id] = budget
        commands = []
        for repeat in range(4):
            if runner == "lmms":
                command = [
                    "python", "-m", "lmms_eval", "--tasks",
                    "blink_offline" if benchmark_id == "blink" else
                    "mathvista_testmini_offline" if benchmark_id == "mathvista" else tasks[0],
                    "--seed", str(42 + repeat),
                    "--gen_kwargs", f"temperature=1.0,max_new_tokens={budget}",
                ]
            else:
                command = [
                    "python", "-m", "replay", "--dataset", contract, "--seed", str(42 + repeat),
                    "--temperature", "1.0", "--max-tokens", str(budget),
                ]
            if phase == "smoke":
                command += ["--limit", "8.0"]
            commands.append(command)
            if runner == "lmms":
                result_dir = run_dir / "lmms" / benchmark_id / f"repeat_{repeat}"
                result_dir.mkdir(parents=True, exist_ok=True)
                results = {}
                counts = {}
                for task_index, task in enumerate(tasks):
                    count = 8 if phase == "smoke" else full_counts[benchmark_id][task_index]
                    results[task] = {metric + ",none": 0.25 + task_index / 100}
                    counts[task] = {"original": count, "effective": count}
                result = {
                    "results": results, "n-samples": counts,
                    "config": {
                        "limit": 8 if phase == "smoke" else None, "random_seed": 42 + repeat,
                        "gen_kwargs": f"temperature=1.0,max_new_tokens={budget}",
                    },
                }
                if benchmark_id in {"blink", "mathvista"}:
                    parent = "blink_offline" if benchmark_id == "blink" else "mathvista_testmini_offline"
                    results[parent] = {}
                    result["group_subtasks"] = {parent: list(tasks)}
                if benchmark_id == "blink":
                    result["groups"] = {"blink_offline": {
                        "blink_acc,none": fmean(results[task]["blink_acc,none"] for task in tasks)
                    }}
                (result_dir / "results.json").write_text(json.dumps(result), encoding="utf-8")
        records.append({
            "benchmark_id": benchmark_id, "status": "completed", "repeat_count": 4,
            "max_new_tokens": budget, "command": commands,
            **{f"returncode_repeat_{index}": 0 for index in range(4)},
        })
        if benchmark_id == "mv_math":
            replay_dir = run_dir / "replay"
            replay_dir.mkdir(exist_ok=True)
            values = []
            strict_paths = []
            rows = 8 if phase == "smoke" else int(os.environ.get("FAKE_MV_ROWS", "2009"))
            for repeat in range(4):
                replay = replay_dir / f"mv_math.repeat_{repeat}.jsonl"
                replay.write_text('{"prediction":"1"}\n' * rows, encoding="utf-8")
                strict_path = replay_dir / f"mv_math.repeat_{repeat}.strict.json"
                strict_path.write_text(json.dumps({
                    "protocol": "strict_completed_answer_official_judge",
                    "judge_model": "Qwen3-VL-32B-Instruct", "replay_jsonl": str(replay),
                    "rows": rows, "completion_gated_rows": 1,
                    "judge_unparsed_or_unextracted": 2, "strict_weighted_accuracy": 0.25,
                }), encoding="utf-8")
                values.append(0.25)
                strict_paths.append(str(strict_path))
            (run_dir / "mv_math_avg4.json").write_text(json.dumps({
                "metric": "strict_weighted_accuracy", "aggregation": "mean", "repeat_count": 4,
                "values": values, "mean": fmean(values), "result_jsons": strict_paths,
            }), encoding="utf-8")
    (run_dir / "run_manifest.json").write_text(json.dumps({
        "run_name": run_dir.name, "checkpoint_path": os.environ["EVAL_CKPT"],
        "requested_benchmarks": list(benchmark_ids), "thinking_protocol": {"mode": os.environ["EVAL_THINK_MODE"]},
        "generation_budgets": budgets, "repeat_count": 4, "sampling_temperature": 1.0,
        "protocol": "avg@4", "judge_policy": "defer" if group_index == 0 else "score",
        "returncode": 0, "runs": records,
    }), encoding="utf-8")
'''


@pytest.fixture
def extension_assets(assets: FollowupAssets, monkeypatch: pytest.MonkeyPatch) -> tuple[FollowupAssets, dict, str]:
    source, checkpoint = make_active_followup(assets)
    target = assets.hw / "configs/eval/project15_extension.yaml"
    target.write_text((ROOT / target.relative_to(assets.hw)).read_text(encoding="utf-8"), encoding="utf-8")
    fake = assets.hw / "fake_extension_runner.py"
    fake.write_text(FAKE_RUNNER, encoding="utf-8")
    canonical = assets.hw / "scripts/eval/run_pinned_eval.sh"
    canonical.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake}" "$@"\n', encoding="utf-8")
    canonical.chmod(0o755)
    sidecar_dir = assets.eval_root / "judged_sidecar_jobs/active-judged"
    write_json(sidecar_dir / "job.json", {
        "kind": "midterm_b6_judged_sidecar", "source_job_path": source["job_dir"] + "/job.json",
        "resources": {"EVAL_GPU": "3", "EVAL_PORT": "8003", "EVAL_JUDGE_GPU": "4", "EVAL_JUDGE_PORT": "8004"},
    })
    write_json(sidecar_dir / "progress.json", {
        "kind": "midterm_b6_judged_sidecar", "phase": "RUNNING_JUDGED",
    })
    monkeypatch.setenv("FAKE_BARRIER", str(assets.root / "worker-barrier"))
    monkeypatch.setenv("B15_STARTUP_SECONDS", "0.05")
    return assets, source, checkpoint


def extension_job(
    assets: FollowupAssets, source: dict, job_id: str = "extension-test",
    resume_smoke: bool = False, resume_job_dir: str | None = None, **resources: str,
) -> dict:
    from types import SimpleNamespace

    return build_job(SimpleNamespace(
        task="T1", hw_root=assets.hw, eval_root=assets.eval_root, eval_env=assets.eval_env,
        followup_job_dir=str(Path(source["job_dir"])), job_id=job_id,
        environment=resources, resume_smoke=resume_smoke, resume_job_dir=resume_job_dir,
    ))


def test_blink_offline_preserves_14_upstream_children_and_equal_weight_group() -> None:
    offline_root = ROOT / "eval_tasks/opd_v1_offline/blink"
    upstream_root = Path(lmms_utils.__file__).resolve().parent / "tasks/blink"
    group = lmms_utils.load_yaml_config(offline_root / "blink_offline.yaml")
    assert group["group"] == "blink_offline"
    assert group["task"] == list(BLINK_TASKS)
    assert group["aggregate_metric_list"] == [{
        "metric": "blink_acc", "aggregation": "mean", "weight_by_size": False,
    }]
    assert len(group["task"]) == 14
    for task in BLINK_TASKS:
        upstream_name = task.removesuffix("_offline")
        upstream = lmms_utils.load_yaml_config(upstream_root / f"{upstream_name}.yaml")
        offline = lmms_utils.load_yaml_config(offline_root / f"{task}.yaml")
        assert offline["dataset_kwargs"]["data_files"]["test"].startswith("assets/datasets/BLINK/")
        for config in (upstream, offline):
            for key in ("task", "tag", "dataset_path", "dataset_name", "dataset_kwargs", "test_split"):
                config.pop(key, None)
        assert _task_semantics(offline) == _task_semantics(upstream)


def test_extension_suite_is_separate_and_excludes_unselected_tasks() -> None:
    suite = load_suite(ROOT / "configs/eval/project15_extension.yaml")
    assert suite.profiles["extension"] == list(EXTENSION_BENCHMARKS)
    assert not {"vqav2", "dynamath", "viewspatial"} & set(suite.benchmarks)
    assert suite.benchmarks["blink"].task == "blink_offline"
    assert suite.benchmarks["mathvista"].task == "mathvista_testmini_offline"
    assert suite.benchmarks["mmsi_bench"].task == "mmsi_bench_offline"
    assert suite.benchmarks["mmvet"].task == "mmvet_offline"
    assert suite.benchmarks["mv_math"].metric_tier == "internal_diagnostic"
    assert {key: spec.max_new_tokens for key, spec in suite.benchmarks.items()} == {
        "mmsi_bench": 2048, "blink": 2048, "mathvista": 4096, "mmvet": 2048, "mv_math": 4096,
    }
    original = load_suite(ROOT / "configs/eval/project_vision_opd.yaml")
    assert len(original.profiles["all"]) == 15


@pytest.mark.parametrize(
    ("benchmark_id", "parent", "metric"),
    (
        ("blink", "blink_offline", "blink_acc"),
        ("mathvista", "mathvista_testmini_offline", "llm_as_judge_eval"),
    ),
)
def test_group_results_require_exact_parent_and_ordered_children(
    benchmark_id: str, parent: str, metric: str,
) -> None:
    children = LMMS_TASKS[benchmark_id]
    results = {task: {metric + ",none": 0.5} for task in children}
    results[parent] = {}
    original = {
        "results": results,
        "group_subtasks": {parent: list(children)},
    }
    if benchmark_id == "blink":
        original["groups"] = {parent: {"blink_acc,none": 0.5}}
    assert _audit_group_aggregation(original, benchmark_id, Path("results.json")) == [0.5] * len(children)

    missing_parent = json.loads(json.dumps(original))
    del missing_parent["results"][parent]
    with pytest.raises(ValueError, match="declared parent and child tasks"):
        _audit_group_aggregation(missing_parent, benchmark_id, Path("results.json"))

    extra_result = json.loads(json.dumps(original))
    extra_result["results"]["unexpected"] = {}
    with pytest.raises(ValueError, match="declared parent and child tasks"):
        _audit_group_aggregation(extra_result, benchmark_id, Path("results.json"))

    wrong_children = json.loads(json.dumps(original))
    wrong_children["group_subtasks"][parent] = list(reversed(children))
    with pytest.raises(ValueError, match="declared ordered children"):
        _audit_group_aggregation(wrong_children, benchmark_id, Path("results.json"))


def test_canonical_extension_defaults_and_worker_overrides(tmp_path: Path) -> None:
    env, trace = trace_runtime(tmp_path)
    script = ROOT / "scripts/eval/run_pinned_eval.sh"
    subprocess.run(["/bin/bash", str(script), "--protocol", "project15-extension"], env=env, check=True)
    env["SFT_RL_BENCHMARKS"] = "mmsi_bench,blink"
    env["SFT_RL_JUDGE_BENCHMARKS"] = ""
    subprocess.run(["/bin/bash", str(script), "--protocol", "project15-extension"], env=env, check=True)
    env["SFT_RL_BENCHMARKS"] = "mv_math"
    env["SFT_RL_JUDGE_BENCHMARKS"] = "mathvista,mmvet"
    subprocess.run(["/bin/bash", str(script), "--protocol", "project15-extension"], env=env, check=True)
    calls = [record for record in read_trace(trace) if record["role"] == "bash"]
    assert [(call["env"]["SFT_RL_BENCHMARKS"], call["env"]["SFT_RL_JUDGE_BENCHMARKS"]) for call in calls] == [
        ("mv_math,mmsi_bench,blink", "mathvista,mmvet"),
        ("mmsi_bench,blink", ""),
        ("mv_math", "mathvista,mmvet"),
    ]
    assert all("vqa" not in call["env"]["SFT_RL_BENCHMARKS"] for call in calls)
    assert calls[0]["env"]["EVAL_RUN_NAME"] == "project15_extension_avg4_think"
    assert all(call["env"]["EVAL_THINK_MODE"] == "think" for call in calls)


def wait_for_terminal(job_dir: Path) -> dict:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        path = job_dir / "status.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        time.sleep(0.05)
    raise AssertionError(f"Extension supervisor did not exit: {job_dir}")


def test_real_bash_launches_two_parallel_audited_workers(
    extension_assets: tuple[FollowupAssets, dict, str],
) -> None:
    assets, source, checkpoint = extension_assets
    env = shell_environment(assets)
    env["FAKE_REQUIRE_BARRIER"] = "1"
    plan_result = subprocess.run(
        ["bash", str(SCRIPT), "T1", "--job-id", "plan-only"], cwd=ROOT, env=env,
        text=True, capture_output=True, check=False, timeout=30,
    )
    assert plan_result.returncode == 0, plan_result.stdout + plan_result.stderr
    plan = json.loads(plan_result.stdout)
    assert plan["executed"] is False and plan["excluded_benchmarks"] == ["vqav2"]
    assert plan["benchmarks"] == list(EXTENSION_BENCHMARKS)
    assert plan["result_boundary"] == "independent_project15_extension_not_b6"
    assert not Path(plan["job_dir"]).exists()
    source_before = (Path(source["job_dir"]) / "job.json").read_bytes()
    launch_result = subprocess.run(
        ["bash", str(SCRIPT), "T1", "--execute", "--job-id", "extension-test"],
        cwd=ROOT, env=env, text=True, capture_output=True, check=False, timeout=30,
    )
    assert launch_result.returncode == 0, launch_result.stdout + launch_result.stderr
    launch = json.loads(launch_result.stdout)
    assert launch["executed"] is True and launch["workers"]["mmsi_blink"]["resources"] == {
        "EVAL_GPU": "5", "EVAL_PORT": "8005",
    }
    status = wait_for_terminal(Path(launch["job_dir"]))
    assert status["returncode"] == 0, status
    assert set(status["result"]["metrics"]) == set(EXTENSION_BENCHMARKS)
    traces = assets.traces()
    assert len(traces) == 4
    assert [trace["phase"] for trace in traces[:2]] == ["smoke", "smoke"]
    assert {trace["worker"] for trace in traces[:2]} == {"mmsi_blink", "math_judged"}
    assert [trace["phase"] for trace in traces[2:]] == ["full", "full"]
    a = next(trace for trace in traces if trace["worker"] == "mmsi_blink")
    assert a["env"]["EVAL_GPU"] == "5" and a["env"]["EVAL_PORT"] == "8005"
    assert a["env"]["SFT_RL_BENCHMARKS"] == "mmsi_bench,blink"
    assert a["env"]["SFT_RL_JUDGE_BENCHMARKS"] == ""
    b = next(trace for trace in traces if trace["worker"] == "math_judged" and trace["phase"] == "full")
    assert (b["env"]["EVAL_GPU"], b["env"]["EVAL_JUDGE_GPU"]) == ("6", "7")
    assert (b["env"]["EVAL_PORT"], b["env"]["EVAL_JUDGE_PORT"]) == ("8006", "8007")
    assert b["env"]["SFT_RL_BENCHMARKS"] == "mv_math"
    assert b["env"]["SFT_RL_JUDGE_BENCHMARKS"] == "mathvista,mmvet"
    job = json.loads((Path(launch["job_dir"]) / "job.json").read_text(encoding="utf-8"))
    mv = audit_worker_outputs(job, "math_judged", "full", checkpoint)
    mv_group = next(group for group in mv["groups"] if group["name"] == "nojudge")
    assert mv_group["benchmarks"]["mv_math"]["row_counts"] == [2009] * 4
    assert mv_group["benchmarks"]["mv_math"]["repeats"][0]["completion_gated_rows"] == 1
    assert (Path(source["job_dir"]) / "job.json").read_bytes() == source_before
    with pytest.raises(FileExistsError, match="Refusing to overwrite extension job"):
        launch_job(job)


def test_eight_gpu_extension_reuses_completed_b6_allocation(extension_assets) -> None:
    assets, source, checkpoint = extension_assets
    devices = "0,1,2,3,4,5,6,7"
    with pytest.raises(ValueError, match="unused devices"):
        extension_job(assets, source, EVAL_GPU_IDS=devices)
    source_dir = Path(source["job_dir"])
    write_json(source_dir / "progress.json", {"kind": source["kind"], "phase": "COMPLETED"})
    write_json(source_dir / "status.json", {
        "kind": "midterm_b6_eval_followup_status", "status": "exited", "returncode": 0,
    })
    write_json(source_dir / "full_validation.json", {
        "kind": "midterm_b6_result_audit", "phase": "full", "status": "PASS",
    })
    write_json(assets.eval_root / "judged_sidecar_jobs/active-judged/status.json", {"returncode": 0})
    job = extension_job(assets, source, EVAL_GPU_IDS=devices)
    assert job["checkpoint"] == checkpoint and job["think_mode"] == "think"
    assert set(job["workers"]) == {"all"}
    assert job["workers"]["all"]["resources"]["EVAL_GPU_IDS"] == devices
    launch = launch_job(job)
    status = wait_for_terminal(Path(launch["job_dir"]))
    assert status["returncode"] == 0, status
    assert set(status["result"]["metrics"]) == set(EXTENSION_BENCHMARKS)
    assert [(row["phase"], row["env"]["EVAL_GPU_IDS"]) for row in assets.traces()] == [
        ("smoke", devices), ("full", devices),
    ]


def make_failed_smoke_job(
    assets: FollowupAssets, source: dict, monkeypatch: pytest.MonkeyPatch, job_id: str,
) -> dict:
    job = extension_job(assets, source, job_id)
    write_json(Path(job["job_dir"]) / "job.json", job)
    original_audit = extension.audit_worker_outputs

    def fail_smoke_audit(job: dict, worker_name: str, phase: str, checkpoint: str) -> dict:
        if phase == "smoke":
            raise ValueError("injected post-smoke audit failure")
        return original_audit(job, worker_name, phase, checkpoint)

    with monkeypatch.context() as failing:
        failing.setattr(extension, "audit_worker_outputs", fail_smoke_audit)
        assert extension.supervise_job(Path(job["job_dir"])) == 1
    return job


def test_real_bash_resume_reuses_only_audited_smoke(
    extension_assets: tuple[FollowupAssets, dict, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    assets, source, checkpoint = extension_assets
    original = make_failed_smoke_job(assets, source, monkeypatch, "original-audit-failure")
    original_dir = Path(original["job_dir"])
    assert [trace["phase"] for trace in assets.traces()] == ["smoke", "smoke"]
    assert json.loads((original_dir / "status.json").read_text(encoding="utf-8"))["returncode"] == 1

    candidate = extension_job(
        assets, source, "hash-check", resume_smoke=True, resume_job_dir=str(original_dir),
    )
    smoke_log = Path(candidate["resume_smoke"]["workers"]["mmsi_blink"]["log"]["path"])
    original_log = smoke_log.read_bytes()
    try:
        with smoke_log.open("ab") as stream:
            stream.write(b"changed-after-binding\n")
        with pytest.raises(ValueError, match="evidence or hashes changed"):
            launch_job(candidate)
        assert not Path(candidate["job_dir"]).exists()
    finally:
        smoke_log.write_bytes(original_log)

    evidence_paths = [original_dir / "job.json", original_dir / "status.json"]
    for name in ("mmsi_blink", "math_judged"):
        evidence_paths.extend(
            original_dir / "workers" / name / filename
            for filename in ("smoke_process.json", "smoke.log", "smoke_validation.json")
        )
    evidence_before = {path: path.read_bytes() for path in evidence_paths}

    env = shell_environment(assets)
    env["EVAL_THINK_MODE"] = original["think_mode"]
    plan_result = subprocess.run(
        ["bash", str(SCRIPT), "T1", "--resume-smoke", "--job-id", "resume-plan"],
        cwd=ROOT, env=env, text=True, capture_output=True, check=False, timeout=30,
    )
    assert plan_result.returncode == 0, plan_result.stdout + plan_result.stderr
    plan = json.loads(plan_result.stdout)
    assert plan["executed"] is False and plan["resume_smoke"] is True
    assert plan["resume_source_job"] == str(original_dir)
    assert not Path(plan["job_dir"]).exists()

    launch_result = subprocess.run(
        ["bash", str(SCRIPT), "T1", "--resume-smoke", "--execute", "--job-id", "resumed-test"],
        cwd=ROOT, env=env, text=True, capture_output=True, check=False, timeout=30,
    )
    assert launch_result.returncode == 0, launch_result.stdout + launch_result.stderr
    launch = json.loads(launch_result.stdout)
    assert launch["executed"] is True and launch["resume_smoke"] is True
    resumed_dir = Path(launch["job_dir"])
    status = wait_for_terminal(resumed_dir)
    assert status["returncode"] == 0, status
    assert set(status["result"]["metrics"]) == set(EXTENSION_BENCHMARKS)
    traces = assets.traces()
    assert len(traces) == 4
    assert [trace["phase"] for trace in traces] == ["smoke", "smoke", "full", "full"]
    resumed_job = json.loads((resumed_dir / "job.json").read_text(encoding="utf-8"))
    assert resumed_job["checkpoint"] == checkpoint
    assert resumed_job["resume_smoke"]["job_dir"] == str(original_dir)
    for name in ("mmsi_blink", "math_judged"):
        worker_dir = resumed_dir / "workers" / name
        assert not (worker_dir / "smoke_process.json").exists()
        validation = json.loads((worker_dir / "smoke_validation.json").read_text(encoding="utf-8"))
        assert validation["status"] == "PASS" and validation["reused"] is True
        assert validation["process"] == str(original_dir / "workers" / name / "smoke_process.json")
        assert validation["log"]["path"] == str(original_dir / "workers" / name / "smoke.log")
        assert validation["process_record"] == resumed_job["resume_smoke"]["workers"][name]["process"]
        full_validation = json.loads((worker_dir / "full_validation.json").read_text(encoding="utf-8"))
        assert full_validation["status"] == "PASS" and full_validation["phase"] == "full"
    assert all(path.read_bytes() == before for path, before in evidence_before.items())

    blocked = subprocess.run(
        ["bash", str(SCRIPT), "T1", "--resume-smoke", "--job-id", "must-not-overwrite-full"],
        cwd=ROOT, env=env, text=True, capture_output=True, check=False, timeout=30,
    )
    assert blocked.returncode == 2
    assert "Refusing to resume after full evaluation started" in blocked.stderr
    assert not (assets.eval_root / "b15_extension_jobs/must-not-overwrite-full").exists()


def test_resume_requires_one_unique_failed_original_job(
    extension_assets: tuple[FollowupAssets, dict, str],
) -> None:
    assets, source, _ = extension_assets
    with pytest.raises(ValueError, match="found 0"):
        extension_job(assets, source, "no-resume-source", resume_smoke=True)
    for job_id in ("failed-one", "failed-two"):
        job = extension_job(assets, source, job_id)
        job_dir = Path(job["job_dir"])
        write_json(job_dir / "job.json", job)
        write_json(job_dir / "status.json", {
            "kind": "midterm_b15_extension_status", "status": "exited",
            "job_dir": str(job_dir), "returncode": 1,
        })
    with pytest.raises(ValueError, match="found 2"):
        extension_job(assets, source, "ambiguous-resume", resume_smoke=True)


def test_smoke_failure_never_starts_that_workers_full(
    extension_assets: tuple[FollowupAssets, dict, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    assets, source, _ = extension_assets
    monkeypatch.setenv("FAKE_FAIL_WORKER", "mmsi_blink")
    job = extension_job(assets, source)
    Path(job["job_dir"]).mkdir(parents=True)
    with pytest.raises(RuntimeError, match=r"failed \(17\)"):
        run_worker(job, "mmsi_blink")
    traces = assets.traces()
    assert len(traces) == 1 and traces[0]["phase"] == "smoke"
    assert not (Path(job["job_dir"]) / "workers/mmsi_blink/full_process.json").exists()


def test_active_b6_and_sidecar_resources_cannot_be_reused(
    extension_assets: tuple[FollowupAssets, dict, str],
) -> None:
    assets, source, _ = extension_assets
    with pytest.raises(ValueError, match="distinct unused devices"):
        extension_job(assets, source, "gpu-main", B15_A_GPU="0")
    with pytest.raises(ValueError, match="distinct unused devices"):
        extension_job(assets, source, "gpu-sidecar", B15_A_GPU="3")
    with pytest.raises(ValueError, match="distinct unused ports"):
        extension_job(assets, source, "port-sidecar", B15_B_PORT="8004")
    occupied = extension_job(assets, source, "occupied-output")
    output = Path(occupied["paths"]["output_root"]) / f"{occupied['workers']['mmsi_blink']['run_name']}_smoke_nojudge"
    output.mkdir(parents=True)
    with pytest.raises(FileExistsError, match="Refusing to overwrite extension output"):
        launch_job(occupied)
    assert not Path(occupied["job_dir"]).exists()


def test_group_child_counts_and_mv_math_aggregate_are_fail_closed(
    extension_assets: tuple[FollowupAssets, dict, str],
) -> None:
    assets, source, checkpoint = extension_assets
    job = extension_job(assets, source)
    Path(job["job_dir"]).mkdir(parents=True)
    run_worker(job, "mmsi_blink")
    audit = audit_worker_outputs(job, "mmsi_blink", "smoke", checkpoint)
    path = Path(audit["groups"][0]["benchmarks"]["blink"]["samples"][0]["result"])
    result = json.loads(path.read_text(encoding="utf-8"))
    result["n-samples"][BLINK_TASKS[0]]["effective"] = 7
    path.write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="eight rows per task"):
        audit_worker_outputs(job, "mmsi_blink", "smoke", checkpoint)

    full_audit = audit_worker_outputs(job, "mmsi_blink", "full", checkpoint)
    for sample in full_audit["groups"][0]["benchmarks"]["mmsi_bench"]["samples"]:
        full_path = Path(sample["result"])
        full_result = json.loads(full_path.read_text(encoding="utf-8"))
        full_result["n-samples"]["mmsi_bench_offline"]["effective"] = 999
        full_path.write_text(json.dumps(full_result), encoding="utf-8")
    with pytest.raises(ValueError, match="requires exactly 1000"):
        audit_worker_outputs(job, "mmsi_blink", "full", checkpoint)

    run_worker(job, "math_judged")
    audit = audit_worker_outputs(job, "math_judged", "full", checkpoint)
    mv_audit = audit["groups"][0]["benchmarks"]["mv_math"]
    replay = Path(mv_audit["repeats"][0]["strict_result"]["path"]).with_name("mv_math.repeat_0.jsonl")
    lines = replay.read_text(encoding="utf-8").splitlines()
    replay.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="2008, expected 2009"):
        audit_worker_outputs(job, "math_judged", "full", checkpoint)
    replay.write_text("\n".join(lines) + "\n", encoding="utf-8")
    aggregate = Path(mv_audit["aggregate"]["path"])
    value = json.loads(aggregate.read_text(encoding="utf-8"))
    value["mean"] = 0.9
    aggregate.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="values/mean"):
        audit_worker_outputs(job, "math_judged", "full", checkpoint)

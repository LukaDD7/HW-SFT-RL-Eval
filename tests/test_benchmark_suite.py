from argparse import Namespace
import fcntl
import json
from pathlib import Path
import subprocess

import pytest

from dual_track_opd.eval.benchmark_suite import (
    _adopt_completed_judged_sidecar,
    build_commands,
    build_command,
    load_suite,
    run_suite,
    select_benchmarks,
    validate_checkpoint_identity,
    validate_resume_benchmarks,
    validate_resume_budgets,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "eval" / "project_vision_opd.yaml"
CONFIG_V2 = ROOT / "configs" / "eval" / "project_vision_opd_v2.yaml"


def test_contract_suite_has_five_benchmarks_per_category() -> None:
    suite = load_suite(CONFIG)
    counts: dict[str, int] = {}
    for spec in suite.benchmarks.values():
        counts[spec.category] = counts.get(spec.category, 0) + 1
    assert counts == {
        "vqa": 5,
        "math_science_reasoning": 5,
        "comprehensive": 5,
    }
    assert suite.raw["suite"]["contract_name_aliases"]["MatchVista"] == "MathVista"


def test_acceptance_core_has_two_items_per_category() -> None:
    suite = load_suite(CONFIG)
    selected = select_benchmarks(suite, "acceptance_core")
    categories = [spec.category for spec in selected]
    assert categories.count("vqa") == 2
    assert categories.count("math_science_reasoning") == 2
    assert categories.count("comprehensive") == 2


def test_target_profile_covers_requested_six_benchmarks() -> None:
    suite = load_suite(CONFIG)
    selected = {spec.benchmark_id for spec in select_benchmarks(suite, "target_benchmarks")}
    assert selected == {"gqa", "mmbench", "remi", "dynamath", "viewspatial", "mmmu_pro"}


def test_project15_complement_excludes_b6_tasks() -> None:
    suite = load_suite(CONFIG)
    selected = {
        spec.benchmark_id
        for spec in select_benchmarks(suite, "project15_complement")
    }
    assert selected == {
        "vqav2",
        "mv_math",
        "mathvista",
        "mmsi_bench",
        "blink",
        "mmvet",
    }


def test_judge_is_deferred_or_predict_only() -> None:
    suite = load_suite(CONFIG)
    spec = suite.benchmarks["mathvista"]
    common = dict(
        suite=suite,
        run_dir=Path("/tmp/run"),
        python="python",
        inference_backend="openai",
        checkpoint="/checkpoint",
        api_base="http://127.0.0.1:8000/v1",
        limit=8,
    )
    assert build_command(spec, judge_policy="defer", **common) is None
    command = build_command(spec, judge_policy="predict", **common)
    assert command is not None
    assert "--predict_only" in command
    assert "mathvista_testmini" in command


def test_replay_requires_openai_endpoint_backend() -> None:
    suite = load_suite(CONFIG)
    spec = suite.benchmarks["mv_math"]
    common = dict(
        suite=suite,
        run_dir=Path("/tmp/run"),
        python="python",
        checkpoint="/checkpoint",
        api_base="http://127.0.0.1:8000/v1",
        limit=8,
        judge_policy="defer",
    )
    assert build_command(spec, inference_backend="vllm", **common) is None
    command = build_command(spec, inference_backend="openai", **common)
    assert command is not None
    assert "dual_track_opd.eval.run_vlm_eval" in command
    assert any(
        value.endswith("qwen3vl8b_MV_MATH_len65536_maxtok1024_raw.jsonl")
        for value in command
    )
    assert "--resume" in command


def test_lmms_command_records_generation_and_raw_outputs() -> None:
    suite = load_suite(CONFIG)
    spec = suite.benchmarks["viewspatial"]
    command = build_command(
        spec,
        suite=suite,
        run_dir=Path("/tmp/run"),
        python="python",
        inference_backend="vllm",
        checkpoint="/checkpoint",
        api_base="http://127.0.0.1:8000/v1",
        limit=4,
        judge_policy="defer",
    )
    assert command is not None
    assert "model=/checkpoint" in command[command.index("--model_args") + 1]
    assert command[command.index("--gen_kwargs") + 1] == "temperature=1.0,max_new_tokens=8192"
    assert command[command.index("--limit") + 1] == "4"
    assert command[command.index("--seed") + 1] == "42"
    output_path = Path(command[command.index("--output_path") + 1])
    cache_path = Path(command[command.index("--use_cache") + 1])
    assert output_path.parts[-2:] == ("viewspatial", "repeat_0")
    assert cache_path.parts[-1] == "repeat_0"
    assert "--log_samples" in command


def test_canonical_generation_budgets() -> None:
    suite = load_suite(CONFIG)
    budgets = {
        benchmark_id: spec.max_new_tokens
        for benchmark_id, spec in suite.benchmarks.items()
    }
    assert budgets["viewspatial"] == 8192
    assert budgets["gqa"] == 8192
    assert budgets["dynamath"] == 16384
    assert budgets["mindcube"] == 1024
    assert budgets["scienceqa"] == 1024
    assert budgets["remi"] == 16384
    assert budgets["blink"] == 2048
    assert budgets["mmbench"] == 8192
    assert budgets["mmmu_pro"] == 16384
    assert budgets["mathverse"] == 4096


def test_avg4_builds_four_independent_repeat_commands() -> None:
    suite = load_suite(CONFIG)
    spec = suite.benchmarks["viewspatial"]
    commands = build_commands(
        spec,
        suite=suite,
        run_dir=Path("/tmp/run"),
        python="python",
        inference_backend="openai",
        checkpoint="/checkpoint",
        api_base="http://127.0.0.1:8000/v1",
        limit=4,
        judge_policy="defer",
    )
    assert len(commands) == 4
    seeds = [int(command[command.index("--seed") + 1]) for command in commands]
    assert seeds == [42, 43, 44, 45]
    outputs = [Path(command[command.index("--output_path") + 1]) for command in commands]
    assert [path.parts[-1] for path in outputs] == [f"repeat_{i}" for i in range(4)]
    assert [path.parts[-2] for path in outputs] == ["viewspatial"] * 4


def test_lmms_command_supports_format_pilot_overrides(monkeypatch) -> None:
    suite = load_suite(CONFIG)
    spec = suite.benchmarks["viewspatial"]
    monkeypatch.setenv("SFT_RL_MAX_NEW_TOKENS_OVERRIDE", "1024")
    monkeypatch.setenv("SFT_RL_SYSTEM_INSTRUCTION", "Answer with only the final choice letter.")
    command = build_command(
        spec,
        suite=suite,
        run_dir=Path("/tmp/run"),
        python="python",
        inference_backend="openai",
        checkpoint="/checkpoint",
        api_base="http://127.0.0.1:8000/v1",
        limit=4,
        judge_policy="defer",
    )
    assert command is not None
    assert command[command.index("--model") + 1] == "async_openai"
    assert command[command.index("--gen_kwargs") + 1] == "temperature=1.0,max_new_tokens=1024"
    model_args = command[command.index("--model_args") + 1]
    assert "system_prompt=Answer with only the final choice letter." in model_args
    assert "is_qwen3_vl=true" in model_args


def test_checkpoint_identity_guard_accepts_matching_ptdpo_path() -> None:
    checkpoint = validate_checkpoint_identity(
        "/models/qwen3vl_ptdpo_r4_step390",
        run_name="project15_ptdpo_r4_step390_offline_core_nojudge",
        served_model_name="Qwen3-VL-8B-PTDPO-R4",
    )
    assert checkpoint.endswith("qwen3vl_ptdpo_r4_step390")


@pytest.mark.parametrize("mode", ["auto", "think", "no-think"])
@pytest.mark.parametrize(
    "benchmark_id",
    ["gqa", "mmmu_pro", "remi", "scienceqa", "mindcube", "mmbench", "mathverse"],
)
def test_b6_prompt_modes_preserve_avg4(monkeypatch, mode, benchmark_id) -> None:
    monkeypatch.setenv("SFT_RL_THINK_MODE", mode)
    suite = load_suite(CONFIG_V2 if benchmark_id in {"gqa", "mmmu_pro"} else CONFIG)
    spec = suite.benchmarks[benchmark_id]
    commands = build_commands(
        spec, suite=suite, run_dir=Path("/tmp/run"), python="python",
        inference_backend="openai", checkpoint="/checkpoint",
        api_base="http://127.0.0.1:8000/v1", limit=4,
        judge_policy="predict" if spec.judge_required else "defer",
    )
    assert len(commands) == 4
    expected_cap = {
        "gqa": 8192,
        "mmmu_pro": 16384,
        "remi": 16384,
        "scienceqa": 1024,
        "mindcube": 1024,
        "mmbench": 8192,
        "mathverse": 4096,
    }[benchmark_id]
    outputs, caches = [], []
    for repeat_index, command in enumerate(commands):
        assert command[command.index("--seed") + 1] == str(42 + repeat_index)
        if spec.runner == "replay_openai":
            assert command[command.index("--temperature") + 1] == "1.0"
            assert command[command.index("--max-tokens") + 1] == str(expected_cap)
            output = command[command.index("--output-jsonl") + 1]
            assert output.endswith(f"remi.repeat_{repeat_index}.jsonl")
        else:
            assert command[2] == "dual_track_opd.eval.lmms_thinking"
            assert command[command.index("--model") + 1] == "openai"
            assert command[command.index("--gen_kwargs") + 1] == (
                f"temperature=1.0,max_new_tokens={expected_cap}"
            )
            output = command[command.index("--output_path") + 1]
            assert output.endswith(f"repeat_{repeat_index}")
            caches.append(command[command.index("--use_cache") + 1])
        outputs.append(output)
    assert len(set(outputs)) == 4
    if caches:
        assert len(set(caches)) == 4


@pytest.mark.parametrize("mode", ["auto", "think", "no-think"])
@pytest.mark.parametrize("benchmark_id", ["mmmu_pro", "remi"])
def test_explicit_budget_override_is_shared_by_modes_and_runners(monkeypatch, mode, benchmark_id):
    monkeypatch.setenv("SFT_RL_THINK_MODE", mode)
    monkeypatch.setenv("SFT_RL_MAX_NEW_TOKENS_OVERRIDE", "12000")
    suite = load_suite(CONFIG)
    command = build_command(
        suite.benchmarks[benchmark_id], suite=suite, run_dir=Path("/tmp/run"), python="python",
        inference_backend="openai", checkpoint="/checkpoint", api_base="http://unused/v1",
        limit=4, judge_policy="defer",
    )
    if benchmark_id == "remi":
        assert command[command.index("--max-tokens") + 1] == "12000"
    else:
        assert command[command.index("--gen_kwargs") + 1] == "temperature=1.0,max_new_tokens=12000"


def test_v2_task_defaults_match_suite_budgets():
    import yaml

    suite = load_suite(CONFIG_V2)
    for spec in suite.benchmarks.values():
        task_path = ROOT / "eval_tasks" / "opd_v2" / f"{spec.task}.yaml"
        task = yaml.load(task_path.read_text(), Loader=yaml.BaseLoader)
        assert int(task["generation_kwargs"]["max_new_tokens"]) == spec.max_new_tokens


def test_resume_rejects_old_or_changed_generation_budgets():
    current = {"remi": 16384, "gqa": 8192}
    validate_resume_budgets(current, current)
    validate_resume_budgets(current, {"remi": 16384})
    for previous in (None, {}, {"remi": 8192, "gqa": 8192}):
        with pytest.raises(ValueError, match="resume generation budget mismatch"):
            validate_resume_budgets(previous, current)


def test_checkpoint_identity_guard_rejects_mislabeled_ptdpo_run() -> None:
    with pytest.raises(ValueError, match="checkpoint identity mismatch"):
        validate_checkpoint_identity(
            "/models/Vision-OPD-Qwen3.5-4B/global_step_65",
            run_name="project15_ptdpo_r4_step390_offline_core_nojudge",
            served_model_name="Qwen3-VL-8B-PTDPO-R4",
        )


def test_checkpoint_identity_guard_rejects_resume_checkpoint_change() -> None:
    with pytest.raises(ValueError, match="resume checkpoint mismatch"):
        validate_checkpoint_identity(
            "/models/qwen3vl_ptdpo_r4_step390",
            run_name="project15_ptdpo_r4_step390_offline_core_nojudge",
            served_model_name="Qwen3-VL-8B-PTDPO-R4",
            previous_checkpoint="/models/Vision-OPD-Qwen3.5-4B/global_step_65",
        )


def completed_record(benchmark_id: str) -> dict[str, str | int]:
    return {"benchmark_id": benchmark_id, "status": "completed", "repeat_count": 4}


def test_resume_allows_an_incomplete_run_with_the_same_benchmark_set():
    current = ["gqa", "mmmu_pro"]
    validate_resume_benchmarks(
        {
            "requested_benchmarks": current,
            "runs": [completed_record("gqa")],
        },
        current,
    )
    validate_resume_benchmarks(
        {"runs": [completed_record("gqa")]},
        current,
    )


@pytest.mark.parametrize(
    "previous",
    [
        {
            "requested_benchmarks": ["gqa", "dynamath", "viewspatial", "mmmu_pro"],
            "runs": [completed_record("gqa")],
        },
        {
            "runs": [
                completed_record("gqa"),
                completed_record("dynamath"),
                completed_record("viewspatial"),
                completed_record("mmmu_pro"),
            ]
        },
        {"runs": [{"benchmark_id": "mathverse", "status": "deferred"}]},
    ],
)
def test_resume_rejects_legacy_or_changed_benchmark_sets(previous):
    with pytest.raises(ValueError, match="resume benchmark set mismatch"):
        validate_resume_benchmarks(previous, ["gqa", "mmmu_pro"])


def test_resume_rejects_adding_benchmarks_to_a_recorded_selection():
    with pytest.raises(ValueError, match="resume benchmark set mismatch"):
        validate_resume_benchmarks(
            {"requested_benchmarks": ["gqa"], "runs": []},
            ["gqa", "mmmu_pro"],
        )


def test_run_suite_records_and_enforces_requested_benchmarks(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    output = tmp_path / "output"
    monkeypatch.setattr(
        "dual_track_opd.eval.benchmark_suite.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout="", stderr=""),
    )
    monkeypatch.setattr(
        "dual_track_opd.eval.benchmark_suite._repeat_has_results",
        lambda **kwargs: True,
    )
    args = Namespace(
        config=str(CONFIG),
        profile="acceptance_core",
        benchmarks=["scienceqa,mindcube"],
        checkpoint=str(checkpoint),
        think_mode="auto",
        api_base=None,
        output_root=str(output),
        run_name="midterm_trace",
        python="python",
        inference_backend="vllm",
        judge_policy="defer",
        limit=None,
        execute=True,
        keep_going=False,
        resume_from=None,
    )
    assert run_suite(args) == 0
    manifest_path = output / "midterm_trace" / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["requested_benchmarks"] == ["scienceqa", "mindcube"]
    assert [record["status"] for record in manifest["runs"]] == ["completed", "completed"]

    args.resume_from = str(output / "midterm_trace")
    assert run_suite(args) == 0
    args.benchmarks = ["scienceqa"]
    with pytest.raises(ValueError, match="resume benchmark set mismatch"):
        run_suite(args)


def test_incomplete_or_active_judged_sidecar_cannot_be_adopted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HW_EVAL_SIDECAR_WAIT_SECONDS", "0")
    run_dir = tmp_path / "run_judged"
    state_dir = tmp_path / ".b6_sidecars/run_judged"
    state_dir.mkdir(parents=True)
    (state_dir / "owner.json").write_text(json.dumps({
        "kind": "midterm_b6_judged_sidecar_owner",
        "status": "RUNNING",
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
    }), encoding="utf-8")
    args = Namespace(resume_from=None, run_name=run_dir.name)
    with (state_dir / "sidecar.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        with pytest.raises(TimeoutError, match="waiting for judged sidecar"):
            _adopt_completed_judged_sidecar(args, output_root=tmp_path, checkpoint="/model")
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    with pytest.raises(ValueError, match="complete handoff"):
        _adopt_completed_judged_sidecar(args, output_root=tmp_path, checkpoint="/model")
    assert args.resume_from is None
    assert not run_dir.exists()

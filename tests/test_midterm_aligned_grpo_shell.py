import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/hpc/run_midterm_aligned_grpo.sh"
LOCAL_DUAL_ROOT = Path(os.environ.get("DUAL_ROOT") or ROOT.with_name("Dual-Track-OPD"))


@pytest.fixture
def shell_assets(tmp_path: Path) -> dict:
    storage = tmp_path / "storage"
    dual_root = tmp_path / "Dual-Track-OPD"
    for name in (
        "scripts/sft_rl/run_midterm.py",
        "scripts/sft_rl/audit_aligned_rewards.py",
        "configs/data/midterm_rl_aligned_v2.yaml",
        "configs/experiment/midterm_t1_base_grpo_aligned_v2.yaml",
        "configs/experiment/midterm_t5_base_sft_grpo_aligned_v2.yaml",
    ):
        file = dual_root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    log = tmp_path / "calls.jsonl"
    train_python = tmp_path / "train-python"
    train_python.write_text("""#!/usr/bin/env python3
import json, os, sys
with open(os.environ["TRAIN_CALL_LOG"], "a", encoding="utf-8") as stream:
    stream.write(json.dumps({"argv": sys.argv[1:], "pythonpath": os.environ.get("PYTHONPATH"), "offline": os.environ.get("HF_HUB_OFFLINE"), "lock_fd": os.environ.get("MIDTERM_LOCK_FD")}) + "\\n")
if sys.argv[1] == "-m" and os.environ.get("REAL_BACKGROUND") == "1":
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
""", encoding="utf-8")
    train_python.chmod(0o755)
    env = os.environ.copy()
    for key in ("DUAL_ROOT", "RUN_ROOT", "STORAGE_ROOT", "TRAIN_PYTHON", "PYTHONPATH"):
        env.pop(key, None)
    env.update({
        "DUAL_ROOT": str(dual_root),
        "TRAIN_PYTHON": str(train_python), "STORAGE_ROOT": str(storage),
        "RUN_ROOT": str(storage / "own-runs"), "HF_HOME": str(storage / "hf-cache"),
        "TRAIN_CALL_LOG": str(log),
    })
    return {"root": tmp_path, "env": env, "log": log, "storage": storage, "dual_root": dual_root}


def invoke(assets: dict, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(
        ["bash", str(SCRIPT), *args], cwd=assets["root"], env=assets["env"],
        text=True, capture_output=True, check=False, timeout=30,
    )
    if check and result.returncode != 0:
        raise AssertionError(f"{result.stdout}\n{result.stderr}")
    return result


def calls(assets: dict) -> list[dict]:
    if not assets["log"].exists():
        return []
    return [json.loads(line) for line in assets["log"].read_text().splitlines()]


def field(arguments: list[str], name: str) -> str:
    return arguments[arguments.index(name) + 1]


def test_own_training_python_is_preconfigured_without_original_assets() -> None:
    text = SCRIPT.read_text()
    assert "/envs/va-opd-qwen35-v090-cu132-r595-v1/bin/python" in text
    assert "/envs/rlsd/bin/python" not in text
    assert "COLLECTION_MANIFEST" not in text
    assert "ORIGINAL_CONFIG" not in text
    assert "Edit TRAIN_PYTHON" not in text


def test_t1_dry_run_and_execute_use_real_own_pipeline(shell_assets: dict) -> None:
    dual_root = shell_assets["dual_root"]
    invoke(shell_assets, "T1", "smoke")
    recorded = calls(shell_assets)
    assert [Path(call["argv"][0]).name for call in recorded] == ["run_midterm.py", "audit_aligned_rewards.py", "run_midterm.py", "run_midterm.py", "run_midterm.py", "run_midterm.py"]
    assert [call["argv"][1] for call in recorded if Path(call["argv"][0]).name == "run_midterm.py"] == ["prepare", "inspect", "inspect", "inspect", "run"]
    prepare, audit, inspect, _, filter_inspect, run = [call["argv"] for call in recorded]
    assert prepare[0] == str(dual_root / "scripts/sft_rl/run_midterm.py")
    assert field(prepare[1:], "--config").endswith("midterm_t1_base_grpo_aligned_v2.yaml")
    assert field(audit[1:], "--config").endswith("midterm_rl_aligned_v2.yaml")
    assert field(inspect[1:], "--max-rows") == "4"
    assert field(filter_inspect[1:], "--max-rows") == "-1"
    assert field(filter_inspect[1:], "--require-min-rows") == "25600"
    assert field(filter_inspect[1:], "--output").endswith("setup/t1-rl-filter.json")
    assert "--filter-overlong-prompts" in filter_inspect and "--reuse-output" in filter_inspect
    assert run[0] == str(dual_root / "scripts/sft_rl/run_midterm.py")
    assert field(run[1:], "--stage") == "grpo" and field(run[1:], "--mode") == "smoke"
    assert "--execute" not in run
    assert recorded[0]["pythonpath"].startswith(str(dual_root / "src"))
    assert recorded[0]["offline"] == "1"

    invoke(shell_assets, "T1", "smoke", "--execute")
    launch_record = calls(shell_assets)[-1]
    execute = launch_record["argv"]
    assert execute[:3] == ["-m", "dual_track_opd.midterm_rl.background", "launch"]
    run = execute[execute.index("--") + 2:]
    assert run[0] == str(dual_root / "scripts/sft_rl/run_midterm.py")
    assert "--execute" in run
    assert launch_record["lock_fd"].isdigit()
    assert field(execute, "--cwd") == str(dual_root)
    assert Path(field(execute, "--log")).is_relative_to(shell_assets["storage"])


def test_real_shell_detaches_and_records_fake_training_exit(shell_assets: dict) -> None:
    import time

    source = LOCAL_DUAL_ROOT / "src"
    if not (source / "dual_track_opd/midterm_rl/background.py").is_file():
        pytest.skip("Detached training integration requires a Dual-Track-OPD checkout")
    (shell_assets["dual_root"] / "src").symlink_to(source.resolve(), target_is_directory=True)
    shell_assets["env"]["REAL_BACKGROUND"] = "1"
    shell_assets["env"]["PATH"] = f"{Path(sys.executable).parent}:{shell_assets['env']['PATH']}"
    result = invoke(shell_assets, "T1", "smoke", "--execute")
    receipt = json.loads(result.stdout)
    status_path = Path(receipt["status_path"])
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not status_path.exists():
        time.sleep(0.05)
    status = json.loads(status_path.read_text())
    assert status["returncode"] == 0
    assert receipt["lock_fd_inherited"] is True
    assert isinstance(receipt["pid"], int) and receipt["pid"] > 0
    assert "BACKGROUND_RETURNCODE=0" in Path(receipt["log"]).read_text()
    runner_path = str(shell_assets["dual_root"] / "scripts/sft_rl/run_midterm.py")
    runner = [call for call in calls(shell_assets) if call["argv"][:1] == [runner_path]][-1]
    assert runner["argv"][1] == "run" and "--execute" in runner["argv"]


def test_full_resume_restart_and_sft_recovery_guards(shell_assets: dict) -> None:
    invoke(shell_assets, "T1", "full", "--execute", "--resume")
    launch = calls(shell_assets)[-1]["argv"]
    resumed = launch[launch.index("--") + 1:]
    assert "--resume" in resumed and "--restart" not in resumed and "--execute" in resumed

    invoke(shell_assets, "T1", "restart", "--execute")
    launch = calls(shell_assets)[-1]["argv"]
    restarted = launch[launch.index("--") + 1:]
    assert "--restart" in restarted and "--resume" not in restarted and "--execute" in restarted
    assert field(restarted[1:], "--mode") == "full"

    before = len(calls(shell_assets))
    result = invoke(shell_assets, "T5", "sft-full", "--execute", "--resume", check=False)
    assert result.returncode != 0 and "not smoke, SFT, or restart" in result.stderr
    assert len(calls(shell_assets)) == before
    result = invoke(shell_assets, "T1", "restart", "--execute", "--resume", check=False)
    assert result.returncode != 0 and "not smoke, SFT, or restart" in result.stderr
    assert len(calls(shell_assets)) == before


def test_t5_stage_graph_and_parent_paths(shell_assets: dict) -> None:
    for action, stage, mode in (("sft-smoke", "sft", "smoke"), ("sft-full", "sft", "full")):
        invoke(shell_assets, "T5", action)
        run = calls(shell_assets)[-1]["argv"]
        assert field(run[1:], "--stage") == stage and field(run[1:], "--mode") == mode
        assert "--sft-checkpoint" not in run
    for action, step in (("smoke", "1"), ("full", "6939")):
        invoke(shell_assets, "T5", action)
        run = calls(shell_assets)[-1]["argv"]
        assert field(run[1:], "--stage") == "grpo"
        assert field(run[1:], "--sft-checkpoint").endswith(f"T5/sft_{action}/global_step_{step}/huggingface")
        filter_inspect = calls(shell_assets)[-2]["argv"]
        assert field(filter_inspect[1:], "--require-min-rows") == "14848"
        assert field(filter_inspect[1:], "--output").endswith("setup/t5-rl-filter.json")
    sft_inspections = [call for call in calls(shell_assets) if len(call["argv"]) > 1 and call["argv"][1] == "inspect" and field(call["argv"][2:], "--stage") == "sft"]
    assert len(sft_inspections) == 2


def test_explicit_human_review_wiring(shell_assets: dict) -> None:
    result = invoke(shell_assets, "T1", "approve-smoke", "--reviewer", "reviewer-a", check=False)
    assert result.returncode != 0 and "--confirm-semantic-smoke" in result.stderr
    assert calls(shell_assets) == []
    invoke(shell_assets, "T1", "approve-smoke", "--reviewer", "reviewer-a", "--confirm-semantic-smoke")
    review = calls(shell_assets)[-1]["argv"]
    assert review[0] == str(shell_assets["dual_root"] / "scripts/sft_rl/run_midterm.py")
    assert review[1] == "review-smoke" and field(review[2:], "--stage") == "grpo"
    assert field(review[2:], "--reviewer") == "reviewer-a"
    assert "--execute" not in review
    invoke(shell_assets, "T5", "approve-sft-smoke", "--reviewer", "reviewer-b", "--confirm-semantic-smoke")
    assert field(calls(shell_assets)[-1]["argv"][2:], "--stage") == "sft"


def test_cleanup_requires_explicit_execute_and_uses_audited_pipeline(shell_assets: dict) -> None:
    result = invoke(shell_assets, "T1", "cleanup-smoke", check=False)
    assert result.returncode != 0 and "permanently deletes reviewed smoke weights" in result.stderr
    assert calls(shell_assets) == []

    invoke(shell_assets, "T1", "cleanup-smoke", "--execute")
    cleanup = calls(shell_assets)[-1]["argv"]
    assert cleanup[0] == str(shell_assets["dual_root"] / "scripts/sft_rl/run_midterm.py")
    assert cleanup[1] == "cleanup-smoke"
    assert field(cleanup[2:], "--config").endswith("midterm_t1_base_grpo_aligned_v2.yaml")
    assert "--execute" not in cleanup
    assert calls(shell_assets)[-1]["offline"] == "1"


def test_shell_rejects_output_inside_git_repositories(shell_assets: dict) -> None:
    shell_assets["env"]["STORAGE_ROOT"] = str(ROOT / "outputs/test-must-not-exist")
    shell_assets["env"]["RUN_ROOT"] = str(ROOT / "outputs/test-must-not-exist/own-runs")
    shell_assets["env"]["HF_HOME"] = str(ROOT / "outputs/test-must-not-exist/hf-cache")
    result = invoke(shell_assets, "T1", "smoke", check=False)
    assert result.returncode != 0 and "outside both Git repositories" in result.stderr
    assert not (ROOT / "outputs/test-must-not-exist").exists()
    assert calls(shell_assets) == []


def test_shell_help_and_syntax() -> None:
    assert subprocess.run(["bash", "-n", str(SCRIPT)], check=False).returncode == 0
    result = subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True, check=False)
    assert result.returncode == 0
    assert "T5 sft-smoke --execute" in result.stdout
    assert "Geometry3K" in result.stdout

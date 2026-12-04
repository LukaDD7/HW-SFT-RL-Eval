import base64
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest

from lmms_eval import utils as lmms_utils
from PIL import Image

from dual_track_opd.eval.benchmark_suite import load_suite


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_B6 = {
    "gqa",
    "mmmu_pro",
    "remi",
    "scienceqa",
    "mindcube",
    "mmbench",
    "mathverse",
}


@pytest.fixture(autouse=True)
def offline_judge_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_TYPE", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "EMPTY")
    monkeypatch.setenv("OPENAI_API_URL", "http://127.0.0.1:9/v1/chat/completions")


def test_canonical_b6_selects_exactly_the_midterm_seven() -> None:
    source = (ROOT / "scripts/eval/run_pinned_eval.sh").read_text(encoding="utf-8")
    b6_block = source.rsplit("  b6-mixed)", 1)[1].split("  project15)", 1)[0]
    assert 'export V2_BENCHMARKS=gqa,mmmu_pro' in b6_block
    assert "SFT_RL_BENCHMARKS=remi,scienceqa,mindcube" in b6_block
    assert "SFT_RL_JUDGE_BENCHMARKS=mmbench,mathverse" in b6_block
    assert 'default_run_name="b6_midterm7_avg4"' in source

    parallel = (ROOT / "scripts/eval/run_target_benchmarks_v2_parallel.sh").read_text(
        encoding="utf-8"
    )
    assert 'export V2_BENCHMARKS="gqa"' in parallel
    assert 'export V2_BENCHMARKS="mmmu_pro"' in parallel
    assert '--benchmarks "gqa,mmmu_pro"' in parallel

    selected = {
        "gqa",
        "mmmu_pro",
        *("remi,scienceqa,mindcube".split(",")),
        *("mmbench,mathverse".split(",")),
    }
    assert selected == EXPECTED_B6


def test_midterm_b6_task_versions_budgets_and_scoring() -> None:
    v1 = load_suite(ROOT / "configs/eval/project_vision_opd.yaml")
    v2 = load_suite(ROOT / "configs/eval/project_vision_opd_v2.yaml")
    expected = {
        "gqa": (v2, "gqa_v2", 8192, "normalized_exact_tag_or_direct"),
        "mmmu_pro": (v2, "mmmu_pro_standard_v2", 16384, "deterministic_mcq_tag_first"),
        "remi": (v1, None, 16384, "official_exact_or_relaxed_accuracy_sidecar"),
        "scienceqa": (v1, "scienceqa_img_offline", 1024, "deterministic_mcq"),
        "mindcube": (v1, "mindcube_full_offline", 1024, "deterministic_mcq_with_subcategories"),
        "mmbench": (v1, "mmbench_en_dev_offline", 8192, "llm_choice_extractor"),
        "mathverse": (v1, "mathverse_testmini_offline", 4096, "llm_as_judge"),
    }
    assert set(expected) == EXPECTED_B6
    assert v1.defaults["include_task_path"] == "eval_tasks/opd_v1_offline"
    for benchmark_id, (suite, task, budget, scoring) in expected.items():
        spec = suite.benchmarks[benchmark_id]
        assert (spec.task, spec.max_new_tokens, spec.scoring) == (task, budget, scoring)


def _task_semantics(value):
    if isinstance(value, dict):
        return {key: _task_semantics(nested) for key, nested in value.items()}
    if isinstance(value, list):
        return [_task_semantics(nested) for nested in value]
    if callable(value):
        return (
            value.__module__.split(".")[-1],
            value.__name__,
            getattr(getattr(value, "__code__", None), "co_code", None),
        )
    return value


def test_b6_offline_tasks_preserve_upstream_evaluation_semantics() -> None:
    upstream_root = Path(lmms_utils.__file__).resolve().parent / "tasks"
    for relative, offline_name in (
        ("scienceqa/scienceqa_img.yaml", "scienceqa_img_offline"),
        ("mindcube/mindcube_full.yaml", "mindcube_full_offline"),
        ("mmbench/mmbench_en_dev.yaml", "mmbench_en_dev_offline"),
        ("mathverse/mathverse_testmini.yaml", "mathverse_testmini_offline"),
    ):
        upstream = lmms_utils.load_yaml_config(upstream_root / relative)
        offline = lmms_utils.load_yaml_config(
            ROOT / "eval_tasks/opd_v1_offline" / f"{offline_name}.yaml"
        )
        for config in (upstream, offline):
            for key in ("task", "dataset_path", "dataset_name", "dataset_kwargs", "test_split"):
                config.pop(key, None)
        if offline_name in {"mmbench_en_dev_offline", "mathverse_testmini_offline"}:
            upstream.pop("doc_to_visual")
            offline.pop("doc_to_visual")
        if offline_name == "mmbench_en_dev_offline":
            for key in ("doc_to_text", "process_results"):
                upstream.pop(key)
                offline.pop(key)
        assert _task_semantics(offline) == _task_semantics(upstream)


def test_mmbench_offline_adapter_preserves_prompt_and_scoring_inputs() -> None:
    upstream_root = Path(lmms_utils.__file__).resolve().parent / "tasks/mmbench"
    upstream = lmms_utils.load_yaml_config(upstream_root / "mmbench_en_dev.yaml")
    offline = lmms_utils.load_yaml_config(
        ROOT / "eval_tasks/opd_v1_offline/mmbench_en_dev_offline.yaml"
    )
    original_doc = {
        "index": 1, "question": "Question?", "hint": "Hint.",
        "A": "first", "B": "second", "answer": "A",
        "category": "category", "L2-category": "subcategory",
        "source": "test", "split": "dev",
    }
    parquet_doc = {
        ("l2-category" if key == "L2-category" else key): value
        for key, value in original_doc.items()
    }
    kwargs = offline["lmms_eval_specific_kwargs"]["default"]
    assert offline["doc_to_text"](parquet_doc, kwargs) == upstream["doc_to_text"](original_doc, kwargs)
    assert offline["process_results"](parquet_doc, ["A"]) == upstream["process_results"](
        original_doc, ["A"]
    )

    image = Image.new("RGB", (2, 3), color=(1, 2, 3))
    encoded = BytesIO()
    image.save(encoded, format="PNG")
    actual = offline["doc_to_visual"]({**parquet_doc, "image": base64.b64encode(encoded.getvalue()).decode()})
    expected = upstream["doc_to_visual"]({**original_doc, "image": image})
    assert len(actual) == len(expected) == 1
    assert actual[0].size == expected[0].size
    assert actual[0].tobytes() == expected[0].tobytes()


def test_mathverse_offline_adapter_preserves_image_bytes() -> None:
    upstream = lmms_utils.load_yaml_config(
        Path(lmms_utils.__file__).resolve().parent / "tasks/mathverse/mathverse_testmini.yaml"
    )
    offline = lmms_utils.load_yaml_config(
        ROOT / "eval_tasks/opd_v1_offline/mathverse_testmini_offline.yaml"
    )
    image = Image.new("RGB", (2, 3), color=(1, 2, 3))
    encoded = BytesIO()
    image.save(encoded, format="PNG")
    actual = offline["doc_to_visual"]({
        "image": {"bytes": encoded.getvalue(), "path": "images/example.png"}
    })
    expected = upstream["doc_to_visual"]({"image": image})
    assert len(actual) == len(expected) == 1
    assert actual[0].size == expected[0].size
    assert actual[0].tobytes() == expected[0].tobytes()
    assert offline["doc_to_visual"]({"image": ""}) == []


def test_midterm_b6_preserves_independent_v2_and_project15_selection() -> None:
    source = (ROOT / "scripts/eval/run_target_benchmarks_v2.sh").read_text(encoding="utf-8")
    assert 'V2_BENCHMARKS:-gqa,dynamath,viewspatial,mmmu_pro' in source

    suite = load_suite(ROOT / "configs/eval/project_vision_opd.yaml")
    assert len(suite.profiles["all"]) == 15
    assert suite.profiles["project15_complement"] == [
        "vqav2",
        "mv_math",
        "mmsi_bench",
        "blink",
        "mathvista",
        "mmvet",
    ]
    pinned = (ROOT / "scripts/eval/run_pinned_eval.sh").read_text(encoding="utf-8")
    complement = pinned.split("  project15-complement)", 1)[1]
    assert "SFT_RL_BENCHMARKS=vqav2,mv_math,mmsi_bench,blink" in complement
    assert "SFT_RL_JUDGE_BENCHMARKS=mathvista,mmvet" in complement


TRACE_HELPER = r'''
import json
import os
from pathlib import Path
import sys

role, args = sys.argv[1], sys.argv[2:]
record = {
    "role": role,
    "args": args,
    "env": {
        key: os.environ.get(key)
        for key in (
            "EVAL_RUN_NAME",
            "HW_EVAL_ROOT",
            "V2_BENCHMARKS",
            "SFT_RL_BENCHMARKS",
            "SFT_RL_JUDGE_BENCHMARKS",
            "DTOPD_EVAL_ROOT",
            "EVAL_THINK_MODE",
            "SFT_RL_THINK_MODE",
            "EVAL_GPU",
            "EVAL_JUDGE_GPU",
            "EVAL_DATA_PARALLEL_SIZE",
            "EVAL_CLIENT_WORKERS",
            "SFT_RL_PARALLEL_GROUPS",
        )
    },
}
encoded = (json.dumps(record) + "\n").encode("utf-8")
fd = os.open(os.environ["MIDTERM_TEST_TRACE"], os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
try:
    os.write(fd, encoded)
finally:
    os.close(fd)

if role == "python" and args[:2] == ["-m", "dual_track_opd.eval.gpu_resources"]:
    os.execv(sys.executable, [sys.executable, *args])

if (
    role == "bash"
    and args[0].endswith("run_target_benchmarks.sh")
    and "remi" in os.environ.get("SFT_RL_BENCHMARKS", "").split(",")
):
    replay = (
        Path(os.environ["DTOPD_EVAL_ROOT"])
        / (os.environ["EVAL_RUN_NAME"] + "_nojudge")
        / "replay"
    )
    replay.mkdir(parents=True, exist_ok=True)
    for index in range(4):
        (replay / f"remi.repeat_{index}.jsonl").write_text("{}\n", encoding="utf-8")
if role == "python" and args[0].endswith("remi_reeval.py"):
    Path(args[args.index("--out") + 1]).write_text("{}\n", encoding="utf-8")
'''


def trace_runtime(tmp_path: Path) -> tuple[dict[str, str], Path]:
    environment = tmp_path / "env"
    executable = environment / "bin"
    executable.mkdir(parents=True)
    helper = tmp_path / "trace_helper.py"
    helper.write_text(TRACE_HELPER, encoding="utf-8")
    for name, role in (("python", "python"), ("bash", "bash")):
        path = executable / name
        path.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{helper}" {role} "$@"\n',
            encoding="utf-8",
        )
        path.chmod(0o755)
    trace = tmp_path / "trace.jsonl"
    env = os.environ.copy()
    for key in ("EVAL_THINK_MODE", "SFT_RL_THINK_MODE", "CUDA_VISIBLE_DEVICES", "EVAL_GPU_IDS"):
        env.pop(key, None)
    env.update(
        {
            "HW_EVAL_ENV": str(environment),
            "MIDTERM_TEST_TRACE": str(trace),
            "DTOPD_EVAL_ROOT": str(tmp_path / "outputs"),
            "PATH": f"{executable}:/usr/bin:/bin",
        }
    )
    return env, trace


def read_trace(trace: Path) -> list[dict]:
    return [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]


def run_checked(args: list[str], *, env: dict[str, str]) -> None:
    result = subprocess.run(args, env=env, text=True, capture_output=True, timeout=30, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_canonical_b6_executes_seven_task_routing(tmp_path: Path) -> None:
    env, trace = trace_runtime(tmp_path)
    env["EVAL_V2_PARALLEL"] = "0"
    env["HW_EVAL_ROOT"] = str(tmp_path / "old-checkout")
    result = subprocess.run(
        ["/bin/bash", str(ROOT / "scripts/eval/run_pinned_eval.sh"), "--protocol", "b6-mixed"],
        cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    records = read_trace(trace)
    bash_calls = [record for record in records if record["role"] == "bash"]
    assert [Path(record["args"][0]).name for record in bash_calls] == [
        "run_target_benchmarks_v2.sh",
        "run_target_benchmarks.sh",
    ]
    assert bash_calls[0]["env"]["V2_BENCHMARKS"] == "gqa,mmmu_pro"
    assert bash_calls[1]["env"]["SFT_RL_BENCHMARKS"] == "remi,scienceqa,mindcube"
    assert bash_calls[1]["env"]["SFT_RL_JUDGE_BENCHMARKS"] == "mmbench,mathverse"
    assert all(record["env"]["EVAL_RUN_NAME"] == "b6_midterm7_avg4_think" for record in bash_calls)
    assert all(record["env"]["HW_EVAL_ROOT"] == str(ROOT) for record in bash_calls)
    assert all(record["env"]["EVAL_THINK_MODE"] == record["env"]["SFT_RL_THINK_MODE"] == "think" for record in bash_calls)

    remi = next(
        record
        for record in records
        if record["role"] == "python" and record["args"][0].endswith("remi_reeval.py")
    )
    assert remi["args"].count("--jsonl") == 4
    assert "--aggregate-mean" in remi["args"]
    assert remi["args"][remi["args"].index("--mode") + 1] == "exact"


def test_canonical_b6_uses_entire_allocation_for_data_parallel_inference(tmp_path: Path) -> None:
    env, trace = trace_runtime(tmp_path)
    env["CUDA_VISIBLE_DEVICES"] = "2,3,4,5,6,7,8,9"
    run_checked(
        ["/bin/bash", str(ROOT / "scripts/eval/run_pinned_eval.sh"), "--protocol", "b6-mixed"],
        env=env,
    )
    v2, v1 = [record["env"] for record in read_trace(trace) if record["role"] == "bash"]
    assert v2["EVAL_GPU"] == "2,3,4,5,6,7,8,9" and v2["EVAL_DATA_PARALLEL_SIZE"] == "8"
    assert v2["EVAL_CLIENT_WORKERS"] == "64"
    assert v1["EVAL_GPU"] == "2,3,4,5,6,7,8" and v1["EVAL_JUDGE_GPU"] == "9"
    assert v1["EVAL_DATA_PARALLEL_SIZE"] == "7" and v1["EVAL_CLIENT_WORKERS"] == "56"
    assert v1["SFT_RL_PARALLEL_GROUPS"] == "1" and v1["SFT_RL_THINK_MODE"] == "think"


def test_parallel_b6_passes_the_two_task_subset_to_merge(tmp_path: Path) -> None:
    env, trace = trace_runtime(tmp_path)
    env["EVAL_RUN_NAME"] = "midterm_parallel_trace"
    run_checked(
        ["/bin/bash", str(ROOT / "scripts/eval/run_target_benchmarks_v2_parallel.sh")],
        env=env,
    )
    records = read_trace(trace)
    shards = [record for record in records if record["role"] == "bash"]
    assert {
        record["env"]["EVAL_RUN_NAME"]: record["env"]["V2_BENCHMARKS"]
        for record in shards
    } == {
        "midterm_parallel_trace_v2a": "gqa",
        "midterm_parallel_trace_v2b": "mmmu_pro",
    }
    merge = next(
        record
        for record in records
        if record["role"] == "python" and "dual_track_opd.eval.merge_v2_shards" in record["args"]
    )
    assert merge["args"][merge["args"].index("--benchmarks") + 1] == "gqa,mmmu_pro"


def test_complement_executes_only_six_non_b6_tasks(tmp_path: Path) -> None:
    env, trace = trace_runtime(tmp_path)
    run_checked(
        [
            "/bin/bash",
            str(ROOT / "scripts/eval/run_pinned_eval.sh"),
            "--protocol",
            "project15-complement",
        ],
        env=env,
    )
    run = next(record for record in read_trace(trace) if record["role"] == "bash")
    assert run["env"]["SFT_RL_BENCHMARKS"] == "vqav2,mv_math,mmsi_bench,blink"
    assert run["env"]["SFT_RL_JUDGE_BENCHMARKS"] == "mathvista,mmvet"
    assert run["env"]["EVAL_RUN_NAME"] == "project15_complement_avg4"

from pathlib import Path

import pytest
import subprocess

from dual_track_opd.eval.runtime_preflight import (
    REMI_REPLAY,
    MV_MATH_METADATA,
    MV_MATH_REPLAY,
    validate_cuda_toolchain,
    validate_environment,
    validate_protocol_assets,
)


def make_environment(root: Path, *, complete: bool = True) -> Path:
    root.mkdir(parents=True)
    (root / "bin").mkdir()
    python = root / "bin" / "python"
    python.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    python.chmod(0o755)
    if complete:
        (root / "bin" / "vllm").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        (root / "bin" / "vllm").chmod(0o755)
    return root


def test_environment_requires_python_and_vllm(tmp_path: Path) -> None:
    environment = make_environment(tmp_path / "env", complete=False)
    with pytest.raises(FileNotFoundError, match="Missing executable"):
        validate_environment(environment)


def test_complete_environment_passes(tmp_path: Path) -> None:
    environment = make_environment(tmp_path / "env")
    validate_environment(environment)


def test_environment_must_import_eval_runtime(tmp_path: Path) -> None:
    environment = make_environment(tmp_path / "env")
    python = environment / "bin" / "python"
    python.write_text("#!/bin/sh\necho 'ModuleNotFoundError' >&2\nexit 1\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="lmms_eval, jinja2"):
        validate_environment(environment)


def test_cuda_toolchain_requires_nvcc(tmp_path: Path) -> None:
    toolchain = tmp_path / "cuda"
    toolchain.mkdir()
    with pytest.raises(FileNotFoundError, match="EVAL_CUDA_TOOLCHAIN and SFT_RL_CUDA_TOOLCHAIN"):
        validate_cuda_toolchain(toolchain)


def test_cuda_toolchain_passes_with_nvcc(tmp_path: Path) -> None:
    toolchain = tmp_path / "cuda"
    (toolchain / "bin").mkdir(parents=True)
    (toolchain / "bin" / "nvcc").touch()
    validate_cuda_toolchain(toolchain)


def make_b6_offline_data(repo: Path, selected: str | None = None) -> None:
    for name, relative, filename in (
        ("ScienceQA", "ScienceQA-IMG/data", "test-00000-of-00001.parquet"),
        ("MindCube", "MindCube_lmmseval/full", "combined-00000-of-00096.parquet"),
        ("MMBench", "MMBench/data", "validation-00000-of-00001.parquet"),
        ("MathVerse", "MathVerse", "testmini.parquet"),
    ):
        if selected is None or selected == name:
            data = repo / "assets/datasets" / relative
            data.mkdir(parents=True, exist_ok=True)
            (data / filename).write_bytes(b"parquet")


def test_b6_requires_remi_replay_and_parquet(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(FileNotFoundError, match="benchmark dataset root not found"):
        validate_protocol_assets(repo, protocol="b6-mixed")

    dataset_root = tmp_path / "datasets"
    (dataset_root / "ReMI").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="ReMI replay source not found"):
        validate_protocol_assets(repo, protocol="b6-mixed", dataset_root=dataset_root)

    remi = repo.joinpath(REMI_REPLAY)
    remi.parent.mkdir(parents=True)
    remi.write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="ReMI parquet files not found"):
        validate_protocol_assets(repo, protocol="b6-mixed", dataset_root=dataset_root)

    (dataset_root / "ReMI" / "test.parquet").write_bytes(b"parquet")
    for name in ("ScienceQA", "MindCube", "MMBench", "MathVerse"):
        with pytest.raises(FileNotFoundError, match=f"{name} offline parquet"):
            validate_protocol_assets(repo, protocol="b6-mixed", dataset_root=dataset_root)
        make_b6_offline_data(repo, name)
    validate_protocol_assets(repo, protocol="b6-mixed", dataset_root=dataset_root)


def test_project15_requires_remi_and_mv_math_assets(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(FileNotFoundError, match="benchmark dataset root not found"):
        validate_protocol_assets(repo, protocol="project15")

    dataset_root = tmp_path / "datasets"
    (dataset_root / "ReMI").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="ReMI replay source not found"):
        validate_protocol_assets(repo, protocol="project15", dataset_root=dataset_root)

    remi = repo.joinpath(REMI_REPLAY)
    remi.parent.mkdir(parents=True)
    remi.write_text("{}", encoding="utf-8")
    (dataset_root / "ReMI" / "test.parquet").write_bytes(b"parquet")
    make_b6_offline_data(repo)
    with pytest.raises(FileNotFoundError, match="MV-MATH replay source not found"):
        validate_protocol_assets(repo, protocol="project15", dataset_root=dataset_root)

    mv_math = repo.joinpath(MV_MATH_REPLAY)
    mv_math.write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="MV-MATH metadata not found"):
        validate_protocol_assets(repo, protocol="project15", dataset_root=dataset_root)

    metadata = dataset_root.joinpath(MV_MATH_METADATA)
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text("[]", encoding="utf-8")
    validate_protocol_assets(repo, protocol="project15", dataset_root=dataset_root)


def test_project15_complement_requires_mv_math_but_not_remi(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    dataset_root = tmp_path / "datasets"
    dataset_root.mkdir()
    with pytest.raises(FileNotFoundError, match="MV-MATH replay source not found"):
        validate_protocol_assets(
            repo,
            protocol="project15-complement",
            dataset_root=dataset_root,
        )

    mv_math = repo.joinpath(MV_MATH_REPLAY)
    mv_math.parent.mkdir(parents=True)
    mv_math.write_text("{}", encoding="utf-8")
    metadata = dataset_root.joinpath(MV_MATH_METADATA)
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text("[]", encoding="utf-8")
    validate_protocol_assets(
        repo,
        protocol="project15-complement",
        dataset_root=dataset_root,
    )


def test_project15_b6_does_not_require_complement_assets(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    dataset_root = tmp_path / "datasets"
    (dataset_root / "ReMI").mkdir(parents=True)
    (dataset_root / "ReMI" / "test.parquet").write_bytes(b"parquet")
    remi = repo.joinpath(REMI_REPLAY)
    remi.parent.mkdir(parents=True)
    remi.write_text("{}", encoding="utf-8")
    make_b6_offline_data(repo)
    validate_protocol_assets(repo, protocol="project15-think-seed43", dataset_root=dataset_root, stages={"b6"})
    with pytest.raises(FileNotFoundError, match="MV-MATH replay source not found"):
        validate_protocol_assets(repo, protocol="project15-think-seed43", dataset_root=dataset_root, stages={"complement"})
    with pytest.raises(ValueError, match="stage selection"):
        validate_protocol_assets(repo, protocol="b6-mixed", dataset_root=dataset_root, stages={"b6"})


def test_canonical_entrypoint_normalizes_runner_variables() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts/eval/run_pinned_eval.sh"
    source = script.read_text(encoding="utf-8")
    assert 'CUDA_TOOLCHAIN="${EVAL_CUDA_TOOLCHAIN:-${SFT_RL_CUDA_TOOLCHAIN' in source
    assert "export EVAL_CUDA_TOOLCHAIN" in source
    assert "export SFT_RL_CUDA_TOOLCHAIN" in source
    assert "dual_track_opd.eval.runtime_preflight" in source
    assert "--dataset-root" in source


def test_canonical_entrypoint_help_does_not_require_environment() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts/eval/run_pinned_eval.sh"
    result = subprocess.run(
        ["bash", str(script), "-h"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "b6-mixed" in result.stdout


def test_canonical_entrypoint_preflight_uses_repository_pythonpath(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts/eval/run_pinned_eval.sh"
    source = script.read_text(encoding="utf-8")
    assert 'export PYTHONPATH="${REPO_ROOT}/src' in source


def test_canonical_entrypoint_propagates_hf_cache_to_v1_runner() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts/eval/run_pinned_eval.sh"
    source = script.read_text(encoding="utf-8")
    assert 'export SFT_RL_HF_CACHE="${SFT_RL_HF_CACHE:-${EVAL_HF_CACHE}}"' in source


def test_canonical_entrypoint_allows_project15_think_modes() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts/eval/run_pinned_eval.sh"
    source = script.read_text(encoding="utf-8")
    assert "The Think adapter currently supports --protocol b6-mixed only" not in source
    assert "B6 and Project15 support think/no-think" in source


def test_project15_extension_requires_exact_offline_assets_without_b6_or_vqa(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    dataset_root = tmp_path / "datasets"
    dataset_root.mkdir()
    with pytest.raises(FileNotFoundError, match="MV-MATH replay source not found"):
        validate_protocol_assets(repo, protocol="project15-extension", dataset_root=dataset_root)
    replay = repo.joinpath(MV_MATH_REPLAY)
    replay.parent.mkdir(parents=True)
    replay.write_text("{}", encoding="utf-8")
    metadata = dataset_root.joinpath(MV_MATH_METADATA)
    metadata.parent.mkdir(parents=True)
    metadata.write_text("[]", encoding="utf-8")
    for name, relative, filename in (
        ("MMSI-Bench", "MMSI-Bench", "MMSI_Bench.parquet"),
        ("BLINK", "BLINK/Art_Style", "val-00000-of-00001.parquet"),
        ("MathVista", "MathVista/data", "testmini-00000-of-00001.parquet"),
        ("MMVet", "MMVet/data", "test-00000-of-00001.parquet"),
    ):
        with pytest.raises(FileNotFoundError, match=f"{name} offline parquet"):
            validate_protocol_assets(repo, protocol="project15-extension", dataset_root=dataset_root)
        path = repo / "assets/datasets" / relative / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"parquet")
    validate_protocol_assets(repo, protocol="project15-extension", dataset_root=dataset_root)
    assert not (repo / "assets/datasets/VQA").exists()
    assert not (repo / "assets/datasets/ReMI").exists()

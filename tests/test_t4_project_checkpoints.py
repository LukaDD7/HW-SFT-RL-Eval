import json
from pathlib import Path
import shutil
import zipfile

import pytest

from dual_track_opd.training import t4_checkpoints as checkpoints


def write_test_checkpoint(folder, *, export_weights=True):
    np = pytest.importorskip("numpy")
    safetensors = pytest.importorskip("safetensors.numpy")
    pytest.importorskip("torch")
    pytest.importorskip("pyarrow")
    actor = folder / "actor"
    export = actor / "huggingface"
    export.mkdir(parents=True)
    for path in [folder / "data.pt", *(actor / f"{part}_world_size_1_rank_0.pt"
                                      for part in ("model", "optim", "extra_state"))]:
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("archive/data.pkl", b"state")
    (export / "config.json").write_text(json.dumps({"model_type": "qwen3_vl"}))
    (export / "tokenizer_config.json").write_text("{}")
    (export / "processor_config.json").write_text('{"image_processor": {"size": 8}}')
    (actor / "fsdp_config.json").write_text('{"world_size": 1}')
    if export_weights:
        safetensors.save_file({"weight": np.zeros(1, dtype="float32")}, export / "model.safetensors")


def save_step(root, step):
    staged = checkpoints.begin_checkpoint(root, step)
    write_test_checkpoint(staged)
    checkpoints.publish_checkpoint(root, staged, step, ranks=1)


def validate_step(root, step, math_score, comprehensive):
    checkpoints.record_validation(root, step, {
        "val-aux/t4_math/reward/mean@1": math_score,
        "val-aux/t4_comprehensive/reward/mean@1": comprehensive,
    }, interval=5, final_step=20)


def test_rolls_latest_and_best_without_duplicate_state(tmp_path):
    save_step(tmp_path, 5)
    validate_step(tmp_path, 5, 0.5, 0.75)
    save_step(tmp_path, 10)
    validate_step(tmp_path, 10, 0.7, 0.5)
    assert checkpoints.latest_step(tmp_path) == 10
    assert checkpoints.best_validation(tmp_path)["step"] == 5
    assert {p.name for p in tmp_path.glob("global_step_*")} == {"global_step_5", "global_step_10"}
    best = tmp_path / "global_step_5"
    assert (best / "actor/huggingface/model.safetensors").is_file()
    assert not list((best / "actor").glob("*.pt"))
    assert not (best / "data.pt").exists()
    assert checkpoints.prepare_resume(tmp_path, ranks=1) == 10

    save_step(tmp_path, 15)
    validate_step(tmp_path, 15, 0.5, 1.0)
    assert checkpoints.latest_step(tmp_path) == 15
    assert checkpoints.best_validation(tmp_path)["score"] == 0.75
    assert {p.name for p in tmp_path.glob("global_step_*")} == {"global_step_15"}


def test_partial_checkpoint_cannot_replace_recoverable_latest(tmp_path):
    save_step(tmp_path, 5)
    stage = checkpoints.begin_checkpoint(tmp_path, 10)
    write_test_checkpoint(stage)
    (stage / "actor/optim_world_size_1_rank_0.pt").write_bytes(b"partial")
    with pytest.raises(ValueError, match="Incomplete Torch archive"):
        checkpoints.publish_checkpoint(tmp_path, stage, 10, ranks=1)
    assert checkpoints.latest_step(tmp_path) == 5
    assert checkpoints.prepare_resume(tmp_path, ranks=1) == 5
    assert not stage.exists()
    assert (tmp_path / "global_step_5").is_dir()


def test_resumes_after_rename_between_checkpoint_and_tracker(tmp_path):
    save_step(tmp_path, 5)
    stage = checkpoints.begin_checkpoint(tmp_path, 10)
    write_test_checkpoint(stage)
    stage.rename(tmp_path / "global_step_10")
    assert checkpoints.latest_step(tmp_path) == 5
    assert checkpoints.prepare_resume(tmp_path, ranks=1) == 10
    assert checkpoints.latest_step(tmp_path) == 10
    assert not (tmp_path / "global_step_5").exists()


def test_publishes_recoverable_state_before_merging_the_validation_best(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    safetensors = pytest.importorskip("safetensors.numpy")
    stage = checkpoints.begin_checkpoint(tmp_path, 5)
    write_test_checkpoint(stage, export_weights=False)
    checkpoints.publish_checkpoint(tmp_path, stage, 5, ranks=1)
    latest = tmp_path / "global_step_5"
    actor = latest / "actor"
    assert checkpoints.prepare_resume(tmp_path, ranks=1) == 5
    assert not list(actor.rglob("*.safetensors"))

    def fail_merge(command, *, check):
        (Path(command[-1]) / "model.safetensors").write_bytes(b"partial")
        raise OSError(122, "Disk quota exceeded")

    monkeypatch.setattr(checkpoints.subprocess, "run", fail_merge)
    with pytest.raises(OSError, match="Disk quota exceeded"):
        validate_step(tmp_path, 5, 0.5, 0.75)
    assert checkpoints.latest_step(tmp_path) == 5
    assert checkpoints.best_validation(tmp_path) is None
    assert not (actor / ".exporting_hf").exists()

    def merge(command, *, check):
        assert check and command[1:6] == ["-m", "verl.model_merger", "merge", "--backend", "fsdp"]
        assert Path(command[-3]) == actor
        output = Path(command[-1])
        shutil.copytree(actor / "huggingface", output, dirs_exist_ok=True)
        safetensors.save_file({"weight": np.zeros(1, dtype="float32")}, output / "model.safetensors")

    monkeypatch.setattr(checkpoints.subprocess, "run", merge)
    validate_step(tmp_path, 5, 0.5, 0.75)
    exported = Path(checkpoints.best_validation(tmp_path)["export"])
    assert exported == actor / "huggingface_merged"
    assert (exported / "model.safetensors").is_file()
    assert (latest / "data.pt").is_file()
    assert not (actor / ".exporting_hf").exists()


def test_rank_writer_archive_reads_with_torch(tmp_path):
    torch = pytest.importorskip("torch")
    path = tmp_path / "optim.pt"
    checkpoints.save_rank_archive({"state": torch.tensor([1.0, 2.0])}, path)
    state = torch.load(path, weights_only=True)
    assert state["state"].tolist() == [1.0, 2.0]

import json
import zipfile

import pytest

from dual_track_opd.training import t4_checkpoints as checkpoints


def write_test_checkpoint(folder):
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


def test_rank_writer_archive_reads_with_torch(tmp_path):
    torch = pytest.importorskip("torch")
    path = tmp_path / "optim.pt"
    checkpoints.save_rank_archive({"state": torch.tensor([1.0, 2.0])}, path)
    state = torch.load(path, weights_only=True)
    assert state["state"].tolist() == [1.0, 2.0]

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path

import pytest
import yaml

from dual_track_opd.training.t4_reward import compute_score


@pytest.mark.parametrize(
    "response, mode, gold, expected",
    [
        ("<think>Reasoning</think><answer>(C)</answer>", "choice", "C", 1.0),
        ("<answer>A or C</answer>", "choice", "C", 0.0),
        ("<think>C</think>", "choice", "C", 0.0),
        ("<answer>C", "choice", "C", 0.0),
        ("<answer>C</answer><answer>B</answer>", "choice", "B", 0.0),
        ("<answer>C</answer> or A", "choice", "C", 0.0),
        ("<answer>No</answer>", "boolean", "false", 1.0),
        ("<answer>-42</answer>", "math", "42", 0.0),
        ("<answer>5 or 6</answer>", "math", "5", 0.0),
        ("<answer>0.125</answer>", "math", "0.1250", 1.0),
    ],
)
def test_t4_reward(response, mode, gold, expected):
    reward = compute_score("t4_math", response, gold, {"reward_type": mode})
    assert reward["score"] == reward["acc"] == expected


def test_equivalent_fraction_in_verl_reward_thread():
    pytest.importorskip("math_verify")
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(compute_score, "t4_math", "<answer>0.125</answer>",
                             r"\frac{1}{8}", {"reward_type": "math"})
        assert future.result()["acc"] == 1


def test_exclusion_uses_question_without_choices_and_decoded_pixels():
    pytest.importorskip("pyarrow")
    image = pytest.importorskip("PIL.Image")
    from dual_track_opd.training.t4_exclusions import Exclusions, image_keys, question_key

    original = "<image>\nQuestion: Which number is written next to the small triangle at the left?"
    first = question_key(original + "\nA. 1\nB. 2")
    second = question_key(original + "\nA. 8\nB. 9")
    source = image.new("RGB", (32, 32), "gray")
    png = BytesIO()
    bmp = BytesIO()
    source.save(png, format="PNG")
    source.save(bmp, format="BMP")
    hashes = image_keys(png.getvalue())
    exclusion = Exclusions()
    exclusion.add(first, [hashes])
    assert exclusion.match(second, []) == "question"
    assert exclusion.match("other text", [image_keys(bmp.getvalue())]) == "image"
    payload, pixels, near = hashes
    assert exclusion.match("other text", [(b"other", b"other", near ^ 5)]) == "near_image"


def test_recipe_and_overrides_keep_dapo_active_only_on_v1(tmp_path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("PIL")
    from dual_track_opd.training.t4_launch import CHECKPOINT_OVERRIDE, RECIPE, STATE_AND_EXPORT, TRAINING_STATE, overrides

    recipe = yaml.safe_load(RECIPE.read_text())
    totals = {name: sum(sum(groups.values()) for groups in source.values())
              for name, source in recipe["data"]["quotas"].items()}
    assert totals == {"math": 8000, "comprehensive": 7000}
    files = {"train": ["/tmp/targeted train.parquet"], "validation": ["/tmp/validation.parquet"]}
    dapo = overrides(recipe["training"], files, tmp_path, tmp_path, "full", "dapo", 8)
    grpo = overrides(recipe["training"], files, tmp_path, tmp_path, "full", "grpo", 8)
    assert "trainer.use_v1=true" in dapo and "algorithm.filter_groups.enable=true" in dapo
    assert "trainer.use_v1=false" in grpo and "algorithm.filter_groups.enable=false" in grpo
    assert 'data.train_files=["/tmp/targeted train.parquet"]' in dapo
    assert "trainer.total_training_steps=300" in dapo
    assert f'trainer.default_local_dir="{tmp_path / "checkpoints"}"' in dapo
    rolling = overrides(recipe["training"], files, tmp_path, tmp_path, "full", "dapo", 8, rolling=True)
    smoke = overrides(recipe["training"], files, tmp_path, tmp_path, "smoke", "dapo", 8, rolling=True)
    assert f"{CHECKPOINT_OVERRIDE}={json.dumps(TRAINING_STATE)}" in rolling
    assert f"{CHECKPOINT_OVERRIDE}={json.dumps(STATE_AND_EXPORT)}" in smoke
    assert "trainer.save_freq=50" in rolling and "trainer.test_freq=50" in rolling
    assert "trainer.save_freq=2" in smoke


def test_rolling_full_resume_allows_checkpoint_layout_and_cadence_changes():
    pytest.importorskip("pyarrow")
    from dual_track_opd.training.t4_launch import CHECKPOINT_OVERRIDE, STATE_AND_EXPORT, TRAINING_STATE, resume_matches

    def receipt(contents, *, batch_size=64, save_freq=5, test_freq=25):
        config = {
            "actor_rollout_ref": {"actor": {"checkpoint": {"save_contents": contents, "load_contents": contents}}},
            "data": {"train_batch_size": batch_size},
            "trainer": {"save_freq": save_freq, "test_freq": test_freq},
        }
        return {"argv": ["python", f"{CHECKPOINT_OVERRIDE}={json.dumps(contents)}",
                         f"trainer.save_freq={save_freq}", f"trainer.test_freq={test_freq}"],
                "resolved_config": yaml.safe_dump(config), "manifest_sha256": "pinned"}

    previous, current = receipt(STATE_AND_EXPORT), receipt(TRAINING_STATE)
    assert resume_matches(previous, current, rolling_full=True)
    assert not resume_matches(previous, current, rolling_full=False)
    assert not resume_matches(previous, receipt(TRAINING_STATE, batch_size=32), rolling_full=True)
    assert not resume_matches(previous, {**current, "manifest_sha256": "different"}, rolling_full=True)
    slower = receipt(TRAINING_STATE, save_freq=25)
    assert resume_matches(current, slower, rolling_full=True)
    assert resume_matches(previous, slower, rolling_full=True)
    assert not resume_matches(current, slower, rolling_full=False)
    assert not resume_matches(current, receipt(TRAINING_STATE, save_freq=25, test_freq=50), rolling_full=True)
    assert not resume_matches(current, {**slower, "argv": current["argv"]}, rolling_full=True)
    aligned = receipt(TRAINING_STATE, save_freq=50, test_freq=50)
    assert resume_matches(current, aligned, rolling_full=True)
    assert resume_matches(slower, aligned, rolling_full=True)
    assert not resume_matches(current, receipt(TRAINING_STATE, test_freq=50), rolling_full=True)


def test_export_is_verified_in_the_configured_checkpoint_directory(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    pytest.importorskip("pyarrow")
    pytest.importorskip("PIL")
    from dual_track_opd.training import t4_launch

    run_dir = tmp_path / "logs"
    checkpoint_dir = tmp_path / "persistent_checkpoints"
    export = checkpoint_dir / "global_step_2" / "actor" / "huggingface"
    source = tmp_path / "t4"
    for path in (source, export):
        path.mkdir(parents=True)
        (path / "config.json").write_text('{"model_type": "qwen3_vl"}')
        (path / "tokenizer_config.json").write_text("{}")
        (path / "model.safetensors").write_bytes(b"test weight")
    (source / "preprocessor_config.json").write_text("{}")
    processor = export / "processor_config.json"
    processor.write_text('{"processor_class": "Qwen3VLProcessor"}')
    with pytest.raises(ValueError, match="Missing tokenizer or image processor"):
        t4_launch.checkpoint_record(export)
    processor.write_text('{"image_processor": {"image_processor_type": "Qwen2VLImageProcessor"}}')
    original_record = t4_launch.checkpoint_record
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 8)))
    monkeypatch.setattr(t4_launch, "checkpoint_record", lambda path, **kwargs: original_record(path))
    monkeypatch.setattr(t4_launch, "version", lambda name: "0")
    monkeypatch.setattr(t4_launch.subprocess, "run", lambda *args, **kwargs: None)
    resolved = yaml.safe_dump({"trainer": {"default_local_dir": str(checkpoint_dir), "total_training_steps": 2}})

    assert t4_launch.execute(["training"], {}, run_dir, source, "data", resolved, 8) == export
    receipt = json.loads((run_dir / "completed.json").read_text())
    assert Path(receipt["export"]["path"]) == export
    assert receipt["step"] == 2


def test_data_reuse_binds_policy_and_shards_without_binding_training_hyperparameters(tmp_path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("PIL")
    from dual_track_opd.training.t4_data import data_policy_sha256
    from dual_track_opd.training.t4_exclusions import file_sha256
    from dual_track_opd.training.t4_launch import checked_files

    recipe_path = tmp_path / "recipe.yaml"
    recipe = {"data": {"seed": 1}, "training": {"learning_rate": 1.0}}
    manifest = {"version": "t4-targeted-rl-v1", "data_policy_sha256": data_policy_sha256(recipe["data"])}
    for split in ("train", "validation"):
        path = tmp_path / f"{split}.parquet"
        path.write_bytes(split.encode())
        manifest[split] = {"rows": 1, "files": [{"path": path.name, "rows": 1, "sha256": file_sha256(path)}]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))

    recipe["training"]["learning_rate"] = 0.25
    recipe_path.write_text(yaml.safe_dump(recipe))
    assert sorted(checked_files(tmp_path, recipe_path)[0]) == ["train", "validation"]

    recipe["data"]["seed"] = 2
    recipe_path.write_text(yaml.safe_dump(recipe))
    with pytest.raises(ValueError, match="data policy"):
        checked_files(tmp_path, recipe_path)

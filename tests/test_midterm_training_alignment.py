import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MIDTERM = ROOT / "docs/midterm_report_202611"
HANDOFF = MIDTERM / "rlsd_rlrt_reproduction_20261124"
SOURCE_RECIPE = HANDOFF / "configs/experiment_recipe.json"
ALIGNED_RECIPE = ROOT / "configs/experiment/midterm_grpo_aligned_20261125.json"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_rl_volume_and_step_units_are_matched() -> None:
    document = (MIDTERM / "training_alignment.md").read_text(encoding="utf-8")
    rows = {
        "T1 / GRPO": (30000, 400, 256, 256, 8),
        "T2 / Base hybrid": (30000, 400, 256, 256, 8),
        "T3 / post-MOPD hybrid": (15000, 400, 256, 256, 8),
        "T5 / post-SFT GRPO": (15000, 400, 256, 256, 8),
    }
    for arm, (records, steps, batch, mini_batch, rollouts) in rows.items():
        prompts = steps * batch
        trajectories = prompts * rollouts
        assert (prompts, trajectories) == (102400, 819200)
        assert steps * (batch // mini_batch) == 400
        expected = (
            f"| {arm} | {records:,} | {steps} | {batch} | {mini_batch} | "
            f"{rollouts} | {prompts:,} | {trajectories:,} | at most 400 |"
        )
        assert expected in document
    assert "global\nrollout steps and optimizer updates" in document
    assert "800/15000" not in document


def test_pr_recipe_retains_original_hybrid_cohort() -> None:
    recipe = load_json(SOURCE_RECIPE)
    common = recipe["common"]
    assert common["trainer.max_steps"] == 400
    assert common["data.rollout_batch_size"] == 256
    assert common["data.mini_rollout_batch_size"] == 256
    assert common["worker.actor.global_batch_size"] == 256
    assert common["worker.rollout.n"] == 8
    assert common["worker.actor.ppo_epochs"] == 1
    assert common["worker.actor.optim.lr"] == 1e-6
    assert common["worker.rollout.seed"] == 1
    assert common["opsd.grpo_opsd_mode"] == "hybrid"
    assert recipe["experiments"]["base_mix30k"]["rows_before_filter"] == 30000
    assert recipe["experiments"]["mopd_rstg15k"]["rows_before_filter"] == 15000
    assert 400 * 256 == 102400
    assert 400 * 256 * 8 == 819200


def test_aligned_grpo_public_fields_match_original_with_declared_runtime_boundaries() -> None:
    original = load_json(SOURCE_RECIPE)
    aligned = load_json(ALIGNED_RECIPE)
    assert aligned["datasets"] == original["datasets"]
    data_differences = {
        key: (original["data_policy"].get(key), value)
        for key, value in aligned["data_policy"].items()
        if original["data_policy"].get(key) != value
    }
    assert data_differences == {
        "val": (
            "ORIGINAL_INDEPENDENT_VALIDATION_ASSET_REQUIRED",
            "OWN_GEOMETRY3K_MONITOR_256_EXACT_ID_QUESTION_PAIR_IMAGE_EXCLUSION",
        ),
        "semantic_or_paraphrase_dedup": (None, False),
    }
    reference_only = {
        "reward_identity", "reward_source_status", "trainer.total_epochs",
        "trainer.save_limit",
        *(key for key in original["common"] if key.startswith("opsd.")),
    }
    resource_only = {
        "worker.actor.max_token_len_per_gpu",
        "worker.ref.max_token_len_per_gpu",
        "worker.rollout.max_num_batched_tokens",
        "worker.rollout.gpu_memory_utilization",
    }
    public_fields = set(original["common"]) - reference_only - resource_only
    assert public_fields <= set(aligned["common"])
    assert {key: aligned["common"][key] for key in public_fields} == {
        key: original["common"][key] for key in public_fields
    }
    assert {key: aligned["common"][key] for key in resource_only} == {
        key: original["common"][key] for key in resource_only
    }
    assert aligned["alignment_contract"]["t2_t3_algorithm"] == {
        "opsd.grpo_opsd_mode": "hybrid"
    }
    assert aligned["alignment_contract"]["t1_t5_algorithm"] == {
        "algorithm.adv_estimator": "grpo",
        "teacher_route": "not_configured",
        "norm_adv_by_std_in_grpo": True,
    }
    assert not any(key.startswith("opsd.") for key in aligned["common"])
    assert aligned["own_runtime"]["teacher_or_opsd_fields_enabled"] is False


def test_h200_resource_profile_does_not_increase_scientific_batch() -> None:
    recipe = load_json(ALIGNED_RECIPE)
    profile = recipe["own_runtime"]["h200_resource_profile"]
    assert profile["id"] == "h200_8x141gb_initial_unverified"
    assert profile["status"] == "PROPOSED_REQUIRES_GPU_SMOKE"
    assert profile["target"] == "8x NVIDIA H200 141GB"
    assert profile["nominal_token_budget_is_strict_microbatch_cap"] is False
    assert profile["reference_worker_active_without_kl"] is False
    assert profile["hydra_overrides"] == {
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu": 32768,
        "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu": 32768,
        "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu": 32768,
        "actor_rollout_ref.rollout.max_num_batched_tokens": 65536,
        "actor_rollout_ref.rollout.gpu_memory_utilization": 0.8,
    }
    common = recipe["common"]
    assert common["trainer.max_steps"] == 400
    assert common["data.rollout_batch_size"] == 256
    assert common["data.mini_rollout_batch_size"] == 256
    assert common["worker.actor.global_batch_size"] == 256
    assert common["worker.rollout.n"] == 8
    assert common["worker.actor.ppo_epochs"] == 1
    assert common["worker.rollout.gpu_memory_utilization"] == 0.6
    assert common["worker.actor.max_token_len_per_gpu"] == 8192
    assert "perf/max_memory_allocated_gb" in profile["verification_metrics"]
    assert "perf/max_memory_reserved_gb" in profile["verification_metrics"]


def test_preemptible_policy_changes_save_cadence_not_training_volume() -> None:
    recipe = load_json(ALIGNED_RECIPE)
    policy = recipe["own_runtime"]["preemptible_grpo_policy"]
    assert policy["full_save_freq"] == 25
    assert policy["full_validation_freq"] == 50
    assert policy["regular_rolling_keep"] == 1
    assert "one rolling regular" in recipe["own_runtime"]["checkpoint_policy"]
    assert "protected validation-best" in recipe["own_runtime"]["checkpoint_policy"]
    assert policy["smoke_save_and_validation_freq"] == 1
    assert policy["t5_sft_save_and_validation_freq"] == 100
    assert policy["verification"].startswith("VERIFIED_LOCALLY;")
    assert "complete" in policy["resume"] and "optimizer" in policy["resume"]
    assert "no tracker" in policy["restart"] and "never overwrites" in policy["restart"]
    assert recipe["common"]["trainer.save_freq"] == 50
    assert recipe["common"]["trainer.val_freq"] == 50
    assert recipe["common"]["trainer.max_steps"] == 400
    assert recipe["common"]["data.rollout_batch_size"] == 256
    assert recipe["common"]["worker.rollout.n"] == 8


def test_pairwise_data_and_initialization_contracts() -> None:
    original = load_json(SOURCE_RECIPE)["experiments"]
    aligned = load_json(ALIGNED_RECIPE)["experiments"]
    t1 = aligned["t1_base_grpo"]
    t2 = original["base_mix30k"]
    t3 = original["mopd_rstg15k"]
    t5 = aligned["t5_post_sft_grpo"]
    assert t1["comparison_arm"] == "T2"
    assert t5["comparison_arm"] == "T3"
    assert t1["datasets"] == t2["datasets"] == ["mopd15k", "rstg15k"]
    assert t5["datasets"] == t3["datasets"] == ["rstg15k"]
    assert t1["rows_before_filter"] == t2["rows_before_filter"] == 30000
    assert t5["rows_before_filter"] == t3["rows_before_filter"] == 15000
    assert t1["model"] == t2["model"] == t5["base_model"]
    assert t1["model_revision"] == t5["base_model_revision"]
    assert t2["model_revision"] == "RECORD_ACTUAL_DOWNLOADED_REVISION"
    assert t1["stage_sequence"] == ["Base", "GRPO"]
    assert t5["stage_sequence"] == ["Base", "SFT", "GRPO"]


def test_aligned_recipe_preserves_own_runtime_boundaries_and_prompt_protocol() -> None:
    recipe = load_json(ALIGNED_RECIPE)
    assert recipe["config_status"] == "OWN_RUNTIME_READY_FOR_GPU_SMOKE"
    assert recipe["execution_status"] == "NOT_LAUNCHED"
    assert set(recipe["run_blockers"]) == {
        "own_runtime_semantic_smoke",
        "base_checkpoint_equivalence",
        "t5_sft_parent",
    }
    for blocker in recipe["run_blockers"].values():
        assert blocker.startswith(("MISSING:", "REQUIRES_SERVER_VERIFICATION:"))
    runtime = recipe["own_runtime"]
    assert runtime["project"] == "Dual-Track-OPD"
    assert runtime["launcher"] == "scripts/hpc/run_midterm_aligned_grpo.sh"
    assert "/envs/va-opd-qwen35-v090-cu132-r595-v1/bin/python" in runtime["python"]
    assert "/backends/verl-qwen35-v090-cu132" in runtime["backend"]
    assert recipe["common"]["reward_identity"] == runtime["reward_version"] == "midterm-grpo-aligned-verifier-v2"
    assert recipe["common"]["reward_source_status"] == "OWN_IMPLEMENTED_AND_FULL_GOLD_WRONG_REPLAY_REQUIRED"
    assert recipe["data_policy"]["val"] == "OWN_GEOMETRY3K_MONITOR_256_EXACT_ID_QUESTION_PAIR_IMAGE_EXCLUSION"
    assert recipe["prompt_protocol"]["published_think_prompt_may_be_used_directly"] is False
    assert recipe["prompt_protocol"]["application_count"] == 1
    manifest = load_json(HANDOFF / "PACKAGE_SHA256.json")
    template = "reference_code/examples/visual_rl/format_prompt/unified.jinja"
    assert recipe["prompt_protocol"]["sha256"] == manifest[template]["sha256"]
    t5 = recipe["experiments"]["t5_post_sft_grpo"]
    assert t5["model"] == "RECORD_FINAL_SFT_PARENT_CHECKPOINT"
    assert t5["model_revision"] == "RECORD_IMMUTABLE_SFT_PARENT_REVISION"


def test_t5_sft_volume_uses_drop_last_accounting() -> None:
    document = (MIDTERM / "training_alignment.md").read_text(encoding="utf-8")
    sft = load_json(ALIGNED_RECIPE)["experiments"]["t5_post_sft_grpo"]["sft_volume_contract"]
    rows = sft["train_rows"]
    batch = sft["global_batch_size"]
    epochs = sft["total_epochs"]
    steps_per_epoch = rows // batch
    steps = steps_per_epoch * epochs
    assert sft["drop_last"] is True
    assert (rows, batch, epochs) == (148054, 64, 3)
    assert (steps_per_epoch, steps, rows % batch) == (2313, 6939, 22)
    assert steps == sft["planned_optimizer_updates"]
    assert steps * batch == sft["planned_example_consumptions"] == 444096
    assert rows % batch == sft["dropped_rows_per_epoch"]
    assert "6,939 global/optimizer steps" in document
    assert "444,096 consumed examples" in document


def test_handoff_package_manifest_matches_checked_out_bytes() -> None:
    records = load_json(HANDOFF / "PACKAGE_SHA256.json")
    actual_files = {
        path.relative_to(HANDOFF).as_posix()
        for path in HANDOFF.rglob("*")
        if path.is_file()
        and path.name != "PACKAGE_SHA256.json"
        and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    }
    assert set(records) == actual_files
    for name, record in records.items():
        content = (HANDOFF / name).read_bytes()
        assert len(content) == record["bytes"], name
        assert hashlib.sha256(content).hexdigest() == record["sha256"], name


def test_handoff_documents_only_self_contained_reference_tests() -> None:
    guide = (HANDOFF / "环境与数据准备.md").read_text(encoding="utf-8")
    assert (
        "python -m unittest test_hybrid_groups "
        "test_rlsd_rlrt_weights.WeightTests test_rlsd_rlrt_weights.ConfigTests"
    ) in guide
    assert "26" in guide
    assert "6" in guide
    assert "torch_functional.py" in guide
    assert "python -m unittest discover" not in guide

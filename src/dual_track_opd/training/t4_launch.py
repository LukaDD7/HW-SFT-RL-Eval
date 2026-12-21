"""Plan, inspect, or run T4 continuation through the installed veRL backend."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from importlib.metadata import version
from importlib.util import find_spec

import yaml

from . import t4_checkpoints
from .t4_data import RECIPE, data_policy_sha256
from .t4_exclusions import file_sha256

REPO = RECIPE.parents[2]
REWARD = Path(__file__).with_name("t4_reward.py").resolve()
CHECKPOINT_OVERRIDE = "actor_rollout_ref.actor.checkpoint.save_contents"
TRAINING_STATE = ["model", "optimizer", "extra"]
STATE_AND_EXPORT = [*TRAINING_STATE, "hf_model"]


def checked_files(data: Path, recipe: Path):
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    policy_hash = data_policy_sha256(yaml.safe_load(recipe.read_text())["data"])
    if manifest["version"] != "t4-targeted-rl-v1" or manifest["data_policy_sha256"] != policy_hash:
        raise ValueError("The mixture manifest and configured data policy differ")
    found = {}
    for split in ("train", "validation"):
        records = manifest[split]["files"]
        if not records or sum(row["rows"] for row in records) != manifest[split]["rows"]:
            raise ValueError(f"Incomplete manifest for {split}")
        files = []
        for row in records:
            path = (data / row["path"]).resolve()
            if not path.is_relative_to(data) or file_sha256(path) != row["sha256"]:
                raise ValueError(f"Dataset shard fails manifest integrity: {path}")
            files.append(str(path))
        found[split] = files
    return found, file_sha256(manifest_path)


def validate_checkpoint_metadata(checkpoint: Path):
    config = json.loads((checkpoint / "config.json").read_text())
    if config.get("model_type") != "qwen3_vl":
        raise ValueError(f"Expected a Qwen3-VL HF export: {checkpoint}")
    has_image_processor = (checkpoint / "preprocessor_config.json").is_file()
    processor_path = checkpoint / "processor_config.json"
    if not has_image_processor and processor_path.is_file():
        image_config = json.loads(processor_path.read_text()).get("image_processor")
        has_image_processor = isinstance(image_config, dict) and bool(image_config)
    if not has_image_processor or not (checkpoint / "tokenizer_config.json").is_file():
        raise ValueError(f"Missing tokenizer or image processor configuration: {checkpoint}")


def checkpoint_record(checkpoint: Path, *, digest=False, verify_tensors=False):
    validate_checkpoint_metadata(checkpoint)
    index_path = checkpoint / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text())["weight_map"]
        weights = set(index.values())
    else:
        weights = {"model.safetensors"}
    if not weights:
        raise ValueError(f"No weights in HF export: {checkpoint}")
    for name in weights:
        if Path(name).name != name or not (checkpoint / name).is_file() or not (checkpoint / name).stat().st_size:
            raise ValueError(f"Incomplete HF shard set: {checkpoint / name}")
    files = sorted({checkpoint / name for name in weights} | set(checkpoint.glob("*.json"))
                   | set(checkpoint.glob("*.jinja")) | set(checkpoint.glob("*.txt")))
    if digest or verify_tensors:
        from safetensors import safe_open

        for name in weights:
            with safe_open(checkpoint / name, framework="pt", device="cpu") as weights_file:
                actual_keys = set(weights_file.keys())
                if not actual_keys or (index_path.is_file() and actual_keys != {key for key, file in index.items() if file == name}):
                    raise ValueError(f"Wrong tensor index in {checkpoint / name}")
    return {"path": str(checkpoint), "files": {p.name: file_sha256(p) if digest else p.stat().st_size for p in files}}


def overrides(recipe, files, checkpoint, output, mode, algorithm, gpus, *, checkpoint_dir=None, rolling=False):
    phase = recipe[mode]
    checkpoint_contents = TRAINING_STATE if rolling and mode == "full" else STATE_AND_EXPORT
    values = {
        "algorithm.adv_estimator": "grpo",
        "algorithm.norm_adv_by_std_in_grpo": True,
        "algorithm.use_kl_in_reward": False,
        "algorithm.filter_groups.enable": algorithm == "dapo",
        "algorithm.filter_groups.metric": "acc",
        "algorithm.filter_groups.max_inflight_gen_batches": 1,
        "data.train_files": files["train"],
        "data.val_files": files["validation"],
        "data.train_max_samples": 512 if mode == "smoke" else -1,
        "data.val_max_samples": phase["validation_prompts"],
        "data.train_batch_size": phase["batch"],
        "data.max_prompt_length": recipe["prompt_tokens"],
        "data.max_response_length": recipe["response_tokens"],
        "data.filter_overlong_prompts": True,
        "data.filter_overlong_prompts_workers": 8,
        "data.truncation": "error",
        "data.shuffle": True,
        "data.seed": recipe["seed"],
        "data.image_key": "images",
        "data.image_patch_size": 16,
        "+data.mm_processor_kwargs.min_pixels": recipe["min_pixels"],
        "+data.mm_processor_kwargs.max_pixels": recipe["max_pixels"],
        "actor_rollout_ref.model.path": str(checkpoint),
        "actor_rollout_ref.model.use_remove_padding": True,
        "actor_rollout_ref.model.enable_gradient_checkpointing": True,
        "actor_rollout_ref.model.use_fused_kernels": False,
        "actor_rollout_ref.actor.strategy": "fsdp2",
        "actor_rollout_ref.actor.use_dynamic_bsz": True,
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu": 32768,
        "actor_rollout_ref.actor.ppo_mini_batch_size": phase["batch"],
        "actor_rollout_ref.actor.ppo_epochs": 1,
        "actor_rollout_ref.actor.clip_ratio_low": recipe["clip_low"],
        "actor_rollout_ref.actor.clip_ratio_high": recipe["clip_high"],
        "actor_rollout_ref.actor.clip_ratio_c": 3.0,
        "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
        "actor_rollout_ref.actor.policy_loss.loss_mode": "vanilla",
        "actor_rollout_ref.actor.use_kl_loss": False,
        "actor_rollout_ref.actor.entropy_coeff": 0.0,
        "actor_rollout_ref.actor.optim.lr": recipe["learning_rate"],
        "actor_rollout_ref.actor.optim.lr_warmup_steps": min(recipe["warmup_steps"], phase["steps"] - 1),
        "actor_rollout_ref.actor.optim.lr_scheduler_type": "constant",
        "actor_rollout_ref.actor.optim.weight_decay": 0.01,
        "actor_rollout_ref.actor.optim.clip_grad": 1.0,
        "actor_rollout_ref.actor.use_torch_compile": False,
        CHECKPOINT_OVERRIDE: checkpoint_contents,
        "actor_rollout_ref.rollout.name": "vllm",
        "actor_rollout_ref.rollout.tensor_model_parallel_size": 1,
        "actor_rollout_ref.rollout.gpu_memory_utilization": 0.75,
        "actor_rollout_ref.rollout.max_num_batched_tokens": 49152,
        "actor_rollout_ref.rollout.n": recipe["rollouts"],
        "actor_rollout_ref.rollout.temperature": 1.0,
        "actor_rollout_ref.rollout.top_p": 1.0,
        "actor_rollout_ref.rollout.top_k": -1,
        "actor_rollout_ref.rollout.seed": recipe["seed"],
        "actor_rollout_ref.rollout.val_kwargs.do_sample": False,
        "actor_rollout_ref.rollout.val_kwargs.n": 1,
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz": True,
        "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu": 32768,
        "reward.custom_reward_function.path": f"file://{REWARD}",
        "reward.custom_reward_function.name": "compute_score",
        "trainer.use_v1": algorithm == "dapo",
        "trainer.v1.trainer_mode": "sync",
        "trainer.nnodes": 1,
        "trainer.n_gpus_per_node": gpus,
        "trainer.project_name": "t4_targeted_rl",
        "trainer.experiment_name": f"{algorithm}_{mode}",
        "trainer.logger": ["console"],
        "trainer.default_local_dir": str(checkpoint_dir or output / "checkpoints"),
        "trainer.total_epochs": 16,
        "trainer.total_training_steps": phase["steps"],
        "trainer.save_freq": phase["save_every"],
        "trainer.max_actor_ckpt_to_keep": None if rolling else 2,
        "trainer.test_freq": phase["validate_every"],
        "trainer.val_before_train": True,
        "trainer.resume_mode": "auto",
        "trainer.rollout_data_dir": str(output / "rollouts") if mode == "smoke" else None,
        "trainer.validation_data_dir": str(output / "validation"),
    }
    return [f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in values.items()]


def training_environment():
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(REPO / "src"), env.get("PYTHONPATH"))))
    env.setdefault("NCCL_NVLS_ENABLE", "0")
    env.setdefault("OMP_NUM_THREADS", "1")
    if cuda := env.get("CUDA_HOME"):
        toolkit = Path(cuda)
        env["PATH"] = os.pathsep.join((str(toolkit / "bin"), env["PATH"]))
        libraries = [toolkit / "lib", toolkit / "lib64", toolkit / "targets/x86_64-linux/lib"]
        if torch := find_spec("torch"):
            libraries.append(Path(torch.origin).parent / "lib")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (*map(str, libraries), env.get("LD_LIBRARY_PATH"))))
    return env


def compose(command, env):
    output = subprocess.run(command[:3] + ["--cfg", "job", "--resolve"] + command[3:], env=env,
                            text=True, stdout=subprocess.PIPE, check=True)
    return output.stdout


def inspect_inputs(files, checkpoint, resolved):
    import torch
    from omegaconf import OmegaConf
    from pyarrow.parquet import ParquetFile
    from verl.utils import hf_processor, hf_tokenizer
    from verl.utils.dataset.rl_dataset import RLHFDataset

    # Filtering already parallelizes over dataset workers.
    torch.set_num_threads(1)
    tokenizer = hf_tokenizer(str(checkpoint), trust_remote_code=False)
    processor = hf_processor(str(checkpoint), trust_remote_code=False)
    if processor is None:
        raise ValueError("veRL did not load a multimodal processor")
    config = OmegaConf.create(resolved).data
    for split, limit in (("train", config.train_max_samples), ("validation", config.val_max_samples)):
        available = sum(ParquetFile(path).metadata.num_rows for path in files[split])
        expected = min(limit, available) if limit > 0 else available
        dataset = RLHFDataset(files[split], tokenizer, config, processor=processor, max_samples=limit)
        kept = len(dataset)
        print(f"{split}: backend kept {kept} of {expected} sampled rows", flush=True)
        if kept == 0:
            raise ValueError(f"No usable prompts in {split}")


def resume_matches(previous, current, *, rolling_full):
    if previous == current:
        return True
    if not rolling_full:
        return False

    previous_config = yaml.safe_load(previous["resolved_config"])
    current_config = yaml.safe_load(current["resolved_config"])
    argv = previous["argv"].copy()

    # The older writer duplicated the model as an HF export in every save.
    # FSDP model, optimizer, RNG and dataloader state are identical across the two layouts.
    legacy = f"{CHECKPOINT_OVERRIDE}={json.dumps(STATE_AND_EXPORT)}"
    compact = f"{CHECKPOINT_OVERRIDE}={json.dumps(TRAINING_STATE)}"
    if legacy in argv and compact in current["argv"]:
        options = previous_config["actor_rollout_ref"]["actor"]["checkpoint"]
        for key in ("save_contents", "load_contents"):
            if options[key] != STATE_AND_EXPORT:
                return False
            options[key] = TRAINING_STATE
        argv[argv.index(legacy)] = compact

    # Keep validation on the checkpoint boundary when both intervals move together.
    previous_trainer = previous_config.get("trainer", {})
    current_trainer = current_config.get("trainer", {})
    save_frequency = current_trainer.get("save_freq")
    intervals = ["save_freq"]
    if save_frequency != previous_trainer.get("save_freq") and current_trainer.get("test_freq") == save_frequency:
        intervals.append("test_freq")
    for key in intervals:
        old_frequency = previous_trainer.get(key)
        new_frequency = current_trainer.get(key)
        if old_frequency == new_frequency:
            continue
        old_arg = f"trainer.{key}={old_frequency}"
        new_arg = f"trainer.{key}={new_frequency}"
        if old_arg not in argv or new_arg not in current["argv"]:
            return False
        argv[argv.index(old_arg)] = new_arg
        previous_trainer[key] = new_frequency

    if argv == previous["argv"] or previous_config != current_config:
        return False
    migrated = {**previous, "argv": argv, "resolved_config": current["resolved_config"]}
    return migrated == current


def execute(command, env, output, checkpoint, manifest_sha, resolved, gpus, *, rolling=False):
    import torch

    if torch.cuda.device_count() != gpus:
        raise ValueError(f"Expected {gpus} visible GPUs, found {torch.cuda.device_count()}")
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((output / ".lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trainer = yaml.safe_load(resolved)["trainer"]
        checkpoint_dir = Path(trainer["default_local_dir"])
        requested = trainer["total_training_steps"]
        if rolling:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            disk_lock = stack.enter_context((checkpoint_dir / ".training.lock").open("a"))
            fcntl.flock(disk_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = output / "launch.json"
        identity = {"argv": command, "checkpoint": checkpoint_record(checkpoint, digest=True),
                    "manifest_sha256": manifest_sha, "verifier_sha256": file_sha256(REWARD),
                    "versions": {name: version(name) for name in ("verl", "vllm", "torch", "transformers", "math-verify")},
                    "resolved_config": resolved}
        rolling_full = rolling and trainer["experiment_name"] == "dapo_full"
        if receipt.exists() and not resume_matches(json.loads(receipt.read_text()), identity, rolling_full=rolling_full):
            raise ValueError(f"Resume inputs changed. Choose a fresh run directory: {output}")
        if (output / "completed.json").exists():
            raise ValueError(f"Training already completed: {output}")
        if rolling:
            owner = checkpoint_dir / "run.json"
            run = {"output": str(output), "manifest_sha256": manifest_sha}
            if owner.is_file():
                if json.loads(owner.read_text()) != run:
                    raise ValueError(f"Checkpoint directory belongs to another run: {checkpoint_dir}")
            else:
                if any(path.name != ".training.lock" for path in checkpoint_dir.iterdir()):
                    raise ValueError(f"Expected a new rolling checkpoint directory: {checkpoint_dir}")
                t4_checkpoints.write_json(owner, run)
            resumed = t4_checkpoints.prepare_resume(checkpoint_dir, gpus)
            print(f"Resume checkpoint step: {resumed}", flush=True)
        temp = receipt.with_suffix(".tmp")
        temp.write_text(json.dumps(identity, indent=2) + "\n")
        temp.replace(receipt)
        (output / "resolved.yaml").write_text(resolved)
        log = output / "train.log"
        print(f"Training log: {log}", flush=True)
        with log.open("a") as stream:
            subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        folder = checkpoint_dir / f"global_step_{requested}"
        if rolling:
            if t4_checkpoints.latest_step(checkpoint_dir) != requested:
                raise ValueError(f"Training did not publish the final checkpoint at step {requested}")
            t4_checkpoints.verify_training_state(folder, gpus)
            if rolling_full and not t4_checkpoints.best_validation(checkpoint_dir):
                raise ValueError(f"Training did not record a validation-best checkpoint: {checkpoint_dir}")
            record = t4_checkpoints.export_checkpoint(folder)
        else:
            record = checkpoint_record(folder / "actor" / "huggingface")
        completed = output / "completed.json"
        temp = completed.with_suffix(".tmp")
        temp.write_text(json.dumps({"step": requested, "export": record}, indent=2) + "\n")
        temp.replace(completed)
        return Path(record["path"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=RECIPE)
    for name in ("data", "checkpoint", "run-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, help="Persistent output for training checkpoints")
    parser.add_argument("--rolling-checkpoints", action="store_true",
                        help="Write serialized FSDP saves with project-volume latest/best retention")
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--algorithm", choices=("dapo", "grpo"), default="dapo")
    parser.add_argument("--gpus", type=int, default=8)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true")
    action.add_argument("--inspect", action="store_true", help="Run the backend's CPU prompt and image filter")
    args = parser.parse_args()
    recipe = yaml.safe_load(args.recipe.read_text())["training"]
    if args.gpus <= 0 or recipe[args.mode]["batch"] % args.gpus:
        parser.error("The number of GPUs must divide the prompt batch")
    if args.rolling_checkpoints:
        if args.algorithm != "dapo" or args.checkpoint_root is None:
            parser.error("Rolling checkpoints require DAPO and --checkpoint-root")
        save_every = recipe[args.mode]["save_every"]
        validate_every = recipe[args.mode]["validate_every"]
        if save_every <= 0 or validate_every <= 0 or validate_every % save_every:
            parser.error("Every validation step must also save a rolling checkpoint")
    checkpoint = args.checkpoint.resolve()
    checkpoint_record(checkpoint)
    files, manifest_sha = checked_files(args.data.resolve(), args.recipe)
    phase = Path(args.algorithm) / args.mode
    output = args.run_root.resolve() / phase
    checkpoint_dir = args.checkpoint_root.resolve() / phase / "checkpoints" if args.checkpoint_root else None
    command = [sys.executable, "-m", "verl.trainer.main_ppo"]
    command += overrides(recipe, files, checkpoint, output, args.mode, args.algorithm, args.gpus,
                         checkpoint_dir=checkpoint_dir, rolling=args.rolling_checkpoints)
    env = training_environment()
    if args.rolling_checkpoints:
        verl_source = find_spec("verl")
        if verl_source is None or verl_source.origin is None:
            parser.error("Rolling checkpoints require the pinned veRL checkout")
        overlay = t4_checkpoints.prepare_backend(
            Path(verl_source.origin).resolve().parent, args.run_root.resolve(),
            REPO / "patches" / "verl_t4_project_checkpoints.patch",
        )
        env["PYTHONPATH"] = os.pathsep.join((str(overlay), env["PYTHONPATH"]))
    resolved = compose(command, env)
    if args.execute:
        print(execute(command, env, output, checkpoint, manifest_sha, resolved, args.gpus,
                      rolling=args.rolling_checkpoints))
    elif args.inspect:
        os.environ.update({key: env[key] for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")})
        inspect_inputs(files, checkpoint, resolved)
    else:
        print(shlex.join(command))


if __name__ == "__main__":
    main()

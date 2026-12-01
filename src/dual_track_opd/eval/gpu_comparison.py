"""Measure matched two-GPU and eight-GPU Think B6 runs on one allocated node."""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean
from threading import Event

from .benchmark_suite import load_suite
from .gpu_resources import resolve_gpu_ids
from .midterm_b6_followup import GROUPS, REMI_FULL_ROWS, SEEDS, SMOKE_ROWS, _load_json, _option


def _gpu_snapshot(devices: tuple[str, ...]) -> list[tuple[str, str, str, int, int]]:
    result = subprocess.run([
        "nvidia-smi", f"--id={','.join(devices)}",
        "--query-gpu=index,uuid,name,utilization.gpu,memory.used",
        "--format=csv,noheader,nounits",
    ], check=True, capture_output=True, text=True, timeout=5)
    return [
        (index.strip(), uuid.strip(), name.strip(), int(utilization), int(memory))
        for index, uuid, name, utilization, memory in csv.reader(result.stdout.splitlines())
    ]


def _sample_gpus(devices: tuple[str, ...], path: Path, stop: Event) -> dict:
    readings: dict[str, list] = {}
    started = time.monotonic()
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("elapsed_seconds", "index", "uuid", "name", "utilization_percent", "memory_mib"))
        while True:
            snapshot = _gpu_snapshot(devices)
            if len(snapshot) != len(devices) or len({sample[1] for sample in snapshot}) != len(devices):
                raise ValueError("nvidia-smi did not report every allocated GPU")
            for index, uuid, name, utilization, memory in snapshot:
                readings.setdefault(uuid, []).append((index, name, utilization, memory))
                writer.writerow((round(time.monotonic() - started, 3), index, uuid, name, utilization, memory))
            handle.flush()
            if stop.wait(1):
                break
    return {
        uuid: {
            "index": samples[0][0], "name": samples[0][1], "samples": len(samples),
            "active_samples": sum(utilization > 0 for _, _, utilization, _ in samples),
            "mean_utilization_percent": fmean(sample[2] for sample in samples),
            "peak_sampled_memory_mib": max(sample[3] for sample in samples),
        }
        for uuid, samples in readings.items()
    }


def _sample_evidence(path: Path, id_key: str, expected: int, budget: int) -> dict:
    ids = set()
    output_tokens = capped = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = row.get(id_key)
            if not isinstance(sample_id, (str, int)) or str(sample_id) in ids:
                raise ValueError(f"Missing or duplicate sample ID in {path}: {sample_id!r}")
            ids.add(str(sample_id))
            if id_key == "sample_id":
                if row.get("error") or row.get("thinking_protocol", {}).get("mode") != "think":
                    raise ValueError(f"Invalid Think replay row in {path}: {sample_id}")
                tokens = int((row.get("usage") or {}).get("completion_tokens") or 0)
                capped += row.get("finish_reason") == "length" or tokens >= budget
            else:
                counts = row.get("token_counts") or [{}]
                tokens = int((counts[0] or {}).get("output_tokens") or 0)
                capped += tokens >= budget
            output_tokens += tokens
    if len(ids) != expected or expected < 1:
        raise ValueError(f"Expected {expected} unique samples in {path}, found {len(ids)}")
    return {
        "samples": len(ids),
        "sample_ids_sha256": hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest(),
        "output_tokens": output_tokens,
        "truncated_or_at_cap": capped,
    }


def _engine_tokens(metrics: Path, devices: tuple[str, ...]) -> dict[str, int]:
    tokens = dict.fromkeys(devices, 0)
    for line in metrics.read_text(encoding="utf-8").splitlines():
        if not line.startswith("vllm:generation_tokens_total{"):
            continue
        labels, count = line.split("}", 1)
        engine = re.search(r'\bengine="(\d+)"', labels)
        if engine is None or int(engine[1]) >= len(devices):
            raise ValueError(f"Unexpected vLLM engine in {metrics}: {labels}")
        tokens[devices[int(engine[1])]] += int(float(count.strip()))
    return tokens


def audit_profile(repo: Path, output: Path, run_name: str, checkpoint: Path, limit: int) -> dict:
    evidence = {}
    for group in GROUPS:
        suite = load_suite(repo / group.config)
        run_dir = output / f"{run_name}{group.suffix}"
        manifest = _load_json(run_dir / "run_manifest.json")
        if (
            manifest.get("thinking_protocol", {}).get("mode") != "think"
            or Path(manifest["checkpoint_path"]).resolve() != checkpoint
            or manifest.get("returncode") != 0
            or manifest.get("judge_policy") != group.judge_policy
            or manifest.get("repeat_count") != len(SEEDS)
            or manifest.get("protocol") != "avg@4"
            or manifest.get("sampling_temperature") != 1.0
            or manifest.get("requested_benchmarks") != list(group.benchmarks)
        ):
            raise ValueError(f"Unexpected Think benchmark profile in {run_dir}")
        records = {record["benchmark_id"]: record for record in manifest["runs"]}
        if len(manifest["runs"]) != len(group.benchmarks) or set(records) != set(group.benchmarks):
            raise ValueError(f"Duplicate or missing benchmarks in {run_dir}")
        for benchmark, record in records.items():
            spec = suite.benchmarks[benchmark]
            commands = record["command"]
            if (
                record["status"] != "completed" or record["max_new_tokens"] != spec.max_new_tokens
                or len(commands) != len(SEEDS)
            ):
                raise ValueError(f"Incomplete generation records for {benchmark}")
            if spec.runner == "replay_openai":
                exact = _load_json(run_dir / "remi_avg4.json")
                expected_replay = min(limit, REMI_FULL_ROWS)
                if (
                    exact.get("mode") != "exact"
                    or exact.get("metric") != "exact_accuracy_full_denominator"
                    or exact.get("row_counts") != [expected_replay] * len(SEEDS)
                ):
                    raise ValueError(f"Missing exact ReMI aggregate in {run_dir}")
            for repeat, seed in enumerate(SEEDS):
                command = commands[repeat]
                if int(_option(command, "--seed")) != seed or float(_option(command, "--limit")) != limit:
                    raise ValueError(f"Wrong seed or sample limit for {benchmark}/{repeat}")
                if spec.runner == "replay_openai":
                    path = run_dir / "replay" / f"{benchmark}.repeat_{repeat}.jsonl"
                    result = _sample_evidence(path, "sample_id", expected_replay, spec.max_new_tokens)
                else:
                    results = list((run_dir / "lmms" / benchmark / f"repeat_{repeat}").rglob("*_results.json"))
                    if len(results) != 1:
                        raise ValueError(f"Expected one result file for {benchmark}/{repeat}")
                    counts = _load_json(results[0])["n-samples"][spec.task]
                    expected = min(limit, int(counts["original"]))
                    samples = list(results[0].parent.glob(f"*_samples_{spec.task}.jsonl"))
                    if len(samples) != 1 or int(counts["effective"]) != expected:
                        raise ValueError(f"Wrong sample file or count for {benchmark}/{repeat}")
                    result = _sample_evidence(samples[0], "doc_id", expected, spec.max_new_tokens)
                evidence[f"{benchmark}/{seed}"] = result
    return evidence


def _run_profile(repo: Path, destination: Path, checkpoint: Path, devices: tuple[str, ...], limit: int) -> dict:
    destination.mkdir()
    issue_smoke = limit == SMOKE_ROWS
    environment = dict(
        os.environ, EVAL_CKPT=str(checkpoint), DTOPD_EVAL_ROOT=str(destination),
        HW_EVAL_LOG_DIR=str(destination / "servers"), EVAL_RUN_NAME="b6_think",
        EVAL_CAPTURE_SERVER_METRICS="1",
        EVAL_GPU_IDS=",".join(devices), EVAL_LIMIT=str(limit), SFT_RL_LIMIT=str(limit),
        EVAL_SMOKE=str(int(issue_smoke)), SFT_RL_SMOKE=str(int(issue_smoke)),
    )
    environment.pop("SFT_RL_MAX_NEW_TOKENS_OVERRIDE", None)
    environment.pop("HW_EVAL_JUDGED_SIDECAR_WORKER", None)
    # Both scripts use the same explicitly selected checkpoint and cache.
    environment["HW_EVAL_ROOT"] = str(repo)
    command = ["bash", "scripts/eval/run_pinned_eval.sh", "--protocol", "b6-mixed", "--think-mode", "think"]
    stop = Event()
    with ThreadPoolExecutor(max_workers=1) as executor, (destination / "eval.log").open("x") as log:
        sampler = executor.submit(_sample_gpus, devices, destination / "nvidia-smi.csv", stop)
        started = time.monotonic()
        try:
            result = subprocess.run(command, cwd=repo, env=environment, stdout=log, stderr=subprocess.STDOUT)
        finally:
            elapsed = time.monotonic() - started
            stop.set()
        gpu = sampler.result()
    if result.returncode:
        raise RuntimeError(f"{len(devices)}-GPU evaluation returned {result.returncode}. See {destination / 'eval.log'}")
    run_name = "b6_think_smoke" if issue_smoke else "b6_think"
    evidence = audit_profile(repo, destination, run_name, checkpoint, limit)
    server_tokens = {
        stage: _engine_tokens(destination / "servers" / f"{log_prefix}_{run_name}.log.metrics", allocation)
        for stage, log_prefix, allocation in (
            ("v2_generation", "v2_bench_eval_server", devices),
            ("v1_generation", "sftrl_bench_eval_server", devices[:-1]),
            ("v1_judging", "sftrl_bench_judge_server", devices[-1:]),
        )
    }
    completed_gpu_work = all(value > 0 for stage in server_tokens.values() for value in stage.values())
    samples = sum(record["samples"] for record in evidence.values())
    output_tokens = sum(record["output_tokens"] for record in evidence.values())
    return {
        "command": command, "checkpoint": str(checkpoint), "gpu_ids": list(devices), "gpus": gpu,
        "elapsed_seconds": elapsed, "samples": samples, "samples_per_second": samples / elapsed,
        "output_tokens_per_second": output_tokens / elapsed, "benchmark_repeats": evidence,
        "vllm_generated_tokens_by_gpu": server_tokens, "all_gpu_roles_generated": completed_gpu_work,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=128, help="Rows per task and repeat in the timed runs.")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[3]
    checkpoint = args.checkpoint.resolve()
    output = args.output.resolve()
    devices = resolve_gpu_ids(os.environ)
    if len(devices) != 8 or args.limit <= SMOKE_ROWS:
        parser.error("The comparison requires exactly eight allocated GPUs and a timed limit above the smoke limit")
    if not (checkpoint / "config.json").is_file() or output.is_relative_to(repo):
        parser.error("Use a local Hugging Face checkpoint and an output directory outside the repository")
    _gpu_snapshot(devices)
    output.mkdir(parents=True, exist_ok=False)
    profiles = {"2gpu": (devices[0], devices[-1]), "8gpu": devices}
    for name, allocation in profiles.items():
        print(f"Starting {name} Think smoke", flush=True)
        _run_profile(repo, output / f"{name}_smoke", checkpoint, allocation, SMOKE_ROWS)
    measurements = {}
    for name, allocation in profiles.items():
        print(f"Starting {name} Think throughput run with {args.limit} rows per task and seed", flush=True)
        measurements[name] = _run_profile(repo, output / name, checkpoint, allocation, args.limit)
    two, eight = measurements["2gpu"], measurements["8gpu"]
    for key, record in eight["benchmark_repeats"].items():
        if record["sample_ids_sha256"] != two["benchmark_repeats"][key]["sample_ids_sha256"]:
            raise ValueError(f"GPU profiles used different samples for {key}")
    all_cards_active = eight["all_gpu_roles_generated"]
    report = {
        "protocol": "b6-mixed", "think_mode": "think", "seeds": list(SEEDS), "limit": args.limit,
        "profiles": measurements, "speedup": two["elapsed_seconds"] / eight["elapsed_seconds"],
        "eight_gpus_active": all_cards_active, "acceptance_pass": all_cards_active and eight["elapsed_seconds"] < two["elapsed_seconds"],
    }
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(output / "comparison.json")
    if not report["acceptance_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

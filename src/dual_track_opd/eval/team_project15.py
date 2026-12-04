"""Run the team Project15 Think protocol from a single H200 allocation."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import signal
import socket
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock

import yaml

from .answer_extraction import extract_answer_tag, final_answer_text
from .benchmark_suite import BenchmarkSpec, SuiteConfig, build_command, load_suite, validate_checkpoint_identity
from .gpu_resources import resolve_gpu_ids
from .parallel_judge import REASONING_TAGS
from .project_summary import _result_jsons, _summarize_lmms
from .response_journal import ResponseJournal, validate_completion
from .runtime_preflight import validate_cuda_toolchain, validate_protocol_assets
from .team_runtime import PauseEvaluation, process, visible_h200, wait_for_server
from .thinking_adapter import (
    TEAM_PROTOCOL_ENV, apply_environment, build_chat_template, load_chat_template, protocol_record,
    render_probe, verify_server_template,
)

REPO = Path(__file__).resolve().parents[3]
PROTOCOL_FILE = REPO / "configs/eval/project15_think_seed43.yaml"
SUITES = {
    "v1": "project_vision_opd.yaml",
    "v2": "project_vision_opd_v2.yaml",
    "offline": "project_vision_opd_v1_offline.yaml",
}
MODEL_ALIAS = "team-eval-model"
PERCENT_METRICS = {"mmbench", "mathvista", "mmvet"}
HUB_INPUTS = {
    "MMMU-Pro": ("MMMU--MMMU_Pro", "563f3e84bb3b90893083a1f039cfa13077f2302b", ("standard (10 options)/test-*.parquet",)),
    "MMBench": ("lmms-lab--MMBench", "56ba1af8954932c4804bd3f522e05ed96e63b654", ("en/dev-*.parquet",)),
    "MathVerse": ("CaraJ--MathVerse-lmmseval", "8479d5e87785a3274da612e169d942c3d972b7fe", ("testmini.parquet",)),
    "GQA": ("lmms-lab--GQA", "a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8",
            ("testdev_balanced_instructions/testdev-*.parquet", "testdev_balanced_images/testdev-*.parquet")),
    "DynaMath": ("kcz358--DynaMath", "c72be604052511aa6f2e94164139f8a2e801bd33", ("data/test-*.parquet",)),
    "ViewSpatial": ("oscarqjh--ViewSpatial_lmmseval", "6ecd92cea06a56231ea1f66602c4bd8af5327089", ("data/test-*.parquet",)),
}


@dataclass(frozen=True)
class Work:
    stage: str
    spec: BenchmarkSpec
    suite: SuiteConfig
    rows: int
    offset: int | None
    limit: int | None

    @property
    def needs_judge(self):
        return self.spec.judge_required or self.spec.benchmark_id == "mv_math"

    @property
    def name(self):
        return self.spec.benchmark_id

    def directory(self, root):
        return root / self.stage / self.name / (f"{self.offset:06d}" if self.offset is not None else "full")


def select_stages(protocol, stages):
    if not stages:
        return protocol
    if len(stages) != len(set(stages)) or any(stage not in protocol["stages"] for stage in stages):
        raise ValueError(f"Stages must be distinct and selected from {list(protocol['stages'])}")
    return protocol | {"stages": {stage: protocol["stages"][stage] for stage in stages}}


def plan(protocol, *, workers, assets, smoke=False):
    suites = {kind: load_suite(REPO / "configs/eval" / file) for kind, file in SUITES.items()}
    work = []
    for stage, benchmarks in protocol["stages"].items():
        for name, task in benchmarks.items():
            source = suites[task["suite"]]
            defaults = dict(source.defaults, seed=protocol["seed"], repeat_count=protocol["repeat_count"],
                            sampling_temperature=protocol["temperature"], workers=workers,
                            prefix_aware_queue=False, adaptive_max_concurrency=workers,
                            served_model_name=MODEL_ALIAS, api_key="EMPTY", dataset_root=str(assets / "datasets"),
                            prior_raw_root=str(assets / "remi_replay/raw_responses"),
                            include_task_path=str(REPO / "eval_tasks" / (
                                "opd_v2" if task["suite"] == "v2" else "opd_v1_offline")))
            suite = replace(source, defaults=defaults)
            spec = suite.benchmarks[name]
            spec = replace(spec, task=task.get("task", spec.task), max_new_tokens=task["max_new_tokens"])
            rows = min(8, task["rows"]) if smoke else task["rows"]
            if not smoke and (size := task.get("shard_size")):
                for offset in range(0, rows, size):
                    count = min(size, rows - offset)
                    work.append(Work(stage, spec, suite, count, offset, count))
            else:
                work.append(Work(stage, spec, suite, rows, None, rows if smoke else None))
    return work


def atomic_text(path, content):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        stream.write(content)
        tmp = Path(stream.name)
    tmp.replace(path)


def save(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def stamp(path):
    info = path.stat()
    return {"path": str(path), "size": info.st_size, "mtime_ns": info.st_mtime_ns}


def fingerprint(checkpoint):
    files = sorted(checkpoint.glob("*.safetensors"))
    if not files or not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(f"Expected an HF safetensors checkpoint at {checkpoint}")
    files.extend(file for file in sorted(checkpoint.glob("*.json")) if file.is_file())
    return {"path": str(checkpoint), "files": [stamp(file) for file in files]}


def load_receipt(directory, identity, job, *, filename="result.json"):
    receipt = directory / filename
    if not receipt.is_file():
        return None
    row = read(receipt)
    if (row["identity"] != identity or row["rows"] != job.rows or row["offset"] != job.offset
            or row["benchmark"] != job.name or any(stamp(Path(item["path"])) != item for item in row["files"])):
        raise ValueError(f"Committed shard changed: {receipt}")
    return row


def lmms_evidence(job, directory, journal_path, seed, context, *, predict_only=False):
    results = _result_jsons(directory / "lmms" / job.name, 1)
    if len(results) != 1:
        raise RuntimeError(f"Expected one metric file for {job.name}, got {len(results)}. See {directory / 'eval.log'}")
    result = results[0]
    if job.spec.judge_required and not predict_only:
        failed_judge = ("Judge evaluation failed:", "Error in matching answer", "GPT API failed to answer.",
                        "GPT output includes 0 / >1 letter", "Server evaluation failed:",
                        "Error in extracting answer for problem")
        with (directory / "eval.log").open(encoding="utf-8") as logs:
            if any(message in line for line in logs for message in failed_judge):
                raise RuntimeError(f"Native judge reported failed requests for {job.name}. See {directory / 'eval.log'}")
    data = read(result)
    config = data["config"]
    generation = config["gen_kwargs"]
    budget = job.spec.max_new_tokens
    if (config["random_seed"] != seed or generation.get("max_new_tokens") != budget
            or generation.get("temperature") != job.suite.defaults["sampling_temperature"]
            or (job.offset is not None and config.get("offset") != job.offset)):
        raise ValueError(f"Unexpected generation settings in {result}")
    paths = [result, journal_path]
    expected = set()
    truncated = missing_final = missing_tag = hits_cap = 0
    vista_scores = []
    prefix = result.name.removesuffix("results.json")
    with ResponseJournal(journal_path) as journal:
        index = {(sample[0], sample[2]): sample for sample in journal.records}
        if len(index) != len(journal.records):
            raise ValueError(f"Duplicate task/document generations in {journal_path}")
        for task, counts in data["n-samples"].items():
            if task not in data["configs"]:
                continue
            raw = result.with_name(f"{prefix}samples_{task}.jsonl")
            paths.append(raw)
            ids = set()
            vista_correct = 0
            for row in json_rows(raw):
                doc_id = int(row["doc_id"])
                key = (task, doc_id)
                if key in expected or key not in index:
                    raise ValueError(f"Unexpected or duplicate document {key!r} in {raw}")
                expected.add(key)
                ids.add(doc_id)
                entry = journal.get(index[key])
                reply = entry["response"]
                choice = reply["choices"][0]
                content = choice["message"]["content"]
                reason = choice["finish_reason"]
                if entry["seed"] != seed or entry["budget"] != budget:
                    raise ValueError(f"Unexpected audited sampling settings for {key!r}")
                validate_completion(content, reason, reply["usage"], budget, context)
                truncated += reason == "length"
                hits_cap += reply["usage"]["completion_tokens"] == budget
                missing_final += not bool(final_answer_text(content))
                missing_tag += not bool(extract_answer_tag(content, complete=True))
                if job.name == "mathvista" and not predict_only:
                    vista_correct += bool(row["llm_as_judge_eval"]["true_false"])
            # The pinned backend reports the full split length in n-samples for offset shards.
            wanted = job.rows if job.offset is not None else counts["effective" if job.limit else "original"]
            if len(ids) != wanted or (job.offset is not None and ids != set(range(job.offset, job.offset + wanted))):
                raise ValueError(f"Unexpected document coverage in {raw}")
            if job.name == "mathvista" and not predict_only:
                vista_scores.append(round(100 * vista_correct / wanted, 2))
    if (not job.limit and len(expected) != job.rows) or not expected or expected != index.keys():
        raise ValueError(f"Recorded and scored requests differ for {job.name}: {len(expected)}/{len(index)}")
    if predict_only:
        return dict(completed=len(expected), files=[stamp(path) for path in paths])
    # The evaluator encodes some zero-valued MathVista scores as null. Recover
    # all prompt scores from the per-sample verdicts before taking their mean.
    value = math.fsum(vista_scores) / len(vista_scores) if vista_scores else _summarize_lmms(directory, job.spec, 1)[0]
    if value is None or not math.isfinite(value):
        raise ValueError(f"Missing primary metric in {result}")
    return dict(score=value, metric=job.spec.primary_metric, completed=len(expected),
                truncated=truncated, hit_token_cap=hits_cap, missing_final_answer=missing_final,
                missing_complete_answer_tag=missing_tag, metric_file=str(result), files=[stamp(path) for path in paths])


def begin_command(command, env, cwd, log, stop):
    if stop.is_set():
        raise PauseEvaluation("Evaluation stopped before starting another process")
    with process(command, log, env=env, cwd=cwd) as child:
        while child.poll() is None:
            if stop.wait(2):
                raise PauseEvaluation(f"Stopped {log.name}; saved responses can be resumed")
        if child.returncode:
            raise RuntimeError(f"Process exited {child.returncode}. See {log}")


def replay_evidence(job, directory, command, env, cwd, judge, judge_alias, stop, *, phase):
    name = job.name
    raw = directory / "replay" / f"{name}.jsonl"
    if phase != "judge":
        begin_command(command, env, cwd, directory / "generation.log", stop)
    rows = list(json_rows(raw))
    seed = job.suite.defaults["seed"]
    budget = job.spec.max_new_tokens
    expected_settings = dict(seed=seed, max_new_tokens=budget, temperature=job.suite.defaults["sampling_temperature"])
    if (len(rows) != job.rows or len({row["sample_id"] for row in rows}) != job.rows
            or any(row["error"] or row["generation_config"] != expected_settings for row in rows)):
        raise ValueError(f"Invalid replay coverage or request configuration in {raw}")
    for row in rows:
        validate_completion(row["prediction"], row["finish_reason"], row["usage"], budget,
                            int(env["HW_EVAL_CONTEXT_LENGTH"]))
    if phase == "generate":
        return dict(completed=len(rows), files=[stamp(raw)])
    files = [raw]
    extra = {}
    if name == "remi":
        source = directory / "remi_seed43.json"
        labels = Path(job.suite.defaults["prior_raw_root"]) / job.spec.source_file
        score = [sys.executable, str(REPO / "scripts/sft_rl/remi_reeval.py"), "--mode", "exact",
                 "--jsonl", str(raw), "--label-jsonl", str(labels), "--aggregate-mean", "--out", str(source)]
        begin_command(score, env, cwd, directory / "scoring.log", stop)
        value = read(source)["mean"]
        metric = "exact_accuracy_full_denominator"
    else:
        source = directory / "mv_math_strict.json"
        official = directory / "mv_math_official.json"
        sidecar = directory / "mv_math_judge.jsonl"
        metadata = Path(job.suite.defaults["dataset_root"]) / "MV-MATH/MV-MATH.json"
        score = [sys.executable, "-m", "dual_track_opd.eval.score_mv_math", "--replay-jsonl", str(raw),
                 "--metadata-json", str(metadata), "--judge-model", judge_alias, "--judge-sidecar", str(sidecar)]
        begin_command(score + ["--mode", "official", "--judge-url", judge, "--judge-key", "EMPTY",
                               "--workers", env.get("HW_EVAL_JUDGE_CONCURRENCY", "64"), "--timeout", "120", "--resume", "--output-json", str(official)],
                      env, cwd, directory / "judging.log", stop)
        begin_command(score + ["--mode", "strict", "--output-json", str(source)],
                      env, cwd, directory / "scoring.log", stop)
        verdict = read(source)
        if verdict["judge_unparsed_or_unextracted"]:
            raise ValueError(f"MV-MATH has unresolved judge verdicts; resume to retry. See {sidecar}")
        value, metric = verdict["strict_weighted_accuracy"], "strict_weighted_accuracy"
        extra = {"judge_diagnostic_score": read(official)["official_weighted_accuracy"],
                 "completion_gated_rows": verdict["completion_gated_rows"]}
        files.extend([sidecar, official])
    if value is None or not math.isfinite(value):
        raise ValueError(f"Missing replay score in {source}")
    return dict(score=value, metric=metric, completed=len(rows), metric_file=str(source),
                truncated=sum(row["finish_reason"] == "length" for row in rows),
                hit_token_cap=sum(row["usage"]["completion_tokens"] == budget for row in rows),
                missing_final_answer=sum(not final_answer_text(row["prediction"]) for row in rows),
                missing_complete_answer_tag=sum(not extract_answer_tag(row["prediction"], complete=True) for row in rows),
                files=[stamp(path) for path in [*files, source]], **extra)


def evaluate(job, root, cwd, env, identity, checkpoint, base, judge, judge_alias, stop, event, *, phase="full"):
    directory = job.directory(root)
    directory.mkdir(parents=True, exist_ok=True)
    event("shard_running", benchmark=job.name, offset=job.offset, phase=phase)
    if job.spec.runner == "lmms_eval":
        output = Path(tempfile.mkdtemp(prefix="attempt-", dir=directory))
    else:
        output = directory
    command = build_command(job.spec, suite=job.suite, run_dir=output, python=sys.executable,
                            inference_backend="openai", checkpoint=str(checkpoint), api_base=base,
                            limit=job.limit, judge_policy="predict" if phase == "generate" else "score")
    if job.spec.runner == "lmms_eval":
        cache = command.index("--use_cache")
        del command[cache:cache + 2]
        if job.offset is not None:
            command.extend(["--offset", str(job.offset)])
        if phase == "judge":
            command.extend(["--reasoning_tags", REASONING_TAGS])
        journal = directory / "responses.jsonl"
        child_env = env | {"HW_EVAL_RESPONSE_JOURNAL": str(journal),
                           "HW_EVAL_PROMPT_AUDIT_DIR": str(output / "prompt_previews")}
        if job.spec.judge_required:
            child_env |= {"OPENAI_API_URL": judge + ("/chat/completions" if job.name == "mmbench" else ""),
                          "OPENAI_API_KEY": "EMPTY", "MODEL_VERSION": judge_alias, "API_TYPE": "openai"}
        if phase == "judge":
            child_env["HW_EVAL_JOURNAL_ONLY"] = "1"
            if job.name == "mmbench":
                child_env["HW_EVAL_MMBENCH_JUDGE"] = "1"
        if phase != "generate" and job.name == "mmvet":
            child_env["HW_EVAL_BOUNDED_MMVET"] = "1"
        begin_command(command, child_env, cwd, output / "eval.log", stop)
        evidence = lmms_evidence(job, output, journal, job.suite.defaults["seed"],
                                 int(env["HW_EVAL_CONTEXT_LENGTH"]), predict_only=phase == "generate")
    else:
        evidence = replay_evidence(job, output, command, env, cwd, judge, judge_alias, stop, phase=phase)
    receipt = dict(identity=identity, benchmark=job.name, stage=job.stage, task=job.spec.task or job.spec.contract_name,
                   rows=job.rows, offset=job.offset, seed=job.suite.defaults["seed"],
                   max_new_tokens=job.spec.max_new_tokens, **evidence)
    save(directory / ("generated.json" if phase == "generate" else "result.json"), receipt)
    event("shard_completed", benchmark=job.name, offset=job.offset, phase=phase, rows=evidence["completed"])
    return receipt


def summarize(jobs, receipts, *, smoke):
    results = []
    for name in dict.fromkeys(job.name for job in jobs):
        work = [job for job in jobs if job.name == name]
        parts = [receipts[(name, job.offset)] for job in work]
        count = sum(part["completed"] for part in parts)
        if not smoke and count != sum(job.rows for job in work):
            raise ValueError(f"Incomplete aggregate for {name}")
        summary = {key: parts[0][key] for key in ("benchmark", "stage", "task", "metric", "seed", "max_new_tokens")}
        summary.update(score=math.fsum(p["score"] * p["completed"] for p in parts) / count, completed=count,
                       truncated=sum(p["truncated"] for p in parts),
                       hit_token_cap=sum(p["hit_token_cap"] for p in parts),
                       missing_final_answer=sum(p["missing_final_answer"] for p in parts),
                       missing_complete_answer_tag=sum(p["missing_complete_answer_tag"] for p in parts),
                       metric_files=[p["metric_file"] for p in parts])
        summary["score_percent"] = summary["score"] * (1 if name in PERCENT_METRICS else 100)
        summary["truncation_rate"] = summary["truncated"] / count
        for key in ("completion_gated_rows", "judge_diagnostic_score"):
            if key in parts[0]:
                summary[key] = parts[0][key]
        results.append(summary)
    return results


def server(model, port, alias, context, tp, dp, template=None):
    command = [str(Path(sys.executable).with_name("vllm")), "serve", str(model), "--host", "127.0.0.1",
               "--port", str(port), "--served-model-name", alias, "--max-model-len", str(context),
               "--tensor-parallel-size", str(tp), "--data-parallel-size", str(dp),
               "--gpu-memory-utilization", "0.85", "--trust-remote-code", "--generation-config", "auto", "--seed", "43"]
    if template:
        command.extend(["--chat-template", str(template), "--chat-template-content-format", "openai"])
    command.extend(["--api-server-count", str(min(dp, 2) if template else 1)])
    return command


def run_stage(pending, *, root, cwd, env, checkpoint, judge_model, template, devices, target_tp, judge_tp=1,
              target_port, judge_port, context, judge_alias, identity, stop, event, receipts):
    base, judge = (f"http://127.0.0.1:{port}/v1" for port in (target_port, judge_port))
    judging = [job for job in pending if job.needs_judge]
    generating = [job for job in pending if not job.needs_judge or
                  load_receipt(job.directory(root), identity, job, filename="generated.json") is None]
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    server_env = env | {"CUDA_VISIBLE_DEVICES": ",".join(devices)}

    def run_phase(phase, jobs, model, port, alias, model_context, tp, url, chat_template=None):
        if not jobs:
            return
        if stop.is_set():
            raise PauseEvaluation("Evaluation stopped before starting the next inference phase")
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", port))
        dp = len(devices) // tp
        event("phase_started", stage=jobs[0].stage, phase=phase, shards=len(jobs),
              gpus=len(devices), tensor_parallel=tp, data_parallel=dp)
        log = logs / f"{phase}-server.log"
        command = server(model, port, alias, model_context, tp, dp, chat_template)
        with process(command, log, env=server_env, cwd=cwd) as child:
            wait_for_server(child, url, log, stop, alias=alias)
            if phase == "generate":
                save(root / "server_prompt_check.json", verify_server_template(checkpoint, "think", base, MODEL_ALIAS))
                jobs = sorted(jobs, key=lambda job: job.rows * job.spec.max_new_tokens, reverse=True)
            else:
                jobs = sorted(jobs, key=lambda job: job.rows, reverse=True)
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = {
                    pool.submit(evaluate, job, root, cwd, env, identity, checkpoint, base, judge, judge_alias,
                                stop, event, phase=phase if job.needs_judge else "full"): job for job in jobs
                }
                try:
                    for future in as_completed(futures):
                        job = futures[future]
                        result = future.result()
                        if phase == "judge" or not job.needs_judge:
                            receipts[(job.name, job.offset)] = result
                except BaseException:
                    stop.set()
                    for future in futures:
                        future.cancel()
                    raise
        event("phase_completed", stage=jobs[0].stage, phase=phase)

    run_phase("generate", generating, checkpoint, target_port, MODEL_ALIAS, context, target_tp, base, template)
    run_phase("judge", judging, judge_model, judge_port, judge_alias, 65536, judge_tp, judge)


def check_assets(assets, cwd, jobs):
    validate_protocol_assets(cwd, protocol="project15-think-seed43", dataset_root=assets / "datasets",
                             stages={job.stage for job in jobs})
    selected = {job.name for job in jobs}
    if "vqav2" in selected and not list((assets / "datasets/VQAv2/data").glob("validation-*.parquet")):
        raise FileNotFoundError("VQAv2 validation parquet files are missing")
    hub = assets / "hf_cache/hub"
    for name, (dataset, revision, patterns) in HUB_INPUTS.items():
        if name.lower().replace("-", "_") not in selected:
            continue
        cache = hub / f"datasets--{dataset}"
        ref = cache / "refs/main"
        if not ref.is_file() or ref.read_text().strip() != revision:
            raise ValueError(f"Expected the {name} offline Hub cache at revision {revision}: {ref}")
        snapshot = cache / "snapshots" / revision
        for pattern in patterns:
            if not any(path.is_file() for path in snapshot.glob(pattern)):
                raise FileNotFoundError(f"Missing {name} offline snapshot files: {snapshot / pattern}")


def launcher_env(assets, context):
    env = os.environ.copy()
    for key in ("SFT_RL_MAX_NEW_TOKENS_OVERRIDE", "EVAL_CLIENT_WORKERS", "HW_EVAL_BOUNDED_MMVET",
                "HW_EVAL_RESPONSE_JOURNAL", "HW_EVAL_JOURNAL_ONLY", "HW_EVAL_JUDGE_CONCURRENCY",
                "HW_EVAL_MMBENCH_JUDGE"):
        env.pop(key, None)
    cuda = Path(env.get("EVAL_CUDA_TOOLCHAIN", "/usr/local/cuda")).resolve()
    validate_cuda_toolchain(cuda)
    env.update(CUDA_HOME=str(cuda), PATH=f"{cuda / 'bin'}:{env['PATH']}", HF_HOME=str(assets / "hf_cache"),
               HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_DATASETS_CACHE=str(assets / "hf_cache/datasets"),
               LMMS_EVAL_DATASETS_CACHE=str(assets / "hf_cache/datasets"), HW_EVAL_CONTEXT_LENGTH=str(context),
               HW_EVAL_REQUEST_SEED="43", TOKENIZERS_PARALLELISM="false", **{TEAM_PROTOCOL_ENV: "1"})
    library = [cuda / "lib64", cuda / "lib", cuda / "targets/x86_64-linux/lib"]
    env["LD_LIBRARY_PATH"] = ":".join([*(str(path) for path in library if path.is_dir()),
                                      env.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    env["HF_HUB_CACHE"] = str(assets / "hf_cache/hub")
    for key in ("NO_PROXY", "no_proxy"):
        env[key] = ",".join(filter(None, ("127.0.0.1", "localhost", env.get(key))))
    env.setdefault("OMP_NUM_THREADS", "4")
    return apply_environment(env, "think")


def runtime_versions():
    installed = {package: importlib.metadata.version(package) for package in
                 ("vllm", "torch", "datasets", "openai", "math-verify", "Levenshtein")}
    spec = importlib.util.find_spec("lmms_eval")
    if not spec or not spec.origin:
        raise RuntimeError("Install the pinned lmms-eval runtime")
    lmms_root = Path(spec.origin).resolve().parents[1]
    revision = subprocess.check_output(["git", "-C", str(lmms_root), "rev-parse", "HEAD"], text=True).strip()
    pinned = load_suite(REPO / "configs/eval/project_vision_opd_v2.yaml").backend["commit"]
    if revision != pinned:
        raise ValueError(f"Expected lmms-eval {pinned}, found {revision}")
    scorer = lmms_root / "lmms_eval/tasks/mmbench/mmbench_evals.py"
    cleaner = lmms_root / "lmms_eval/api/reasoning.py"
    if ("def extract_final_answer" not in scorer.read_text() or "terminal answer" not in cleaner.read_text()
            or 'raise RuntimeError("Judge evaluation failed:' not in scorer.read_text()):
        raise RuntimeError("Prepare the pinned MMBench patch with scripts/eval/apply_mmbench_patch.sh")
    backend_files = subprocess.check_output(["git", "-C", str(lmms_root), "diff", "HEAD", "--", "lmms_eval"])
    return installed | {"lmms_eval_commit": revision,
                        "lmms_eval_local_diff_sha256": hashlib.sha256(backend_files).hexdigest()}


def checkpoint_sampling_defaults(checkpoint):
    config = json.loads((Path(checkpoint) / "generation_config.json").read_text())
    return {key: config.get(key) for key in ("top_k", "top_p")}


def identity_record(checkpoint, judge_model, assets, template, protocol, context, smoke, target_tp, runtime, *,
                    judge_tp, request_workers, judge_workers):
    hashes = {}
    for directory in (REPO / "src/dual_track_opd/eval", REPO / "configs/eval", REPO / "eval_tasks"):
        for path in sorted(directory.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                hashes[str(path.relative_to(REPO))] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path in (REPO / "scripts/sft_rl/remi_reeval.py", REPO / "patches/lmms_eval_mmbench_tag_first.patch",
                 REPO / "patches/lmms_eval_mmbench_fail_closed.patch"):
        hashes[str(path.relative_to(REPO))] = hashlib.sha256(path.read_bytes()).hexdigest()
    snapshots = sorted(str(p.relative_to(assets)) for p in (assets / "hf_cache/hub").glob("datasets--*/snapshots/*"))
    evidence = [stamp(p) for directory in (assets / "datasets", assets / "remi_replay")
                for p in sorted(directory.rglob("*")) if p.is_file()]
    dataset = {"path": str(assets), "hub_snapshots": snapshots, "file_count": len(evidence),
               "files_sha256": hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()}
    return dict(generation=protocol, thinking_protocol=protocol_record("think"), checkpoint=fingerprint(checkpoint),
                generation_config="auto", checkpoint_sampling_defaults=checkpoint_sampling_defaults(checkpoint),
                judge_checkpoint=fingerprint(judge_model), assets=dataset, source_hashes=hashes,
                template_sha256=hashlib.sha256(template.read_bytes()).hexdigest(), context=context,
                smoke=smoke, target_tp=target_tp, runtime=runtime, judge_tp=judge_tp,
                request_concurrency=request_workers, judge_concurrency=judge_workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Print the frozen task list without starting services")
    parser.add_argument("--stage", action="append", choices=("b6", "complement"),
                        help="Run only this stage; repeat to select multiple stages")
    args = parser.parse_args()
    protocol = yaml.safe_load(PROTOCOL_FILE.read_text())
    protocol = select_stages(protocol, args.stage)
    assets = Path(os.environ.get("DTOPD_ASSET_ROOT", REPO / "assets")).expanduser().resolve()
    smoke = os.environ.get("EVAL_SMOKE") == "1"
    workers = int(os.environ.get("EVAL_REQUEST_CONCURRENCY", "128"))
    if workers < 1:
        raise ValueError("EVAL_REQUEST_CONCURRENCY must be positive")
    jobs = plan(protocol, workers=workers, assets=assets, smoke=smoke)
    if args.plan or os.environ.get("EVAL_PLAN_ONLY") == "1":
        print(json.dumps(dict(protocol=protocol["protocol"], seed=protocol["seed"],
                              repeat_count=protocol["repeat_count"], temperature=protocol["temperature"],
                              stages=list(protocol["stages"]),
                              jobs=[dict(stage=j.stage, benchmark=j.name, task=j.spec.task or j.spec.contract_name,
                                         rows=j.rows, offset=j.offset, max_new_tokens=j.spec.max_new_tokens)
                                    for j in jobs]), indent=2))
        return
    os.environ[TEAM_PROTOCOL_ENV] = "1"
    os.environ.pop("SFT_RL_MAX_NEW_TOKENS_OVERRIDE", None)
    os.environ.pop("EVAL_CLIENT_WORKERS", None)
    apply_environment(os.environ, "think")
    checkpoint = Path(validate_checkpoint_identity(os.environ["EVAL_CKPT"], run_name=os.environ["EVAL_RUN_NAME"],
                                                   served_model_name=MODEL_ALIAS))
    judge_model = Path(os.environ["HW_JUDGE_MODEL"]).expanduser().resolve()
    run_name = os.environ["EVAL_RUN_NAME"]
    if Path(run_name).name != run_name or run_name in {"", ".", ".."}:
        raise ValueError("EVAL_RUN_NAME must be a single directory name")
    root = Path(os.environ["DTOPD_EVAL_ROOT"]).expanduser().resolve() / (run_name + ("_smoke" if smoke else ""))
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(root, assets, checkpoint, judge_model, protocol, jobs, smoke)


def run(root, assets, checkpoint, judge_model, protocol, jobs, smoke):
    cwd = root / "work"
    cwd.mkdir(exist_ok=True)
    link = cwd / "assets"
    if not link.is_symlink():
        link.symlink_to(assets, target_is_directory=True)
    if link.resolve() != assets:
        raise ValueError("The run directory is linked to another benchmark asset root")
    check_assets(assets, cwd, jobs)
    context = int(os.environ.get("EVAL_MAX_LEN", "65536"))
    if context <= max(job.spec.max_new_tokens for job in jobs):
        raise ValueError("EVAL_MAX_LEN must leave context space for benchmark inputs")
    tp = int(os.environ.get("EVAL_TARGET_TP", "1"))
    judge_tp = int(os.environ.get("EVAL_JUDGE_TP", "1"))
    if tp not in {1, 2, 4} or judge_tp not in {1, 2, 4}:
        raise ValueError("EVAL_TARGET_TP and EVAL_JUDGE_TP must be 1, 2, or 4")
    judge_workers = int(os.environ.get("EVAL_JUDGE_CONCURRENCY", "64"))
    if judge_workers < 1:
        raise ValueError("EVAL_JUDGE_CONCURRENCY must be positive")
    target_port = int(os.environ.get("EVAL_PORT", "8000"))
    judge_port = int(os.environ.get("EVAL_JUDGE_PORT", "8001"))
    if target_port == judge_port:
        raise ValueError("Target and judge must use distinct ports")
    devices = resolve_gpu_ids(os.environ)
    visible_h200(devices)
    env = launcher_env(assets, context) | {"HW_EVAL_JUDGE_CONCURRENCY": str(judge_workers)}
    runtime = runtime_versions()
    nvcc = Path(env["CUDA_HOME"]) / "bin/nvcc"
    runtime["nvcc_version"] = subprocess.check_output([str(nvcc), "--version"], text=True, timeout=10).strip()
    template = root / "chat_template.jinja"
    text = build_chat_template(load_chat_template(checkpoint), "think")
    if not render_probe(text, [{"role": "user", "content": "What is 2 + 2?"}]).endswith("<think>\n"):
        raise ValueError("The checkpoint template did not render the Think prefill")
    atomic_text(template, text)
    identity = identity_record(checkpoint, judge_model, assets, template, protocol, context, smoke, tp, runtime,
                               judge_tp=judge_tp, request_workers=jobs[0].suite.defaults["workers"],
                               judge_workers=judge_workers)
    manifest_path = root / "run_manifest.json"
    if manifest_path.exists() and read(manifest_path)["identity"] != identity:
        raise ValueError("Resume identity changed. Use the original inputs or a new run name")
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    receipts = {}
    for job in jobs:
        if result := load_receipt(job.directory(root), identity_hash, job):
            receipts[(job.name, job.offset)] = result
    stop = Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    write_lock = Lock()

    def event(status, **details):
        row = {"time": datetime.now(timezone.utc).isoformat(), "event": status, **details}
        with write_lock, (root / "pipeline.jsonl").open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(json.dumps(row, ensure_ascii=False), flush=True)

    manifest = {"identity": identity, "identity_sha256": identity_hash, "planned_shards": len(jobs),
                "benchmark_count": len({job.name for job in jobs})}
    save(manifest_path, manifest | {"status": "running", "completed_shards": len(receipts)})
    try:
        for stage in protocol["stages"]:
            pending = [job for job in jobs if job.stage == stage and (job.name, job.offset) not in receipts]
            if pending:
                run_stage(pending, root=root, cwd=cwd, env=env, checkpoint=checkpoint, judge_model=judge_model,
                          template=template, devices=devices, target_tp=tp, judge_tp=judge_tp, target_port=target_port,
                          judge_port=judge_port, context=context, judge_alias=protocol["judge_alias"],
                          identity=identity_hash, stop=stop, event=event, receipts=receipts)
            event("stage_completed", stage=stage)
        summary = summarize(jobs, receipts, smoke=smoke)
        save(root / "summary.json", summary)
        with (root / "summary.csv.tmp").open("w", newline="") as stream:
            fields = list(dict.fromkeys(key for row in summary for key in row))
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(row | {"metric_files": json.dumps(row["metric_files"])} for row in summary)
        (root / "summary.csv.tmp").replace(root / "summary.csv")
        save(manifest_path, manifest | {"status": "completed", "completed_shards": len(receipts),
                                        "summary": "summary.json"})
    except BaseException as exc:
        event("paused" if isinstance(exc, PauseEvaluation) else "failed", detail=str(exc))
        save(manifest_path, manifest | {"status": "paused" if isinstance(exc, PauseEvaluation) else "failed",
                                        "completed_shards": len(receipts), "error": str(exc)})
        raise


if __name__ == "__main__":
    main()

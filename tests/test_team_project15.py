import json
import os
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace

import pytest
import yaml

from dual_track_opd.eval import team_project15 as team
from dual_track_opd.eval.answer_extraction import final_answer_text, scienceqa_option
from dual_track_opd.eval.lmms_thinking import _audited_completion, install_think_scoring, replay_generations
from dual_track_opd.eval.mmvet_judge import install as install_mmvet_judge
from dual_track_opd.eval.response_journal import IdentifiedMessages, ResponseJournal, validate_completion
from dual_track_opd.eval.parallel_judge import install_parallel_circular_eval, install_parallel_doc_judge


def test_frozen_plan_and_nonoverlapping_shards(tmp_path):
    protocol = yaml.safe_load(team.PROTOCOL_FILE.read_text())
    jobs = team.plan(protocol, workers=3, assets=tmp_path)
    assert [job.stage for job in jobs] == sorted(job.stage for job in jobs)
    assert list(dict.fromkeys(job.name for job in jobs if job.stage == "b6")) == [
        "mmmu_pro", "mmbench", "remi", "mathverse", "gqa", "scienceqa", "mindcube",
    ]
    budgets = {
        "mmmu_pro": 32768, "mmbench": 16384, "remi": 32768, "mathverse": 16384, "gqa": 16384,
        "scienceqa": 4096, "mindcube": 8192, "dynamath": 32768, "viewspatial": 16384,
        "vqav2": 1024, "mv_math": 32768, "mathvista": 16384, "mmsi_bench": 16384,
        "blink": 8192, "mmvet": 8192,
    }
    assert {job.name: job.spec.max_new_tokens for job in jobs} == budgets
    assert all(job.suite.defaults["seed"] == 43 and job.suite.defaults["repeat_count"] == 1 for job in jobs)
    for name, expected_rows in {"mindcube": 21154, "vqav2": 214354, "mmvet": 218}.items():
        end = 0
        for job in (job for job in jobs if job.name == name):
            assert job.offset == end
            assert job.rows == job.limit
            end += job.rows
        assert end == expected_rows


def test_b6_stage_selection_reaches_the_frozen_plan(tmp_path):
    protocol = yaml.safe_load(team.PROTOCOL_FILE.read_text())
    selected = team.select_stages(protocol, ["b6"])
    jobs = team.plan(selected, workers=128, assets=tmp_path)
    assert list(selected["stages"]) == ["b6"]
    assert list(protocol["stages"]) == ["b6", "complement"]
    assert list(dict.fromkeys(job.name for job in jobs)) == [
        "mmmu_pro", "mmbench", "remi", "mathverse", "gqa", "scienceqa", "mindcube",
    ]
    assert {job.name: job.spec.max_new_tokens for job in jobs} == {
        "mmmu_pro": 32768, "mmbench": 16384, "remi": 32768, "mathverse": 16384,
        "gqa": 16384, "scienceqa": 4096, "mindcube": 8192,
    }
    assert all(job.suite.defaults["seed"] == 43 and job.suite.defaults["repeat_count"] == 1 for job in jobs)
    with pytest.raises(ValueError, match="distinct"):
        team.select_stages(protocol, ["b6", "b6"])
    with pytest.raises(ValueError, match="selected"):
        team.select_stages(protocol, ["other"])


def run_pinned_plan(arguments=()):
    env = os.environ | {"EVAL_PLAN_ONLY": "1", "HW_EVAL_ENV": str(Path(sys.executable).parent.parent)}
    for key in ("EVAL_THINK_MODE", "SFT_RL_THINK_MODE"):
        env.pop(key, None)
    result = subprocess.run(
        ["bash", str(team.REPO / "scripts/eval/run_pinned_eval.sh"), *arguments],
        env=env, capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize("arguments", [(), ("--protocol", "project15-think-seed43")])
def test_default_entrypoint_is_seven_task_think_seed43_single(arguments):
    printed = run_pinned_plan(arguments)
    assert printed["protocol"] == "project15-think-seed43-v1"
    assert printed["stages"] == ["b6"]
    assert (printed["seed"], printed["repeat_count"], printed["temperature"]) == (43, 1, 1.0)
    assert len(printed["jobs"]) == 48
    assert list(dict.fromkeys(job["benchmark"] for job in printed["jobs"])) == [
        "mmmu_pro", "mmbench", "remi", "mathverse", "gqa", "scienceqa", "mindcube",
    ]


def test_explicit_stages_select_all_project15_tasks():
    printed = run_pinned_plan((
        "--protocol", "project15-think-seed43", "--stage", "b6", "--stage", "complement",
    ))
    assert printed["stages"] == ["b6", "complement"]
    assert len(set(job["benchmark"] for job in printed["jobs"])) == 15
    assert (printed["seed"], printed["repeat_count"], printed["temperature"]) == (43, 1, 1.0)


def test_mmbench_malformed_judge_replies_cannot_become_a_score(tmp_path):
    protocol = yaml.safe_load(team.PROTOCOL_FILE.read_text())
    job = next(job for job in team.plan(protocol, workers=3, assets=tmp_path) if job.name == "mmbench")
    job = replace(job, rows=1, limit=1)
    result_dir = tmp_path / "lmms/mmbench/model"
    result_dir.mkdir(parents=True)
    task = job.spec.task
    team.save(result_dir / "sample_results.json", {
        "config": {"random_seed": 43, "gen_kwargs": {"max_new_tokens": 16384, "temperature": 1.0}},
        "configs": {task: {}}, "n-samples": {task: {"original": 1, "effective": 1}},
        "results": {task: {"acc,none": 0.0}},
    })
    (result_dir / f"sample_samples_{task}.jsonl").write_text('{"doc_id":0}\n')
    journal_path = tmp_path / "responses.jsonl"
    with ResponseJournal(journal_path) as journal:
        journal.save((task, "dev", 0, 0), {
            "choices": [{"finish_reason": "stop", "message": {"content": "<answer>A</answer>"}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 5},
        }, seed=43, budget=16384)
    (tmp_path / "eval.log").write_text('GPT output includes 0 / >1 letter in "ABCD": cannot decide\n')
    with pytest.raises(RuntimeError, match="Native judge reported failed requests"):
        team.lmms_evidence(job, tmp_path, journal_path, 43, 65536)


@pytest.mark.parametrize(("response", "want"), [
    ("<think>A seems plausible.</think>\n<ANSWER>b</ANSWER>", "B"),
    ("Earlier <answer>A</answer>. <answer>Final answer is (c).</answer>", "C"),
    ("B. oxygen", "B"),
    ("<think>Maybe A", ""),
    ("</think><answer>B", ""),
    ("<answer>Z</answer>", ""),
    ("There are A and B", ""),
])
def test_scienceqa_uses_only_a_valid_final_choice(response, want):
    assert scienceqa_option(response, 3) == want


def test_vqav2_final_short_answer_reaches_native_scorer():
    class Task:
        config = SimpleNamespace(task="vqav2_val_offline")
        OUTPUT_TYPE = "generate_until"

        def process_results(self, doc, results, full_docs=None):
            return results

    install_think_scoring(Task, team=True)
    assert Task().process_results({}, ["<think>Could be a bus</think><answer>Fire truck</answer>"]) == ["Fire truck"]
    assert final_answer_text("<think>A comparison</think><answer>blue</answer>") == "blue"
    assert final_answer_text("</think><answer>blue") == ""


def test_truncation_and_resume_audit_at_the_api_boundary(tmp_path, monkeypatch):
    ChatCompletion = pytest.importorskip("openai.types.chat").ChatCompletion
    monkeypatch.setenv("HW_EVAL_REQUEST_SEED", "43")
    monkeypatch.setenv("HW_EVAL_CONTEXT_LENGTH", "65536")
    key = ("scienceqa_img_offline", "test", 1, 0)
    path = tmp_path / "responses.jsonl"
    response = ChatCompletion.model_validate({
        "id": "sample", "model": "test", "object": "chat.completion", "created": 123,
        "choices": [{"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": "<think>"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 16, "total_tokens": 19},
    })
    request = {"messages": IdentifiedMessages([{"role": "user", "content": "image"}], key), "max_tokens": 16}
    sent = []

    def create(**payload):
        sent.append(payload)
        return response

    with ResponseJournal(path) as journal:
        assert _audited_completion(create, journal, 16, **request) == response
    with path.open("ab") as stream:
        stream.write(b'{"partial":')
    with ResponseJournal(path) as journal:
        assert _audited_completion(create, journal, 16, **request) == response
        assert journal.get(key)["response"]["choices"][0]["finish_reason"] == "length"
        with pytest.raises(ValueError, match="Cached request parameters changed"):
            _audited_completion(create, journal, 17, **request)
    assert sent == [{"seed": 43, "messages": [{"role": "user", "content": "image"}], "max_tokens": 16}]
    assert path.read_bytes().endswith(b"\n")
    with pytest.raises(ValueError, match="exceed context"):
        validate_completion("A", "stop", {"prompt_tokens": 100, "completion_tokens": 1}, 16, 100)


def test_metric_coverage_and_receipt_verification(tmp_path):
    proto = yaml.safe_load(team.PROTOCOL_FILE.read_text())
    job = next(job for job in team.plan(proto, workers=3, assets=tmp_path) if job.name == "mindcube")
    job = replace(job, rows=2, offset=10, limit=2)
    result_dir = tmp_path / "lmms/mindcube/model"
    result_dir.mkdir(parents=True)
    metric = result_dir / "sample_results.json"
    journal_path = tmp_path / "responses.jsonl"
    leaf = job.spec.task
    team.save(metric, {
        "config": {"random_seed": 43, "gen_kwargs": {"max_new_tokens": 8192, "temperature": 1.0}, "offset": 10},
        "configs": {leaf: {}}, "n-samples": {leaf: {"original": 21154, "effective": 21154}},
        "results": {leaf: {"overall_accuracy,none": 0.5}},
    })
    raw = result_dir / f"sample_samples_{leaf}.jsonl"
    raw.write_text('{"doc_id":10}\n{"doc_id":11}\n')
    with ResponseJournal(journal_path) as journal:
        for index, reason, content, tokens in ((10, "length", "<think>", 8192), (11, "stop", "<answer>B</answer>", 55)):
            reply = {"choices": [{"finish_reason": reason, "message": {"content": content}}],
                     "usage": {"prompt_tokens": 50, "completion_tokens": tokens}}
            journal.save((leaf, "test", index, 0), reply, seed=43, budget=8192)
    evidence = team.lmms_evidence(job, tmp_path, journal_path, 43, 65536)
    assert evidence["truncated"] == evidence["missing_complete_answer_tag"] == evidence["hit_token_cap"] == 1
    receipt = dict(evidence, identity="run", benchmark="mindcube", stage="b6", task=leaf, seed=43,
                   max_new_tokens=8192, rows=2, offset=10)
    team.save(tmp_path / "result.json", receipt)
    assert team.load_receipt(tmp_path, "run", job) == receipt
    summary, = team.summarize([job], {(job.name, job.offset): receipt}, smoke=False)
    assert (summary["score_percent"], summary["truncation_rate"]) == (50, 0.5)
    raw.write_text('{"doc_id":10}\n{"doc_id":120}\n')
    with pytest.raises(ValueError, match="Committed shard changed"):
        team.load_receipt(tmp_path, "run", job)
    with pytest.raises(ValueError, match="Unexpected or duplicate document"):
        team.lmms_evidence(job, tmp_path, journal_path, 43, 65536)


def test_server_uses_checkpoint_generation_defaults():
    command = team.server(Path("target"), 8000, "target", 65536, 1, 8)
    assert command[command.index("--generation-config") + 1] == "auto"


def test_checkpoint_sampling_defaults(tmp_path):
    (tmp_path / "generation_config.json").write_text(json.dumps({"top_k": 20, "top_p": 0.8, "temperature": 0.7}))
    assert team.checkpoint_sampling_defaults(tmp_path) == {"top_k": 20, "top_p": 0.8}


def test_stage_uses_all_gpus_and_swaps_services(tmp_path, monkeypatch):
    protocol = yaml.safe_load(team.PROTOCOL_FILE.read_text())
    jobs = [job for job in team.plan(protocol, workers=128, assets=tmp_path, smoke=True) if job.stage == "b6"]
    completed_generation = next(job for job in jobs if job.name == "mmbench")
    directory = completed_generation.directory(tmp_path)
    directory.mkdir(parents=True)
    team.save(directory / "generated.json", {"identity": "test", "rows": completed_generation.rows,
                                              "offset": None, "benchmark": "mmbench", "files": []})
    devices = list(map(str, range(8)))
    started = []
    scored = []
    active = []

    @contextmanager
    def process(command, log, *, env, cwd):
        assert not active
        assert env["CUDA_VISIBLE_DEVICES"] == ",".join(devices)
        alias = command[command.index("--served-model-name") + 1]
        replicas = int(command[command.index("--data-parallel-size") + 1])
        tp = int(command[command.index("--tensor-parallel-size") + 1])
        assert replicas * tp == 8
        active.append(alias)
        started.append((alias, replicas))
        yield object()
        active.pop()

    def evaluate(job, *args, phase):
        assert active == ["judge" if phase == "judge" else team.MODEL_ALIAS]
        scored.append((job.name, phase))
        return job.name

    monkeypatch.setattr(team, "process", process)
    monkeypatch.setattr(team, "wait_for_server", lambda *args, **kwargs: None)
    monkeypatch.setattr(team, "verify_server_template", lambda *args: {})
    monkeypatch.setattr(team, "evaluate", evaluate)
    with team.socket.socket() as target, team.socket.socket() as judge:
        target.bind(("127.0.0.1", 0))
        judge.bind(("127.0.0.1", 0))
        target_port, judge_port = target.getsockname()[1], judge.getsockname()[1]
    receipts = {}
    team.run_stage(jobs, root=tmp_path, cwd=tmp_path, env={}, checkpoint=Path("target"), judge_model=Path("judge"),
                   template=Path("template"), devices=devices, target_tp=1, judge_tp=2, target_port=target_port,
                   judge_port=judge_port, context=65536, judge_alias="judge", identity="test", stop=Event(),
                   event=lambda *args, **kwargs: None, receipts=receipts)
    assert started == [(team.MODEL_ALIAS, 8), ("judge", 4)]
    assert ("mmbench", "generate") not in scored
    assert ("mathverse", "generate") in scored
    assert set(scored[-2:]) == {("mmbench", "judge"), ("mathverse", "judge")}
    assert receipts == {(job.name, job.offset): job.name for job in jobs}


def test_journal_replay_preserves_token_counts_and_requires_a_matching_request(tmp_path):
    pytest.importorskip("lmms_eval")
    sample = ("task", "test", 2, 0)
    request = SimpleNamespace(args=("", None, {"max_new_tokens": 16}, 2, "task", "test"), idx=0)
    with ResponseJournal(tmp_path / "responses.jsonl") as journal:
        with pytest.raises(ValueError, match="Missing audited generation"):
            replay_generations([request], journal, 43)
        response = {"choices": [{"message": {"content": "raw reasoning and answer"}}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 6,
                              "completion_tokens_details": {"reasoning_tokens": 4}}}
        journal.save(sample, response, seed=43, budget=16)
        result, = replay_generations([request], journal, 43)
        assert result.text == "raw reasoning and answer"
        assert (result.token_counts.input_tokens, result.token_counts.output_tokens,
                result.token_counts.reasoning_tokens) == (8, 6, 4)
        with pytest.raises(ValueError, match="Cached request parameters changed"):
            replay_generations([request], journal, 44)


def test_doc_judge_keeps_native_results_and_runs_concurrently():
    pytest.importorskip("lmms_eval")
    barrier = Barrier(2, timeout=5)

    class Task:
        config = SimpleNamespace(task="mathverse_testmini", repeats=1, reasoning_tags=None)
        eval_docs_no_media = [{"sample_index": "first"}, {"sample_index": "second"}]
        instances = [SimpleNamespace(doc_id=i) for i in range(2)]

        def apply_filters(self):
            for request, answer in zip(self.instances, ["A", "B"]):
                request.filtered_resps = {"none": f"<think>reasoning</think> {answer}"}

        def process_results(self, doc, results):
            barrier.wait()
            return {"native": f"{doc['sample_index']}:{results[0]}"}

    install_parallel_doc_judge(Task, 2)
    task = Task()
    task.apply_filters()
    for doc, answer in zip(task.eval_docs_no_media, ["A", "B"]):
        assert task.process_results(doc, [answer]) == {"native": f"{doc['sample_index']}:{answer}"}


def test_circular_judge_runs_complete_rotation_groups_concurrently():
    pd = pytest.importorskip("pandas")
    barrier = Barrier(2, timeout=5)

    class Evaluator:
        def eval_sub_data(self, rows, answers):
            barrier.wait()
            assert len(rows) == 2
            return int(all(row.prediction == answers[row.index] for row in rows.itertuples(index=False)))

        def eval_result(self, results, method):
            assert method == "openai"
            data = pd.DataFrame(results).sort_values("index")
            answers = dict(zip(data["index"], data["answer"]))
            return [self.eval_sub_data(rows, answers) for _, rows in data.groupby(data["index"] % 1_000_000)]

    evaluator = Evaluator()
    install_parallel_circular_eval(evaluator, 2)
    rows = [dict(index=i, prediction=guess, answer="A")
            for i, guess in [(2_000_001, "A"), (1, "A"), (2, "A"), (1_000_002, "B")]]
    assert evaluator.eval_result(rows, "openai") == [1, 0]


def test_mmvet_malformed_judge_reply_stops_after_three_attempts():
    requests = []

    class Client:
        def __init__(self):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def with_options(self, *, max_retries):
            assert max_retries == 0
            return self

        def create(self, **payload):
            requests.append(payload)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="perhaps"))])

    task = SimpleNamespace(server=SimpleNamespace(client=Client()), MODEL_VERSION="judge")
    install_mmvet_judge(task)
    with pytest.raises(RuntimeError, match="after three attempts"):
        task.get_chat_response("score this")
    assert len(requests) == 3
    assert requests[0]["extra_body"]["structured_outputs"]["regex"]

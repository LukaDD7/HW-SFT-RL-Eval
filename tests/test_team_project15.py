from dataclasses import replace
from types import SimpleNamespace

import pytest
import yaml

from dual_track_opd.eval import team_project15 as team
from dual_track_opd.eval.answer_extraction import final_answer_text, scienceqa_option
from dual_track_opd.eval.lmms_thinking import _audited_completion, install_think_scoring
from dual_track_opd.eval.mmvet_judge import install as install_mmvet_judge
from dual_track_opd.eval.response_journal import IdentifiedMessages, ResponseJournal, validate_completion
from dual_track_opd.eval.team_runtime import UtilizationWatch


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


def test_utilization_watch_signals_before_recycle():
    watch = UtilizationWatch()
    assert watch.poll(0, 5, 0) is None
    assert watch.poll(15 * 60, 9, 0) == "warn"
    assert watch.poll(20 * 60, 7, 1) is None
    assert watch.poll(50 * 60, 3, 1) == "pause"
    assert watch.poll(51 * 60, 10, 1) is None
    for minutes in range(52, 142):
        assert watch.poll(minutes * 60, 5, minutes) is None
    assert watch.poll(142 * 60, 5, 142) == "pause"


def test_mmvet_malformed_judge_reply_stops_after_three_attempts(tmp_path):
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
    install_mmvet_judge(task, tmp_path / "judge-progress")
    with pytest.raises(RuntimeError, match="after three attempts"):
        task.get_chat_response("score this")
    assert len(requests) == 3
    assert requests[0]["extra_body"]["structured_outputs"]["regex"]

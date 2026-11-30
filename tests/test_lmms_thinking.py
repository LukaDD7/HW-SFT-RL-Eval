"""Check the SDK payload after a backend applies its historical token clamp."""
from concurrent.futures import ThreadPoolExecutor
import sys
from types import ModuleType, SimpleNamespace

import pytest

from dual_track_opd.eval import lmms_thinking
from dual_track_opd.eval.lmms_thinking import adapt_requests, install_adapter
from dual_track_opd.eval.thinking_adapter import THINKING_SYSTEM_PROMPT, protocol_record


@pytest.fixture
def task_class():
    class Task:
        OUTPUT_TYPE = "generate_until"

        def __init__(self, name):
            self.config = SimpleNamespace(task=name)

        def process_results(self, doc, results, full_docs=None):
            return results

    lmms_thinking.install_think_scoring(Task)
    return Task


@pytest.mark.parametrize(
    ("name", "expected"),
    [("scienceqa_img", "B"), ("blink_counting", "B"), ("mindcube_full_offline", "B"),
     ("mmsi_bench", "B"), ("mathverse_testmini", "A? <answer>\nB\n</answer>"),
     ("gqa_v2", "A? <answer>\nB\n</answer>")],
)
def test_native_scoring_preserves_raw_samples(task_class, name, expected):
    raw = "A? <answer>\nB\n</answer>"
    responses = [[raw]]
    assert task_class(name).process_results({}, responses) == [[expected]]
    assert responses == [[raw]]


def test_native_scoring_handles_multiple_empty_and_incomplete_tags(task_class):
    task = task_class("scienceqa_img")
    assert task.process_results({}, ["<answer>A</answer> checking <answer>B</answer>"]) == ["B"]
    assert task.process_results({}, ["A? <answer></answer>"]) == [""]
    assert task.process_results({}, ["A? <answer>B"]) == ["A? <answer>B"]
    assert task.process_results({}, ["B"]) == ["B"]
    dyna = task_class("dynamath_reasoning")
    assert dyna.process_results({}, ["<answer>4</answer><answer>5</answer>"]) == ["<answer>5</answer>"]


def test_native_think_reuses_v2_result_scorers(task_class):
    assert task_class("gqa").process_results({"answer": "no"}, [
        "The clouds are elsewhere.\n<answer>No.</answer>",
    ]) == {"exact_match": 1.0}
    assert task_class("viewspatial").process_results({"answer": "B. right"}, [
        "A is unlikely.\n<answer>B</answer>\nThat resolves A.",
    ])["overall_accuracy"]["score"] == 1.0
    doc = {"id": "fixture", "subject": "test", "answer": "B", "options": "['one', 'two']"}
    task = task_class("mmmu_pro_standard")
    assert task.process_results(doc, ["A is tempting. <answer>B</answer>"])["mmmu_acc"]["parsed_pred"] == "B"
    assert task.process_results(doc, ["A is tempting. <answer>Z</answer>"])["mmmu_acc"]["parsed_pred"] == ""
    assert task.process_results(doc, ["I could not decide."])["mmmu_acc"]["parsed_pred"] == ""


@pytest.mark.parametrize("mode", ["think", "auto", "no-think"])
def test_entrypoint_installs_scoring_only_for_think(monkeypatch, mode):
    events = []
    task = ModuleType("lmms_eval.api.task")
    task.ConfigurableTask = object
    cli = ModuleType("lmms_eval.__main__")
    cli.cli_evaluate = lambda: events.append("evaluate")
    monkeypatch.setitem(sys.modules, "lmms_eval.api.task", task)
    monkeypatch.setitem(sys.modules, "lmms_eval.__main__", cli)
    monkeypatch.setenv("SFT_RL_THINK_MODE", mode)
    monkeypatch.setattr(lmms_thinking, "install_adapter", lambda: events.append("generate"))
    monkeypatch.setattr(lmms_thinking, "install_think_scoring", lambda cls: events.append(cls))
    lmms_thinking.main()
    assert events == (["generate", object, "evaluate"] if mode == "think" else ["generate", "evaluate"])
    assert ("lmms_answer_scoring" in protocol_record(mode)) == (mode == "think")


@pytest.mark.parametrize("task_name", [
    "blink_counting", "scienceqa_img_offline", "mathvista_testmini_cot",
    "mathvista_testmini_format", "mathvista_testmini_solution_offline",
])
def test_project15_leaf_accepts_think_prompt(task_name):
    messages = [{"role": "user", "content": "Which option?"}]
    args = ("", lambda doc: messages, {}, 0, task_name, "val")
    request = SimpleNamespace(args=args, arguments=args)
    adapted = adapt_requests([request], "think")
    assert adapted[0].arguments[1]({})[0]["role"] == "system"


@pytest.mark.parametrize("mode", ["auto", "think", "no-think"])
@pytest.mark.parametrize("expected", [8192, 16384])
@pytest.mark.parametrize("token_key", ["max_tokens", "max_completion_tokens"])
@pytest.mark.parametrize("fails", [False, True])
def test_sdk_budget_survives_backend_clamp_and_is_restored(monkeypatch, mode, expected, token_key, fails):
    sent = []

    def create(**payload):
        sent.append(payload)
        return "answer"

    class Backend:
        is_simple = False

        def generate_until(self, requests):
            # Reproduce the pinned backend's payload creation and concurrent
            # SDK calls without importing the GPU evaluation environment.
            def send(request):
                _, converter, kwargs, *_ = request.arguments
                return self.client.chat.completions.create(
                    messages=converter({}),
                    model="qwen-test", temperature=1.0, seed=44,
                    **{token_key: min(kwargs["max_new_tokens"], 4096)},
                )

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(send, requests))
            if fails:
                raise RuntimeError("backend failed")
            return results

    Backend.__module__ = "lmms_eval.models.chat.openai"
    models = ModuleType("lmms_eval.models")
    models.get_model = lambda name: Backend
    monkeypatch.setitem(sys.modules, "lmms_eval.models", models)
    monkeypatch.setenv("SFT_RL_THINK_MODE", mode)
    install_adapter()
    backend = Backend()
    completions = SimpleNamespace(create=create)
    backend.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    media = {"type": "image_url", "image_url": {"url": "fixture-image"}}
    messages = [{"role": "user", "content": [
        {"type": "text", "text": "Question"}, media,
    ]}]
    args = ("context", lambda doc: messages, {"max_new_tokens": expected}, 0, "gqa_v2", "test")
    request = SimpleNamespace(args=args, arguments=args)
    if fails:
        with pytest.raises(RuntimeError, match="backend failed"):
            backend.generate_until([request, request])
    else:
        assert backend.generate_until([request, request]) == ["answer", "answer"]
    assert completions.create is create
    assert len(sent) == 2
    for payload in sent:
        assert payload[token_key] == expected
        assert payload["temperature"] == 1.0
        assert payload["seed"] == 44
        assert payload["model"] == "qwen-test"
        assert payload["messages"][-1]["content"][-1] == media
        if mode == "think":
            assert payload["messages"][0]["content"] == [{"type": "text", "text": THINKING_SYSTEM_PROMPT}]
        elif mode == "auto":
            assert payload["messages"] == messages
    assert messages[0]["role"] == "user"


def test_mixed_request_budgets_preserve_order_and_do_not_leak(monkeypatch):
    seen = []

    def create(**payload):
        seen.append((payload["model"], payload["max_tokens"]))
        return payload["model"]

    class Backend:
        is_simple = False

        def generate_until(self, requests):
            def send(request):
                return self.client.chat.completions.create(model=request.args[0], max_tokens=4096)

            with ThreadPoolExecutor(max_workers=2) as pool:
                return list(pool.map(send, requests))

    Backend.__module__ = "lmms_eval.models.chat.openai"
    models = ModuleType("lmms_eval.models")
    models.get_model = lambda name: Backend
    monkeypatch.setitem(sys.modules, "lmms_eval.models", models)
    monkeypatch.setenv("SFT_RL_THINK_MODE", "auto")
    install_adapter()
    backend = Backend()
    completions = SimpleNamespace(create=create)
    backend.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    budgets = [8192, 16384, 8192, 1024]
    requests = [SimpleNamespace(args=(str(i), None, {"max_new_tokens": cap}, i, "task", "test"))
                for i, cap in enumerate(budgets)]
    assert backend.generate_until(requests) == ["0", "1", "2", "3"]
    assert dict(seen) == {str(i): cap for i, cap in enumerate(budgets)}
    assert completions.create is create
    assert backend.generate_until([]) == []


@pytest.mark.parametrize("mode", ["think", "no-think"])
def test_prompt_adapter_satisfies_real_lmms_message_schema(mode):
    from lmms_eval.protocol import ChatMessages

    messages = [{"role": "user", "content": "Which option?"}]
    request = SimpleNamespace(args=("", lambda doc: messages, {"max_new_tokens": 16384},
                                    0, "mmmu_pro_standard_v2", "test"))
    adapted = adapt_requests([request], mode)
    result = adapted[0].arguments[1]({})
    chat = ChatMessages(messages=result)
    payload = chat.to_openai_messages()
    assert payload[0]["role"] == "system"
    assert payload[-1]["content"] == [{"type": "text", "text": "Which option?"}]
    assert messages == [{"role": "user", "content": "Which option?"}]

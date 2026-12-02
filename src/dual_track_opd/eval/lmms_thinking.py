"""Run the pinned lmms OpenAI chat backend through the repository B6 adapter.

Adapt messages before the OpenAI backend sends requests and preserve configured
token budgets at the SDK boundary. Adapt native Think tasks at the scoring
boundary so lmms-eval still logs the original responses.
"""
from __future__ import annotations

import copy
import json
import os
import sys
from functools import wraps
from pathlib import Path

from .answer_extraction import (
    extract_answer_tag, final_answer_text, gqa_v2_process_results, mmmu_pro_v2_process_results,
    scienceqa_option,
    strip_stale_answer_tags, viewspatial_v2_process_results,
)
from .response_journal import IdentifiedMessages, ResponseJournal, validate_completion
from .thinking_adapter import (
    apply_environment, apply_openai_messages,
    mode_from_environment, protocol_record,
)

_V2_RESULT_SCORERS = {
    "gqa": gqa_v2_process_results,
    "mmmu_pro_standard": mmmu_pro_v2_process_results,
    "viewspatial": viewspatial_v2_process_results,
}
_NATIVE_TAG_FIRST_TASKS = {"blink", "scienceqa_img", "mindcube_full", "mmsi_bench"}


def _last_answer_or_original(response: str) -> str:
    answer = extract_answer_tag(response)
    return response if answer is None else answer


def _map_responses(responses, extract):
    # lmms-eval filters can supply either strings or lists of generations.
    return [_map_responses(response, extract) if isinstance(response, list) else extract(response)
            for response in responses]


def install_think_scoring(task_class, *, team=False):
    """Apply the audited extraction rules before scoring native Think tasks."""
    native_process_results = task_class.process_results

    @wraps(native_process_results)
    def process_results(self, doc, results, full_docs=None):
        name = self.config.task.lower().removesuffix("_offline")
        if self.OUTPUT_TYPE == "generate_until" and results:
            if scorer := _V2_RESULT_SCORERS.get(name):
                predictions = results[0] if isinstance(results[0], list) else results
                return scorer(doc, [response.strip() for response in predictions])
            if team and name == "scienceqa_img":
                results = _map_responses(results, lambda response: scienceqa_option(response, len(doc["choices"])))
            elif team and (name in {"vqav2_val", "mmvet", "mathverse_testmini"} or name.startswith("mathvista_")):
                results = _map_responses(results, final_answer_text)
            elif name == "dynamath_reasoning":
                results = _map_responses(results, strip_stale_answer_tags)
            elif team and (name in _NATIVE_TAG_FIRST_TASKS or name.startswith("blink_")):
                results = _map_responses(results, final_answer_text)
            elif name in _NATIVE_TAG_FIRST_TASKS or name.startswith("blink_"):
                results = _map_responses(results, _last_answer_or_original)
        return native_process_results(self, doc, results, full_docs=full_docs)

    task_class.process_results = process_results


def adapt_requests(requests, mode, *, identify=False):
    if mode == "auto":
        return list(requests)
    adapted = []
    for request in requests:
        context, converter, kwargs, doc_id, task, split = request.args
        if not callable(converter):
            raise TypeError("Think adapter requires the lmms OpenAI chat request interface")

        sample = (task, split, int(doc_id), int(request.idx)) if identify else None

        def adapted_converter(doc, original=converter, task_name=task, sample_key=sample):
            messages = apply_openai_messages(original(doc), task_name=task_name, mode=mode)
            # lmms ChatMessages requires typed content lists even for system
            # text; the direct OpenAI replay API also accepts plain strings.
            for message in messages:
                if isinstance(message["content"], str):
                    message["content"] = [{"type": "text", "text": message["content"]}]
            if directory := os.environ.get("HW_EVAL_PROMPT_AUDIT_DIR"):
                path = Path(directory) / f"{task_name}.json"
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    preview = copy.deepcopy(messages)
                    for message in preview:
                        if isinstance(message["content"], list):
                            message["content"] = [p if p.get("type") == "text" else
                                                   {"type": p.get("type"), "media": "omitted"}
                                                   for p in message["content"]]
                    path.write_text(json.dumps({"protocol": protocol_record(mode), "messages": preview},
                                               ensure_ascii=False, indent=2), encoding="utf-8")
            return IdentifiedMessages(messages, sample_key) if sample_key is not None else messages

        updated = copy.copy(request)
        updated.arguments = (context, adapted_converter, kwargs, doc_id, task, split)
        adapted.append(updated)
    return adapted


def _identify_serialized_messages(module):
    original = module.ChatMessages

    class AuditedMessages(original):
        def __init__(self, *, messages):
            super().__init__(messages=messages)
            object.__setattr__(self, "_sample", messages.sample)

        def to_openai_messages(self, *args, **kwargs):
            return IdentifiedMessages(super().to_openai_messages(*args, **kwargs), self._sample)

    module.ChatMessages = AuditedMessages


def _audited_completion(create, journal, budget, *args, **payload):
    from openai.types.chat import ChatCompletion

    sample = payload["messages"].sample
    payload["messages"] = list(payload["messages"])
    seed = int(os.environ["HW_EVAL_REQUEST_SEED"])
    context = int(os.environ["HW_EVAL_CONTEXT_LENGTH"])
    payload["seed"] = seed
    if cached := journal.get(sample):
        if cached["seed"] != seed or cached["budget"] != budget:
            raise ValueError(f"Cached request parameters changed for {sample!r}")
        return ChatCompletion.model_validate(cached["response"])
    response = create(*args, **payload)
    choice = response.choices[0]
    usage = response.usage.model_dump() if response.usage else {}
    validate_completion(choice.message.content, choice.finish_reason, usage, budget, context)
    journal.save(sample, response.model_dump(mode="json"), seed=seed, budget=budget)
    return response


def replay_generations(requests, journal, seed):
    from lmms_eval.api.instance import GenerationResult, TokenCounts

    results = []
    for request in requests:
        _, _, kwargs, doc_id, task, split = request.args
        sample = (task, split, int(doc_id), int(request.idx))
        entry = journal.get(sample)
        if entry is None:
            raise ValueError(f"Missing audited generation for {sample!r}")
        if entry["seed"] != seed or entry["budget"] != int(kwargs.get("max_new_tokens", 1024)):
            raise ValueError(f"Cached request parameters changed for {sample!r}")
        response = entry["response"]
        usage = response["usage"]
        results.append(GenerationResult(
            text=response["choices"][0]["message"]["content"],
            token_counts=TokenCounts(input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"],
                                     reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
        ))
    return results


def install_adapter(*, journal=None):
    from lmms_eval.models import get_model
    backend = get_model("openai")
    if backend.is_simple or backend.__module__ != "lmms_eval.models.chat.openai":
        raise RuntimeError("Think adapter requires the pinned lmms OpenAI chat backend")
    journal_only = os.environ.get("HW_EVAL_JOURNAL_ONLY") == "1"
    if journal_only and journal is None:
        raise ValueError("Judge phase requires an audited response journal")
    if journal is not None and not journal_only:
        _identify_serialized_messages(sys.modules[backend.__module__])
    apply_environment(os.environ)
    mode = mode_from_environment()
    original = backend.generate_until

    @wraps(original)
    def generate_until(self, requests):
        if journal_only:
            return replay_generations(requests, journal, int(os.environ["HW_EVAL_REQUEST_SEED"]))
        adapted = adapt_requests(requests, mode, identify=journal is not None)
        if not adapted:
            return []
        # A suite process normally evaluates one task. Group mixed-task calls
        # by budget as well, so concurrent SDK calls cannot borrow another
        # task's cap. Restore results to the caller's original order.
        groups = {}
        for index, request in enumerate(adapted):
            budget = int(request.args[2].get("max_new_tokens", 1024))
            if budget <= 0:
                raise ValueError(f"max_new_tokens must be positive, got {budget}")
            groups.setdefault(budget, []).append((index, request))

        completions = self.client.chat.completions
        create = completions.create
        responses = [None] * len(adapted)
        try:
            for budget, indexed_requests in groups.items():
                @wraps(create)
                def create_with_budget(*args, **payload):
                    key = "max_completion_tokens" if "max_completion_tokens" in payload else "max_tokens"
                    payload[key] = budget
                    if journal is not None:
                        return _audited_completion(create, journal, budget, *args, **payload)
                    return create(*args, **payload)

                completions.create = create_with_budget
                # generate_until joins its worker threads before returning.
                results = original(self, [request for _, request in indexed_requests])
                if len(results) != len(indexed_requests):
                    raise RuntimeError("lmms backend returned an unexpected number of responses")
                for (index, _), result in zip(indexed_requests, results):
                    responses[index] = result
            return responses
        finally:
            completions.create = create

    backend.generate_until = generate_until
    return backend


def _evaluate(journal=None):
    if journal is None:
        install_adapter()
    else:
        install_adapter(journal=journal)
    if mode_from_environment() == "think":
        from lmms_eval.api.task import ConfigurableTask

        if journal is None:
            install_think_scoring(ConfigurableTask)
        else:
            install_think_scoring(ConfigurableTask, team=True)
    if os.environ.get("HW_EVAL_BOUNDED_MMVET") == "1":
        from lmms_eval.tasks.mmvet import utils
        from .mmvet_judge import install

        install(utils)
    if os.environ.get("HW_EVAL_JOURNAL_ONLY") == "1":
        from lmms_eval.api.task import ConfigurableTask
        from .parallel_judge import install_parallel_doc_judge

        workers = int(os.environ["HW_EVAL_JUDGE_CONCURRENCY"])
        install_parallel_doc_judge(ConfigurableTask, workers)
        if os.environ.get("HW_EVAL_MMBENCH_JUDGE") == "1":
            from lmms_eval.tasks.mmbench.en_utils import mmbench_evaluator
            from .parallel_judge import install_parallel_circular_eval

            install_parallel_circular_eval(mmbench_evaluator, workers)
    from lmms_eval.__main__ import cli_evaluate
    cli_evaluate()


def main():
    if path := os.environ.get("HW_EVAL_RESPONSE_JOURNAL"):
        with ResponseJournal(Path(path)) as journal:
            _evaluate(journal)
    else:
        _evaluate()


if __name__ == "__main__":
    main()

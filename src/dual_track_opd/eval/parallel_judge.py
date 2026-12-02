"""Dispatch independent native judgment work concurrently during journal replay."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import wraps

REASONING_TAGS = '[["<think>", "</think>"], ["<analysis>", "</analysis>"]]'
DOC_KEYS = {
    "mathverse_testmini": "sample_index",
    "mathvista_testmini_cot_offline": "pid",
    "mathvista_testmini_format_offline": "pid",
    "mathvista_testmini_solution_offline": "pid",
    "mmvet_offline": "question_id",
}


def install_parallel_doc_judge(task_class, workers):
    from lmms_eval.api.reasoning import parse_reasoning_tags_config, strip_reasoning_tags

    native_filters = task_class.apply_filters

    @wraps(native_filters)
    def apply_filters(task):
        filtered = native_filters(task)
        if not (key := DOC_KEYS.get(task.config.task)) or not task.instances:
            return filtered
        if task.config.repeats != 1 or any(list(req.filtered_resps) != ["none"] for req in task.instances):
            raise ValueError(f"Unexpected filters or repeats for parallel judging of {task.config.task}")
        tags = parse_reasoning_tags_config(cli_value=REASONING_TAGS, task_value=task.config.reasoning_tags)

        docs = task.eval_docs_no_media
        inputs = {}
        for req in task.instances:
            doc = docs[req.doc_id]
            prediction = req.filtered_resps["none"]
            if doc[key] in inputs or not isinstance(prediction, str):
                raise ValueError(f"Expected one prediction per {task.config.task} document")
            inputs[doc[key]] = (doc, strip_reasoning_tags(prediction, tags) if tags is not None else prediction)

        native_score = task.process_results

        def score(item):
            doc, prediction = item
            return native_score(doc, [prediction])

        with ThreadPoolExecutor(max_workers=workers) as pool:
            verdicts = dict(zip(inputs, pool.map(score, inputs.values())))

        def process_results(doc, results):
            if results != [inputs[doc[key]][1]]:
                raise ValueError(f"Evaluator changed the prediction for {task.config.task} {doc[key]!r}")
            return verdicts[doc[key]]

        # The pinned evaluator still records each sample and aggregates native metrics.
        task.process_results = process_results
        return filtered

    task_class.apply_filters = apply_filters


def install_parallel_circular_eval(evaluator, workers):
    import pandas as pd

    native_eval = evaluator.eval_result
    native_group_score = evaluator.eval_sub_data

    @wraps(native_eval)
    def eval_result(results, eval_method):
        # Match the pinned CircularEval input ordering and rotation grouping.
        modulus = 1_000_000
        data = pd.DataFrame(results).sort_values(by="index")
        data["prediction"] = data["prediction"].astype(str)
        data = data.rename(columns=lambda name: name if name in "ABCD" else name.lower())
        answers = dict(zip(data["index"], data["answer"]))
        main_ids = set(data.loc[data["index"] < modulus, "index"])
        groups = {index: rows for index, rows in data.groupby(data["index"] % modulus, sort=False)
                  if index in main_ids}

        def score(rows):
            return native_group_score(rows, answers)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            verdicts = dict(zip(groups, pool.map(score, groups.values())))

        def group_score(rows, _answers):
            return verdicts[rows["index"].iloc[0] % modulus]

        evaluator.eval_sub_data = group_score
        try:
            return native_eval(results, eval_method)
        finally:
            evaluator.eval_sub_data = native_group_score

    evaluator.eval_result = eval_result

import ast
import re
from collections import defaultdict

from dual_track_opd.eval.answer_extraction import (  # noqa: F401
    mmmu_pro_v2_extract_pred,
    mmmu_pro_v2_process_results,
)

# Same question/options rendering as the upstream mmmu_pro_standard task,
# but the answer instruction asks for <answer> tags so long-CoT checkpoints
# terminate cleanly and can be scored without first-letter-in-CoT artifacts.
POST_PROMPT = "Answer with the option letter inside <answer></answer> tags."


def replace_images_tokens(input_string):
    for i in range(1, 8):
        question_text = f"<image {i}>"
        query_text = "<image>"
        if question_text in input_string:
            input_string = input_string.replace(question_text, query_text)
    return input_string


def parse_options(options):
    option_letters = [chr(ord("A") + i) for i in range(len(options))]
    return "\n".join(f"{letter}. {option}" for letter, option in zip(option_letters, options))


def construct_prompt(doc, post_prompt=POST_PROMPT):
    question = doc["question"]
    parsed_options = parse_options(ast.literal_eval(doc["options"]))
    return f"{question}\n{parsed_options}\n\n{post_prompt}"


def mmmu_pro_v2_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    question = construct_prompt(doc)
    return question


def mmmu_pro_v2_doc_to_visual(doc):
    prompt = construct_prompt(doc)
    image_tokens = re.findall(r"<image \d+>", prompt)
    image_tokens = sorted({token.strip("<>").replace(" ", "_") for token in image_tokens})
    return [doc[token].convert("RGB") for token in image_tokens]


def mmmu_pro_v2_aggregate_results(results):
    evaluation_result = {}
    subset_to_eval_samples = defaultdict(list)
    for result in results:
        subset_to_eval_samples[result["subject"]].append(result)

    for subset, sub_eval_samples in subset_to_eval_samples.items():
        acc = sum(1 for s in sub_eval_samples if s["answer"] == s["parsed_pred"]) / len(sub_eval_samples)
        evaluation_result[subset] = {"acc": acc, "num_example": len(sub_eval_samples)}

    total = sum(v["num_example"] for v in evaluation_result.values())
    if total == 0:
        return 0.0
    all_ins_acc = sum(v["acc"] * v["num_example"] for v in evaluation_result.values()) / total
    return all_ins_acc

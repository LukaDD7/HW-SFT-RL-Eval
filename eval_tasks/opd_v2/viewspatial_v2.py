from dual_track_opd.eval.answer_extraction import viewspatial_v2_process_results  # noqa: F401

# Prompt mirrors the original ViewSpatial-Bench task but asks for the
# letter inside <answer> tags so long-CoT checkpoints can finish within
# budget and still be scored deterministically.
POST_PROMPT = (
    "Reply only to the corresponding option.\n"
    "Answer with the option letter inside <answer></answer> tags."
)


def viewspatial_v2_doc_to_text(doc):
    question = doc["question"]
    choices = doc["choices"]
    question_text = f"Question: {question}\n"
    choices_text = f"Choices: {choices}\n"
    return question_text + choices_text + POST_PROMPT


def viewspatial_v2_doc_to_visual(doc):
    return [visual.convert("RGB") for visual in doc["images"]]


def viewspatial_v2_aggregate_results(results):
    total_score = 0.0
    for res in results:
        total_score += res["score"]
    return total_score / len(results) if results else 0.0

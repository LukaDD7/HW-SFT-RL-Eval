from dual_track_opd.eval.answer_extraction import strip_stale_answer_tags

from lmms_eval.tasks.dynamath.reasoning.utils import (  # noqa: E402
    SYSTEM_PROMPT,
    dynamath_aggregate_results_average,
    dynamath_aggregate_results_worst,
    dynamath_doc_to_messages_cot,
    dynamath_doc_to_text_cot,
    dynamath_doc_to_visual,
    dynamath_process_results as _upstream_dynamath_process_results,
)

# lmms-eval v0.7.1's TaskManager indexes bundled tasks first, so a yaml with
# the upstream task name would silently lose the conflict resolution.  The
# v2 name sidesteps that; these aliases keep the official doc-to-* functions
# and scoring chain exactly as-is.
dynamath_v2_doc_to_text = dynamath_doc_to_text_cot
dynamath_v2_doc_to_visual = dynamath_doc_to_visual
dynamath_v2_doc_to_messages = dynamath_doc_to_messages_cot
dynamath_v2_aggregate_results_average = dynamath_aggregate_results_average
dynamath_v2_aggregate_results_worst = dynamath_aggregate_results_worst


def dynamath_v2_process_results(doc, results):
    # Upstream dynamath_process_results feeds raw predictions into
    # reasoning_utils.compute_score, whose extract_anwser_tag uses re.search
    # (first <answer> match).  MMF-SFT models emit multiple directed-style
    # blocks; the final one holds the settled answer.  Strip earlier tags so
    # the first-match semantics land on the settled answer, keeping every
    # other scoring step identical.
    preds = [str(p) for p in results]
    retagged = [strip_stale_answer_tags(p) for p in preds]
    return _upstream_dynamath_process_results(doc, retagged)

"""Prompt-mode regression tests: conflicts, actual Jinja render, and run isolation."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from dual_track_opd.eval.thinking_adapter import (
    ASSISTANT_HEADER, DYNAMATH_SYSTEM_PROMPT, NO_THINK_SYSTEM_PROMPT,
    SUFFIXES, THINKING_MATH_INSTRUCTION, THINKING_SYSTEM_PROMPT,
    apply_environment, apply_openai_messages, build_chat_template,
    load_chat_template, normalize_mode,
    protocol_record, render_probe, validate_resume_protocol,
)

PLAIN = """{%- for message in messages %}
{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"""
HARD_THINK = PLAIN.replace("assistant\\n'", "assistant\\n<think>\\n'")
CONDITIONAL = PLAIN.replace("assistant\\n'", "assistant\\n'") + """
{%- if add_generation_prompt %}
{%- if enable_thinking is defined and enable_thinking is false %}
{{- '<think>\\n\\n</think>\\n\\n' }}
{%- else %}{{- '<think>\\n' }}{%- endif %}{%- endif %}"""


@pytest.mark.parametrize("mode", ["auto", "think", "no-think"])
def test_prompt_protocol_uses_benchmark_budget_policy(mode):
    record = protocol_record(mode)
    assert record["generation_budget_policy"] == "benchmark_config"
    assert "max_new_tokens" not in record
    if mode != "auto":
        assert record["version"] == "open-mopd-b6-prompt-v4"


@pytest.mark.parametrize("source", [PLAIN, HARD_THINK, CONDITIONAL])
@pytest.mark.parametrize("mode", ["think", "no-think"])
def test_render_changes_only_generation_suffix(source, mode):
    messages = [{"role": "system", "content": "Instructions"},
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": "<think>Past reasoning</think>Earlier answer"},
                {"role": "user", "content": "Next question"}]
    original = render_probe(source, messages)
    expected = original.rpartition(ASSISTANT_HEADER)[0] + ASSISTANT_HEADER
    expected += "<think>\n" if mode == "think" else ""
    assert render_probe(build_chat_template(source, mode), messages) == expected


def test_unknown_template_fails():
    with pytest.raises(ValueError, match="Qwen assistant"):
        render_probe(build_chat_template("USER: question ASSISTANT:", "think"), [])


def test_auto_preserves_native_protocol():
    messages = [{"role": "system", "content": DYNAMATH_SYSTEM_PROMPT}]
    assert apply_openai_messages(messages, task_name="dynamath", mode="auto") is messages
    assert build_chat_template(HARD_THINK, "auto") == HARD_THINK
    env = {"SFT_RL_SYSTEM_INSTRUCTION": "historical override"}
    apply_environment(env, "auto")
    assert env["SFT_RL_SYSTEM_INSTRUCTION"] == "historical override"


@pytest.mark.parametrize("mode", ["think", "no-think"])
def test_adapter_clears_legacy_injection(mode):
    env = {"SFT_RL_SYSTEM_INSTRUCTION": "stale",
           "VISION_OPD_THINK_SYSTEM_PROMPT": "stale", "VISION_OPD_THINK_MATH_TASKS": "stale",
           "VISION_OPD_MAX_NEW_TOKENS_CAP": "4096"}
    apply_environment(env, mode)
    assert env == {"SFT_RL_THINK_MODE": mode}


@pytest.mark.parametrize("mode", ["think", "no-think"])
@pytest.mark.parametrize(
    "task",
    [
        "gqa", "mmbench", "viewspatial", "mmmu_pro", "dynamath", "remi",
        "mindcube_full", "vqav2_val", "scienceqa_img", "mv-math",
        "mathverse_testmini", "mathvista_testmini", "mmsi_bench", "blink",
        "mmvet",
    ],
)
def test_project15_messages_are_conflict_free_and_preserve_media(task, mode):
    question = "Original question, A. 1 B. 2."
    suffix = SUFFIXES.get(task, ("Answer with the option letter inside <answer></answer> tags.", ""))[0]
    messages = [{"role": "user", "content": [
        {"type": "text", "text": question + "\n\n" + suffix},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,TEST"}},
    ]}]
    if task == "dynamath":
        messages.insert(0, {"role": "system", "content": [{"type": "text", "text": DYNAMATH_SYSTEM_PROMPT}]})
    saved = copy.deepcopy(messages)
    result = apply_openai_messages(messages, task_name=task, mode=mode)
    expected = THINKING_SYSTEM_PROMPT if mode == "think" else NO_THINK_SYSTEM_PROMPT
    if task == "dynamath":
        expected += THINKING_MATH_INSTRUCTION
    assert result[0] == {"role": "system", "content": expected}
    assert result[-1]["content"][0]["text"].startswith(question)
    assert result[-1]["content"][1] == messages[-1]["content"][1]
    assert "Do not provide reasoning." not in result[-1]["content"][0]["text"]
    assert "response must include two parts" not in result[0]["content"]
    assert messages == saved
    assert apply_openai_messages(result, task_name=task, mode=mode) == result


def test_original_question_is_not_rewritten():
    # A formatting phrase embedded within a question is not a benchmark footer.
    text = 'Quote "Return only the final answer. Do not provide reasoning." and explain its meaning.'
    result = apply_openai_messages([{"role": "user", "content": text}], task_name="remi", mode="think")
    assert result[-1]["content"] == text


def test_resume_requires_same_mode_and_protocol():
    validate_resume_protocol(None, protocol_record("auto"))
    validate_resume_protocol(protocol_record("think"), protocol_record("think"))
    for previous in (None, protocol_record("auto"), protocol_record("no-think")):
        with pytest.raises(ValueError, match="resume thinking protocol mismatch"):
            validate_resume_protocol(previous, protocol_record("think"))


def test_load_checkpoint_template_variants(tmp_path):
    config = tmp_path / "chat_template.json"
    config.write_text(json.dumps({"chat_template": PLAIN}))
    assert load_chat_template(tmp_path) == PLAIN
    (tmp_path / "chat_template.jinja").write_text(HARD_THINK)
    assert load_chat_template(tmp_path) == HARD_THINK


def test_invalid_mode_and_unsupported_tasks_fail():
    with pytest.raises(ValueError, match="invalid think mode"):
        normalize_mode("thnik")
    with pytest.raises(ValueError, match="B6 and Project15 tasks only"):
        apply_openai_messages([], task_name="unknown_task", mode="think")


def test_project15_task_aliases_are_supported():
    from dual_track_opd.eval.thinking_adapter import TASK_ALIASES

    expected = {
        "mindcube_full", "vqav2_val", "scienceqa_img", "mv-math",
        "mathverse_testmini", "mathvista_testmini", "mmsi_bench", "blink",
        "mmvet",
    }
    assert expected.issubset(TASK_ALIASES)


@pytest.mark.parametrize(
    ("task", "original", "benchmark"),
    [
        ("scienceqa_img_offline", "scienceqa_img", "scienceqa"),
        ("mindcube_full_offline", "mindcube_full", "mindcube"),
        ("mmbench_en_dev_offline", "mmbench_en_dev", "mmbench"),
        ("mathverse_testmini_offline", "mathverse_testmini", "mathverse"),
    ],
)
def test_offline_task_aliases_preserve_prompt_adapter(task, original, benchmark):
    from dual_track_opd.eval.thinking_adapter import TASK_ALIASES

    assert TASK_ALIASES[task] == benchmark
    assert apply_openai_messages([], task_name=task, mode="think") == apply_openai_messages(
        [], task_name=original, mode="think"
    )

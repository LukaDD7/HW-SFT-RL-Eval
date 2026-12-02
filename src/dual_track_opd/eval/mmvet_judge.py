"""Bound retries while preserving the upstream MMVet prompt and score rubric."""
from __future__ import annotations

import re
from functools import lru_cache

SCORE = r"(?:0(?:\.[0-9])?|1(?:\.0)?)"


def install(task, progress=None):
    client = task.server.client.with_options(max_retries=0)

    @lru_cache(maxsize=1024)
    def get_score(prompt):
        last_error = None
        for _ in range(3):
            try:
                response = client.chat.completions.create(
                    model=task.MODEL_VERSION,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=16,
                    timeout=60,
                    extra_body={"structured_outputs": {"regex": SCORE}},
                )
                value = (response.choices[0].message.content or "").strip()
                if re.fullmatch(SCORE, value):
                    if progress:
                        progress.touch()
                    return value, response.model
                last_error = ValueError("MMVet judge returned a value outside its score rubric")
            except Exception as exc:
                last_error = exc
        raise RuntimeError("MMVet judge failed after three attempts") from last_error

    task.get_chat_response = lambda prompt, **_: get_score(prompt)

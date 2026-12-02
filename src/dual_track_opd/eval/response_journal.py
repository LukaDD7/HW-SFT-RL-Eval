"""Persist successful lmms chat responses before the scorer can consume them."""
from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Lock


class IdentifiedMessages(list):
    def __init__(self, messages, sample):
        super().__init__(messages)
        self.sample = sample


def validate_completion(content, reason, usage, budget, context):
    if not isinstance(content, str) or reason not in {"stop", "length"}:
        raise ValueError(f"Invalid generation response: finish_reason={reason!r}")
    prompt = usage.get("prompt_tokens")
    output = usage.get("completion_tokens")
    if not isinstance(prompt, int) or not isinstance(output, int) or not 0 <= output <= budget:
        raise ValueError("Missing or inconsistent generation token counts")
    if prompt + budget > context:
        raise ValueError(f"Prompt tokens {prompt} plus output budget {budget} exceed context {context}")


class ResponseJournal:
    """Index append-only records by sample identity, tolerating an interrupted final write."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = Lock()
        self.records = {}

    def __enter__(self):
        self.stream = self.path.open("a+b")
        try:
            self.stream.seek(0)
            while line := self.stream.readline():
                offset = self.stream.tell() - len(line)
                if not line.endswith(b"\n"):
                    self.stream.truncate(offset)
                    break
                item = json.loads(line)
                sample = tuple(item["sample"])
                if sample in self.records:
                    raise ValueError(f"Duplicate response for {sample!r} in {self.path}")
                self.records[sample] = offset
        except BaseException:
            self.stream.close()
            raise
        return self

    def __exit__(self, *_):
        self.stream.close()

    def get(self, sample):
        with self.lock:
            if sample not in self.records:
                return None
            self.stream.seek(self.records[sample])
            return json.loads(self.stream.readline())

    def save(self, sample, response, *, seed, budget):
        with self.lock:
            if sample in self.records:
                raise ValueError(f"Duplicate response for {sample!r}")
            self.stream.seek(0, os.SEEK_END)
            offset = self.stream.tell()
            row = {"sample": sample, "seed": seed, "budget": budget, "response": response}
            self.stream.write(json.dumps(row, ensure_ascii=False).encode() + b"\n")
            self.stream.flush()
            self.records[sample] = offset

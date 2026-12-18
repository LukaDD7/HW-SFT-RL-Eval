"""Deduplicate training material against the four official evaluation inputs."""
from __future__ import annotations

import base64
import hashlib
import io
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps

IMAGE_MARKER = re.compile(r"<image(?:[ _]?\d+)?>", re.IGNORECASE)
OPTION_LINE = re.compile(r"(?m)^[ \t]*(?:\(([A-J])\)|([A-J])[.\):：])[ \t]*[^\n]+$")
TOKEN = re.compile(r"\w+|[+\-*/^=<>%]", re.UNICODE)
_DCT = np.cos((np.arange(32) + 0.5) * np.arange(8)[:, None] * np.pi / 32)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def question_key(question: str) -> str:
    value = OPTION_LINE.split(question, maxsplit=1)[0]
    value = IMAGE_MARKER.sub(" ", value)
    value = unicodedata.normalize("NFKC", value).casefold()
    value = re.sub(r"^\s*(?:question|problem)\s*:\s*", "", value)
    return " ".join(TOKEN.findall(value))


def image_bytes(value):
    if isinstance(value, dict):
        return value.get("bytes") or b""
    if isinstance(value, bytes):
        return value
    if isinstance(value, str) and value.strip():
        return base64.b64decode(value, validate=True)
    return b""


def image_keys(payload: bytes, *, training=False):
    with Image.open(io.BytesIO(payload)) as source:
        width, height = source.size
        if training and (min(width, height) < 16 or max(width, height) > 100 * min(width, height)
                         or width * height > 25_000_000 or len(payload) > 8 * 1024**2):
            raise ValueError("Unusable training image dimensions or size")
        image = ImageOps.exif_transpose(source).convert("RGB")
        pixels = hashlib.sha256(f"{image.width}x{image.height}:".encode() + image.tobytes()).digest()
        gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        spectrum = (_DCT @ np.asarray(gray, dtype=np.float64) @ _DCT.T).ravel()[1:]
        median = np.median(spectrum)
        near = int.from_bytes(np.packbits(np.r_[False, spectrum > median]).tobytes(), "big")
    return hashlib.sha256(payload).digest(), pixels, near


class Exclusions:
    def __init__(self):
        self.questions = set()
        self.exact_images = set()
        self.near_images = defaultdict(set)

    @staticmethod
    def bands(value):
        return ((index, (value >> (16 * index)) & 0xFFFF) for index in range(4))

    def add(self, question, images):
        if len(question) >= 48:
            self.questions.add(question)
        for payload_hash, pixel_hash, near in images:
            self.exact_images.update((payload_hash, pixel_hash))
            for band in self.bands(near):
                self.near_images[band].add(near)

    def match(self, question, images):
        if question in self.questions:
            return "question"
        for payload_hash, pixel_hash, near in images:
            if payload_hash in self.exact_images or pixel_hash in self.exact_images:
                return "image"
            for band in self.bands(near):
                if any((other ^ near).bit_count() <= 2 for other in self.near_images.get(band, ())):
                    return "near_image"
        return None


def official_exclusions(assets: Path):
    from dual_track_opd.eval.team_project15 import HUB_INPUTS

    expected = {"MMMU-Pro": 1730, "MMBench": 4329, "MathVerse": 3940, "ReMI": 2600}
    groups = {"ReMI": [assets / "datasets/ReMI/test.parquet"]}
    for name in expected.keys() - groups.keys():
        repo, revision, patterns = HUB_INPUTS[name]
        snapshot = assets / "hf_cache/hub" / f"datasets--{repo}/snapshots/{revision}"
        groups[name] = [p for pattern in patterns for p in sorted(snapshot.glob(pattern))]

    index = Exclusions()
    records = {}
    for name in expected:
        rows, images = 0, 0
        files = groups[name]
        if not files:
            raise ValueError(f"Missing pinned {name} parquet files under {assets}")
        records[name] = {"files": []}
        for path in files:
            parquet = pq.ParquetFile(path)
            question_cols = [c for c in ("question", "question_for_eval") if c in parquet.schema_arrow.names]
            image_cols = [c for c in parquet.schema_arrow.names if c == "image" or re.fullmatch(r"image_\d+", c)]
            if not question_cols or not image_cols:
                raise ValueError(f"Missing question or image columns: {path}")
            for batch in parquet.iter_batches(columns=question_cols + image_cols, batch_size=16):
                for row in batch.to_pylist():
                    keys = [image_keys(payload) for col in image_cols if (payload := image_bytes(row[col]))]
                    for col in question_cols:
                        index.add(question_key(str(row[col] or "")), ())
                    index.add("", keys)
                    rows += 1
                    images += len(keys)
            records[name]["files"].append({"path": str(path.relative_to(assets)), "sha256": file_sha256(path)})
        if rows != expected[name] or not images:
            raise ValueError(f"Unexpected {name} inventory: {rows} rows, {images} images")
        records[name].update(rows=rows, image_occurrences=images)
        print(f"Indexed {name}: {rows} rows and {images} image occurrences", flush=True)
    return index, records

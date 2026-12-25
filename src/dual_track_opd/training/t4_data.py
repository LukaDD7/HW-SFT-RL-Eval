"""Build a pinned math/comprehensive RL mixture and an independent validation split."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from PIL import Image

from .t4_exclusions import IMAGE_MARKER, OPTION_LINE, Exclusions, file_sha256, image_bytes, image_keys, official_exclusions, question_key
from .t4_reward import AMBIGUOUS, BOOLEAN, MATH_SYNTAX, math_text, option_letter, score_answer, text_value, unbox

RECIPE = Path(__file__).resolve().parents[3] / "configs/training/t4_targeted_rl.yaml"
SYSTEM = (
    "Use the image and question to solve the problem. Put your reasoning in <think>...</think> "
    "and your final answer in one <answer>...</answer> tag. For a question with lettered options, "
    "give only the option letter in the answer tag. For other questions, give only the requested value or short answer."
)
QUANTITATIVE_CHARTS = "Quantitative Charts"
CHARTS = "Tables/Diagrams/Charts"
CHART_ARITHMETIC = re.compile(r"\b(?:difference|ratio|median|mean|average|percentage|percent|combined|sum|"
                              r"increase|decrease|how much more|how many more|times as)\b", re.IGNORECASE)
UNSAFE_MARKUP = re.compile(r"</?(?:answer|think|thought|video|audio)(?:[\s>])|<\|im_(?:start|end)\|>", re.IGNORECASE)
COMPOSITE_ANSWER = re.compile(r"\b(?:or|and|respectively)\b|[\n;]", re.IGNORECASE)
SHARD_ROWS = 512


def ranked(seed, *parts):
    return hashlib.sha256(json.dumps([seed, *parts], ensure_ascii=False).encode()).digest()


def data_policy_sha256(policy):
    return hashlib.sha256(json.dumps(policy, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def clean_question(question, count):
    question = str(question or "").strip()
    if not question or len(question) > 6000 or not 1 <= count <= 3 or UNSAFE_MARKUP.search(question):
        return None
    if re.search(r"(?im)^\s*(?:solution|correct answer)\s*:\s*\S", question):
        return None
    markers = IMAGE_MARKER.findall(question)
    numbered = [int(match[0]) for marker in markers if (match := re.search(r"\d+", marker))]
    if numbered and numbered != list(range(1, count + 1)):
        return None
    if not markers:
        return "<image>\n" * count + question
    return IMAGE_MARKER.sub("<image>", question) if len(markers) == count else None


def answer_rule(question, ground_truth, published_rule):
    gold = unbox(str(ground_truth or ""))
    if not gold or len(gold) > 256 or UNSAFE_MARKUP.search(gold):
        return None
    option = option_letter(gold)
    labels = {match[1] or match[2] for match in OPTION_LINE.finditer(question)}
    options = published_rule.get("options") or []
    if option and (option in labels or (len(options) >= 2 and ord(option) - ord("A") < len(options))):
        return option, "choice"
    if text_value(gold) in BOOLEAN:
        return gold, "boolean"
    if option or labels or options or COMPOSITE_ANSWER.search(gold):
        return None
    if MATH_SYNTAX.search(gold) and re.search(r"\d|[=\\π∞]", gold):
        if AMBIGUOUS.search(gold) or len(math_text(gold)) > 140:
            return None
        return gold, "math"
    if len(gold.split()) <= 8 and len(gold) <= 96:
        return gold, "exact"
    return None


def virl_difficulty(row):
    small, large = row["PassRate_7BBase"], row["PassRate_32BTrained"]
    if small is not None and 0.125 <= small <= 0.875:
        return 0, "7b_mixed"
    if large is not None and 0.125 <= large < 1:
        return 1, "32b_mixed"
    return 2, "other"


def read_virl(root, source, groups, seed):
    parquet = root / "39Krelease.parquet"
    digest = file_sha256(parquet)
    metadata = root / ".cache/huggingface/download/39Krelease.parquet.metadata"
    if metadata.is_file():
        revision, etag, *_ = metadata.read_text().splitlines()
        if revision != source["revision"] or etag != digest:
            raise ValueError("ViRL39K metadata does not match the pinned revision and parquet")
    elif digest != "ea1655368fd3774d37baf54c65aef345b0766f4c80d6aeac91a311fa7e4fba92":
        raise ValueError("ViRL39K parquet does not match the pinned release")
    candidates = {group: [] for group in groups}
    for row in pq.read_table(parquet).to_pylist():
        category = row["category"]
        uid = f"virl:{row['source']}:{row['qid']}"
        record = (virl_difficulty(row)[0], ranked(seed, uid), row)
        if category in candidates:
            candidates[category].append(record)
        if category == CHARTS and QUANTITATIVE_CHARTS in candidates and CHART_ARITHMETIC.search(row["question"]):
            candidates[QUANTITATIVE_CHARTS].append(record)
    return candidates, {**source, "file": parquet.name, "sha256": digest}


def read_rstg(root, source, groups, seed):
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    candidates = {group: [] for group in groups}
    source_counts = Counter()
    domain_counts = Counter()
    all_ids = set()
    for entry in manifest["shards"]:
        path = root / entry["path"]
        if path.stat().st_size != entry["bytes"] or file_sha256(path) != entry["sha256"]:
            raise ValueError(f"T3 RL shard fails published integrity check: {path.name}")
        parquet = pq.ParquetFile(path)
        if parquet.metadata.num_rows != entry["rows"]:
            raise ValueError(f"T3 RL shard row count changed: {path.name}")
        for batch in parquet.iter_batches(batch_size=64):
            for row in batch.to_pylist():
                domain, uid = row["domain"], row["sample_id"]
                if not uid or uid in all_ids:
                    raise ValueError("T3 exact release has a missing or duplicate sample ID")
                all_ids.add(uid)
                source_counts[row["dataset"]] += 1
                domain_counts[domain] += 1
                if domain in candidates:
                    candidates[domain].append((0, ranked(seed, uid), row))
    if len(all_ids) != manifest["rows"] or len(all_ids) != 15000 or dict(source_counts) != manifest["source_counts"]:
        raise ValueError("Incomplete T3 RL split")
    return candidates, {**source, "manifest_sha256": file_sha256(manifest_path),
                        "rows": len(all_ids), "source_counts": source_counts, "domains": domain_counts}


def source_example(row, source, virl_root):
    if source == "virl":
        image_paths = row["image"] or []
        root = (virl_root / "images").resolve()
        paths = [(virl_root / part).resolve() for part in image_paths]
        if any(not path.is_relative_to(root) for path in paths) or not 1 <= len(paths) <= 3:
            return None
        payloads = [path.read_bytes() for path in paths]
        return (f"virl:{row['source']}:{row['qid']}", row["source"], payloads,
                row["question"], row["answer"], {}, virl_difficulty(row)[1])
    payload = image_bytes(row["image"])
    if hashlib.sha256(payload).hexdigest() != row["image_sha256"]:
        raise ValueError(f"T3 RL release image SHA-256 mismatch at {row['sample_id']}")
    rule = json.loads(row["rule_solution_json"])
    if row["ground_truth"] not in rule.get("references", []):
        return None
    return (f"rstg:{row['sample_id']}", row["source"], [payload], row["question"],
            row["ground_truth"], rule, "unscored")


def eligible_record(row, source, group, ability, virl_root):
    try:
        example = source_example(row, source, virl_root)
    except FileNotFoundError:
        return "missing_image", None
    if example is None:
        return "source_schema", None
    uid, origin, payloads, question, answer, rule, difficulty = example
    question = clean_question(question, len(payloads))
    if question is None:
        return "question_or_media_count", None
    target = answer_rule(question, answer, rule)
    if target is None:
        return "answer_rule", None
    ground_truth, reward_type = target
    if group == QUANTITATIVE_CHARTS and reward_type != "math":
        return "chart_non_numeric", None
    if not score_answer(ground_truth, ground_truth, reward_type):
        return "gold_failed", None
    try:
        hashes = [image_keys(payload, training=True) for payload in payloads]
    except (OSError, ValueError, Image.DecompressionBombError):
        return "invalid_image", None
    record = {
        "sample_uid": uid,
        "data_source": f"t4_{ability}",
        "ability": ability,
        "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
        "images": [{"bytes": payload, "path": None} for payload in payloads],
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": {"reward_type": reward_type, "source": source, "original_source": origin,
                       "group": group, "difficulty_proxy": difficulty, "sample_uid": uid},
    }
    return None, (record, question_key(question), hashes)


def select_group(candidates, ability, source, group, count, excluded, seen, uids, virl_root):
    records = []
    dropped = Counter()
    for _, _, row in sorted(candidates, key=lambda item: item[:2]):
        reason, result = eligible_record(row, source, group, ability, virl_root)
        if reason is not None:
            dropped[reason] += 1
            continue
        record, question, images = result
        if record["sample_uid"] in uids:
            dropped["sample_uid"] += 1
            continue
        if reason := excluded.match(question, images):
            dropped[f"eval_{reason}"] += 1
            continue
        if reason := seen.match(question, images):
            dropped[f"split_{reason}"] += 1
            continue
        seen.add(question, images)
        uids.add(record["sample_uid"])
        records.append(record)
        if len(records) == count:
            break
    if len(records) != count:
        raise ValueError(f"Insufficient eligible {ability}/{source}/{group}: {len(records)}/{count}. Rejections: {dropped}")
    return records, dropped


def write_split(directory, name, rows):
    file_records = []
    for start in range(0, len(rows), SHARD_ROWS):
        shard = rows[start:start + SHARD_ROWS]
        path = directory / f"{name}-{start // SHARD_ROWS:03}.parquet"
        pq.write_table(pa.Table.from_pylist(shard), path)
        file_records.append({"path": path.name, "rows": len(shard), "sha256": file_sha256(path)})
    return {"rows": len(rows), "files": file_records,
            "abilities": dict(Counter(row["ability"] for row in rows)),
            "reward_types": dict(Counter(row["extra_info"]["reward_type"] for row in rows)),
            "sources": dict(Counter(row["extra_info"]["source"] for row in rows))}


def build(recipe, virl_root, rstg_root, assets, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    config = yaml.safe_load(recipe.read_text())["data"]
    seed = config["seed"]
    excluded, exclusions = official_exclusions(assets)
    seen = Exclusions()
    uids = set()
    sources = {}
    candidates = {}
    for source, root, read in (("virl", virl_root, read_virl), ("rstg", rstg_root, read_rstg)):
        groups = {g for ability in config["quotas"].values() for g in ability.get(source, {})}
        candidates[source], sources[source] = read(root, config["sources"][source], groups, seed)
        print(f"Read {source} candidate groups", flush=True)
    train = []
    validation = []
    audit = []
    for ability, by_source in config["quotas"].items():
        for source, quotas in by_source.items():
            for group, quota in quotas.items():
                holdout = round(quota * config["validation_fraction"])
                records, discarded = select_group(candidates[source][group], ability, source, group, quota + holdout,
                                                  excluded, seen, uids, virl_root)
                records.sort(key=lambda row: ranked(seed, "validation", row["sample_uid"]))
                validation.extend(records[:holdout])
                train.extend(records[holdout:])
                audit.append({"ability": ability, "source": source, "group": group, "train": quota,
                              "validation": holdout, "rejected": discarded,
                              "difficulty_proxy": dict(Counter(r["extra_info"]["difficulty_proxy"] for r in records))})
                print(f"Selected {ability}/{source}/{group}: {quota} train and {holdout} validation", flush=True)
    random.Random(seed).shuffle(train)
    random.Random(seed + 1).shuffle(validation)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".t4-data-") as temporary:
        stage = Path(temporary) / "split"
        stage.mkdir()
        manifest = {"version": "t4-targeted-rl-v1", "seed": seed, "data_policy_sha256": data_policy_sha256(config),
                    "recipe_sha256": file_sha256(recipe),
                    "sources": sources, "benchmark_exclusions": exclusions, "bucket_audit": audit,
                    "train": write_split(stage, "train", train),
                    "validation": write_split(stage, "validation", validation)}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        stage.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=RECIPE)
    for name in ("virl-root", "rstg-root", "eval-assets", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    manifest = build(args.recipe, args.virl_root, args.rstg_root, args.eval_assets, args.output)
    print(json.dumps({key: manifest[key]["abilities"] for key in ("train", "validation")}, indent=2))


if __name__ == "__main__":
    main()

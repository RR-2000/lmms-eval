"""Unassisted, scale-free MOVi-A tasks used by Qwen3-VL flow mapping."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re

from datasets import Dataset
from PIL import Image


LETTERS = "ABCDE"
FRAME_ROOT = Path(os.getenv("MOVI_A_TRAIN_EXPORT_ROOT", "/home/ramanathan/data/movi_a_train_export"))
BALANCED_LABELS = {
    "moved_or_stationary": ("moved", "stationary"),
    "left_or_right": ("left", "right"),
    "collision_or_no_collision": ("collision", "no collision"),
    "five_way_direction": ("left", "right", "up", "down", "stationary"),
}


def _process(dataset, subtask: str) -> Dataset:
    limit = int(os.getenv("MOVI_FLOW_SAMPLES_PER_TASK", "400"))
    rows = [dict(row) for row in dataset if str(row.get("subtask")) == subtask]
    key = lambda row: hashlib.sha1(str(row["qid"]).encode()).hexdigest()
    if limit >= 0 and subtask in BALANCED_LABELS:
        labels = BALANCED_LABELS[subtask]
        per_label = limit // len(labels)
        selected = []
        for label in labels:
            group = sorted((row for row in rows if row["answer_detail"] == label), key=key)
            selected.extend(group[:per_label])
        remainder = limit - len(selected)
        used = {row["qid"] for row in selected}
        selected.extend(sorted((row for row in rows if row["qid"] not in used), key=key)[:remainder])
        rows = selected
    else:
        rows.sort(key=key)
        if limit >= 0:
            rows = rows[:limit]
    return Dataset.from_list(rows)


def process_identify_docs(dataset): return _process(dataset, "identify_target_color_shape")
def process_moved_docs(dataset): return _process(dataset, "moved_or_stationary")
def process_faster_docs(dataset): return _process(dataset, "faster_of_two")
def process_left_right_docs(dataset): return _process(dataset, "left_or_right")
def process_collision_docs(dataset): return _process(dataset, "collision_or_no_collision")
def process_path_docs(dataset): return _process(dataset, "greatest_path_of_five")
def process_direction_docs(dataset): return _process(dataset, "five_way_direction")


def doc_to_visual(doc):
    paths = json.loads(doc["frames_json"])
    resolved = []
    for value in paths:
        source = Path(str(value))
        rebased = FRAME_ROOT / str(doc["sequence_id"]) / "frames" / source.name
        path = rebased if rebased.is_file() else source
        if not path.is_file():
            raise FileNotFoundError(path)
        resolved.append(Image.open(path).convert("RGB"))
    return resolved


def doc_to_text(doc, lmms_eval_specific_kwargs=None):
    kwargs = lmms_eval_specific_kwargs or {}
    frame_ids = json.loads(doc.get("selected_frame_indices_json") or "[]")
    available = [(letter, str(doc.get(letter, ""))) for letter in LETTERS if str(doc.get(letter, "")).strip()]
    options = "\n".join(f"{letter}. {text}" for letter, text in available)
    valid = ", ".join(letter for letter, _ in available)
    return "\n\n".join(
        part for part in [
            str(kwargs.get("pre_prompt", "")).strip(),
            f"The images are ordered and correspond to original frame IDs {frame_ids}.",
            f"Question: {doc['question']}",
            f"Options:\n{options}",
            f"Answer with only one option letter ({valid}).",
        ] if part
    )


def doc_to_target(doc):
    return str(doc["answer"])


def _letter(text: str):
    match = re.search(r"^\s*([A-E])(?:[\s.)]|$)", str(text or ""), re.I)
    return match.group(1).upper() if match else None


def process_results(doc, results):
    response = str(results[0] if results else "")
    parsed = _letter(response)
    entry = {
        "qid": doc["qid"], "sequence_id": doc["sequence_id"], "subtask": doc["subtask"],
        "prediction": response, "parsed_prediction": parsed, "gold": str(doc["answer"]),
        "score": float(parsed == str(doc["answer"])), "parse_success": float(parsed is not None),
        "answer_detail": doc["answer_detail"], "ground_truth": json.loads(doc["ground_truth_json"]),
    }
    return {"accuracy": entry, "parse_success": entry}


def aggregate_accuracy(items):
    return sum(float(item["score"]) for item in items) / len(items) if items else 0.0


def aggregate_parse_success(items):
    return sum(float(item["parse_success"]) for item in items) / len(items) if items else 0.0

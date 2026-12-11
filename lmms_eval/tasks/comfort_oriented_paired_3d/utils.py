"""LMMS adapter for the exact paired COMFORT dataset used by FrameBind."""

from collections import Counter, defaultdict
from pathlib import Path

from datasets import Dataset

from lmms_eval.tasks.comfort_direction_object import utils as base


DATA_ROOT = Path("/home/ramanathan/data/COMFORT_Oriented_Paired_3D")
DATASET_NAME = "COMFORT_Oriented_Paired_3D"
TASK_NAME = "comfort_oriented_paired_3d_direction_object"
ANSWER_FORMATS = ("direction", "object")
DIRECTIONS = ("left", "right", "front", "behind")


def _relation(doc):
    value = doc.get("answer") if doc.get("task") == "direction" else doc.get("direction")
    return str(value or "").strip().lower()


def _target(doc):
    value = doc.get("target_object") if doc.get("task") == "direction" else doc.get("answer")
    return str(value or "").strip()


def process_docs(dataset):
    records = []
    skipped = Counter()
    for source in dataset:
        doc = dict(source)
        answer_format = str(doc.get("task", "")).strip().lower()
        relation = _relation(doc)
        target = _target(doc)
        anchor = str(doc.get("reference_object", "")).strip()
        options = [str(option).strip() for option in (doc.get("options") or [])]
        try:
            answer_index = int(doc.get("answer_index"))
        except (TypeError, ValueError):
            skipped["invalid_answer_index"] += 1
            continue
        if answer_format not in ANSWER_FORMATS or relation not in DIRECTIONS or not anchor or not target:
            skipped["invalid_metadata"] += 1
            continue
        if len(options) != 2 or len(set(options)) != 2:
            skipped["invalid_options"] += 1
            continue
        if answer_index not in (0, 1) or options[answer_index] != str(doc.get("answer", "")).strip():
            skipped["answer_option_mismatch"] += 1
            continue
        image = Path(str(doc.get("image", "")))
        image_path = image if image.is_absolute() else DATA_ROOT / image
        if not image_path.is_file():
            skipped["missing_image"] += 1
            continue
        source_id = f"{doc['scene_id']}::{relation}"
        doc.update(
            {
                "qid": str(doc["id"]),
                "index": str(doc["id"]),
                "source_qid": source_id,
                "source_relation_id": source_id,
                "source_task_family": DATASET_NAME,
                "task_family": TASK_NAME,
                "diagnostic_variant": answer_format,
                "diagnostic_answer_format": answer_format,
                "diagnostic_anchor": anchor,
                "diagnostic_target_object": target,
                "diagnostic_relation": relation,
                "diagnostic_question": str(doc.get("question", "")).strip(),
                "options": options,
                "num_options": 2,
                "gold_option_letter": "AB"[answer_index],
                "answer_idx": answer_index,
                "img_path": str(image_path),
                "image_path": str(image_path),
                "viewpoint": "reference_object",
            }
        )
        records.append(doc)

    grouped = defaultdict(set)
    for row in records:
        grouped[row["source_relation_id"]].add(row["diagnostic_answer_format"])
    incomplete = {key for key, formats in grouped.items() if formats != set(ANSWER_FORMATS)}
    if incomplete:
        skipped["incomplete_pair"] += sum(row["source_relation_id"] in incomplete for row in records)
        records = [row for row in records if row["source_relation_id"] not in incomplete]
    if skipped:
        raise ValueError(f"Unexpected invalid paired COMFORT rows: {dict(skipped)}")
    return Dataset.from_list(records)


doc_to_visual = base.doc_to_visual
doc_to_text = base.doc_to_text
doc_to_target = base.doc_to_target
process_results = base.process_results
aggregate_accuracy = base.aggregate_accuracy
aggregate_object_answer_accuracy = base.aggregate_object_answer_accuracy
aggregate_direction_answer_accuracy = base.aggregate_direction_answer_accuracy
aggregate_object_minus_direction = base.aggregate_object_minus_direction
aggregate_parse_success_rate = base.aggregate_parse_success_rate
aggregate_object_correct_direction_wrong = base.aggregate_object_correct_direction_wrong
aggregate_direction_correct_object_wrong = base.aggregate_direction_correct_object_wrong
aggregate_both_correct = base.aggregate_both_correct
aggregate_both_wrong = base.aggregate_both_wrong


def aggregate_results_for_submission(results, args):
    return base.aggregate_results_for_submission_for_task(
        results,
        args,
        dataset_name=DATASET_NAME,
        task_name=TASK_NAME,
    )

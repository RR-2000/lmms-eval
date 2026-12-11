"""Fixed-camera reference-rotation task with explicit scene object names."""

import json
from pathlib import Path

from lmms_eval.tasks.comfort_direction_object import utils as base
from lmms_eval.tasks.comfort_fixed_camera_ref_rotations_direction_object import (
    utils as rotation,
)


DATA_ROOT = Path(
    "/home/ramanathan/data/COMFORT_Multi_3D_Fixed_Camera_Ref_Rotations"
)
SCENES_PATH = DATA_ROOT / "scenes.jsonl"
DATASET_NAME = "COMFORT_Multi_3D_Fixed_Camera_Ref_Rotations"
TASK_NAME = "comfort_fixed_camera_ref_rotations_direction_object_scene_inventory"


def _load_scene_objects() -> dict[str, list[str]]:
    lookup: dict[str, list[str]] = {}
    with SCENES_PATH.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            scene = json.loads(line)
            scene_id = scene.get("scene_id")
            labels = [
                str(obj.get("label", "")).strip()
                for obj in scene.get("objects", [])
                if isinstance(obj, dict) and str(obj.get("label", "")).strip()
            ]
            if not isinstance(scene_id, str) or not scene_id or len(labels) != 5:
                raise ValueError(f"Invalid scene inventory at {SCENES_PATH}:{line_number}")
            if scene_id in lookup:
                raise ValueError(f"Duplicate scene ID {scene_id!r} at {SCENES_PATH}:{line_number}")
            lookup[scene_id] = labels
    return lookup


SCENE_OBJECTS = _load_scene_objects()


def _add_scene_inventory(doc: dict) -> dict:
    scene_id = str(doc.get("scene_id", ""))
    labels = SCENE_OBJECTS.get(scene_id)
    if labels is None:
        raise ValueError(f"No scene inventory found for {scene_id!r}")
    return {
        **doc,
        "task_family": TASK_NAME,
        "scene_object_labels": labels,
    }


def process_docs(dataset):
    return rotation.process_docs(dataset).map(_add_scene_inventory)


doc_to_visual = rotation.doc_to_visual
doc_to_target = rotation.doc_to_target


def _format_inventory(labels: list[str]) -> str:
    if len(labels) == 1:
        names = labels[0]
    elif len(labels) == 2:
        names = f"{labels[0]} and {labels[1]}"
    else:
        names = f"{', '.join(labels[:-1])}, and {labels[-1]}"
    return f"The following objects are in the scene: {names}."


def doc_to_text(doc, lmms_eval_specific_kwargs=None):
    prompt = base.doc_to_text(doc, lmms_eval_specific_kwargs)
    inventory = _format_inventory(list(doc["scene_object_labels"]))
    marker = "\nQuestion:"
    if marker not in prompt:
        raise ValueError("Base COMFORT prompt does not contain the expected Question marker")
    return prompt.replace(marker, f"\n{inventory}{marker}", 1)


process_results = rotation.process_results
aggregate_accuracy = rotation.aggregate_accuracy
aggregate_object_answer_accuracy = rotation.aggregate_object_answer_accuracy
aggregate_direction_answer_accuracy = rotation.aggregate_direction_answer_accuracy
aggregate_object_minus_direction = rotation.aggregate_object_minus_direction
aggregate_format_switch_gain = rotation.aggregate_format_switch_gain
aggregate_parse_success_rate = rotation.aggregate_parse_success_rate
aggregate_object_parse_success_rate = rotation.aggregate_object_parse_success_rate
aggregate_direction_parse_success_rate = rotation.aggregate_direction_parse_success_rate
aggregate_object_correct_direction_wrong = rotation.aggregate_object_correct_direction_wrong
aggregate_direction_correct_object_wrong = rotation.aggregate_direction_correct_object_wrong
aggregate_both_correct = rotation.aggregate_both_correct
aggregate_both_wrong = rotation.aggregate_both_wrong


def aggregate_results_for_submission(results, args):
    return base.aggregate_results_for_submission_for_task(
        results,
        args,
        dataset_name=DATASET_NAME,
        task_name=TASK_NAME,
    )

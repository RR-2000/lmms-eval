"""Evaluation helpers for the fixed-camera 4COMFORT yaw intervention."""

import os
import re
from pathlib import Path

from lmms_eval.tasks.comfort_direction_object import utils as base


DATA_ROOT = Path(
    "/home/ramanathan/data/COMFORT_Multi_3D_Fixed_Camera_Ref_Rotations"
)
DATASET_NAME = "COMFORT_Multi_3D_Fixed_Camera_Ref_Rotations"
TASK_NAME = "comfort_fixed_camera_ref_rotations_direction_object"
SCENE_PATTERN = re.compile(r"^(scene_\d+)_yaw_(000|090|180|270)$")
# PBS temporarily refused qalter/qdel for this superseded cvml03 submission.
# Keep it from running if the scheduler later dispatches it; job 157802 is the
# intended cvml10 replacement.
SUPERSEDED_PBS_JOB_IDS = {"157744"}


def _rotation_metadata(scene_id: str) -> dict:
    match = SCENE_PATTERN.fullmatch(str(scene_id))
    if not match:
        return {"base_scene_id": None, "reference_yaw_degrees": None}
    return {
        "base_scene_id": match.group(1),
        "reference_yaw_degrees": int(match.group(2)),
    }


def process_docs(dataset):
    pbs_job_id = os.environ.get("PBS_JOBID", "").split(".", 1)[0]
    if pbs_job_id in SUPERSEDED_PBS_JOB_IDS:
        raise RuntimeError(
            f"PBS job {pbs_job_id} was superseded by the cvml10 submission; refusing duplicate evaluation."
        )
    normalized = base.process_docs_for_dataset(
        dataset,
        data_root=DATA_ROOT,
        dataset_name=DATASET_NAME,
        task_name=TASK_NAME,
    )
    return normalized.map(
        lambda doc: {**doc, **_rotation_metadata(doc.get("scene_id", ""))}
    )


doc_to_visual = base.doc_to_visual
doc_to_text = base.doc_to_text
doc_to_target = base.doc_to_target


def process_results(doc, results):
    output = base.process_results(doc, results)
    intervention = {
        "base_scene_id": doc.get("base_scene_id"),
        "reference_yaw_degrees": doc.get("reference_yaw_degrees"),
    }
    for record in output.values():
        if isinstance(record, dict):
            record.update(intervention)
    return output


aggregate_accuracy = base.aggregate_accuracy
aggregate_object_answer_accuracy = base.aggregate_object_answer_accuracy
aggregate_direction_answer_accuracy = base.aggregate_direction_answer_accuracy
aggregate_object_minus_direction = base.aggregate_object_minus_direction
aggregate_format_switch_gain = base.aggregate_format_switch_gain
aggregate_parse_success_rate = base.aggregate_parse_success_rate
aggregate_object_parse_success_rate = base.aggregate_object_parse_success_rate
aggregate_direction_parse_success_rate = base.aggregate_direction_parse_success_rate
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

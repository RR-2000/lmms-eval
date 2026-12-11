"""COMFORT_Oriented_3D GT assistance ladder: SymPL-style and overlay pipelines.

Environment:
  COMFORT_LADDER_LEVEL      required, one of L0..L6
  COMFORT_LADDER_PERMS      cyclic option orders to evaluate (default "0,1,2,3")
  COMFORT_LADDER_IMAGE_DIR  if set, save every distinct model-visible image once
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

from datasets import Dataset
from loguru import logger as eval_logger

from lmms_eval.tasks._task_utils.file_utils import generate_submission_file
from lmms_eval.tasks.comfort_direction_object import utils as base
from lmms_eval.utils import sanitize_model_name

from lmms_eval.tasks.comfort_gt_ladder import geometry as geo
from lmms_eval.tasks.comfort_gt_ladder import render

DATASET_NAME = "COMFORT_Oriented_3D"
OPTION_LETTERS = base.OPTION_LETTERS


def current_level() -> str:
    level = os.getenv("COMFORT_LADDER_LEVEL", "").strip().upper()
    if level not in render.LEVELS:
        raise ValueError(f"Set COMFORT_LADDER_LEVEL to one of {render.LEVELS} (got {level!r})")
    return level


def _perms() -> list[int]:
    raw = os.getenv("COMFORT_LADDER_PERMS", "0,1,2,3")
    perms = sorted({int(value) for value in raw.split(",") if value.strip()})
    if not perms or any(p not in range(4) for p in perms):
        raise ValueError(f"COMFORT_LADDER_PERMS must list values in 0..3, got {raw!r}")
    return perms


_VALIDATED = False


def _validate_geometry_once() -> None:
    global _VALIDATED
    if _VALIDATED:
        return
    report = geo.validate_scenes()
    if report["mismatches"]:
        raise RuntimeError(
            f"GT reference axes disagree with objects_at_reference_directions in "
            f"{len(report['mismatches'])}/{report['scenes']} scenes, e.g. {report['mismatches'][0]}"
        )
    eval_logger.info("GT ladder geometry validated on {} scenes (focal={:.1f}px@512).", report["scenes"], geo.focal_length_512())
    _VALIDATED = True


def _camera_frame_answer(scene: dict, doc: dict) -> str:
    """What the answer would be if the question were read from the camera viewpoint."""
    cam = geo.camera_axes(scene)
    if doc["diagnostic_answer_format"] == "direction":
        target = next(o for o in geo.candidates(scene) if o["label"] == doc["diagnostic_target_object"])
        return geo.classify(scene, target, cam)
    by_direction = {geo.classify(scene, o, cam): o["label"] for o in geo.candidates(scene)}
    return by_direction.get(doc["diagnostic_relation"], "")


def _process(dataset: Dataset, pipeline: str) -> Dataset:
    level = current_level()
    _validate_geometry_once()
    normalized = base.process_docs_for_dataset(
        dataset,
        data_root=geo.DATA_ROOT,
        dataset_name=DATASET_NAME,
        task_name=f"comfort_gt_ladder_{pipeline}",
        pair_by_answer_index=False,
    )
    records = []
    for source in normalized:
        scene = geo.scene_for(source)
        camera_answer = _camera_frame_answer(scene, source)
        for perm in _perms():
            doc = dict(source)
            options = list(doc["options"])
            rotated = options[perm:] + options[:perm]
            answer_index = rotated.index(doc["answer"])
            relation_id = f"{doc['scene_id']}::{doc['diagnostic_relation']}::p{perm}"
            doc.update(
                {
                    "qid": f"{source['qid']}::p{perm}",
                    "index": f"{source['qid']}::p{perm}",
                    "base_qid": source["qid"],
                    "source_qid": relation_id,
                    "source_relation_id": relation_id,
                    "option_permutation": perm,
                    "options": rotated,
                    "answer_index": answer_index,
                    "answer_idx": answer_index,
                    "gold_option_letter": OPTION_LETTERS[answer_index],
                    "ladder_pipeline": pipeline,
                    "ladder_level": level,
                    "camera_frame_answer": camera_answer,
                    "agrees_with_camera": camera_answer == doc["answer"],
                    "reference_facing_azimuth_deg": round(geo.facing_azimuth_degrees(scene), 2),
                }
            )
            records.append(doc)
    eval_logger.info(
        "comfort_gt_ladder_{} level {}: {} records ({} perms).", pipeline, level, len(records), len(_perms())
    )
    return Dataset.from_list(records)


def process_docs_sympl(dataset: Dataset) -> Dataset:
    return _process(dataset, "sympl")


def process_docs_overlay(dataset: Dataset) -> Dataset:
    return _process(dataset, "overlay")


# ------------------------------------------------------------------ visuals

def _render_key(doc: dict) -> str:
    level = doc["ladder_level"]
    key = f"{doc['ladder_pipeline']}_{level}_{doc['scene_id']}"
    if render.level_index(level) >= 5:  # question-specific highlight
        if doc["diagnostic_answer_format"] == "object":
            key += f"_object_{doc['diagnostic_relation']}"
        else:
            key += f"_direction_{re.sub(r'[^A-Za-z0-9]+', '_', doc['diagnostic_target_object'])}"
    return key


def image_path_for(doc: dict) -> str | None:
    root = os.getenv("COMFORT_LADDER_IMAGE_DIR", "").strip()
    if not root:
        return None
    return str(Path(root) / doc["ladder_pipeline"] / doc["ladder_level"] / f"{_render_key(doc)}.png")


def _visual(doc: dict):
    image = render.RENDERERS[doc["ladder_pipeline"]](doc, doc["ladder_level"])
    path = image_path_for(doc)
    if path and not Path(path).is_file():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(f"{path}.{os.getpid()}.tmp")
        image.save(temporary, format="PNG")
        os.replace(temporary, path)
    return [image]


doc_to_visual = _visual


# --------------------------------------------------------------------- text

def _legend(doc: dict, marker: str) -> str:
    scene = geo.scene_for(doc)
    colors = render.color_assignment(scene)
    ref_label = geo.reference(scene)["label"]
    ref_marker = "ring" if marker == "dot" else "box"
    parts = [f"the gray {ref_marker} is the {ref_label} (the reference object)"]
    for obj in geo.candidates(scene):
        parts.append(f"the {colors[obj['label']][0]} {marker} is the {obj['label']}")
    return "Legend: " + "; ".join(parts) + "."


def _aid_text(doc: dict) -> str:
    index = render.level_index(doc["ladder_level"])
    if index == 0:
        return ""
    sympl = doc["ladder_pipeline"] == "sympl"
    ref = doc["diagnostic_anchor"]
    lines = []
    if sympl:
        if index <= 2:
            lines.append(
                f"The image is a top-down map of the scene seen from above, centred on the {ref}. "
                "It is drawn from the camera's viewpoint: up on the map points away from the camera "
                "and right on the map is the camera's right."
            )
        else:
            lines.append(
                f"The image is a top-down map of the scene seen from above, centred on the {ref} and "
                f"rotated into the {ref}'s own frame: the {ref} faces up on the map."
            )
    else:
        lines.append("Coloured boxes mark the objects in the photo.")
    lines.append(_legend(doc, "dot" if sympl else "box"))
    if index == 2:
        lines.append(f"The cyan arrow shows the direction the {ref} is facing.")
    if index >= 3:
        where = "" if sympl else ", projected onto the ground"
        lines.append(
            f"The four labelled cyan arrows on the {ref} show its own front, right, behind and left directions{where}."
        )
    if index >= 4:
        where = "" if sympl else " on the ground"
        lines.append(
            f"The four labelled regions{where} around the {ref} mark the areas to its front, right, behind and left."
        )
    if index >= 5:
        if doc["diagnostic_answer_format"] == "object":
            lines.append(f"The yellow region is the {ref}'s {doc['diagnostic_relation']} region.")
        else:
            shape = "ring" if sympl else "box"
            lines.append(f"The {doc['diagnostic_target_object']} is highlighted with a yellow {shape}.")
    if index >= 6:
        lines.append(f"Each object is labelled with its direction relative to the {ref}.")
    return "\n".join(lines) + "\n"


def doc_to_text(doc, lmms_eval_specific_kwargs=None):
    return _aid_text(doc) + base.doc_to_text(doc, lmms_eval_specific_kwargs)


doc_to_target = base.doc_to_target


# ------------------------------------------------------------------ results

METRIC_KEYS = (
    "accuracy",
    "object_answer_accuracy",
    "direction_answer_accuracy",
    "object_minus_direction",
    "parse_success_rate",
    "both_correct",
    "both_wrong",
    "object_correct_direction_wrong",
    "direction_correct_object_wrong",
    "permutation_consistency",
    "submission",
)


def process_results(doc, results):
    output = base.process_results(doc, results)
    extra = {
        "base_qid": doc.get("base_qid"),
        "pipeline": doc.get("ladder_pipeline"),
        "level": doc.get("ladder_level"),
        "option_permutation": doc.get("option_permutation"),
        "options": list(doc["options"]),
        "gold_answer": doc.get("answer"),
        "predicted_answer": (
            doc["options"][OPTION_LETTERS.index(output["accuracy"]["predicted_option_letter"])]
            if output["accuracy"]["predicted_option_letter"]
            else None
        ),
        "camera_frame_answer": doc.get("camera_frame_answer"),
        "agrees_with_camera": doc.get("agrees_with_camera"),
        "reference_facing_azimuth_deg": doc.get("reference_facing_azimuth_deg"),
    }
    for value in output.values():
        value.update(extra)
    output["permutation_consistency"] = dict(output["accuracy"])
    output = {key: output[key] for key in METRIC_KEYS}
    output["submission"].update(
        {
            "question_prompt": doc_to_text(doc),
            "model_visible_image": image_path_for(doc),
            "color_legend": {label: name for label, (name, _) in render.color_assignment(geo.scene_for(doc)).items()},
        }
    )
    return output


aggregate_accuracy = base.aggregate_accuracy
aggregate_object_answer_accuracy = base.aggregate_object_answer_accuracy
aggregate_direction_answer_accuracy = base.aggregate_direction_answer_accuracy
aggregate_object_minus_direction = base.aggregate_object_minus_direction
aggregate_parse_success_rate = base.aggregate_parse_success_rate
aggregate_both_correct = base.aggregate_both_correct
aggregate_both_wrong = base.aggregate_both_wrong
aggregate_object_correct_direction_wrong = base.aggregate_object_correct_direction_wrong
aggregate_direction_correct_object_wrong = base.aggregate_direction_correct_object_wrong


def aggregate_permutation_consistency(results):
    """Fraction of base questions whose chosen answer text is identical across all evaluated orders."""
    chosen = {}
    for row in results:
        chosen.setdefault(row["base_qid"], []).append(row.get("predicted_answer"))
    groups = [values for values in chosen.values() if len(values) > 1]
    if not groups:
        return float("nan")
    return sum(len(set(values)) == 1 and values[0] is not None for values in groups) / len(groups)


def _submission(results, args, pipeline: str):
    level = next((row.get("level") for row in results), "unknown")
    task_name = f"comfort_gt_ladder_{pipeline}"
    model = sanitize_model_name(getattr(args, "model", "") or "unknown_model")
    path = generate_submission_file(f"{task_name}_{level}_{model}.json", args)
    report = {
        "dataset": DATASET_NAME,
        "task": task_name,
        "pipeline": pipeline,
        "level": level,
        "num_records": len(results),
        "prediction_distribution": dict(Counter(row.get("predicted_option_letter") or "parse_failure" for row in results)),
        "records": results,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    eval_logger.info("{} {} records saved to {}.", task_name, level, path)
    return len(results)


def aggregate_submission_sympl(results, args):
    return _submission(results, args, "sympl")


def aggregate_submission_overlay(results, args):
    return _submission(results, args, "overlay")

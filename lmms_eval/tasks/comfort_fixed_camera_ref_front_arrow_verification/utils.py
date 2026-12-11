"""Binary reference-front arrow diagnostic for fixed-camera COMFORT scenes.

Every scene/yaw permutation produces one positive example whose rendered arrow
is within 30 screen-space degrees of the projected reference front and one
clearly negative example.  The source RGB and all scene geometry remain fixed.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Optional

from datasets import Dataset
from PIL import Image, ImageDraw

from lmms_eval.tasks._task_utils.file_utils import generate_submission_file
from lmms_eval.utils import sanitize_model_name


DATA_ROOT = Path("/home/ramanathan/data/COMFORT_Multi_3D_Fixed_Camera_Ref_Rotations")
TASK_NAME = "comfort_fixed_camera_ref_front_arrow_verification"
POSITIVE_OFFSETS = (-30, 0, 30)
NEGATIVE_OFFSETS = (-90, 90, 180)
ARROW_COLOR = (0, 220, 255)
REFERENCE_COLOR = (255, 64, 64)
OPTIONS = ("Yes", "No")


def _stable_index(text: str, modulo: int) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % modulo


def _reference_object(doc: dict[str, Any]) -> dict[str, Any]:
    for obj in doc.get("objects") or []:
        if obj.get("role") == "reference" or obj.get("object_id") == "reference":
            return obj
    raise ValueError(f"Scene {doc.get('scene_id')!r} has no reference object")


def _front_object(doc: dict[str, Any]) -> dict[str, Any]:
    for obj in doc.get("objects") or []:
        if obj.get("reference_direction") == "front":
            return obj
    raise ValueError(f"Scene {doc.get('scene_id')!r} has no front target")


def _camera_position(obj: dict[str, Any]) -> tuple[float, float, float]:
    position = (obj.get("camera_frame") or {}).get("position")
    if not isinstance(position, (list, tuple)) or len(position) != 3:
        raise ValueError(f"Object {obj.get('object_id')!r} has no camera-frame position")
    return tuple(float(value) for value in position)


def _bbox(obj: dict[str, Any]) -> tuple[float, float, float, float]:
    bbox = obj.get("bbox_2d_normalized_xyxy")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"Object {obj.get('object_id')!r} has no normalized bbox")
    return tuple(float(value) for value in bbox)


def _true_front_screen_direction(doc: dict[str, Any]) -> tuple[float, float]:
    """Project the authoritative reference-to-front-target tangent to the RGB."""
    x, y, z = _camera_position(_reference_object(doc))
    front_x, front_y, front_z = _camera_position(_front_object(doc))
    vx, vy, vz = front_x - x, front_y - y, front_z - z
    if abs(y) < 1e-8:
        raise ValueError(f"Scene {doc.get('scene_id')!r} projects at zero depth")
    du = (vx * y - x * vy) / (y * y)
    dv = -(vz * y - z * vy) / (y * y)
    norm = math.hypot(du, dv)
    if norm < 1e-8:
        return (0.0, -1.0 if vy >= 0 else 1.0)
    return (du / norm, dv / norm)


def _rotate_screen_direction(
    direction: tuple[float, float], offset_degrees: float
) -> tuple[float, float]:
    radians = math.radians(offset_degrees)
    cosine, sine = math.cos(radians), math.sin(radians)
    dx, dy = direction
    return (dx * cosine - dy * sine, dx * sine + dy * cosine)


def _condition_doc(source: dict[str, Any], *, is_front: bool) -> dict[str, Any]:
    scene_id = str(source.get("scene_id", ""))
    if not scene_id:
        raise ValueError("A fixed-camera scene is missing scene_id")
    offsets = POSITIVE_OFFSETS if is_front else NEGATIVE_OFFSETS
    condition = "correct_or_close" if is_front else "incorrect"
    offset = offsets[_stable_index(f"{scene_id}:{condition}:offset", len(offsets))]
    answer = "Yes" if is_front else "No"
    option_order = list(OPTIONS)
    if _stable_index(f"{scene_id}:{condition}:options", 2):
        option_order.reverse()
    reference_label = str(source.get("reference_object") or _reference_object(source).get("label") or "reference object")
    return {
        **source,
        "qid": f"{scene_id}__front_arrow__{condition}",
        "source_qid": scene_id,
        "base_scene_id": source.get("base_scene_id"),
        "reference_yaw_degrees": int(source.get("reference_yaw_degrees", 0)),
        "reference_label": reference_label,
        "condition": condition,
        "is_front_arrow": is_front,
        "arrow_offset_degrees": int(offset),
        "options": option_order,
        "answer": answer,
        "gold_option_letter": "AB"[option_order.index(answer)],
    }


def process_docs(dataset: Dataset) -> Dataset:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for source in dataset:
        scene_id = str(source.get("scene_id", ""))
        if scene_id in seen:
            raise ValueError(f"Duplicate fixed-camera scene permutation: {scene_id}")
        seen.add(scene_id)
        image_path = DATA_ROOT / str(source.get("image", ""))
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        _reference_object(source)
        _front_object(source)
        records.append(_condition_doc(dict(source), is_front=True))
        records.append(_condition_doc(dict(source), is_front=False))
    return Dataset.from_list(records)


def _bbox_pixels(obj: dict[str, Any], image: Image.Image) -> tuple[int, int, int, int]:
    left, top, right, bottom = _bbox(obj)
    return (
        round(left * image.width),
        round(top * image.height),
        round(right * image.width),
        round(bottom * image.height),
    )


def _bounded_arrow_length(
    start: tuple[float, float],
    direction: tuple[float, float],
    desired: float,
    image: Image.Image,
    margin: float = 8.0,
) -> float:
    limits: list[float] = []
    for origin, delta, low, high in (
        (start[0], direction[0], margin, image.width - margin),
        (start[1], direction[1], margin, image.height - margin),
    ):
        if delta > 1e-8:
            limits.append((high - origin) / delta)
        elif delta < -1e-8:
            limits.append((low - origin) / delta)
    return max(12.0, min(desired, *(value for value in limits if value > 0)))


def _draw_arrow(doc: dict[str, Any], image: Image.Image) -> Image.Image:
    output = image.convert("RGB").copy()
    reference = _reference_object(doc)
    left, top, right, bottom = _bbox_pixels(reference, output)
    start = ((left + right) / 2.0, (top + bottom) / 2.0)
    true_direction = _true_front_screen_direction(doc)
    direction = _rotate_screen_direction(true_direction, doc["arrow_offset_degrees"])
    desired = max(44.0, 0.95 * math.hypot(right - left, bottom - top))
    length = _bounded_arrow_length(start, direction, desired, output)
    end = (start[0] + direction[0] * length, start[1] + direction[1] * length)

    draw = ImageDraw.Draw(output)
    width = max(4, round(min(output.size) / 120))
    draw.rectangle((left, top, right, bottom), outline=REFERENCE_COLOR, width=width)
    label_box = draw.textbbox((left + 3, top + 2), "REF")
    draw.rectangle(
        (left, top, label_box[2] + 3, label_box[3] + 2), fill=REFERENCE_COLOR
    )
    draw.text((left + 3, top + 2), "REF", fill=(0, 0, 0))

    draw.line((start, end), fill=(0, 0, 0), width=width + 4)
    draw.line((start, end), fill=ARROW_COLOR, width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    head = max(12.0, width * 3.5)
    black_head = [
        end,
        (end[0] - (head + 2) * math.cos(angle - math.pi / 6), end[1] - (head + 2) * math.sin(angle - math.pi / 6)),
        (end[0] - (head + 2) * math.cos(angle + math.pi / 6), end[1] - (head + 2) * math.sin(angle + math.pi / 6)),
    ]
    color_head = [
        end,
        (end[0] - head * math.cos(angle - math.pi / 6), end[1] - head * math.sin(angle - math.pi / 6)),
        (end[0] - head * math.cos(angle + math.pi / 6), end[1] - head * math.sin(angle + math.pi / 6)),
    ]
    draw.polygon(black_head, fill=(0, 0, 0))
    draw.polygon(color_head, fill=ARROW_COLOR)
    radius = max(4, width)
    draw.ellipse(
        (start[0] - radius, start[1] - radius, start[0] + radius, start[1] + radius),
        fill=(255, 255, 255),
        outline=(0, 0, 0),
        width=2,
    )
    return output


def doc_to_visual(doc: dict[str, Any]) -> list[Image.Image]:
    image_path = DATA_ROOT / str(doc["image"])
    with Image.open(image_path) as image:
        return [_draw_arrow(doc, image)]


def doc_to_text(doc: dict[str, Any], lmms_eval_specific_kwargs=None) -> str:
    kwargs = lmms_eval_specific_kwargs or {}
    options = "\n".join(
        f"{letter}. {option}" for letter, option in zip("AB", doc["options"])
    )
    question = (
        f"The red box marks the reference object ({doc['reference_label']}). "
        "The cyan arrow starts at that object. Does the arrow point out from "
        "the front of the reference object, allowing about 30 degrees of tolerance?"
    )
    return (
        f"{kwargs.get('pre_prompt', '')}{question}\n{options}\n"
        f"{kwargs.get('post_prompt', 'Answer with the option letter only.')}"
    )


def doc_to_target(doc: dict[str, Any]) -> str:
    return str(doc["gold_option_letter"])


def _extract_option_letter(text: str, options: list[str]) -> Optional[str]:
    stripped = str(text or "").strip()
    for pattern in (
        r"^\s*([AB])(?:[.\s):]|$)",
        r"\b(?:answer|option|choice)\s*(?:is|:)?\s*\(?([AB])\b",
        r"\(([AB])\)",
    ):
        match = re.search(pattern, stripped, flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()
    normalized = stripped.lower().rstrip(".! ")
    for letter, option in zip("AB", options):
        if normalized == option.lower():
            return letter
    return None


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, Any]:
    prediction = results[0].strip() if results else ""
    parsed = _extract_option_letter(prediction, list(doc["options"]))
    predicted_answer = (
        doc["options"]["AB".index(parsed)] if parsed in ("A", "B") else None
    )
    entry = {
        "qid": doc["qid"],
        "source_qid": doc["source_qid"],
        "base_scene_id": doc.get("base_scene_id"),
        "scene_id": doc["scene_id"],
        "reference_label": doc["reference_label"],
        "reference_yaw_degrees": doc["reference_yaw_degrees"],
        "condition": doc["condition"],
        "is_front_arrow": bool(doc["is_front_arrow"]),
        "arrow_offset_degrees": int(doc["arrow_offset_degrees"]),
        "options": list(doc["options"]),
        "gold_answer": doc["answer"],
        "gold_option_letter": doc["gold_option_letter"],
        "prediction": prediction,
        "predicted_answer": predicted_answer,
        "predicted_option_letter": parsed,
        "parse_success": parsed is not None,
        "score": float(parsed == doc["gold_option_letter"]),
        "image": str((DATA_ROOT / doc["image"]).resolve()),
        "question_prompt": doc_to_text(doc),
    }
    metric_names = (
        "accuracy",
        "correct_arrow_accuracy",
        "incorrect_arrow_accuracy",
        "exact_front_accuracy",
        "near_front_accuracy",
        "balanced_accuracy",
        "yes_prediction_rate",
        "parse_success_rate",
    )
    output = {name: dict(entry) for name in metric_names}
    output["submission"] = entry
    return output


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def aggregate_accuracy(results) -> float:
    return _mean(row["score"] for row in results)


def aggregate_correct_arrow_accuracy(results) -> float:
    return _mean(row["score"] for row in results if row["is_front_arrow"])


def aggregate_incorrect_arrow_accuracy(results) -> float:
    return _mean(row["score"] for row in results if not row["is_front_arrow"])


def aggregate_exact_front_accuracy(results) -> float:
    return _mean(row["score"] for row in results if row["arrow_offset_degrees"] == 0)


def aggregate_near_front_accuracy(results) -> float:
    return _mean(
        row["score"]
        for row in results
        if row["is_front_arrow"] and row["arrow_offset_degrees"] != 0
    )


def aggregate_balanced_accuracy(results) -> float:
    return 0.5 * (
        aggregate_correct_arrow_accuracy(results)
        + aggregate_incorrect_arrow_accuracy(results)
    )


def aggregate_yes_prediction_rate(results) -> float:
    return _mean(float(row["predicted_answer"] == "Yes") for row in results)


def aggregate_parse_success_rate(results) -> float:
    return _mean(float(row["parse_success"]) for row in results)


def aggregate_results_for_submission(results, args) -> None:
    model = sanitize_model_name(getattr(args, "model", "") or "unknown_model")
    path = generate_submission_file(f"{TASK_NAME}_{model}.json", args)
    report = {
        "dataset": "COMFORT_Multi_3D_Fixed_Camera_Ref_Rotations",
        "task": TASK_NAME,
        "num_records": len(results),
        "num_scene_permutations": len({row["source_qid"] for row in results}),
        "positive_offsets_degrees": list(POSITIVE_OFFSETS),
        "negative_offsets_degrees": list(NEGATIVE_OFFSETS),
        "records": results,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

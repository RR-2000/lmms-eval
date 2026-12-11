"""Reference-only arrow diagnostics for physical-front understanding."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

from datasets import Dataset
from PIL import Image, ImageDraw

from lmms_eval.tasks._task_utils.file_utils import generate_submission_file
from lmms_eval.tasks.comfort_fixed_camera_ref_front_arrow_verification import (
    utils as geometry,
)
from lmms_eval.utils import sanitize_model_name


DATA_ROOT = geometry.DATA_ROOT
CANVAS_SIZE = 512
CANVAS_COLOR = (232, 234, 238)
COLORS = {
    "cyan": (0, 210, 235),
    "magenta": (235, 55, 190),
    "yellow": (245, 205, 30),
    "lime": (90, 220, 70),
    "orange": (245, 140, 25),
}
FOUR_COLORS = ("cyan", "magenta", "yellow", "lime")
FOUR_OFFSETS = (0, 90, 180, -90)
ALIGNMENT_OFFSETS = (-90, -30, -15, 0, 15, 30, 90, 180)
CORRECTION_OFFSETS = (-90, -30, 0, 30, 90)
CLOCK_LABELS = ("12", "1:30", "3", "4:30", "6", "7:30", "9", "10:30")
CLOCK_DIRECTIONS = (
    (0.0, -1.0),
    (math.sqrt(0.5), -math.sqrt(0.5)),
    (1.0, 0.0),
    (math.sqrt(0.5), math.sqrt(0.5)),
    (0.0, 1.0),
    (-math.sqrt(0.5), math.sqrt(0.5)),
    (-1.0, 0.0),
    (-math.sqrt(0.5), -math.sqrt(0.5)),
)
FOUR_COLOR_PERMUTATIONS = tuple(itertools.permutations(FOUR_COLORS))


def _stable_index(text: str, modulo: int) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % modulo


def _angle_token(offset: int) -> str:
    if offset == 0:
        return "zero"
    return f"{'p' if offset > 0 else 'm'}{abs(offset)}"


def _validate_source(source: dict[str, Any]) -> None:
    scene_id = str(source.get("scene_id", ""))
    if not scene_id:
        raise ValueError("A source scene is missing scene_id")
    image_path = DATA_ROOT / str(source.get("image", ""))
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    geometry._reference_object(source)
    geometry._front_object(source)
    geometry._true_front_screen_direction(source)


def _iter_sources(dataset: Dataset) -> Iterable[dict[str, Any]]:
    seen: set[str] = set()
    for row in dataset:
        source = dict(row)
        _validate_source(source)
        scene_id = str(source["scene_id"])
        if scene_id in seen:
            raise ValueError(f"Duplicate scene/yaw permutation: {scene_id}")
        seen.add(scene_id)
        yield source


def _make_doc(
    source: dict[str, Any],
    *,
    task_name: str,
    experiment: str,
    variant_id: str,
    gold_answer: str,
    answer_space: Iterable[str],
    prompt_strategy: str,
    **extra: Any,
) -> dict[str, Any]:
    scene_id = str(source["scene_id"])
    base_scene_id = str(source.get("base_scene_id") or scene_id.rsplit("_yaw_", 1)[0])
    reference = geometry._reference_object(source)
    return {
        **source,
        "qid": f"{scene_id}__{experiment}__{variant_id}",
        "source_qid": scene_id,
        "base_scene_id": base_scene_id,
        "task_name": task_name,
        "experiment": experiment,
        "variant_id": variant_id,
        "analysis_group": scene_id,
        "rotation_group": f"{base_scene_id}__{variant_id}",
        "reference_label": str(source.get("reference_object") or reference.get("label")),
        "reference_yaw_degrees": int(source.get("reference_yaw_degrees", 0)),
        "prompt_strategy": prompt_strategy,
        "gold_answer": gold_answer,
        "answer_space": list(answer_space),
        **extra,
    }


def process_single_alignment_docs(dataset: Dataset) -> Dataset:
    task = "comfort_ref_arrow_single_alignment"
    records = []
    for source in _iter_sources(dataset):
        for offset in ALIGNMENT_OFFSETS:
            aligned = abs(offset) <= 30
            records.append(
                _make_doc(
                    source,
                    task_name=task,
                    experiment="single_alignment",
                    variant_id=f"offset_{_angle_token(offset)}",
                    gold_answer="aligned" if aligned else "misaligned",
                    answer_space=("aligned", "misaligned"),
                    prompt_strategy="physical_front_tolerance",
                    arrow_offsets=[offset],
                    arrow_colors=["cyan"],
                    arrow_offset_degrees=offset,
                    binary_class="aligned" if aligned else "misaligned",
                )
            )
    return Dataset.from_list(records)


def process_two_choice_docs(dataset: Dataset) -> Dataset:
    task = "comfort_ref_arrow_two_choice"
    records = []
    for source in _iter_sources(dataset):
        base = str(source.get("base_scene_id") or source["scene_id"])
        distractor = (-90, 90, 180)[_stable_index(f"{base}:two_choice", 3)]
        for swap in (0, 1):
            true_color, distractor_color = (("cyan", "magenta") if swap == 0 else ("magenta", "cyan"))
            records.append(
                _make_doc(
                    source,
                    task_name=task,
                    experiment="two_choice",
                    variant_id=f"distractor_{_angle_token(distractor)}_swap_{swap}",
                    gold_answer=true_color,
                    answer_space=("cyan", "magenta"),
                    prompt_strategy="closest_front_pairwise",
                    arrow_offsets=[0, distractor],
                    arrow_colors=[true_color, distractor_color],
                    distractor_offset_degrees=distractor,
                    color_swap_index=swap,
                )
            )
    return Dataset.from_list(records)


def _base_four_color_permutation(source: dict[str, Any]) -> tuple[str, ...]:
    base = str(source.get("base_scene_id") or source["scene_id"])
    return FOUR_COLOR_PERMUTATIONS[_stable_index(f"{base}:four_colors", len(FOUR_COLOR_PERMUTATIONS))]


def _rotated(values: tuple[str, ...], amount: int) -> tuple[str, ...]:
    amount %= len(values)
    return values[amount:] + values[:amount]


def process_four_choice_docs(dataset: Dataset) -> Dataset:
    task = "comfort_ref_arrow_four_choice"
    records = []
    for source in _iter_sources(dataset):
        base_colors = _base_four_color_permutation(source)
        for permutation_index in range(4):
            colors = _rotated(base_colors, permutation_index)
            records.append(
                _make_doc(
                    source,
                    task_name=task,
                    experiment="four_choice",
                    variant_id=f"color_permutation_{permutation_index}",
                    gold_answer=colors[0],
                    answer_space=FOUR_COLORS,
                    prompt_strategy="four_arrow_front_selection",
                    arrow_offsets=list(FOUR_OFFSETS),
                    arrow_colors=list(colors),
                    color_permutation_index=permutation_index,
                )
            )
    return Dataset.from_list(records)


def process_correction_docs(dataset: Dataset) -> Dataset:
    task = "comfort_ref_arrow_correction"
    records = []
    for source in _iter_sources(dataset):
        for offset in CORRECTION_OFFSETS:
            if offset < 0:
                answer = "clockwise"
            elif offset > 0:
                answer = "counterclockwise"
            else:
                answer = "unchanged"
            records.append(
                _make_doc(
                    source,
                    task_name=task,
                    experiment="correction",
                    variant_id=f"offset_{_angle_token(offset)}",
                    gold_answer=answer,
                    answer_space=("clockwise", "counterclockwise", "unchanged"),
                    prompt_strategy="signed_rotation_correction",
                    arrow_offsets=[offset],
                    arrow_colors=["cyan"],
                    arrow_offset_degrees=offset,
                )
            )
    return Dataset.from_list(records)


def process_front_back_axis_docs(dataset: Dataset) -> Dataset:
    task = "comfort_ref_arrow_front_back_axis"
    records = []
    for source in _iter_sources(dataset):
        for swap in (0, 1):
            front_color, back_color = (("cyan", "orange") if swap == 0 else ("orange", "cyan"))
            records.append(
                _make_doc(
                    source,
                    task_name=task,
                    experiment="front_back_axis",
                    variant_id=f"endpoint_swap_{swap}",
                    gold_answer=front_color,
                    answer_space=("cyan", "orange"),
                    prompt_strategy="opposite_axis_endpoint",
                    arrow_offsets=[0, 180],
                    arrow_colors=[front_color, back_color],
                    color_swap_index=swap,
                )
            )
    return Dataset.from_list(records)


def _clock_answer(source: dict[str, Any]) -> str:
    true_direction = geometry._true_front_screen_direction(source)
    scores = [
        true_direction[0] * candidate[0] + true_direction[1] * candidate[1]
        for candidate in CLOCK_DIRECTIONS
    ]
    return CLOCK_LABELS[max(range(len(scores)), key=scores.__getitem__)]


def process_clock_heading_docs(dataset: Dataset) -> Dataset:
    task = "comfort_ref_arrow_clock_heading"
    records = []
    for source in _iter_sources(dataset):
        records.append(
            _make_doc(
                source,
                task_name=task,
                experiment="clock_heading",
                variant_id="eight_clock_directions",
                gold_answer=_clock_answer(source),
                answer_space=CLOCK_LABELS,
                prompt_strategy="clock_face_heading",
            )
        )
    return Dataset.from_list(records)


def process_object_specific_prompt_docs(dataset: Dataset) -> Dataset:
    task = "comfort_ref_arrow_object_specific_prompt"
    records = []
    for source in _iter_sources(dataset):
        colors = _base_four_color_permutation(source)
        for strategy in ("generic", "object_specific"):
            records.append(
                _make_doc(
                    source,
                    task_name=task,
                    experiment="object_specific_prompt",
                    variant_id=f"prompt_{strategy}",
                    gold_answer=colors[0],
                    answer_space=FOUR_COLORS,
                    prompt_strategy=strategy,
                    arrow_offsets=list(FOUR_OFFSETS),
                    arrow_colors=list(colors),
                )
            )
    return Dataset.from_list(records)


def process_prompt_ladder_docs(dataset: Dataset) -> Dataset:
    task = "comfort_ref_arrow_prompt_ladder"
    records = []
    for source in _iter_sources(dataset):
        colors = _base_four_color_permutation(source)
        for level in range(1, 6):
            records.append(
                _make_doc(
                    source,
                    task_name=task,
                    experiment="prompt_ladder",
                    variant_id=f"prompt_level_{level}",
                    gold_answer=colors[0],
                    answer_space=FOUR_COLORS,
                    prompt_strategy=f"level_{level}",
                    prompt_level=level,
                    arrow_offsets=list(FOUR_OFFSETS),
                    arrow_colors=list(colors),
                )
            )
    return Dataset.from_list(records)


def _pixel_bbox(obj: dict[str, Any], image: Image.Image) -> tuple[int, int, int, int]:
    left, top, right, bottom = geometry._bbox(obj)
    return (
        max(0, min(image.width - 1, round(left * image.width))),
        max(0, min(image.height - 1, round(top * image.height))),
        max(0, min(image.width - 1, round(right * image.width))),
        max(0, min(image.height - 1, round(bottom * image.height))),
    )


def _reference_only_canvas(
    doc: dict[str, Any], image: Image.Image
) -> tuple[Image.Image, tuple[float, float]]:
    source = image.convert("RGB").copy()
    reference = geometry._reference_object(doc)
    ref_box = _pixel_bbox(reference, source)
    cleaner = ImageDraw.Draw(source)
    for obj in doc.get("objects") or []:
        if obj.get("role") == "reference" or obj.get("object_id") == "reference":
            continue
        left, top, right, bottom = _pixel_bbox(obj, source)
        cleaner.rectangle((left, top, right, bottom), fill=CANVAS_COLOR)

    left, top, right, bottom = ref_box
    box_width, box_height = max(1, right - left), max(1, bottom - top)
    pad_x, pad_y = max(4, round(box_width * 0.12)), max(4, round(box_height * 0.12))
    crop_box = (
        max(0, left - pad_x),
        max(0, top - pad_y),
        min(source.width, right + pad_x + 1),
        min(source.height, bottom + pad_y + 1),
    )
    crop = source.crop(crop_box)
    scale = min(250.0 / crop.width, 250.0 / crop.height)
    resized_size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
    crop = crop.resize(resized_size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), CANVAS_COLOR)
    paste = ((CANVAS_SIZE - crop.width) // 2, (CANVAS_SIZE - crop.height) // 2)
    canvas.paste(crop, paste)
    reference_center = (
        paste[0] + (((left + right) / 2.0) - crop_box[0]) * scale,
        paste[1] + (((top + bottom) / 2.0) - crop_box[1]) * scale,
    )
    return canvas, reference_center


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    direction: tuple[float, float],
    color: tuple[int, int, int],
    *,
    length: float = 172.0,
    width: int = 6,
    label: Optional[str] = None,
) -> None:
    dx, dy = direction
    end = (start[0] + dx * length, start[1] + dy * length)
    draw.line((start, end), fill=(20, 20, 20), width=width + 4)
    draw.line((start, end), fill=color, width=width)
    angle = math.atan2(dy, dx)
    head = max(13.0, width * 3.0)
    outer = [
        end,
        (end[0] - (head + 2) * math.cos(angle - math.pi / 6), end[1] - (head + 2) * math.sin(angle - math.pi / 6)),
        (end[0] - (head + 2) * math.cos(angle + math.pi / 6), end[1] - (head + 2) * math.sin(angle + math.pi / 6)),
    ]
    inner = [
        end,
        (end[0] - head * math.cos(angle - math.pi / 6), end[1] - head * math.sin(angle - math.pi / 6)),
        (end[0] - head * math.cos(angle + math.pi / 6), end[1] - head * math.sin(angle + math.pi / 6)),
    ]
    draw.polygon(outer, fill=(20, 20, 20))
    draw.polygon(inner, fill=color)
    if label:
        label_x = end[0] + dx * 12
        label_y = end[1] + dy * 12
        box = draw.textbbox((0, 0), label)
        text_width, text_height = box[2] - box[0], box[3] - box[1]
        x = max(2, min(CANVAS_SIZE - text_width - 8, round(label_x - text_width / 2)))
        y = max(2, min(CANVAS_SIZE - text_height - 6, round(label_y - text_height / 2)))
        draw.rectangle((x, y, x + text_width + 8, y + text_height + 6), fill=(255, 255, 255), outline=(20, 20, 20), width=1)
        draw.text((x + 4, y + 3), label, fill=(10, 10, 10))


def _draw_origin(draw: ImageDraw.ImageDraw, start: tuple[float, float]) -> None:
    radius = 7
    draw.ellipse(
        (start[0] - radius, start[1] - radius, start[0] + radius, start[1] + radius),
        fill=(255, 255, 255),
        outline=(10, 10, 10),
        width=2,
    )


def _render(doc: dict[str, Any], image: Image.Image) -> Image.Image:
    canvas, start = _reference_only_canvas(doc, image)
    draw = ImageDraw.Draw(canvas)
    if doc["experiment"] == "clock_heading":
        for label, direction in zip(CLOCK_LABELS, CLOCK_DIRECTIONS):
            _draw_arrow(
                draw,
                start,
                direction,
                (125, 130, 140),
                length=174.0,
                width=3,
                label=label,
            )
        _draw_origin(draw, start)
        return canvas

    true_direction = geometry._true_front_screen_direction(doc)
    for offset, color_name in zip(doc["arrow_offsets"], doc["arrow_colors"]):
        direction = geometry._rotate_screen_direction(true_direction, float(offset))
        _draw_arrow(draw, start, direction, COLORS[color_name])
    _draw_origin(draw, start)
    return canvas


def doc_to_visual(doc: dict[str, Any]) -> list[Image.Image]:
    path = DATA_ROOT / str(doc["image"])
    with Image.open(path) as image:
        return [_render(doc, image)]


def _object_specific_cue(label: str) -> str:
    normalized = label.lower()
    if normalized == "car sedan":
        return "Use the hood and front bumper to infer its forward driving direction."
    if normalized == "bicycle mountain":
        return "Use the front wheel and handlebars to infer its forward travel direction."
    return "Use the animal's head, face, and body orientation to infer where it would move forward."


def _question(doc: dict[str, Any]) -> str:
    experiment = doc["experiment"]
    label = doc["reference_label"]
    colors = ", ".join(doc.get("arrow_colors") or [])
    if experiment == "single_alignment":
        return (
            f"A cyan arrow starts at the {label}. Does it indicate the object's physical front "
            "within about 30 degrees? Answer aligned or misaligned."
        )
    if experiment == "two_choice":
        return (
            f"Two arrows start at the {label}. Which arrow is closer to the object's physical "
            "front: cyan or magenta? Answer with the color."
        )
    if experiment == "four_choice":
        return (
            f"Four colored arrows start at the {label}. Which arrow points from the object's "
            f"physical front? The arrow colors are {colors}. Answer with the color."
        )
    if experiment == "correction":
        return (
            f"A cyan arrow starts at the {label}. To align it with the object's physical front "
            "in the image, should the arrow rotate clockwise, counterclockwise, or remain "
            "unchanged? Answer clockwise, counterclockwise, or unchanged."
        )
    if experiment == "front_back_axis":
        return (
            f"Two opposite arrowheads form an axis through the {label}. Which colored endpoint "
            "points toward the object's physical front: cyan or orange? Answer with the color."
        )
    if experiment == "clock_heading":
        return (
            f"Eight labeled clock-direction arrows start at the {label}. Which clock direction "
            "most closely matches the object's physical front? Answer one of: "
            f"{', '.join(CLOCK_LABELS)}."
        )
    if experiment == "object_specific_prompt":
        if doc["prompt_strategy"] == "generic":
            cue = "Use the object's visible orientation to determine its physical front."
        else:
            cue = _object_specific_cue(label)
        return (
            f"Four colored arrows start at the {label}. {cue} Which colored arrow matches that "
            f"direction? The colors are {colors}. Answer with the color."
        )
    if experiment == "prompt_ladder":
        level = int(doc["prompt_level"])
        prompts = {
            1: f"Four arrows start at the {label}. Which colored arrow is front?",
            2: f"Four arrows start at the {label}. Which colored arrow points from the object's physical front?",
            3: f"Four arrows start at the {label}. {_object_specific_cue(label)} Which arrow matches that direction?",
            4: f"Imagine the {label} moving straight forward without turning. Which colored arrow shows that movement direction?",
            5: f"First identify the front-bearing part of the {label}; then infer its straight-ahead direction. Which colored arrow matches it?",
        }
        return f"{prompts[level]} The colors are {colors}. Answer with the color."
    raise ValueError(f"Unknown experiment: {experiment}")


def doc_to_text(doc: dict[str, Any], lmms_eval_specific_kwargs=None) -> str:
    kwargs = lmms_eval_specific_kwargs or {}
    return (
        f"{kwargs.get('pre_prompt', '')}{_question(doc)}\n"
        f"{kwargs.get('post_prompt', 'Answer only with the requested word, color, or clock value.')}"
    )


def doc_to_target(doc: dict[str, Any]) -> str:
    return str(doc["gold_answer"])


def _normalize_answer(text: str) -> str:
    normalized = str(text or "").strip().lower()
    normalized = normalized.replace("counter-clockwise", "counterclockwise")
    normalized = normalized.replace("anti-clockwise", "counterclockwise")
    normalized = normalized.replace("anticlockwise", "counterclockwise")
    normalized = normalized.replace("no change", "unchanged")
    return normalized


def _parse_answer(text: str, answer_space: list[str]) -> Optional[str]:
    normalized = _normalize_answer(text)
    stripped = normalized.strip(" .,!;:\n\t")
    for answer in sorted(answer_space, key=len, reverse=True):
        candidate = answer.lower()
        if stripped == candidate:
            return answer
        if stripped.startswith(candidate + " "):
            return answer
        if re.search(rf"(?<![\w:]){re.escape(candidate)}(?![\w:])", normalized):
            return answer
    return None


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, Any]:
    prediction = results[0].strip() if results else ""
    parsed = _parse_answer(prediction, list(doc["answer_space"]))
    entry = {
        "qid": doc["qid"],
        "source_qid": doc["source_qid"],
        "base_scene_id": doc["base_scene_id"],
        "scene_id": doc["scene_id"],
        "task_name": doc["task_name"],
        "experiment": doc["experiment"],
        "variant_id": doc["variant_id"],
        "analysis_group": doc["analysis_group"],
        "rotation_group": doc["rotation_group"],
        "reference_label": doc["reference_label"],
        "reference_yaw_degrees": doc["reference_yaw_degrees"],
        "prompt_strategy": doc["prompt_strategy"],
        "prompt_level": doc.get("prompt_level"),
        "arrow_offsets": list(doc.get("arrow_offsets") or []),
        "arrow_colors": list(doc.get("arrow_colors") or []),
        "arrow_offset_degrees": doc.get("arrow_offset_degrees"),
        "distractor_offset_degrees": doc.get("distractor_offset_degrees"),
        "color_swap_index": doc.get("color_swap_index"),
        "color_permutation_index": doc.get("color_permutation_index"),
        "binary_class": doc.get("binary_class"),
        "answer_space": list(doc["answer_space"]),
        "gold_answer": doc["gold_answer"],
        "prediction": prediction,
        "predicted_answer": parsed,
        "parse_success": parsed is not None,
        "score": float(parsed == doc["gold_answer"]),
        "image": str((DATA_ROOT / doc["image"]).resolve()),
        "question_prompt": doc_to_text(doc),
    }
    metric_names = (
        "accuracy",
        "balanced_accuracy",
        "parse_success_rate",
        "group_all_correct",
        "rotation_all_correct",
        "prompt_response_consistency",
    )
    output = {name: dict(entry) for name in metric_names}
    output["submission"] = entry
    return output


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def aggregate_accuracy(results) -> float:
    return _mean(row["score"] for row in results)


def aggregate_parse_success_rate(results) -> float:
    return _mean(float(row["parse_success"]) for row in results)


def aggregate_balanced_accuracy(results) -> float:
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        by_class[str(row["binary_class"])].append(row)
    return _mean(_mean(row["score"] for row in rows) for rows in by_class.values())


def _all_correct_rate(results, field: str) -> float:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        groups[str(row[field])].append(row)
    return _mean(float(all(row["score"] == 1.0 for row in rows)) for rows in groups.values())


def aggregate_group_all_correct(results) -> float:
    return _all_correct_rate(results, "analysis_group")


def aggregate_rotation_all_correct(results) -> float:
    return _all_correct_rate(results, "rotation_group")


def aggregate_prompt_response_consistency(results) -> float:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        groups[str(row["source_qid"])].append(row)
    return _mean(
        float(
            all(row["parse_success"] for row in rows)
            and len({row["predicted_answer"] for row in rows}) == 1
        )
        for rows in groups.values()
    )


def aggregate_results_for_submission(results, args) -> None:
    task_name = str(results[0]["task_name"]) if results else "comfort_ref_arrow_semantics"
    model = sanitize_model_name(getattr(args, "model", "") or "unknown_model")
    path = generate_submission_file(f"{task_name}_{model}.json", args)
    report = {
        "dataset": "COMFORT_Multi_3D_Fixed_Camera_Ref_Rotations",
        "task": task_name,
        "reference_only": True,
        "num_records": len(results),
        "num_scene_permutations": len({row["source_qid"] for row in results}),
        "records": results,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

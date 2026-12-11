"""Exact local ViewSpatial person-perspective relative-direction subset."""

import json
import re
from pathlib import Path

from PIL import Image


QUESTION_TYPE = "Person perspective - Relative Direction"
DIRECTIONS = {
    "front",
    "back",
    "left",
    "right",
    "front-left",
    "front-right",
    "back-left",
    "back-right",
}
IMAGE_ROOT = Path("/home/ramanathan/data")


def _strip_letter(text):
    return re.sub(r"^[A-D]\.\s*", "", str(text).strip())


def _is_target_row(doc):
    return doc.get("question_type") == QUESTION_TYPE and len(doc.get("image_path") or []) == 1


def _normalize(doc):
    options = [_strip_letter(line) for line in str(doc["choices"]).splitlines() if line.strip()]
    answer = _strip_letter(doc["answer"])
    if len(options) not in (2, 4) or len(set(options)) != len(options) or not set(options) <= DIRECTIONS:
        raise ValueError(f"Unexpected ViewSpatial options at source row {doc.get('source_index')}: {options}")
    if answer not in options:
        raise ValueError(f"Gold answer {answer!r} is absent from options at source row {doc.get('source_index')}")
    source_index = int(doc["source_index"])
    return {
        **doc,
        "qid": f"viewspatial_{source_index:06d}",
        "index": source_index,
        "options": options,
        "gold_answer_text": answer,
        "gold_option_letter": "ABCD"[options.index(answer)],
        "option_family": f"{len(options)}_options_" + (
            "diagonal" if any("-" in option for option in options) else "cardinal"
        ),
    }


def process_docs(dataset):
    dataset = dataset.map(lambda doc, index: {"source_index": index}, with_indices=True)
    return dataset.filter(_is_target_row).map(_normalize)


def doc_to_visual(doc):
    image_path = IMAGE_ROOT / doc["image_path"][0]
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    with Image.open(image_path) as image:
        return [image.convert("RGB")]


def doc_to_text(doc, lmms_eval_specific_kwargs=None):
    kwargs = lmms_eval_specific_kwargs or {}
    options = "\n".join(
        f"{letter}. {option}" for letter, option in zip("ABCD", doc["options"])
    )
    post = kwargs.get(
        "post_prompt",
        "Please select the correct answer directly from the options above and include its Option letter.\n",
    )
    return f"{kwargs.get('pre_prompt', '')}{doc['question']}\n{options}\n{post}"


def doc_to_target(doc):
    return doc["gold_option_letter"]


def _extract_answer(text):
    for pattern in (
        r"^\s*([A-D])(?:[.\s):]|$)",
        r"\b(?:answer|option|choice)\s*(?:is|:)?\s*\(?([A-D])\b",
        r"\(([A-D])\)",
        r"\b([A-D])\b",
    ):
        match = re.search(pattern, str(text), flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()
    return None


def process_results(doc, results):
    prediction = results[0].strip() if results else ""
    predicted_letter = _extract_answer(prediction)
    if predicted_letter is None:
        normalized = _strip_letter(prediction).lower().rstrip(".! ")
        predicted_letter = next(
            (
                letter
                for letter, option in zip("ABCD", doc["options"])
                if normalized == option.lower()
            ),
            None,
        )
    score = float(predicted_letter == doc["gold_option_letter"])
    return {
        "vanilla_accuracy": score,
        "submission": {
            "qid": doc["qid"],
            "source_index": doc["source_index"],
            "image": str((IMAGE_ROOT / doc["image_path"][0]).resolve()),
            "question_type": doc["question_type"],
            "question": doc["question"],
            "options": list(doc["options"]),
            "option_family": doc["option_family"],
            "gt_answer": doc["gold_option_letter"],
            "gt_answer_text": doc["gold_answer_text"],
            "model_answer": prediction,
            "pred_answer": predicted_letter,
            "score": score,
        },
    }


def aggregate_results_for_submission(results, args):
    from lmms_eval.tasks._task_utils.file_utils import generate_submission_file

    path = generate_submission_file("viewspatial_person_relative_direction_predictions.json", args)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

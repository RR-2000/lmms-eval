"""Local SpatialMQA evaluations restricted to direction questions."""

import json
import os
import re
from pathlib import Path

from PIL import Image


DIRECTION_SETS = {
    frozenset(("in front of", "behind", "left of", "right of")),
    frozenset(("on/above", "below", "left of", "right of")),
    frozenset(("on/above", "below", "in front of", "behind")),
}

TWO_DIRECTION_SETS = {
    frozenset(("left of", "right of")),
    frozenset(("on/above", "below")),
    frozenset(("in front of", "behind")),
}

AGENT_VIEWPOINT_IDS_PATH = Path(
    "/home/ramanathan/VLM/Dir_Clr/followup/framebind_optimized/data/subsets/"
    "smqa_agent_viewpoint.txt"
)


def is_four_direction(doc):
    options = doc["options"]
    return len(options) == 4 and frozenset(options) in DIRECTION_SETS


def process_docs(dataset):
    # Preserve source row indices before filtering for traceable predictions.
    dataset = dataset.map(lambda doc, index: {"index": index}, with_indices=True)
    return dataset.filter(is_four_direction)


def is_two_direction(doc):
    options = doc["options"]
    return len(options) == 2 and frozenset(options) in TWO_DIRECTION_SETS


def process_docs_two_direction(dataset):
    """Preserve source indices and select SpatialMQA's native binary rows."""
    dataset = dataset.map(lambda doc, index: {"index": index}, with_indices=True)
    return dataset.filter(is_two_direction)


def _agent_viewpoint_source_indices():
    indices = set()
    for sample_id in AGENT_VIEWPOINT_IDS_PATH.read_text(encoding="utf-8").split():
        match = re.fullmatch(r"spatialmqa_test_(\d{6})", sample_id)
        if not match:
            raise ValueError(f"Invalid SpatialMQA subset ID: {sample_id!r}")
        indices.add(int(match.group(1)))
    return indices


AGENT_VIEWPOINT_SOURCE_INDICES = _agent_viewpoint_source_indices()


def process_docs_four_direction_agent_viewpoint(dataset):
    """Select the exact 510 named-agent four-option rows used by FrameBind."""
    dataset = dataset.map(lambda doc, index: {"index": index}, with_indices=True)
    return dataset.filter(
        lambda doc: is_four_direction(doc)
        and int(doc["index"]) in AGENT_VIEWPOINT_SOURCE_INDICES
    )


def process_docs_answer_pair(dataset):
    """Validate the materialized 510 answer/opposite rows used by FrameBind."""
    dataset = dataset.map(
        lambda doc: {
            "index": int(doc["source_index"]),
        }
    )
    return dataset.filter(is_two_direction)


def doc_to_visual(doc):
    root = Path(os.environ.get("SPATIALMQA_IMAGE_ROOT", "/home/ramanathan/data/SpatialMQA/images"))
    with Image.open(root / doc["image"]) as image:
        return [image.convert("RGB")]


def doc_to_text(doc, lmms_eval_specific_kwargs=None):
    kwargs = lmms_eval_specific_kwargs or {}
    options = "\n".join(f"{letter}. {option}" for letter, option in zip("ABCD", doc["options"]))
    post = kwargs.get("post_prompt", "Please answer with the option letter (A, B, C, D).")
    return f"{kwargs.get('pre_prompt', '')}{doc['question']}\n{options}\n{post}"


def doc_to_target(doc):
    return "ABCD"[doc["options"].index(doc["answer"])]


def extract_answer(text, options):
    text = text.strip()
    # Also accept an exact option text; never guess from an arbitrary direction
    # mentioned in a longer explanation.
    normalized = text.lower().rstrip(".!")
    for letter, option in zip("ABCD", options):
        if normalized == option.lower():
            return letter
    for pattern in (
        r"^([A-Da-d])(?:[.\s)]|$)",
        r"(?i)\b(?:answer|option)(?:\s+is)?\s*[:\s]*\(?([a-d])\b",
        r"\(([A-D])\)",
        r"\b([A-D])\b",
    ):
        match = re.search(pattern, text)
        if match:
            return match.group(1).upper()
    return None


def process_results(doc, results):
    prediction = results[0] if results else ""
    answer = extract_answer(prediction, doc["options"])
    target = doc_to_target(doc)
    score = float(answer == target)
    return {
        "vanilla_accuracy": score,
        "submission": {
            "index": doc.get("index"),
            "image": doc["image"],
            "question": doc["question"],
            "options": doc["options"],
            "gt_answer": target,
            "gt_answer_text": doc["answer"],
            "model_answer": prediction,
            "pred_answer": answer,
            "score": score,
        },
    }


def aggregate_results_for_submission(results, args):
    from lmms_eval.tasks._task_utils.file_utils import generate_submission_file

    path = generate_submission_file("spatialmqa_4_direction_predictions.json", args)
    with open(path, "w") as handle:
        json.dump(results, handle, indent=2)


def aggregate_four_direction_all_results_for_submission(results, args):
    from lmms_eval.tasks._task_utils.file_utils import generate_submission_file

    path = generate_submission_file("spatialmqa_4_direction_all_predictions.json", args)
    with open(path, "w") as handle:
        json.dump(results, handle, indent=2)


def aggregate_two_direction_results_for_submission(results, args):
    from lmms_eval.tasks._task_utils.file_utils import generate_submission_file

    path = generate_submission_file("spatialmqa_2_direction_predictions.json", args)
    with open(path, "w") as handle:
        json.dump(results, handle, indent=2)


def aggregate_two_direction_native_results_for_submission(results, args):
    from lmms_eval.tasks._task_utils.file_utils import generate_submission_file

    path = generate_submission_file("spatialmqa_2_direction_native_predictions.json", args)
    with open(path, "w") as handle:
        json.dump(results, handle, indent=2)


def aggregate_agent_viewpoint_results_for_submission(results, args):
    from lmms_eval.tasks._task_utils.file_utils import generate_submission_file

    path = generate_submission_file(
        "spatialmqa_4_direction_agent_viewpoint_predictions.json", args
    )
    with open(path, "w") as handle:
        json.dump(results, handle, indent=2)


def aggregate_answer_pair_results_for_submission(results, args):
    from lmms_eval.tasks._task_utils.file_utils import generate_submission_file

    path = generate_submission_file(
        "spatialmqa_2_direction_answer_pair_predictions.json", args
    )
    with open(path, "w") as handle:
        json.dump(results, handle, indent=2)

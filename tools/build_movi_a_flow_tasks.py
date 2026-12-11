#!/usr/bin/env python3
"""Build simple, scale-free MOVi-A tasks for causal flow-map experiments.

All labels are derived from MOVi-A metadata.  The visual input is always the
same twelve unmodified RGB frames; no boxes, rulers, tracks, or state values
are exposed to the model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
import random

from datasets import Dataset


LETTERS = "ABCDE"
FRAME_IDS = [0, 2, 4, 6, 8, 10, 13, 15, 17, 19, 21, 23]
DIRECTION_OPTIONS = ["left", "right", "up", "down", "stationary"]
STATIONARY_THRESHOLD = 0.012
APPEARANCES = [
    f"{color} {shape}"
    for color in ("blue", "brown", "cyan", "gray", "green", "purple", "red", "yellow")
    for shape in ("cube", "cylinder", "sphere")
]


def stable_key(*values: object) -> str:
    return hashlib.sha1("::".join(map(str, values)).encode()).hexdigest()


def option_fields(values: list[str], answer: str, seed: str) -> tuple[dict, str]:
    values = list(values)
    random.Random(stable_key(seed)).shuffle(values)
    fields = {letter: "" for letter in LETTERS}
    for letter, value in zip(LETTERS, values):
        fields[letter] = value
    return fields, LETTERS[values.index(answer)]


def image_delta(rows: list[dict], start: int, end: int) -> tuple[float, float, float]:
    x0, y0 = rows[start]["image_position_normalized"]
    x1, y1 = rows[end]["image_position_normalized"]
    dx, dy = float(x1) - float(x0), float(y1) - float(y0)
    return dx, dy, math.hypot(dx, dy)


def path_length(rows: list[dict]) -> float:
    positions = [rows[i]["position_world"] for i in FRAME_IDS]
    return sum(math.dist(a, b) for a, b in zip(positions, positions[1:]))


def mean_speed(rows: list[dict]) -> float:
    return sum(float(rows[i]["speed"]) for i in FRAME_IDS) / len(FRAME_IDS)


def direction(dx: float, dy: float, magnitude: float) -> str:
    if magnitude < STATIONARY_THRESHOLD:
        return "stationary"
    if abs(dx) >= abs(dy):
        return "right" if dx > 0 else "left"
    return "down" if dy > 0 else "up"


def base_record(gt: dict, subtask: str, question: str, start: int, end: int) -> dict:
    sequence_id = str(gt["sequence_id"])
    qid = f"movi_a_flow_{stable_key(sequence_id, subtask, question)[:20]}"
    root = Path(gt["frame_paths"][0]).parent
    paths = [str(root / f"frame_{i:05d}.png") for i in FRAME_IDS]
    return {
        "qid": qid,
        "sequence_id": sequence_id,
        "source": "MOVi-A",
        "task": "Scale-free flow mapping",
        "subtask": subtask,
        "question": question,
        "frame_start": int(start),
        "frame_end": int(end),
        "fps": float(gt.get("fps", 12.0)),
        "target_object_id": -1,
        "target_description": "",
        "answer_detail": "",
        "answer_value": None,
        "answer_unit": "category",
        "ground_truth_json": "{}",
        "frames_json": json.dumps(paths, separators=(",", ":")),
        "selected_frame_indices_json": json.dumps(FRAME_IDS),
        "source_split": str(gt.get("source_split", "train")),
        "scaffold_suite": "flow_map_unassisted",
        "scaffold_condition": "baseline",
    }


def add_record(pools: dict[str, list[dict]], gt: dict, subtask: str, question: str,
               options: list[str], answer_text: str, start: int, end: int,
               detail: dict, target_id: int = -1, target_description: str = "") -> None:
    record = base_record(gt, subtask, question, start, end)
    fields, answer = option_fields(options, answer_text, record["qid"])
    record.update(fields)
    record.update({
        "answer": answer,
        "answer_detail": answer_text,
        "target_object_id": int(target_id),
        "target_description": target_description,
        "ground_truth_json": json.dumps(detail, separators=(",", ":")),
    })
    pools[subtask].append(record)


def candidates_for_sequence(gt: dict, pools: dict[str, list[dict]]) -> None:
    objects = list(gt.get("objects") or [])
    if len(objects) != 5:
        return
    rows = {int(o["object_id"]): o["frame_quantities"] for o in objects}
    descriptions = {int(o["object_id"]): str(o["description"]) for o in objects}

    # Static visual-control task: position identifies the target; answer is appearance.
    leftmost = min(objects, key=lambda o: float(o["frame_quantities"][0]["image_position_normalized"][0]))
    target_id = int(leftmost["object_id"])
    target_row = leftmost["frame_quantities"][0]
    appearance = f"{target_row['color']} {target_row['shape']}"
    distractors = sorted((value for value in APPEARANCES if value != appearance), key=lambda value: stable_key(gt["sequence_id"], value))[:4]
    add_record(
        pools, gt, "identify_target_color_shape",
        "At frame 0, what are the color and shape of the object whose center is farthest left in the image?",
        [appearance, *distractors], appearance, 0, 0,
        {"metric": "initial_leftmost_appearance", "target_object_id": target_id, "appearance": appearance},
        target_id, descriptions[target_id],
    )

    # Pairwise speed task, restricted to a clear ratio to avoid near ties.
    ranked_speed = sorted(((mean_speed(rows[i]), i) for i in rows))
    slow_speed, slow_id = ranked_speed[0]
    fast_speed, fast_id = ranked_speed[-1]
    if fast_speed > max(0.05, slow_speed * 1.15):
        answer_text = descriptions[fast_id]
        mentioned = [fast_id, slow_id]
        random.Random(stable_key(gt["sequence_id"], "faster-question-order")).shuffle(mentioned)
        add_record(
            pools, gt, "faster_of_two",
            f"Across the displayed clip, which moves faster on average: the {descriptions[mentioned[0]]} or the {descriptions[mentioned[1]]}?",
            [descriptions[fast_id], descriptions[slow_id]], answer_text, FRAME_IDS[0], FRAME_IDS[-1],
            {"metric": "mean_speed", "candidate_values": {str(fast_id): fast_speed, str(slow_id): slow_speed}},
            fast_id, descriptions[fast_id],
        )

    # Five-object path comparison.
    lengths = {i: path_length(rows[i]) for i in rows}
    path_id = max(lengths, key=lengths.get)
    add_record(
        pools, gt, "greatest_path_of_five",
        "Which of the five objects travels the greatest total path across the displayed frames?",
        [descriptions[i] for i in sorted(descriptions)], descriptions[path_id], FRAME_IDS[0], FRAME_IDS[-1],
        {"metric": "sampled_path_length", "candidate_values": {str(i): lengths[i] for i in lengths}},
        path_id, descriptions[path_id],
    )

    # Pair-specific object-object collision tasks. Floor contacts never count.
    collided = set()
    for event in (gt.get("collisions") or {}).get("episodes", []):
        ids = [int(x) for x in event.get("instances", []) if int(x) >= 0]
        if len(set(ids)) >= 2 and not bool(event.get("involves_floor", False)):
            collided.add(tuple(sorted(ids[:2])))
    all_pairs = [(a, b) for a in sorted(rows) for b in sorted(rows) if a < b]
    positive = next((pair for pair in all_pairs if pair in collided), None)
    negative = next((pair for pair in all_pairs if pair not in collided), None)
    for pair, label in ((positive, "collision"), (negative, "no collision")):
        if pair is None:
            continue
        a, b = pair
        add_record(
            pools, gt, "collision_or_no_collision",
            f"Do the {descriptions[a]} and the {descriptions[b]} collide with each other during the displayed clip?",
            ["collision", "no collision"], label, FRAME_IDS[0], FRAME_IDS[-1],
            {"metric": "object_pair_collision", "object_ids": [a, b], "collided": label == "collision"},
        )

    # Short intervals provide all five image-plane direction classes, including rest.
    for object_id in sorted(rows):
        for start, end in zip(FRAME_IDS, FRAME_IDS[1:]):
            dx, dy, magnitude = image_delta(rows[object_id], start, end)
            label = direction(dx, dy, magnitude)
            desc = descriptions[object_id]
            detail = {"metric": "image_plane_direction", "dx": dx, "dy": dy, "magnitude": magnitude,
                      "stationary_threshold": STATIONARY_THRESHOLD, "frame_start": start, "frame_end": end}
            add_record(
                pools, gt, "five_way_direction",
                f"From frame {start} to frame {end}, what is the dominant image-plane motion of the {desc}?",
                DIRECTION_OPTIONS, label, start, end, detail, object_id, desc,
            )
            binary = "stationary" if label == "stationary" else "moved"
            add_record(
                pools, gt, "moved_or_stationary",
                f"From frame {start} to frame {end}, does the {desc} move in the image or remain stationary?",
                ["moved", "stationary"], binary, start, end, detail, object_id, desc,
            )
            if label in {"left", "right"} and abs(dx) >= 1.25 * abs(dy):
                add_record(
                    pools, gt, "left_or_right",
                    f"From frame {start} to frame {end}, does the {desc} move left or right in the image?",
                    ["left", "right"], label, start, end, detail, object_id, desc,
                )


def balanced_sample(records: list[dict], limit: int, subtask: str) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[str(record["answer_detail"])].append(record)
    for label in groups:
        groups[label].sort(key=lambda row: stable_key(row["qid"], "sample"))
    if not groups:
        return []
    per_label = max(1, limit // len(groups))
    chosen = [row for label in sorted(groups) for row in groups[label][:per_label]]
    remaining = limit - len(chosen)
    if remaining > 0:
        leftovers = [row for label in sorted(groups) for row in groups[label][per_label:]]
        leftovers.sort(key=lambda row: stable_key(row["qid"], "remainder"))
        chosen.extend(leftovers[:remaining])
    chosen.sort(key=lambda row: stable_key(subtask, row["qid"]))
    return chosen[:limit]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground-truth-root", type=Path, default=Path("/home/ramanathan/data/movi_a_motion/ground_truth"))
    parser.add_argument("--output", type=Path, default=Path("/home/ramanathan/data/movi_a_flow/qa.parquet"))
    parser.add_argument("--samples-per-task", type=int, default=500)
    parser.add_argument("--max-sequences", type=int, default=-1)
    args = parser.parse_args()

    pools: dict[str, list[dict]] = defaultdict(list)
    paths = sorted(args.ground_truth_root.glob("*.json"), key=lambda p: stable_key(p.stem, "flow-build"))
    if args.max_sequences >= 0:
        paths = paths[:args.max_sequences]
    for index, path in enumerate(paths, 1):
        candidates_for_sequence(json.loads(path.read_text()), pools)
        if index % 250 == 0:
            print(f"scanned={index} " + " ".join(f"{key}={len(value)}" for key, value in sorted(pools.items())))
        # The rarest class is five-way/up; scan at least 500 sequences.
        if index >= 500:
            enough = True
            for task in ("identify_target_color_shape", "moved_or_stationary", "faster_of_two", "left_or_right",
                         "collision_or_no_collision", "greatest_path_of_five", "five_way_direction"):
                labels = defaultdict(int)
                for row in pools[task]:
                    labels[row["answer_detail"]] += 1
                required_labels = 5 if task == "five_way_direction" else (2 if task in {"moved_or_stationary", "left_or_right", "collision_or_no_collision"} else 1)
                if len(labels) < required_labels or min(labels.values()) < math.ceil(args.samples_per_task / len(labels)):
                    enough = False
                    break
            if enough:
                break

    tasks = ["identify_target_color_shape", "moved_or_stationary", "faster_of_two", "left_or_right",
             "collision_or_no_collision", "greatest_path_of_five", "five_way_direction"]
    output = []
    for task in tasks:
        selected = balanced_sample(pools[task], args.samples_per_task, task)
        if len(selected) < args.samples_per_task:
            raise RuntimeError(f"Only generated {len(selected)}/{args.samples_per_task} records for {task}")
        output.extend(selected)
        counts = defaultdict(int)
        for row in selected:
            counts[row["answer_detail"]] += 1
        print(task, len(selected), dict(counts))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(output).to_parquet(str(args.output))
    print(f"wrote {len(output)} records to {args.output}")


if __name__ == "__main__":
    main()

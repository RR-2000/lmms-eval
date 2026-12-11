#!/usr/bin/env python3
"""Plot COMFORT direction/object confusion matrices grouped by reference yaw.

This is the rotation-stratified counterpart of
``plot_comfort_confusion_matrices.py``. Object-answer selections are first
resolved to their actual reference-relative direction using ``scenes.jsonl``.
The script then writes one direction-task and one object-task matrix for each
reference rotation, plus two four-panel comparison figures and a JSON report.
Every matrix includes the matching rotation of one shared sample scene below
it; the automatically selected sample contains neither HorseR nor HorseL.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from plot_comfort_confusion_matrices import DIRECTIONS, annotations, counts_matrix
from plot_comfort_direction_object_distributions import (
    count_distributions,
    load_object_directions,
    load_records,
    serialise,
)


DEFAULT_SCENES = Path(
    "/home/ramanathan/data/COMFORT_Multi_3D_Fixed_Camera_Ref_Rotations/scenes.jsonl"
)
TASK_KEYS = ("direction_tasks", "object_tasks")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path, help="Wrapped task submission JSON")
    parser.add_argument("--scenes", type=Path, default=DEFAULT_SCENES)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Default: <submission parent>/<submission stem>_rotation_confusion_matrices",
    )
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument(
        "--sample-base-scene",
        help="Base scene ID to show below every matrix (default: first scene without HorseR/HorseL)",
    )
    return parser.parse_args()


def reference_yaw(row: dict[str, Any]) -> int:
    value = row.get("reference_yaw_degrees")
    try:
        yaw = int(value) % 360
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Record {row.get('qid', '<unknown>')} has invalid reference yaw {value!r}") from exc
    return yaw


def group_records(records: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in records:
        grouped.setdefault(reference_yaw(row), []).append(row)
    return dict(sorted(grouped.items()))


def accuracy(counts: dict[str, Counter[str]]) -> dict[str, float | int | None]:
    correct = sum(counts[direction][direction] for direction in DIRECTIONS)
    total = sum(sum(row.values()) for row in counts.values())
    return {
        "correct": correct,
        "count": total,
        "accuracy": correct / total if total else None,
    }


def load_sample_scenes(
    scenes_path: Path, required_yaws: set[int], requested_base_scene: str | None
) -> tuple[str, dict[int, dict[str, Any]]]:
    """Choose one horse-free base scene and return its record for each yaw."""
    candidates: dict[str, dict[int, dict[str, Any]]] = {}
    with scenes_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            scene = json.loads(line)
            labels = {
                str(obj.get("label", "")).strip().lower()
                for obj in scene.get("objects", [])
                if isinstance(obj, dict)
            }
            if {"horser", "horsel"} & labels:
                continue
            base_scene_id = scene.get("base_scene_id")
            try:
                yaw = int(scene.get("reference_yaw_degrees")) % 360
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid yaw at {scenes_path}:{line_number}") from exc
            if isinstance(base_scene_id, str):
                candidates.setdefault(base_scene_id, {})[yaw] = scene

    complete = {
        base_scene_id: by_yaw
        for base_scene_id, by_yaw in candidates.items()
        if required_yaws <= by_yaw.keys()
    }
    if requested_base_scene:
        if requested_base_scene not in complete:
            raise ValueError(
                f"Sample {requested_base_scene!r} is unavailable at every requested yaw "
                "or contains HorseR/HorseL"
            )
        selected = requested_base_scene
    elif complete:
        selected = sorted(complete)[0]
    else:
        raise ValueError("No HorseR/HorseL-free base scene is available at every requested yaw")

    selected_scenes = complete[selected]
    for yaw, scene in selected_scenes.items():
        image_value = scene.get("image")
        if not isinstance(image_value, str):
            raise ValueError(f"Sample scene {selected}, yaw {yaw} has no image path")
        image_path = Path(image_value)
        if not image_path.is_absolute():
            image_path = scenes_path.parent / image_path
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        scene["_resolved_image_path"] = str(image_path.resolve())
    return selected, selected_scenes


def draw_heatmap(
    axis: Any,
    counts: np.ndarray,
    *,
    colorbar: bool,
    colorbar_axis: Any | None = None,
) -> None:
    row_totals = counts.sum(axis=1, keepdims=True)
    percentages = np.divide(
        counts,
        row_totals,
        out=np.zeros_like(counts, dtype=float),
        where=row_totals != 0,
    ) * 100.0
    sns.heatmap(
        percentages,
        annot=annotations(counts),
        fmt="",
        cmap="Blues",
        vmin=0,
        vmax=100,
        linewidths=1,
        linecolor="white",
        square=True,
        xticklabels=[direction.title() for direction in DIRECTIONS],
        yticklabels=[direction.title() for direction in DIRECTIONS],
        cbar=colorbar,
        cbar_ax=colorbar_axis,
        cbar_kws={"format": "%.0f%%"},
        ax=axis,
    )
    axis.set_xlabel("Selected direction")
    axis.set_ylabel("True direction")
    axis.tick_params(axis="x", rotation=0)
    axis.tick_params(axis="y", rotation=0)


def save_matrix_with_sample(
    counts: np.ndarray,
    sample: dict[str, Any],
    yaw: int,
    output_path: Path,
    dpi: int,
) -> None:
    sns.set_theme(style="white", context="talk")
    figure = plt.figure(figsize=(8.5, 11.5))
    grid = figure.add_gridspec(2, 1, height_ratios=(1.15, 1.0), hspace=0.22)
    matrix_axis = figure.add_subplot(grid[0])
    sample_axis = figure.add_subplot(grid[1])
    draw_heatmap(matrix_axis, counts, colorbar=True)
    matrix_axis.set_title(f"Reference rotation: {yaw}°")
    sample_axis.imshow(plt.imread(sample["_resolved_image_path"]))
    sample_axis.set_title(f"Sample: {sample['scene_id']}", fontsize=16)
    sample_axis.axis("off")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def save_panel_plot(
    reports: dict[int, dict[str, Any]],
    samples: dict[int, dict[str, Any]],
    task_key: str,
    output_path: Path,
    dpi: int,
) -> None:
    yaws = list(reports)
    figure = plt.figure(figsize=(6.1 * len(yaws), 10.2))
    grid = figure.add_gridspec(
        2,
        len(yaws),
        height_ratios=(1.0, 0.78),
        left=0.055,
        right=0.94,
        bottom=0.04,
        top=0.91,
        wspace=0.3,
        hspace=0.25,
    )
    matrix_axes = [figure.add_subplot(grid[0, index]) for index in range(len(yaws))]
    sample_axes = [figure.add_subplot(grid[1, index]) for index in range(len(yaws))]
    sns.set_theme(style="white", context="talk")
    for index, yaw in enumerate(yaws):
        axis = matrix_axes[index]
        counts = counts_matrix(reports[yaw], task_key)
        draw_heatmap(
            axis,
            counts,
            colorbar=False,
        )
        axis.set_title(f"Reference rotation: {yaw}°")
        axis.set_ylabel("True direction" if index == 0 else "")
        sample_axis = sample_axes[index]
        sample_axis.imshow(plt.imread(samples[yaw]["_resolved_image_path"]))
        sample_axis.set_title(samples[yaw]["scene_id"], fontsize=16)
        sample_axis.axis("off")
    answer_type = "Direction-answer" if task_key == "direction_tasks" else "Object-answer"
    figure.suptitle(f"{answer_type} confusion matrices by reference rotation", y=0.98)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or (
        args.submission.parent / f"{args.submission.stem}_rotation_confusion_matrices"
    )
    object_directions = load_object_directions(args.scenes)
    grouped = group_records(load_records(args.submission))
    sample_base_scene, sample_scenes = load_sample_scenes(
        args.scenes, set(grouped), args.sample_base_scene
    )
    reports: dict[int, dict[str, Any]] = {}

    for yaw, records in grouped.items():
        direction_counts, object_counts, skipped = count_distributions(records, object_directions)
        report = {
            "reference_yaw_degrees": yaw,
            "records": len(records),
            "direction_tasks": serialise(direction_counts),
            "object_tasks": serialise(object_counts),
            "accuracy": {
                "direction_tasks": accuracy(direction_counts),
                "object_tasks": accuracy(object_counts),
            },
            "skipped": skipped,
        }
        reports[yaw] = report
        yaw_dir = output_dir / f"rotation_{yaw:03d}"
        for task_key in TASK_KEYS:
            output_path = yaw_dir / f"{task_key}_confusion_matrix.png"
            save_matrix_with_sample(
                counts_matrix(report, task_key), sample_scenes[yaw], yaw, output_path, args.dpi
            )
            print(f"Saved: {output_path}")

    for task_key in TASK_KEYS:
        output_path = output_dir / f"{task_key}_confusion_matrices_by_rotation.png"
        save_panel_plot(reports, sample_scenes, task_key, output_path, args.dpi)
        print(f"Saved: {output_path}")

    report_path = output_dir / "confusion_matrices_by_rotation.json"
    report_path.write_text(
        json.dumps(
            {
                "submission": str(args.submission.resolve()),
                "scenes": str(args.scenes.resolve()),
                "sample_base_scene": sample_base_scene,
                "sample_scenes": {
                    str(yaw): {
                        "scene_id": scene["scene_id"],
                        "image": scene["_resolved_image_path"],
                        "object_labels": [obj.get("label") for obj in scene.get("objects", [])],
                    }
                    for yaw, scene in sample_scenes.items()
                    if yaw in grouped
                },
                "rotations": {str(yaw): report for yaw, report in reports.items()},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()

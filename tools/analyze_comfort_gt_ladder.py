#!/usr/bin/env python3
"""Summarize the COMFORT GT assistance ladder (SymPL-style vs overlay).

Usage:
    python tools/analyze_comfort_gt_ladder.py outputs/comfort_gt_ladder_8

Writes <root>/analysis/{ladder_summary.md, ladder_cells.csv, ladder_long.csv, ladder_accuracy.png}.
The overlay L0 run (original photo) is used as L0 for both pipelines.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

LEVELS = ("L0", "L1", "L2", "L3", "L4", "L5", "L6")
PIPELINES = ("sympl", "overlay")
RELATIONS = ("front", "right", "behind", "left")
LETTERS = "ABCD"
LEVEL_NAMES = {
    "L0": "photo only",
    "L1": "+ positions",
    "L2": "+ heading",
    "L3": "+ 4 axes",
    "L4": "+ regions",
    "L5": "+ query highlight",
    "L6": "+ direction labels",
}


def load_cell(root: Path, pipeline: str, level: str):
    directory = root / pipeline / level
    if not directory.is_dir() and level == "L0":
        directory = root / "overlay" / "L0"
    submissions = sorted(glob.glob(str(directory / "evaluation" / "submissions" / "*.json")))
    if not submissions:
        return None
    records = json.load(open(submissions[-1]))["records"]
    probs = {}
    for path in glob.glob(str(directory / "first_token_probs" / "*.jsonl")):
        with open(path) as handle:
            for line in handle:
                row = json.loads(line)
                probs[row["qid"]] = row
    for record in records:
        row = probs.get(record["qid"])
        if row:
            letter = {k: row["letter_probs"].get(k, 0.0) for k in LETTERS}
            mass = sum(letter.values()) or 1.0
            record["p_gold"] = letter[record["gold_option_letter"]] / mass
            record["p_max"] = max(letter.values()) / mass
            record["entropy_bits"] = -sum((p / mass) * math.log2(p / mass) for p in letter.values() if p > 0)
            camera = record.get("camera_frame_answer")
            if camera in record["options"]:
                record["p_camera"] = letter[LETTERS[record["options"].index(camera)]] / mass
    return records


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else float("nan")


def summarize(records):
    by_format = defaultdict(list)
    for r in records:
        by_format[r["answer_format"]].append(r)
    groups = defaultdict(list)
    for r in records:
        groups[r["base_qid"]].append(r)
    consistent = [len({r["predicted_answer"] for r in g}) == 1 and g[0]["predicted_answer"] is not None for g in groups.values()]
    all_correct = [all(r["score"] == 1 for r in g) for g in groups.values()]
    pairs = defaultdict(dict)
    for r in records:
        pairs[r["source_relation_id"]][r["answer_format"]] = r["score"]
    full_pairs = [p for p in pairs.values() if len(p) == 2]
    wrong = [r for r in records if r["score"] == 0 and r["predicted_answer"] is not None]
    conflict = [r for r in records if not r["agrees_with_camera"]]
    agree = [r for r in records if r["agrees_with_camera"]]
    out = {
        "n": len(records),
        "accuracy": mean(r["score"] for r in records),
        "object": mean(r["score"] for r in by_format["object"]),
        "direction": mean(r["score"] for r in by_format["direction"]),
        "parse": mean(float(r["parse_success"]) for r in records),
        "both_correct": mean(float(p["object"] == 1 and p["direction"] == 1) for p in full_pairs),
        "perm_consistency": mean(consistent),
        "perm_all_correct": mean(all_correct),
        "acc_agree_camera": mean(r["score"] for r in agree),
        "acc_conflict_camera": mean(r["score"] for r in conflict),
        "wrong_is_camera_answer": mean(float(r["predicted_answer"] == r["camera_frame_answer"]) for r in wrong),
        "p_gold": mean(r.get("p_gold") for r in records),
        "p_max": mean(r.get("p_max") for r in records),
        "entropy_bits": mean(r.get("entropy_bits") for r in records),
        "letter_dist": dict(Counter(r["predicted_option_letter"] or "none" for r in records)),
    }
    for fmt in ("object", "direction"):
        for rel in RELATIONS:
            out[f"{fmt}_{rel}"] = mean(r["score"] for r in by_format[fmt] if r["relation"] == rel)
    for lo in range(0, 360, 90):
        sub = [r for r in records if lo - 45 <= ((r["reference_facing_azimuth_deg"] + 45) % 360) - 45 < lo + 45 or
               (lo == 0 and r["reference_facing_azimuth_deg"] >= 315)]
        out[f"facing_{lo}"] = mean(r["score"] for r in sub)
    return out


def transitions(prev, cur):
    before = {r["qid"]: r["score"] for r in prev}
    gained = lost = 0
    for r in cur:
        b = before.get(r["qid"])
        if b is None:
            continue
        gained += b == 0 and r["score"] == 1
        lost += b == 1 and r["score"] == 0
    return gained, lost


def pct(x):
    return "—" if x != x else f"{100 * x:.1f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    out_dir = root / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    cells, data = {}, {}
    for pipeline in PIPELINES:
        for level in LEVELS:
            records = load_cell(root, pipeline, level)
            if records:
                data[(pipeline, level)] = records
                cells[(pipeline, level)] = summarize(records)

    lines = ["# COMFORT GT assistance ladder — Qwen3-VL-8B", ""]
    lines += ["16,000 records per cell (4,000 questions × 4 option orders). Chance = 25%. L0 is the shared photo-only run.", ""]
    lines += ["## Accuracy (%)", "", "| Level | GT added | SymPL overall | SymPL obj | SymPL dir | Overlay overall | Overlay obj | Overlay dir |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for level in LEVELS:
        s, o = cells.get(("sympl", level)), cells.get(("overlay", level))
        row = [level, LEVEL_NAMES[level]]
        for c in (s, o):
            row += [pct(c["accuracy"]), pct(c["object"]), pct(c["direction"])] if c else ["—"] * 3
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## Step gains on identical qids (wrong→right / right→wrong)", "", "| Step | SymPL Δacc | SymPL gained/lost | Overlay Δacc | Overlay gained/lost |", "|---|---:|---:|---:|---:|"]
    for a, b in zip(LEVELS, LEVELS[1:]):
        row = [f"{a}→{b}"]
        for p in PIPELINES:
            if (p, a) in data and (p, b) in data:
                g, l = transitions(data[(p, a)], data[(p, b)])
                row += [f"{100 * (cells[(p, b)]['accuracy'] - cells[(p, a)]['accuracy']):+.1f}", f"{g}/{l}"]
            else:
                row += ["—", "—"]
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## Camera-viewpoint conflict and robustness (%)", "",
              "| Pipeline | Level | Acc (answer = camera view) | Acc (answer ≠ camera view) | Wrong answers = camera-view answer | Perm. consistency | All 4 orders correct | Mean p(gold) | Mean p(max) |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for p in PIPELINES:
        for level in LEVELS:
            c = cells.get((p, level))
            if c:
                lines.append(f"| {p} | {level} | {pct(c['acc_agree_camera'])} | {pct(c['acc_conflict_camera'])} | {pct(c['wrong_is_camera_answer'])} | {pct(c['perm_consistency'])} | {pct(c['perm_all_correct'])} | {pct(c['p_gold'])} | {pct(c['p_max'])} |")

    for fmt in ("direction", "object"):
        lines += ["", f"## {fmt.title()}-answer accuracy by relation (%)", "", "| Pipeline | Level | front | right | behind | left |", "|---|---|---:|---:|---:|---:|"]
        for p in PIPELINES:
            for level in LEVELS:
                c = cells.get((p, level))
                if c:
                    lines.append(f"| {p} | {level} | " + " | ".join(pct(c[f'{fmt}_{r}']) for r in RELATIONS) + " |")

    lines += ["", "## Accuracy by reference facing relative to camera (%)", "", "0° = faces away from camera, 180° = faces camera.", "", "| Pipeline | Level | 0° | 90° (camera-right) | 180° | 270° (camera-left) |", "|---|---|---:|---:|---:|---:|"]
    for p in PIPELINES:
        for level in LEVELS:
            c = cells.get((p, level))
            if c:
                lines.append(f"| {p} | {level} | " + " | ".join(pct(c[f'facing_{a}']) for a in (0, 90, 180, 270)) + " |")

    lines += ["", "## Predicted letter distribution", "", "| Pipeline | Level | A | B | C | D | none |", "|---|---|---:|---:|---:|---:|---:|"]
    for p in PIPELINES:
        for level in LEVELS:
            c = cells.get((p, level))
            if c:
                d = c["letter_dist"]
                lines.append(f"| {p} | {level} | " + " | ".join(str(d.get(k, 0)) for k in ("A", "B", "C", "D", "none")) + " |")

    (out_dir / "ladder_summary.md").write_text("\n".join(lines) + "\n")
    keys = [k for k in next(iter(cells.values())) if k != "letter_dist"]
    with open(out_dir / "ladder_cells.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pipeline", "level", *keys])
        for (p, level), c in cells.items():
            writer.writerow([p, level, *[c[k] for k in keys]])
    with open(out_dir / "ladder_long.csv", "w", newline="") as handle:
        fields = ["pipeline", "level", "qid", "base_qid", "scene_id", "answer_format", "relation", "option_permutation",
                  "gold_option_letter", "predicted_option_letter", "gold_answer", "predicted_answer", "camera_frame_answer",
                  "agrees_with_camera", "reference_facing_azimuth_deg", "score", "p_gold", "p_max", "p_camera", "entropy_bits"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for (p, level), records in data.items():
            for r in records:
                writer.writerow({**r, "pipeline": p, "level": level})

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
        for ax, metric, title in zip(axes, ("accuracy", "object", "direction"), ("Overall", "Object answers", "Direction answers")):
            for p, style in (("sympl", "o-"), ("overlay", "s--")):
                xs = [i for i, l in enumerate(LEVELS) if (p, l) in cells]
                ax.plot(xs, [100 * cells[(p, LEVELS[i])][metric] for i in xs], style, label=p)
            ax.axhline(25, color="gray", lw=0.8, ls=":")
            ax.set_xticks(range(len(LEVELS)), [f"{l}\n{LEVEL_NAMES[l]}" for l in LEVELS], fontsize=7)
            ax.set_title(title)
            ax.set_ylim(0, 102)
        axes[0].set_ylabel("accuracy (%)")
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(out_dir / "ladder_accuracy.png", dpi=150)
    except ImportError:
        pass
    print("\n".join(lines))


if __name__ == "__main__":
    main()

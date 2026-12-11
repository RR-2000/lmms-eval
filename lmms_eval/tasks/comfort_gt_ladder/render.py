"""Renderers for the SymPL-style and overlay-style GT assistance ladders.

Both pipelines draw the same cumulative information at each level:

L0  nothing (original photo)
L1  object positions          (+ colour legend in text)
L2  + reference facing arrow  (camera viewpoint, model must rotate)
L3  + four labelled reference axes (rotation done for the model)
L4  + four labelled 90-degree relation regions
L5  + question-specific highlight (queried region / question target)
L6  + every candidate labelled with its GT direction (ceiling)
"""

from __future__ import annotations

import hashlib
import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lmms_eval.tasks.comfort_gt_ladder import geometry as geo

LEVELS = ("L0", "L1", "L2", "L3", "L4", "L5", "L6")

# Candidate colours are assigned by a scene-seeded shuffle, never by relation.
CANDIDATE_COLORS = (
    ("red", (230, 45, 45)),
    ("blue", (40, 110, 240)),
    ("green", (40, 185, 70)),
    ("magenta", (220, 60, 220)),
)
REFERENCE_COLOR = ("gray", (175, 175, 175))
AXIS_COLOR = (0, 215, 255)  # cyan: facing arrow and labelled axes
HIGHLIGHT_COLOR = (255, 230, 0)  # yellow: L5 only
REGION_LINE = (255, 255, 255)
SYMPL_SIZE = 512
SYMPL_BACKGROUND = (0, 0, 0)
DOT_RADIUS = 9  # native SymPL dot radius
SYMPL_EXTENT = 0.4  # farthest object at 0.4 * canvas from the centre (native SymPL)
ARROW_BBOX_FRACTION = 0.8  # FrameBind display length (fraction of reference bbox diagonal)
REGION_LABEL_OFFSET_DEG = 30.0  # region labels sit off-axis so they never cover on-axis objects


def level_index(level: str) -> int:
    if level not in LEVELS:
        raise ValueError(f"Unknown ladder level {level!r}; expected one of {LEVELS}")
    return LEVELS.index(level)


@lru_cache(maxsize=8)
def _font(size: int, bold: bool = True):
    for name in ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def color_assignment(scene: dict) -> dict[str, tuple[str, tuple[int, int, int]]]:
    """Object label -> (colour name, rgb), including the reference (gray)."""
    labels = [obj["label"] for obj in geo.candidates(scene)]
    order = sorted(
        range(len(labels)),
        key=lambda i: hashlib.sha1(f"{scene['scene_id']}::{labels[i]}".encode()).hexdigest(),
    )
    mapping = {labels[i]: CANDIDATE_COLORS[rank] for rank, i in enumerate(order)}
    mapping[geo.reference(scene)["label"]] = REFERENCE_COLOR
    return mapping


# ------------------------------------------------------------------ drawing

def _arrow(draw, start, direction, length, color, width, label=None, font=None, label_fraction=None):
    """Draw an arrow; the label sits past the tip, or at ``label_fraction`` of its length."""
    sx, sy = start
    dx, dy = direction
    ex, ey = sx + dx * length, sy + dy * length
    draw.line((sx, sy, ex, ey), fill=color, width=width)
    head = max(8.0, 3.2 * width)
    angle = math.atan2(dy, dx)
    left = (ex - head * math.cos(angle - 0.45), ey - head * math.sin(angle - 0.45))
    right = (ex - head * math.cos(angle + 0.45), ey - head * math.sin(angle + 0.45))
    draw.polygon([(ex, ey), left, right], fill=color)
    if label and font is not None:
        if label_fraction is None:
            at = (ex + dx * (head + 4), ey + dy * (head + 4))
        else:
            at = (sx + dx * length * label_fraction, sy + dy * length * label_fraction)
        _text(draw, at, label, font, color)


def _text(draw, center, text, font, color, background=(0, 0, 0)):
    box = draw.textbbox((0, 0), text, font=font)
    w, h = box[2] - box[0], box[3] - box[1]
    x, y = center[0] - w / 2.0, center[1] - h / 2.0
    draw.rectangle((x - 3, y - 2, x + w + 3, y + h + 4), fill=background)
    draw.text((x, y - box[1]), text, font=font, fill=color)


def _blend(base: Image.Image, overlay: Image.Image) -> Image.Image:
    return Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")


def _wedge_points(center, axis_vec, perp_vec, radius, samples=18):
    """Polygon of a 90-degree sector centred on ``axis_vec`` (2D or 3D)."""
    points = [center]
    for step in range(samples + 1):
        theta = math.radians(-45.0 + 90.0 * step / samples)
        points.append(center + radius * (math.cos(theta) * axis_vec + math.sin(theta) * perp_vec))
    return points


# ------------------------------------------------------------- SymPL style

def _sympl_layout(scene: dict, level: int) -> tuple[dict[str, tuple[float, float]], dict[str, np.ndarray]]:
    """Canvas pixel position of every candidate and the 2D direction axes."""
    rotated = level >= 3
    axes3 = geo.reference_axes(scene) if rotated else geo.camera_axes(scene)
    coords = {obj["label"]: geo.planar(scene, obj, axes3) for obj in geo.candidates(scene)}
    farthest = max(math.hypot(x, y) for x, y in coords.values())
    scale = SYMPL_EXTENT * SYMPL_SIZE / farthest
    c = SYMPL_SIZE / 2.0
    pixels = {label: (c + scale * x, c - scale * y) for label, (x, y) in coords.items()}
    # Reference axes expressed in canvas pixels (up on the canvas = -y).
    if rotated:
        axes2 = {"front": np.array([0.0, -1.0]), "right": np.array([1.0, 0.0])}
    else:
        cam = geo.camera_axes(scene)
        ref = geo.reference_axes(scene)
        def to_canvas(vec):
            return np.array([float(vec @ cam["right"]), -float(vec @ cam["front"])])
        axes2 = {"front": to_canvas(ref["front"]), "right": to_canvas(ref["right"])}
    axes2["behind"], axes2["left"] = -axes2["front"], -axes2["right"]
    return pixels, axes2


def render_sympl(doc: dict, level: str) -> Image.Image:
    index = level_index(level)
    scene = geo.scene_for(doc)
    if index == 0:
        with Image.open(doc["img_path"]) as source:
            return source.convert("RGB")
    canvas = Image.new("RGB", (SYMPL_SIZE, SYMPL_SIZE), SYMPL_BACKGROUND)
    pixels, axes2 = _sympl_layout(scene, index)
    colors = color_assignment(scene)
    center = np.array([SYMPL_SIZE / 2.0, SYMPL_SIZE / 2.0])
    font = _font(15)
    radius = SYMPL_SIZE * 0.47

    if index >= 4:
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        queried = doc["diagnostic_relation"] if index >= 5 and doc["diagnostic_answer_format"] == "object" else None
        for k, name in enumerate(geo.DIRECTIONS):
            axis = axes2[name]
            perp = np.array([-axis[1], axis[0]])
            points = [tuple(p) for p in _wedge_points(center, axis, perp, radius)]
            if name == queried:
                fill = (*HIGHLIGHT_COLOR, 255)  # native SymPL: solid yellow region
            else:
                fill = (70, 70, 70, 255) if k % 2 == 0 else (40, 40, 40, 255)
            draw.polygon(points, fill=fill)
        canvas = _blend(canvas, overlay)
    draw = ImageDraw.Draw(canvas)
    if index >= 4:
        for name in geo.DIRECTIONS:
            for sign in (1, -1):
                bisector = axes2[name] + sign * np.array([-axes2[name][1], axes2[name][0]])
                bisector = bisector / np.linalg.norm(bisector)
                end = center + radius * bisector
                draw.line((*center, *end), fill=REGION_LINE, width=1)
            axis = axes2[name]
            off = math.radians(REGION_LABEL_OFFSET_DEG)
            label_dir = math.cos(off) * axis + math.sin(off) * np.array([-axis[1], axis[0]])
            label_at = center + 0.5 * radius * label_dir
            _text(draw, label_at, name.upper(), font, (255, 255, 255), background=(20, 20, 20))

    if index == 2:
        _arrow(draw, center, axes2["front"], 70, AXIS_COLOR, 4)
    if index >= 3:
        for name in geo.DIRECTIONS:
            _arrow(draw, center, axes2[name], 60, AXIS_COLOR, 3, label=name.upper(), font=_font(13))

    # Reference: hollow gray ring (native SymPL does not draw the reference).
    r = DOT_RADIUS + 3
    draw.ellipse((center[0] - r, center[1] - r, center[0] + r, center[1] + r), outline=REFERENCE_COLOR[1], width=3)

    target = doc["diagnostic_target_object"] if index >= 5 and doc["diagnostic_answer_format"] == "direction" else None
    relations = geo.relation_map(scene) if index >= 6 else {}
    for label, (x, y) in pixels.items():
        if label == target:
            ring = DOT_RADIUS + 7
            draw.ellipse((x - ring, y - ring, x + ring, y + ring), outline=HIGHLIGHT_COLOR, width=4)
        draw.ellipse((x - DOT_RADIUS, y - DOT_RADIUS, x + DOT_RADIUS, y + DOT_RADIUS), fill=colors[label][1])
        if label in relations:
            _text(draw, (x, y + DOT_RADIUS + 13), relations[label], _font(14), (255, 255, 255), background=(20, 20, 20))
    return canvas


# ----------------------------------------------------------- overlay style

def _box(draw, box, color, width):
    draw.rectangle(box, outline=color, width=width)


def render_overlay(doc: dict, level: str) -> Image.Image:
    index = level_index(level)
    scene = geo.scene_for(doc)
    with Image.open(doc["img_path"]) as source:
        image = source.convert("RGB")
    if index == 0:
        return image
    size = image.size
    colors = color_assignment(scene)
    axes3 = geo.reference_axes(scene)
    ref = geo.reference(scene)
    ref_box = geo.bbox_pixels(ref, size)
    font = _font(max(12, round(size[0] / 34)))
    width = max(2, round(min(size) / 170))

    if index >= 4:
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        center3 = geo.position(ref)  # asset root rests on the ground plane
        up = geo.ground_up(scene)
        radius = 1.2 * max(
            np.linalg.norm((geo.position(o) - center3) - ((geo.position(o) - center3) @ up) * up)
            for o in geo.candidates(scene)
        )
        queried = doc["diagnostic_relation"] if index >= 5 and doc["diagnostic_answer_format"] == "object" else None
        for k, name in enumerate(geo.DIRECTIONS):
            axis = axes3[name]
            perp = np.cross(up, axis)
            points = [geo.project(p, size) for p in _wedge_points(center3, axis, perp, radius)]
            if name == queried:
                fill = (*HIGHLIGHT_COLOR, 120)
            else:
                fill = (255, 255, 255, 55) if k % 2 == 0 else (0, 0, 0, 55)
            draw.polygon(points, fill=fill)
        image = _blend(image, overlay)
        draw = ImageDraw.Draw(image)
        for name in geo.DIRECTIONS:
            axis = axes3[name]
            for sign in (1, -1):
                bisector = axis + sign * np.cross(up, axis)
                bisector = bisector / np.linalg.norm(bisector)
                start = geo.project(center3, size)
                end = geo.project(center3 + radius * bisector, size)
                draw.line((*start, *end), fill=REGION_LINE, width=1)
            off = math.radians(REGION_LABEL_OFFSET_DEG)
            label_dir = math.cos(off) * axis + math.sin(off) * np.cross(up, axis)
            _text(draw, geo.project(center3 + 0.5 * radius * label_dir, size), name.upper(), font, (255, 255, 255), background=(20, 20, 20))

    draw = ImageDraw.Draw(image)
    target = doc["diagnostic_target_object"] if index >= 5 and doc["diagnostic_answer_format"] == "direction" else None
    relations = geo.relation_map(scene) if index >= 6 else {}
    for obj in geo.scene_for(doc)["objects"]:
        box = geo.bbox_pixels(obj, size)
        label = obj["label"]
        if label == target:
            pad = width + 3
            _box(draw, (box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad), HIGHLIGHT_COLOR, width + 2)
        _box(draw, box, colors[label][1], width)
        if label in relations:
            _text(draw, ((box[0] + box[2]) / 2.0, max(10.0, box[1] - 10.0)), relations[label], font, (0, 0, 0), background=(255, 255, 255))

    if index >= 2:
        anchor = geo.reference_anchor(scene, size)
        start = ((ref_box[0] + ref_box[2]) / 2.0, (ref_box[1] + ref_box[3]) / 2.0)
        length = max(30.0, ARROW_BBOX_FRACTION * math.hypot(ref_box[2] - ref_box[0], ref_box[3] - ref_box[1]))
        names = ("front",) if index == 2 else geo.DIRECTIONS
        for name in names:
            direction = geo.screen_direction(anchor, axes3[name], size)
            label = name.upper() if index >= 3 else None
            _arrow(draw, start, direction, length, AXIS_COLOR, width + 1, label=label, font=font, label_fraction=0.6)
    return image


RENDERERS = {"sympl": render_sympl, "overlay": render_overlay}

"""Ground-truth geometry for the COMFORT_Oriented_3D assistance ladder.

Camera-frame convention of ``scenes.jsonl``: ``(right, forward, up)``.  A point
projects to ``u = W/2 + f*x/y`` and ``v = H/2 - f*z/y``.

The reference axes are derived from the reference object's GT orientation
matrix and the ground plane, never from the placed target objects.  Each asset
has a fixed local front axis (``ASSET_FRONT_AXIS``); ``validate_scenes`` checks
that the derived axes reproduce every scene's ``objects_at_reference_directions``.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA_ROOT = Path("/home/ramanathan/data/COMFORT_Oriented_3D")
SCENES_PATH = DATA_ROOT / "scenes.jsonl"
DIRECTIONS = ("front", "right", "behind", "left")

# Signed column of the camera-frame orientation matrix that is the asset's
# semantic front.  Calibrated once per asset (each asset is 100% consistent
# across all of its scenes, min cosine >= 0.95 to the placed front target).
ASSET_FRONT_AXIS = {
    "new_angler_fish": (1, -1),
    "new_bear": (0, -1),
    "new_chicken": (1, -1),
    "new_fox": (1, 1),
    "new_giraffe": (0, 1),
    "new_lion": (1, -1),
    "new_plane": (1, 1),
    "new_rescue_helicopter": (1, -1),
    "new_tank": (0, -1),
    "new_teddy_bear": (1, 1),
    "original_bicycle_mountain": (0, 1),
    "original_car_sedan": (1, 1),
    "original_dog": (1, -1),
    "original_duck": (1, -1),
    "original_horsel": (1, -1),
    "original_horser": (1, 1),
}


def _unit(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if norm < 1e-9:
        raise ValueError("Cannot normalize a zero vector")
    return vector / norm


@lru_cache(maxsize=1)
def load_scenes(path: str = str(SCENES_PATH)) -> dict[str, dict]:
    scenes = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                scene = json.loads(line)
                scenes[str(scene["scene_id"])] = scene
    return scenes


def scene_for(doc_or_scene_id) -> dict:
    scene_id = doc_or_scene_id if isinstance(doc_or_scene_id, str) else doc_or_scene_id["scene_id"]
    return load_scenes()[str(scene_id)]


def reference(scene: dict) -> dict:
    return next(obj for obj in scene["objects"] if obj.get("role") == "reference")


def candidates(scene: dict) -> list[dict]:
    """Non-reference objects in file order (no relation information in the order)."""
    return [obj for obj in scene["objects"] if obj.get("role") != "reference"]


def position(obj: dict) -> np.ndarray:
    return np.asarray(obj["camera_frame"]["position"], dtype=float)


def camera_pose_up(scene: dict) -> np.ndarray:
    """World +Z expressed in the camera's (right, forward, up) frame."""
    eye = np.asarray(scene["camera_world_position"], dtype=float)
    target = np.asarray(scene["camera_look_at_world"], dtype=float)
    forward = _unit(target - eye)
    right = _unit(np.cross(forward, [0.0, 0.0, 1.0]))
    up = np.cross(right, forward)
    world_up = np.array([0.0, 0.0, 1.0])
    return _unit([world_up @ right, world_up @ forward, world_up @ up])


def ground_up(scene: dict) -> np.ndarray:
    """Reference object's own vertical axis (aligned with world up)."""
    matrix = np.asarray(reference(scene)["camera_frame"]["orientation_matrix"], dtype=float)
    pose_up = camera_pose_up(scene)
    column = max(range(3), key=lambda i: abs(matrix[:, i] @ pose_up))
    axis = matrix[:, column]
    return _unit(axis if axis @ pose_up > 0 else -axis)


def _horizontal(vector: np.ndarray, up: np.ndarray) -> np.ndarray:
    return _unit(vector - (vector @ up) * up)


def reference_axes(scene: dict) -> dict[str, np.ndarray]:
    """Unit horizontal camera-frame vectors for the reference's four directions."""
    ref = reference(scene)
    up = ground_up(scene)
    column, sign = ASSET_FRONT_AXIS[ref["asset_key"]]
    matrix = np.asarray(ref["camera_frame"]["orientation_matrix"], dtype=float)
    front = _horizontal(sign * matrix[:, column], up)
    right = _unit(np.cross(front, up))
    return {"front": front, "right": right, "behind": -front, "left": -right}


def camera_axes(scene: dict) -> dict[str, np.ndarray]:
    """Camera viewpoint directions on the ground plane."""
    up = ground_up(scene)
    front = _horizontal(np.array([0.0, 1.0, 0.0]), up)
    right = _unit(np.cross(front, up))
    return {"front": front, "right": right, "behind": -front, "left": -right}


def planar(scene: dict, obj: dict, axes: dict[str, np.ndarray]) -> tuple[float, float]:
    """(right, front) coordinates of ``obj`` relative to the reference in ``axes``."""
    delta = position(obj) - position(reference(scene))
    return float(delta @ axes["right"]), float(delta @ axes["front"])


def classify(scene: dict, obj: dict, axes: dict[str, np.ndarray]) -> str:
    delta = position(obj) - position(reference(scene))
    return max(DIRECTIONS, key=lambda name: float(delta @ axes[name]))


def relation_map(scene: dict, axes: dict[str, np.ndarray] | None = None) -> dict[str, str]:
    """Object label -> direction derived from GT geometry."""
    axes = axes or reference_axes(scene)
    return {obj["label"]: classify(scene, obj, axes) for obj in candidates(scene)}


def facing_azimuth_degrees(scene: dict) -> float:
    """Reference front relative to camera forward, clockwise seen from above.

    0 = facing away from the camera, 90 = facing camera-right, 180 = facing the camera.
    """
    cam = camera_axes(scene)
    front = reference_axes(scene)["front"]
    return math.degrees(math.atan2(float(front @ cam["right"]), float(front @ cam["front"]))) % 360.0


def validate_scenes() -> dict:
    """Check GT-derived axes against the dataset's authoritative relations."""
    mismatches = []
    scenes = load_scenes()
    for scene_id, scene in scenes.items():
        derived = relation_map(scene)
        expected = {label: direction for direction, label in scene["objects_at_reference_directions"].items()}
        if derived != expected:
            mismatches.append({"scene_id": scene_id, "derived": derived, "expected": expected})
    return {"scenes": len(scenes), "mismatches": mismatches}


# ---------------------------------------------------------------- projection

@lru_cache(maxsize=1)
def focal_length_512() -> float:
    """Least-squares focal length (pixels at 512 px width) from GT box centres."""
    numerator = denominator = 0.0
    for scene in load_scenes().values():
        for obj in scene["objects"]:
            x, y, _ = position(obj)
            if y <= 1e-6:
                continue
            ratio = x / y
            x1, _, x2, _ = obj["bbox_2d_normalized_xyxy"]
            numerator += ratio * ((x1 + x2) / 2.0 * 512.0 - 256.0)
            denominator += ratio * ratio
    return numerator / denominator


def project(point, size: tuple[int, int]) -> tuple[float, float]:
    width, height = size
    focal = focal_length_512() * width / 512.0
    x, y, z = (float(value) for value in point)
    y = max(y, 1e-3)
    return width / 2.0 + focal * x / y, height / 2.0 - focal * z / y


def bbox_pixels(obj: dict, size: tuple[int, int]) -> tuple[float, float, float, float]:
    width, height = size
    x1, y1, x2, y2 = obj["bbox_2d_normalized_xyxy"]
    return x1 * width, y1 * height, x2 * width, y2 * height


def reference_anchor(scene: dict, size: tuple[int, int]) -> np.ndarray:
    """3D point at the reference depth that projects onto its 2D box centre."""
    width, height = size
    focal = focal_length_512() * width / 512.0
    x1, y1, x2, y2 = bbox_pixels(reference(scene), size)
    depth = position(reference(scene))[1]
    u, v = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    return np.array([(u - width / 2.0) * depth / focal, depth, (height / 2.0 - v) * depth / focal])


def screen_direction(anchor: np.ndarray, axis: np.ndarray, size: tuple[int, int]) -> tuple[float, float]:
    """Unit image-plane tangent of a 3D axis at ``anchor`` (perspective-correct)."""
    step = 0.05 * float(anchor[1])
    u0, v0 = project(anchor, size)
    u1, v1 = project(anchor + step * axis, size)
    du, dv = u1 - u0, v1 - v0
    norm = math.hypot(du, dv)
    if norm < 1e-6:
        return (0.0, -1.0) if axis[1] > 0 else (0.0, 1.0)
    return du / norm, dv / norm

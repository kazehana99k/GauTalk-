"""Shared immutable definitions for the R54 report-only metric expansion."""

from __future__ import annotations
from gtlib import paths as _gtpaths

import hashlib
import json
import os
import stat
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import sqrtm
from scipy.spatial.transform import Rotation


WORK = Path(_gtpaths.src('HDD'))
TG = WORK / "TalkingGaussian"
ROOT = TG / "experiments/r54_submission_metrics"
OUT = ROOT / "outputs"
PLAN = TG / "experiments/head_motion_plan_s"
ROUND = TG / "experiments/tg_native_cue_completion"
MM = TG / "experiments/multimodal_v1"
R47 = MM / "r47"
R48 = TG / "experiments/r48_final"
R49 = TG / "experiments/r49_gate8_diagnosis"
R50 = TG / "experiments/r50_au_temporal_flicker"
R51 = TG / "experiments/r51_renderer_fidelity"
R52 = TG / "experiments/r52_new_audio"
R53 = TG / "experiments/r53_scope_freeze"
POSE_V3 = WORK / "outputs/cycle2_p12/pose_space_table_v3.json"
AU_V1 = MM / "AU_COMPARISON_TABLE_v1.json"
FIT = (0, 3552)
DEV = (4413, 5556)
FPS = 25.0
SEEDS = tuple(2026080800 + index for index in range(25))
POSE_ORDER = (
    "mean", "hold", "AR(2)", "ours-main", "prior-only", "ARTalk-proposal",
    "SadTalker", "Audio2Head", "DiffPoseTalk", "JoyVASA", "EMAGE", "EDTalk",
)

for entry in (PLAN, ROUND, PLAN / "scripts", R47, TG / "experiments/head_motion_token_planner_v3"):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def record(path: Path) -> dict[str, Any]:
    info = path.stat()
    return {
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "bytes": int(info.st_size),
        "mode": f"{stat.S_IMODE(info.st_mode):04o}",
    }


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    raise TypeError(type(value).__name__)


def write_once(path: Path, payload: Any, *, freeze: bool = True) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False, default=json_default) + "\n",
        encoding="utf-8",
    )
    if freeze:
        path.chmod(0o444)


def frechet_distance(first: np.ndarray, second: np.ndarray) -> float:
    x = np.asarray(first, dtype=np.float64)
    y = np.asarray(second, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or min(len(x), len(y)) < 2:
        raise ValueError(f"invalid Frechet samples: {x.shape} {y.shape}")
    mu_x, mu_y = np.mean(x, axis=0), np.mean(y, axis=0)
    cov_x, cov_y = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    product_root, _ = sqrtm(cov_x @ cov_y, disp=False)
    if not np.isfinite(product_root).all():
        epsilon = 1e-6
        product_root = sqrtm(
            (cov_x + epsilon * np.eye(cov_x.shape[0]))
            @ (cov_y + epsilon * np.eye(cov_y.shape[0]))
        )
    if np.iscomplexobj(product_root):
        if np.max(np.abs(np.imag(np.diag(product_root)))) > 1e-3:
            raise RuntimeError("Frechet covariance product has a material imaginary component")
        product_root = np.real(product_root)
    value = float(np.sum((mu_x - mu_y) ** 2) + np.trace(cov_x + cov_y - 2 * product_root))
    return max(0.0, value) if value > -1e-8 else value


def summarize(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "mean": float(np.mean(array)),
        "sample_std": float(np.std(array, ddof=1)) if array.size > 1 else None,
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "values": array.tolist(),
    }


def matrix_log_vectors(rotations: np.ndarray) -> np.ndarray:
    values = np.asarray(rotations, dtype=np.float64)
    return Rotation.from_matrix(values.reshape(-1, 3, 3)).as_rotvec().reshape(values.shape[:-2] + (3,))


def body_velocity(rotations: np.ndarray) -> np.ndarray:
    values = np.asarray(rotations, dtype=np.float64)
    relative = np.einsum("tji,tjk->tik", values[:-1], values[1:])
    return matrix_log_vectors(relative) * FPS


def speed_acceleration(rotations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    velocity = body_velocity(rotations)
    acceleration = np.diff(velocity, axis=0) * FPS
    return np.linalg.norm(velocity, axis=1), np.linalg.norm(acceleration, axis=1)


def kinematic_features(rotations: np.ndarray, neutral: np.ndarray) -> np.ndarray:
    values = np.asarray(rotations, dtype=np.float64)
    orientation = matrix_log_vectors(np.einsum("ij,tjk->tik", neutral.T, values))
    velocity = body_velocity(values)
    acceleration = np.diff(velocity, axis=0) * FPS
    return np.concatenate([orientation[1:-1], velocity[1:], acceleration], axis=1)


def target_rotations() -> np.ndarray:
    try:
        from scripts.build_r37_pose_space_table_v2 import target_rotations as loader
    except ImportError as e:
        raise ImportError('target_rotations needs build_r37_pose_space_table_v2 from the TalkingGaussian experiments tree; it is not part of this repository') from e

    values = np.asarray(loader(), dtype=np.float64)
    if values.shape[0] < DEV[1] or values.shape[1:] != (3, 3):
        raise RuntimeError(f"Macron target rotation shape drift: {values.shape}")
    return values


def load_pose_stacks() -> tuple[OrderedDict[str, np.ndarray], np.ndarray, np.ndarray, dict[str, Any]]:
    if sha256(POSE_V3) != "5b5c8696e1f819dbc743a89a22bd36d14ed2d8320bce3af769c4a631ef545f8a":
        raise RuntimeError("pose v3 authority drift")
    authority = load(POSE_V3)
    by_method = {row["method"]: row for row in authority["rows"]}
    all_target = target_rotations()
    fit_rotations = all_target[FIT[0]:FIT[1]]
    target_dev = all_target[DEV[0]:DEV[1]]

    from gtlib.metrics.plan_s.artalk_calibration import karcher_mean
    from gtlib.metrics.train_eval_round294b_motion_only_prior import fit_ar2, metricize, rollout_ar2, rollout_hold, trajectory_body_twists

    transform_rows = load(TG / "data/macron/transforms_train.json")["frames"]
    translations = np.stack(
        [np.asarray(row["transform_matrix"], dtype=np.float64)[:3, 3] for row in transform_rows]
    )
    fit_translations = translations[FIT[0]:FIT[1]]
    dev_translations = translations[DEV[0]:DEV[1]]
    mean_rotation, _ = karcher_mean(fit_rotations)
    mean_trace = np.repeat(mean_rotation[None], len(target_dev), axis=0)[None]
    hold_trace = rollout_hold(target_dev[:25], dev_translations[:25], len(target_dev))["rotations"][None]
    ar_model = fit_ar2(metricize(trajectory_body_twists(fit_rotations, fit_translations), 45.0))
    ar_trace = rollout_ar2(
        ar_model, target_dev[:25], dev_translations[:25], len(target_dev), 45.0
    )["rotations"][None]

    from gtlib.metrics.plan_s.controls import ClipSlice
    from gtlib.metrics.plan_s.cycle2_person_recipe import load_person_recipe_context
    from gtlib.metrics.plan_s.recipe_calibration import rollout_clip
    from gtlib.metrics.plan_s.twist_blend_r15 import assemble_twist_blended_trajectory

    plan_prereg = load(PLAN / "PREREGISTRATION_V3.json")
    sampling = tuple(map(int, plan_prereg["seeds"]["sampling"]))
    shuffle = tuple(map(int, plan_prereg["seeds"]["shuffle"]))
    recipe = load(PLAN / "outputs/cycle2_p4/grids/Macron.json")["selected_recipe"]
    threshold = float(
        load(PLAN / "outputs/cycle2_p2/recipes/Macron/person_recipe_manifest.json")[
            "selected_hazard_threshold"
        ]
    )
    context = load_person_recipe_context("Macron", shuffle, threshold)
    window = ClipSlice("R54_Macron_development", DEV[0], DEV[1])
    project = {}
    for method, lambda_value in (
        ("ours-main", float(recipe["lambda_star"])),
        ("prior-only", 0.0),
    ):
        rows = []
        for seed in sampling:
            rollout = rollout_clip(
                context,
                window,
                context.normal_hazard,
                context.normal_audio_evidence,
                lambda_value,
                float(recipe["temperature_star"]),
                int(seed),
            )
            trajectory = assemble_twist_blended_trajectory(
                context.mats, rollout.source_ids, rollout.boundaries
            )
            rows.append(np.asarray(trajectory.matrices[:, :3, :3], dtype=np.float64))
        project[method] = np.stack(rows)

    file_sources = {
        "SadTalker": (WORK / "outputs/cycle2_p12/r37_pose_baselines_v2/trajectories/sadtalker_dev_so3_25seeds.npz", "rotations"),
        "Audio2Head": (WORK / "outputs/cycle2_p12/r37_pose_baselines_v2/trajectories/audio2head_dev_so3_deterministic.npz", "rotations"),
        "ARTalk-proposal": (WORK / "outputs/cycle2_p12/r37_pose_baselines_v2/trajectories/artalk_dev_so3_deterministic.npz", "rotations"),
        "DiffPoseTalk": (R47 / "outputs/diffposetalk/dev_25seeds_raw_and_mapped.npz", "mapped_rotations"),
        "JoyVASA": (R47 / "outputs/joyvasa/dev_25seeds_raw_and_mapped.npz", "mapped_rotations"),
        "EMAGE": (R47 / "outputs/emage/dev_deterministic_raw_and_mapped.npz", "mapped_rotations"),
        "EDTalk": (R47 / "outputs/edtalk_macron_pose/dev_mapped_rotations.npz", "mapped_rotations"),
    }
    stacks: OrderedDict[str, np.ndarray] = OrderedDict()
    stacks["mean"] = mean_trace
    stacks["hold"] = hold_trace
    stacks["AR(2)"] = ar_trace
    stacks["ours-main"] = project["ours-main"]
    stacks["prior-only"] = project["prior-only"]
    for method in ("ARTalk-proposal", "SadTalker", "Audio2Head", "DiffPoseTalk", "JoyVASA", "EMAGE", "EDTalk"):
        path, key = file_sources[method]
        with np.load(path, allow_pickle=False) as archive:
            value = np.asarray(archive[key], dtype=np.float64)
        stacks[method] = value if value.ndim == 4 else value[None]

    if tuple(stacks) != POSE_ORDER:
        raise RuntimeError(f"R54 pose order drift: {tuple(stacks)}")
    integrity = {}
    for method, stack in stacks.items():
        if stack.shape[1:] != (DEV[1] - DEV[0], 3, 3) or stack.shape[0] not in (1, 25):
            raise RuntimeError(f"R54 trajectory shape drift: {method} {stack.shape}")
        row = by_method[method]
        expected = row["trajectory_provenance"].get("array_bytes_sha256")
        if expected is not None and array_sha(stack[0]) != expected:
            raise RuntimeError(f"R54 simple trajectory hash mismatch: {method}")
        if method in ("ours-main", "prior-only"):
            expected_stack = row["trajectory_provenance"]["reconstructed_repeat_stack_array_bytes_sha256"]
            if array_sha(stack) != expected_stack:
                raise RuntimeError(f"R54 project trajectory stack mismatch: {method}")
        integrity[method] = {
            "shape": list(stack.shape),
            "array_sha256": array_sha(stack),
            "comparability": row["comparability"],
            "pipeline": row["pipeline"],
        }
    return stacks, fit_rotations, target_dev, integrity

"""Frozen-TalkingGaussian execution adapter and render-error diagnosis hooks."""

from __future__ import annotations

from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('TG/experiments/head_motion_plan_s/plan_s/executor_adapter.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


TG_ROOT = Path(_SRC).resolve().parents[3]


@dataclass(frozen=True)
class MappingAudit:
    passed: bool
    frame_count: int
    fit_only: bool
    no_repeated_source_frame: bool
    camera_torso_locked: bool
    missing_torso_frames: tuple[int, ...]


@dataclass(frozen=True)
class FrozenTGExecutorAdapter:
    source_scene: Path
    fit_end_exclusive: int

    def validate_native_mapping(self, source_ids: np.ndarray) -> MappingAudit:
        values = np.asarray(source_ids, dtype=np.int64)
        if values.ndim != 1 or values.size == 0:
            raise ValueError("Source mapping must be a nonempty vector")
        torso_dir = self.source_scene / "torso_imgs"
        missing = tuple(
            int(value)
            for value in np.unique(values)
            if not (torso_dir / f"{int(value)}.png").is_file()
        )
        fit_only = bool(np.all((values >= 0) & (values < int(self.fit_end_exclusive))))
        no_repeat = bool(np.all(np.diff(values) != 0))
        locked = not missing
        return MappingAudit(
            passed=fit_only and no_repeat and locked,
            frame_count=int(values.size),
            fit_only=fit_only,
            no_repeated_source_frame=no_repeat,
            camera_torso_locked=locked,
            missing_torso_frames=missing,
        )

    def native_payload(self, source_ids: np.ndarray) -> dict[str, Any]:
        """Return camera matrices and matched torso paths without rendering."""

        audit = self.validate_native_mapping(source_ids)
        if not audit.passed:
            raise ValueError(f"Unsafe native mapping: {audit}")
        transform_path = self.source_scene / "transforms_train.json"
        transforms = json.loads(transform_path.read_text(encoding="utf-8"))["frames"]
        ids = np.asarray(source_ids, dtype=np.int64)
        matrices = np.stack(
            [np.asarray(transforms[int(index)]["transform_matrix"], dtype=np.float64) for index in ids]
        )
        return {
            "source_ids": ids,
            "camera_matrices": matrices,
            "torso_paths": tuple(
                self.source_scene / "torso_imgs" / f"{int(index)}.png" for index in ids
            ),
            "translation_generated_independently": False,
            "camera_torso_locked": True,
        }


@dataclass(frozen=True)
class RenderSafetyObservation:
    black_frame_count: int
    out_of_bounds_count: int
    boundary_spike_ratio: float
    sync_c_relative_degradation: float
    csim_difference: float
    rollout_seconds: float


def audit_render_safety(observation: RenderSafetyObservation) -> dict[str, Any]:
    """Apply proposed G-S4 thresholds to externally measured render outputs."""

    checks = {
        "rollout_at_least_60_seconds": float(observation.rollout_seconds) >= 60.0,
        "zero_black_frames": int(observation.black_frame_count) == 0,
        "zero_out_of_bounds": int(observation.out_of_bounds_count) == 0,
        "boundary_spike_below_1p50": float(observation.boundary_spike_ratio) < 1.50,
        "sync_c_relative_degradation_below_5pct": float(
            observation.sync_c_relative_degradation
        ) < 0.05,
        "csim_noninferior_margin_minus_0p01": float(observation.csim_difference) >= -0.01,
    }
    return {
        "status": "proposed_gate_not_formally_run",
        "checks": checks,
        "passed": all(checks.values()),
    }


def diagnose_existing_isolated_candidates(round295b_dir: Path) -> dict[str, Any]:
    """Classify existing candidates as seam/non-seam without altering outputs."""

    qa = json.loads(
        (round295b_dir / "round295d_gt_strict_prosody_qa.json").read_text(encoding="utf-8")
    )
    mappings = np.load(round295b_dir / "round295b_test_source_mappings.npz", allow_pickle=False)
    source = np.asarray(mappings["prosody__source_ids"], dtype=np.int64)
    boundaries = set(int(value) for value in mappings["prosody__boundaries"])
    rows: list[dict[str, Any]] = []
    for candidate in qa["isolated_frame_candidates"]:
        frame = int(candidate["frame"])
        left = max(frame - 1, 0)
        right = min(frame + 1, source.size - 1)
        sequential = bool(source[frame] == source[left] + (frame - left)) and bool(
            source[right] == source[frame] + (right - frame)
        )
        rows.append(
            {
                **candidate,
                "source_frame": int(source[frame]),
                "is_block_boundary": frame in boundaries,
                "native_source_is_sequential": sequential,
                "diagnosis": (
                    "non_seam_native_motion_candidate_needs_local_rerender_and_human_confirmation"
                    if sequential and frame not in boundaries
                    else "seam_candidate"
                ),
            }
        )
    return {
        "status": "candidate_localization_only_defect_not_confirmed",
        "candidate_count": len(rows),
        "top_candidate_frame": int(rows[0]["frame"]) if rows else None,
        "all_candidates_inside_sequential_native_blocks": bool(
            rows
            and all(
                row["native_source_is_sequential"] and not row["is_block_boundary"]
                for row in rows
            )
        ),
        "candidates": rows,
    }


def artalk_base_pose_to_tg_rotation(
    artalk_pose6: np.ndarray,
    *,
    artalk_neutral_rotation: np.ndarray,
    tg_neutral_rotation: np.ndarray,
    coordinate_basis: np.ndarray,
) -> np.ndarray:
    """Map ARTalk's FLAME base axis-angle to relative TG rotations.

    The first three values of ARTalk's six pose values are the FLAME base/head
    axis-angle; the last three are jaw articulation and are intentionally not
    treated as camera pose.  All calibration inputs must be fit-only.
    Translation and torso/neck must be supplied by a retrieved native payload.
    """

    if str(TG_ROOT / "experiments" / "tg_native_cue_completion") not in sys.path:
        pass
    from gtlib.metrics.build_round294a_real_motion_options import project_so3, so3_exp

    pose = np.asarray(artalk_pose6, dtype=np.float64)
    if pose.ndim != 2 or pose.shape[1] != 6:
        raise ValueError("ARTalk pose must have shape (T,6)")
    neutral_a = project_so3(np.asarray(artalk_neutral_rotation, dtype=np.float64))
    neutral_tg = project_so3(np.asarray(tg_neutral_rotation, dtype=np.float64))
    basis = project_so3(np.asarray(coordinate_basis, dtype=np.float64))
    rotations = []
    for axis_angle in pose[:, :3]:
        absolute_a = so3_exp(axis_angle)
        relative_a = neutral_a.T @ absolute_a
        relative_tg = basis @ relative_a @ basis.T
        rotations.append(project_so3(neutral_tg @ relative_tg))
    return np.stack(rotations)


def artalk_motion106_to_tg_rotation(
    motion106: np.ndarray,
    *,
    artalk_neutral_rotation: np.ndarray,
    tg_neutral_rotation: np.ndarray,
    coordinate_basis: np.ndarray,
) -> np.ndarray:
    """Fair baseline boundary: ignore expr[0:100], map base pose[100:103] only."""
    motion = np.asarray(motion106, dtype=np.float64)
    if motion.ndim != 2 or motion.shape[1] != 106:
        raise ValueError("Official ARTalk motion must have shape (T,106)")
    pose6 = motion[:, 100:106]
    return artalk_base_pose_to_tg_rotation(
        pose6, artalk_neutral_rotation=artalk_neutral_rotation,
        tg_neutral_rotation=tg_neutral_rotation, coordinate_basis=coordinate_basis,
    )


def tg_rotation_to_euler_audited_convention(rotations: np.ndarray) -> np.ndarray:
    """Apply the formula audited by v3 for TG's ``Rx @ Ry @ Rz`` convention.

    This small boundary formula is kept local so importing it does not execute
    the v3 training/evaluation module and its unrelated dependencies.
    """

    values = np.asarray(rotations, dtype=np.float64)
    if values.ndim < 2 or values.shape[-2:] != (3, 3):
        raise ValueError("TG rotations must end in shape (3,3)")
    pitch = np.arcsin(np.clip(values[..., 0, 2], -1.0, 1.0))
    yaw = np.arctan2(values[..., 0, 1], values[..., 0, 0])
    roll = np.arctan2(-values[..., 1, 2], values[..., 2, 2])
    return np.stack([roll, pitch, yaw], axis=-1)

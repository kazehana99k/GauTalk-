#!/usr/bin/env python3
"""Build leakage-controlled real-motion options for Round294A.

This round repairs the supervision before any learned motion prior is trained:

* split the strict-train prefix by complete transcript sentence groups;
* fit pose statistics and all data-derived thresholds on the fit partition only;
* cover every frame with a real chronological motion option;
* preserve the option endpoint instead of endpoint-zeroing the trajectory;
* partition every option into preparation/stroke/recovery exactly once; and
* export the real chronological option trace, not a synthetic scripted teacher.

Offline ASR is used only to define sentence groups and split boundaries. It is
not an inference feature in this round.
"""

from __future__ import annotations

from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('TG/experiments/tg_native_cue_completion/build_round294a_real_motion_options.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np


ROOT = Path(_SRC).resolve().parents[2]
DEFAULT_SOURCE_SCENE = ROOT / "data/macron"
DEFAULT_SEMANTIC_SEGMENTS = (
    ROOT
    / "data_cues/tg_native_stage1/macron/features/semantic_scene_faster_whisper_largev3_fr"
    / "semantic_scene_segments.json"
)
DEFAULT_OUTPUT_DIR = (
    ROOT / "outputs/tg_native_stage1/macron/round294a_real_motion_options_20260711"
)

SPLIT_TO_CODE = {"fit": 0, "calib": 1, "test": 2}
TERMINAL_PUNCTUATION = re.compile(r"[.!?\u2026][\"'\u00bb)]*$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_scene", type=Path, default=DEFAULT_SOURCE_SCENE)
    parser.add_argument("--semantic_segments", type=Path, default=DEFAULT_SEMANTIC_SEGMENTS)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--strict_train_frames", type=int, default=5556)
    parser.add_argument("--fit_target_ratio", type=float, default=0.64)
    parser.add_argument("--calib_target_ratio", type=float, default=0.80)
    parser.add_argument("--smooth_width", type=int, default=7)
    parser.add_argument("--peak_floor_quantile", type=float, default=45.0)
    parser.add_argument("--salience_quantile", type=float, default=65.0)
    parser.add_argument("--carrier_quantile", type=float, default=30.0)
    parser.add_argument("--min_option_frames", type=int, default=8)
    parser.add_argument("--max_option_frames", type=int, default=75)
    parser.add_argument("--peak_min_gap", type=int, default=10)
    parser.add_argument("--stroke_half_width", type=int, default=2)
    parser.add_argument("--translation_metric_scale", type=float, default=45.0)
    return parser.parse_args()


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=json_default) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def project_so3(matrix: np.ndarray) -> np.ndarray:
    u, _s, vt = np.linalg.svd(np.asarray(matrix, dtype=np.float64))
    rotation = u @ vt
    if np.linalg.det(rotation) < 0.0:
        u[:, -1] *= -1.0
        rotation = u @ vt
    return rotation


def skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = [float(value) for value in np.asarray(vector, dtype=np.float64)]
    return np.asarray(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=np.float64,
    )


def so3_exp(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    theta = float(np.linalg.norm(vector))
    matrix = skew(vector)
    if theta < 1.0e-8:
        return np.eye(3, dtype=np.float64) + matrix + 0.5 * (matrix @ matrix)
    a = math.sin(theta) / theta
    b = (1.0 - math.cos(theta)) / (theta * theta)
    return np.eye(3, dtype=np.float64) + a * matrix + b * (matrix @ matrix)


def so3_log(rotation: np.ndarray) -> np.ndarray:
    rotation = project_so3(rotation)
    cosine = float(np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(cosine)
    vee = np.asarray(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ],
        dtype=np.float64,
    )
    if theta < 1.0e-8:
        return 0.5 * vee
    if math.pi - theta < 1.0e-5:
        axis = np.sqrt(np.maximum(np.diag(rotation) + 1.0, 0.0) * 0.5)
        if float(np.linalg.norm(axis)) < 1.0e-8:
            axis = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
        axis /= max(float(np.linalg.norm(axis)), 1.0e-8)
        nonzero = np.abs(vee) > 1.0e-8
        if np.any(nonzero):
            axis[nonzero] *= np.sign(vee[nonzero])
            axis /= max(float(np.linalg.norm(axis)), 1.0e-8)
        return theta * axis
    return (theta / (2.0 * math.sin(theta))) * vee


def geodesic_deg(rotation_a: np.ndarray, rotation_b: np.ndarray) -> float:
    relative = np.asarray(rotation_a, dtype=np.float64).T @ np.asarray(rotation_b, dtype=np.float64)
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.rad2deg(math.acos(cosine)))


def frames_to_matrices(frames: Sequence[Mapping[str, Any]], count: int) -> np.ndarray:
    if len(frames) < int(count):
        raise ValueError(f"Transform source has {len(frames)} frames, expected at least {count}")
    matrices: List[np.ndarray] = []
    for index, frame in enumerate(frames[: int(count)]):
        if int(frame.get("img_id", -1)) != index or int(frame.get("aud_id", -1)) != index:
            raise ValueError(f"Non-contiguous img_id/aud_id at frame {index}")
        matrix = np.asarray(frame["transform_matrix"], dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid transform matrix at frame {index}: {matrix.shape}")
        matrices.append(matrix)
    return np.stack(matrices, axis=0)


def compute_mean_pose(matrices: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    rotations = np.stack([project_so3(matrix[:3, :3]) for matrix in matrices], axis=0)
    raw_rotation = rotations.mean(axis=0)
    rotation = project_so3(raw_rotation)
    tangent_residual = float("inf")
    iterations = 0
    for iterations in range(1, 65):
        tangent = np.mean(
            np.stack([so3_log(rotation.T @ target) for target in rotations], axis=0),
            axis=0,
        )
        tangent_residual = float(np.linalg.norm(tangent))
        if tangent_residual < 1.0e-12:
            break
        rotation = project_so3(rotation @ so3_exp(tangent))
    translation = np.asarray(matrices[:, :3, 3], dtype=np.float64).mean(axis=0)
    return rotation, translation, {
        "rotation_projection_delta_fro": float(np.linalg.norm(rotation - raw_rotation, ord="fro")),
        "rotation_orthogonality_error": float(np.linalg.norm(rotation.T @ rotation - np.eye(3), ord="fro")),
        "rotation_determinant_error": float(abs(np.linalg.det(rotation) - 1.0)),
        "karcher_iterations": int(iterations),
        "karcher_tangent_residual": tangent_residual,
    }


def moving_average(values: np.ndarray, width: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    window = max(1, int(width))
    if window % 2 == 0:
        window += 1
    if window == 1 or array.size <= 1:
        return array.copy()
    pad = window // 2
    padded = np.pad(array, (pad, pad), mode="edge")
    return np.convolve(padded, np.ones(window, dtype=np.float64) / window, mode="valid")


def build_sentence_groups(
    semantic_payload: Mapping[str, Any],
    strict_train_frames: int,
) -> Tuple[List[Dict[str, Any]], List[Mapping[str, Any]]]:
    hard_clip_boundaries = sorted(
        {
            int(value)
            for value in semantic_payload.get("hard_clip_boundaries", [])
            if 0 < int(value) < int(strict_train_frames)
        }
    )
    segments = [
        segment
        for segment in semantic_payload.get("segments", [])
        if str(segment.get("strict_split")) == "strict_train"
    ]
    segments.sort(key=lambda row: (int(row["start_frame"]), int(row["end_frame_exclusive"])))
    if not segments:
        raise ValueError("No strict_train semantic segments found")

    previous_end = -1
    for segment in segments:
        start = int(segment["start_frame"])
        end = int(segment["end_frame_exclusive"])
        # WhisperX frame rounding creates a few one-frame overlaps inside the
        # same sentence. Larger overlaps indicate a broken alignment artifact.
        if start < previous_end - 1 or not (0 <= start < end <= strict_train_frames):
            raise ValueError(f"Invalid or overlapping semantic segment: {segment}")
        previous_end = max(previous_end, end)

    grouped_segments: List[List[Mapping[str, Any]]] = []
    current: List[Mapping[str, Any]] = []
    for segment in segments:
        if current and any(
            int(current[-1]["end_frame_exclusive"]) <= boundary <= int(segment["start_frame"])
            for boundary in hard_clip_boundaries
        ):
            grouped_segments.append(current)
            current = []
        current.append(segment)
        if TERMINAL_PUNCTUATION.search(str(segment.get("text", "")).strip()):
            grouped_segments.append(current)
            current = []
    if current:
        grouped_segments.append(current)

    # A Whisper segment can overlap its successor by one frame because the
    # source timestamps and 25-fps half-open intervals are rounded in opposite
    # directions.  The validation above explicitly permits that one-frame
    # overlap.  If it falls across terminal punctuation, two disjoint sentence
    # groups cannot both cover their source transcript frames.  Coalesce only
    # those adjacent groups into the same sentence/pollution unit; no source
    # frame is clipped and overlaps larger than one frame remain rejected.
    merged_for_cross_group_rounding_overlap: List[List[Mapping[str, Any]]] = []
    for group in grouped_segments:
        if (
            merged_for_cross_group_rounding_overlap
            and int(group[0]["start_frame"])
            < int(merged_for_cross_group_rounding_overlap[-1][-1]["end_frame_exclusive"])
        ):
            overlap = (
                int(merged_for_cross_group_rounding_overlap[-1][-1]["end_frame_exclusive"])
                - int(group[0]["start_frame"])
            )
            if overlap != 1:
                raise ValueError(f"Cross-group transcript overlap is {overlap}, expected 1")
            merged_for_cross_group_rounding_overlap[-1].extend(group)
        else:
            merged_for_cross_group_rounding_overlap.append(list(group))
    grouped_segments = merged_for_cross_group_rounding_overlap

    starts = [0]
    for group_index in range(1, len(grouped_segments)):
        previous_segment_end = int(grouped_segments[group_index - 1][-1]["end_frame_exclusive"])
        current_segment_start = int(grouped_segments[group_index][0]["start_frame"])
        separating_boundaries = [
            boundary
            for boundary in hard_clip_boundaries
            if previous_segment_end <= boundary <= current_segment_start
        ]
        starts.append(
            separating_boundaries[0]
            if separating_boundaries
            else (previous_segment_end + current_segment_start) // 2
        )
    ends = starts[1:] + [int(strict_train_frames)]

    rows: List[Dict[str, Any]] = []
    for group_id, (members, start, end) in enumerate(zip(grouped_segments, starts, ends)):
        if not (0 <= start < end <= strict_train_frames):
            raise ValueError(f"Invalid sentence group interval {group_id}: [{start}, {end})")
        source_start = int(members[0]["start_frame"])
        source_end = int(members[-1]["end_frame_exclusive"])
        if start > source_start or end < source_end:
            raise ValueError(f"Sentence group {group_id} clips source transcript frames")
        internal_overlap_frames = sum(
            max(
                0,
                int(members[index - 1]["end_frame_exclusive"])
                - int(members[index]["start_frame"]),
            )
            for index in range(1, len(members))
        )
        terminal_complete = bool(
            TERMINAL_PUNCTUATION.search(str(members[-1].get("text", "")).strip())
        )
        rows.append(
            {
                "sentence_group_id": int(group_id),
                "start": int(start),
                "end_exclusive": int(end),
                "end_inclusive": int(end - 1),
                "duration": int(end - start),
                "source_scene_id_start": int(members[0]["scene_id"]),
                "source_scene_id_end": int(members[-1]["scene_id"]),
                "source_segment_count": int(len(members)),
                "source_text_start": source_start,
                "source_text_end_exclusive": source_end,
                "text": " ".join(str(member.get("text", "")).strip() for member in members).strip(),
                "terminal_punctuation_complete": terminal_complete,
                "right_censored_by_strict_train": bool(group_id == len(grouped_segments) - 1 and not terminal_complete),
                "asr_internal_overlap_frames": int(internal_overlap_frames),
                "offline_asr_grouping_only": True,
            }
        )
    if any(
        int(row["start"]) < boundary < int(row["end_exclusive"])
        for row in rows
        for boundary in hard_clip_boundaries
    ):
        raise AssertionError("R27 hard clip boundary crossed by a sentence group")
    return rows, segments


def assign_sentence_group_splits(
    groups: List[Dict[str, Any]],
    strict_train_frames: int,
    fit_target_ratio: float,
    calib_target_ratio: float,
) -> Dict[str, Any]:
    boundaries = [int(row["end_exclusive"]) for row in groups[:-1]]
    if len(boundaries) < 2:
        raise ValueError("Need at least three sentence groups for fit/calib/test")
    fit_target = float(strict_train_frames) * float(fit_target_ratio)
    calib_target = float(strict_train_frames) * float(calib_target_ratio)
    fit_end = min(boundaries, key=lambda value: abs(float(value) - fit_target))
    calib_candidates = [value for value in boundaries if value > fit_end]
    if not calib_candidates:
        raise ValueError("No sentence boundary available after fit boundary")
    calib_end = min(calib_candidates, key=lambda value: abs(float(value) - calib_target))

    for row in groups:
        start = int(row["start"])
        end = int(row["end_exclusive"])
        if end <= fit_end:
            split = "fit"
        elif start >= fit_end and end <= calib_end:
            split = "calib"
        elif start >= calib_end:
            split = "test"
        else:
            raise AssertionError(f"Sentence group crosses a split boundary: {row}")
        row["split"] = split
        row["split_code"] = SPLIT_TO_CODE[split]

    return {
        "strict_train_frames": int(strict_train_frames),
        "fit_target_ratio": float(fit_target_ratio),
        "calib_target_ratio": float(calib_target_ratio),
        "fit_target_frame": float(fit_target),
        "calib_target_frame": float(calib_target),
        "fit_end_exclusive": int(fit_end),
        "calib_end_exclusive": int(calib_end),
        "test_end_exclusive": int(strict_train_frames),
        "fit_frame_count": int(fit_end),
        "calib_frame_count": int(calib_end - fit_end),
        "test_frame_count": int(strict_train_frames - calib_end),
        "split_policy": "nearest_complete_sentence_group_boundary",
        "offline_asr_used_only_for_grouping": True,
    }


def make_frame_assignments(
    groups: Sequence[Mapping[str, Any]],
    strict_train_frames: int,
) -> Tuple[np.ndarray, np.ndarray]:
    group_ids = np.full(strict_train_frames, -1, dtype=np.int64)
    split_codes = np.full(strict_train_frames, -1, dtype=np.int64)
    coverage = np.zeros(strict_train_frames, dtype=np.int64)
    for row in groups:
        start = int(row["start"])
        end = int(row["end_exclusive"])
        group_ids[start:end] = int(row["sentence_group_id"])
        split_codes[start:end] = int(row["split_code"])
        coverage[start:end] += 1
    if not np.all(coverage == 1):
        raise AssertionError("Sentence groups do not partition strict-train frames exactly once")
    return group_ids, split_codes


def compute_pose_states(
    matrices: np.ndarray,
    mean_rotation: np.ndarray,
    mean_translation: np.ndarray,
    split_codes: np.ndarray,
    translation_metric_scale: float,
    clip_ids: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    frame_count = matrices.shape[0]
    rotations = np.stack([project_so3(matrix[:3, :3]) for matrix in matrices], axis=0)
    translations = np.asarray(matrices[:, :3, 3], dtype=np.float64)
    pose_rotvec = np.stack([so3_log(mean_rotation.T @ rotation) for rotation in rotations], axis=0)
    pose_translation_world = translations - mean_translation[None, :]
    pose_translation_body = (mean_rotation.T @ pose_translation_world.T).T
    omega = np.zeros((frame_count, 3), dtype=np.float64)
    delta_translation_world = np.zeros((frame_count, 3), dtype=np.float64)
    delta_translation_body = np.zeros((frame_count, 3), dtype=np.float64)
    discontinuity = split_codes[1:] != split_codes[:-1]
    if clip_ids is not None:
        clip_ids = np.asarray(clip_ids)
        if clip_ids.shape != (frame_count,):
            raise ValueError("clip_ids must have one entry per pose frame")
        discontinuity = discontinuity | (clip_ids[1:] != clip_ids[:-1])
    for frame in range(1, frame_count):
        if discontinuity[frame - 1]:
            continue
        omega[frame] = so3_log(rotations[frame - 1].T @ rotations[frame])
        delta_translation_world[frame] = translations[frame] - translations[frame - 1]
        delta_translation_body[frame] = rotations[frame - 1].T @ delta_translation_world[frame]
    velocity_metric = np.concatenate(
        [np.rad2deg(omega), float(translation_metric_scale) * delta_translation_body],
        axis=1,
    )
    speed = np.linalg.norm(velocity_metric, axis=1)
    acceleration = np.zeros_like(velocity_metric)
    acceleration[1:] = velocity_metric[1:] - velocity_metric[:-1]
    acceleration[1:][discontinuity] = 0.0
    return {
        "rotations": rotations,
        "translations": translations,
        "pose_rotvec": pose_rotvec,
        "pose_translation_world": pose_translation_world,
        "pose_translation_body": pose_translation_body,
        "omega": omega,
        "delta_translation_world": delta_translation_world,
        "delta_translation_body": delta_translation_body,
        "velocity_metric": velocity_metric,
        "speed": speed,
        "acceleration": acceleration,
    }


def smooth_by_sentence_groups(
    values: np.ndarray,
    groups: Sequence[Mapping[str, Any]],
    width: int,
) -> np.ndarray:
    output = np.zeros_like(np.asarray(values, dtype=np.float64))
    for group in groups:
        start = int(group["start"])
        end = int(group["end_exclusive"])
        output[start:end] = moving_average(values[start:end], width)
    return output


def local_maxima(values: np.ndarray, start: int, end_exclusive: int, floor: float) -> List[int]:
    output: List[int] = []
    lower = max(start + 1, 1)
    upper = min(end_exclusive - 1, values.shape[0] - 1)
    for frame in range(lower, upper):
        if values[frame] >= floor and values[frame] >= values[frame - 1] and values[frame] >= values[frame + 1]:
            output.append(frame)
    return output


def select_spaced_peaks(candidates: Sequence[int], values: np.ndarray, min_gap: int) -> List[int]:
    selected: List[int] = []
    for candidate in sorted(candidates, key=lambda frame: float(values[frame]), reverse=True):
        if all(abs(int(candidate) - old) >= int(min_gap) for old in selected):
            selected.append(int(candidate))
    return sorted(selected)


def add_long_interval_split(
    boundaries: List[int],
    values: np.ndarray,
    min_frames: int,
    max_frames: int,
) -> bool:
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        if right - left <= max_frames:
            continue
        midpoint = (left + right) // 2
        search_radius = max(min_frames, (right - left) // 5)
        low = max(left + min_frames, midpoint - search_radius)
        high = min(right - min_frames, midpoint + search_radius)
        if high < low:
            split = left + (right - left) // 2
        else:
            split = low + int(np.argmin(values[low : high + 1]))
        boundaries.append(int(split))
        boundaries.sort()
        return True
    return False


def remove_short_interval_boundary(
    boundaries: List[int],
    values: np.ndarray,
    min_frames: int,
) -> bool:
    lengths = np.diff(np.asarray(boundaries, dtype=np.int64))
    short_indices = np.flatnonzero(lengths < int(min_frames))
    if short_indices.size == 0:
        return False
    index = int(short_indices[0])
    if len(boundaries) <= 2:
        return False
    if index == 0:
        del boundaries[1]
    elif index == len(lengths) - 1:
        del boundaries[-2]
    else:
        left_boundary = boundaries[index]
        right_boundary = boundaries[index + 1]
        if float(values[left_boundary]) >= float(values[right_boundary]):
            del boundaries[index]
        else:
            del boundaries[index + 1]
    return True


def segment_sentence_group(
    start: int,
    end_exclusive: int,
    smooth_speed: np.ndarray,
    peak_floor: float,
    min_frames: int,
    max_frames: int,
    peak_min_gap: int,
) -> List[Tuple[int, int]]:
    candidates = local_maxima(smooth_speed, start, end_exclusive, peak_floor)
    peaks = select_spaced_peaks(candidates, smooth_speed, peak_min_gap)
    boundaries = [int(start), int(end_exclusive)]
    for left_peak, right_peak in zip(peaks[:-1], peaks[1:]):
        low = left_peak + 1
        high = right_peak
        if high <= low:
            continue
        valley = low + int(np.argmin(smooth_speed[low:high]))
        if start + min_frames <= valley <= end_exclusive - min_frames:
            boundaries.append(int(valley))
    boundaries = sorted(set(boundaries))

    for _iteration in range(1000):
        if add_long_interval_split(boundaries, smooth_speed, min_frames, max_frames):
            continue
        if remove_short_interval_boundary(boundaries, smooth_speed, min_frames):
            continue
        break
    else:
        raise RuntimeError("Option-boundary normalization did not converge")

    options = [(int(left), int(right)) for left, right in zip(boundaries[:-1], boundaries[1:])]
    if options[0][0] != start or options[-1][1] != end_exclusive:
        raise AssertionError("Sentence-group options do not preserve group endpoints")
    if any(left >= right for left, right in options):
        raise AssertionError("Generated an empty option")
    return options


def option_raw_metrics(
    option_id: int,
    group: Mapping[str, Any],
    start: int,
    end_exclusive: int,
    pose: Mapping[str, np.ndarray],
    mean_rotation: np.ndarray,
    mean_translation: np.ndarray,
    translation_metric_scale: float,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    rotations = pose["rotations"][start:end_exclusive]
    translations = pose["translations"][start:end_exclusive]
    base_rotation = rotations[0]
    base_translation = translations[0]
    local_rotvec = np.stack([so3_log(base_rotation.T @ rotation) for rotation in rotations], axis=0)
    local_translation_world = translations - base_translation[None, :]
    local_translation_body = (base_rotation.T @ local_translation_world.T).T
    local_curve = np.concatenate([local_rotvec, local_translation_body], axis=1)
    local_curve_world_translation = np.concatenate([local_rotvec, local_translation_world], axis=1)
    local_twist = np.zeros_like(local_curve)
    for index in range(1, local_curve.shape[0]):
        local_twist[index, :3] = so3_log(rotations[index - 1].T @ rotations[index])
        local_twist[index, 3:] = rotations[index - 1].T @ (
            translations[index] - translations[index - 1]
        )
    global_twist = np.concatenate(
        [pose["omega"][start:end_exclusive], pose["delta_translation_body"][start:end_exclusive]],
        axis=1,
    )
    metric_curve = np.concatenate(
        [np.rad2deg(local_rotvec), float(translation_metric_scale) * local_translation_body],
        axis=1,
    )
    metric_twist = np.concatenate(
        [np.rad2deg(local_twist[:, :3]), float(translation_metric_scale) * local_twist[:, 3:]],
        axis=1,
    )
    local_speed = np.linalg.norm(metric_twist, axis=1)
    displacement = np.linalg.norm(metric_curve, axis=1)
    apex_local = int(np.argmax(displacement))
    stroke_local = int(np.argmax(local_speed))
    rotation_range = np.ptp(metric_curve[:, :3], axis=0)
    translation_range = np.ptp(metric_curve[:, 3:], axis=0)
    rotation_range_norm = float(np.linalg.norm(rotation_range))
    translation_range_norm = float(np.linalg.norm(translation_range))
    amplitude_score = float(np.max(displacement))
    endpoint_displacement = float(displacement[-1])
    speed_rms = float(np.sqrt(np.mean(local_speed * local_speed)))
    start_pose_metric = np.concatenate(
        [
            np.rad2deg(so3_log(mean_rotation.T @ base_rotation)),
            float(translation_metric_scale) * (mean_rotation.T @ (base_translation - mean_translation)),
        ]
    )
    end_pose_metric = np.concatenate(
        [
            np.rad2deg(so3_log(mean_rotation.T @ rotations[-1])),
            float(translation_metric_scale) * (mean_rotation.T @ (translations[-1] - mean_translation)),
        ]
    )
    row: Dict[str, Any] = {
        "option_id": int(option_id),
        "sentence_group_id": int(group["sentence_group_id"]),
        "split": str(group["split"]),
        "split_code": int(group["split_code"]),
        "start": int(start),
        "end_exclusive": int(end_exclusive),
        "end_inclusive": int(end_exclusive - 1),
        "duration": int(end_exclusive - start),
        "stroke_frame": int(start + stroke_local),
        "stroke_local": int(stroke_local),
        "apex_frame": int(start + apex_local),
        "apex_local": int(apex_local),
        "amplitude_score": amplitude_score,
        "endpoint_displacement": endpoint_displacement,
        "endpoint_to_peak_ratio": float(endpoint_displacement / max(amplitude_score, 1.0e-8)),
        "speed_peak": float(np.max(local_speed)),
        "speed_mean": float(np.mean(local_speed)),
        "speed_rms": speed_rms,
        "motion_energy": float(np.sum(local_speed * local_speed)),
        "rotation_range_norm_deg": rotation_range_norm,
        "translation_range_norm_scaled": translation_range_norm,
        "pitch_range_deg": float(rotation_range[0]),
        "yaw_range_deg": float(rotation_range[1]),
        "roll_range_deg": float(rotation_range[2]),
        "tx_range_scaled": float(translation_range[0]),
        "ty_range_scaled": float(translation_range[1]),
        "tz_range_scaled": float(translation_range[2]),
        "start_fit_pose_norm": float(np.linalg.norm(start_pose_metric)),
        "end_fit_pose_norm": float(np.linalg.norm(end_pose_metric)),
        "curve_starts_at_zero_by_relative_definition": bool(float(np.linalg.norm(local_curve[0])) < 1.0e-12),
        "endpoint_zero_applied": False,
    }
    arrays = {
        "curve": local_curve,
        "curve_world_translation": local_curve_world_translation,
        "local_twist": local_twist,
        "global_twist": global_twist,
        "initial_pose_rel_fit": np.concatenate(
            [
                so3_log(mean_rotation.T @ base_rotation),
                mean_rotation.T @ (base_translation - mean_translation),
            ]
        ),
        "final_pose_rel_fit": np.concatenate(
            [
                so3_log(mean_rotation.T @ rotations[-1]),
                mean_rotation.T @ (translations[-1] - mean_translation),
            ]
        ),
    }
    return row, arrays


def signed_peak_direction(curve: np.ndarray, axis: int) -> str:
    values = np.rad2deg(curve[:, axis])
    index = int(np.argmax(np.abs(values)))
    sign = "pos" if values[index] > 0.0 else "neg" if values[index] < 0.0 else "zero"
    return f"camera_axis_{axis}_{sign}"


def quantile_pair(values: Sequence[float]) -> Tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("Cannot fit quantiles from an empty sequence")
    return float(np.percentile(array, 33.0)), float(np.percentile(array, 66.0))


def fit_and_assign_option_labels(
    rows: List[Dict[str, Any]],
    arrays: Sequence[Mapping[str, np.ndarray]],
    carrier_quantile: float,
    salience_quantile: float,
) -> Dict[str, Any]:
    fit_rows = [row for row in rows if row["split"] == "fit"]
    if not fit_rows:
        raise ValueError("No fit options available")
    fit_amplitudes = np.asarray([float(row["amplitude_score"]) for row in fit_rows], dtype=np.float64)
    fit_speed_peaks = np.asarray([float(row["speed_peak"]) for row in fit_rows], dtype=np.float64)
    carrier_threshold = float(np.percentile(fit_amplitudes, carrier_quantile))
    salience_amplitude = float(np.percentile(fit_amplitudes, salience_quantile))
    salience_speed = float(np.percentile(fit_speed_peaks, salience_quantile))

    for row, option_arrays in zip(rows, arrays):
        rotation_ranges = np.asarray(
            [row["pitch_range_deg"], row["yaw_range_deg"], row["roll_range_deg"]],
            dtype=np.float64,
        )
        rotation_norm = float(row["rotation_range_norm_deg"])
        translation_norm = float(row["translation_range_norm_scaled"])
        dominant_axis = int(np.argmax(rotation_ranges))
        sorted_ranges = np.sort(rotation_ranges)
        dominance = float(sorted_ranges[-1] / max(sorted_ranges[-2], 1.0e-8))
        if float(row["amplitude_score"]) <= carrier_threshold:
            family = "carrier_micro_sway"
        elif translation_norm > 1.8 * max(rotation_norm, 1.0e-8):
            family = "coupled_translation_shift"
        elif dominance >= 1.25:
            family = ("pitch_nod", "yaw_turn", "roll_tilt")[dominant_axis]
        else:
            family = "coupled_rotation"

        curve = np.asarray(option_arrays["curve"], dtype=np.float64)
        if family == "carrier_micro_sway":
            direction = "continuous_micro_motion"
        elif family == "coupled_translation_shift":
            translation_curve = curve[:, 3:]
            trans_axis = int(np.argmax(np.ptp(translation_curve, axis=0)))
            values = translation_curve[:, trans_axis]
            peak = float(values[int(np.argmax(np.abs(values)))])
            direction = f"camera_translation_axis_{trans_axis}_{'pos' if peak > 0 else 'neg' if peak < 0 else 'zero'}"
        else:
            direction = signed_peak_direction(curve, dominant_axis)

        endpoint_ratio = float(row["endpoint_to_peak_ratio"])
        start_norm = float(row["start_fit_pose_norm"])
        end_norm = float(row["end_fit_pose_norm"])
        if family == "carrier_micro_sway":
            intent = "continuous_carrier"
        elif endpoint_ratio <= 0.35:
            intent = "oscillate_return"
        elif end_norm <= 0.80 * max(start_norm, 1.0e-6):
            intent = "return_to_fit_mean"
        elif end_norm >= 1.20 * max(start_norm, 1.0e-6):
            intent = "depart_from_fit_mean"
        else:
            intent = "pose_shift"

        row["family"] = family
        row["direction"] = direction
        row["intent"] = intent
        row["salient"] = bool(
            float(row["amplitude_score"]) >= salience_amplitude
            or float(row["speed_peak"]) >= salience_speed
        )
        row["salience_score"] = float(
            0.5 * float(row["amplitude_score"]) / max(salience_amplitude, 1.0e-8)
            + 0.5 * float(row["speed_peak"]) / max(salience_speed, 1.0e-8)
        )

    global_amplitude_q33, global_amplitude_q66 = quantile_pair(
        [float(row["amplitude_score"]) for row in fit_rows]
    )
    duration_q33, duration_q66 = quantile_pair([float(row["duration"]) for row in fit_rows])
    family_thresholds: Dict[str, Dict[str, Any]] = {}
    for family in sorted({str(row["family"]) for row in rows}):
        values = [
            float(row["amplitude_score"])
            for row in fit_rows
            if str(row["family"]) == family
        ]
        if len(values) >= 3:
            q33, q66 = quantile_pair(values)
            source = "fit_family"
        else:
            q33, q66 = global_amplitude_q33, global_amplitude_q66
            source = "fit_global_fallback"
        family_thresholds[family] = {
            "q33": float(q33),
            "q66": float(q66),
            "fit_option_count": int(len(values)),
            "source": source,
        }

    for row in rows:
        family_threshold = family_thresholds[str(row["family"])]
        amplitude = float(row["amplitude_score"])
        if amplitude <= float(family_threshold["q33"]):
            amplitude_bin = "small"
        elif amplitude <= float(family_threshold["q66"]):
            amplitude_bin = "medium"
        else:
            amplitude_bin = "large"
        duration = float(row["duration"])
        if duration <= duration_q33:
            duration_bin = "short"
        elif duration <= duration_q66:
            duration_bin = "medium"
        else:
            duration_bin = "long"
        row["amplitude_bin"] = amplitude_bin
        row["duration_bin"] = duration_bin
        row["token_key"] = "|".join(
            [str(row["family"]), str(row["direction"]), str(row["intent"]), amplitude_bin, duration_bin]
        )

    return {
        "threshold_source_split": "fit",
        "carrier_amplitude_quantile": float(carrier_quantile),
        "carrier_amplitude_threshold": carrier_threshold,
        "salience_quantile": float(salience_quantile),
        "salience_amplitude_threshold": salience_amplitude,
        "salience_speed_peak_threshold": salience_speed,
        "global_amplitude_q33": global_amplitude_q33,
        "global_amplitude_q66": global_amplitude_q66,
        "duration_q33": duration_q33,
        "duration_q66": duration_q66,
        "family_amplitude_thresholds": family_thresholds,
        "fit_option_count": int(len(fit_rows)),
    }


def build_phase_rows(
    options: Sequence[Mapping[str, Any]],
    stroke_half_width: int,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    frame_count = max(int(option["end_exclusive"]) for option in options)
    phase_codes = np.full(frame_count, -1, dtype=np.int64)
    phase_names = ("preparation", "stroke", "recovery")
    rows: List[Dict[str, Any]] = []
    for option in options:
        start = int(option["start"])
        end = int(option["end_exclusive"])
        stroke = int(option["stroke_frame"])
        stroke_start = max(start, stroke - int(stroke_half_width))
        stroke_end = min(end, stroke + int(stroke_half_width) + 1)
        intervals = (
            ("preparation", start, stroke_start),
            ("stroke", stroke_start, stroke_end),
            ("recovery", stroke_end, end),
        )
        option_coverage = np.zeros(end - start, dtype=np.int64)
        for order, (name, phase_start, phase_end) in enumerate(intervals):
            if phase_end <= phase_start:
                continue
            code = phase_names.index(name)
            phase_codes[phase_start:phase_end] = code
            option_coverage[phase_start - start : phase_end - start] += 1
            rows.append(
                {
                    "option_id": int(option["option_id"]),
                    "sentence_group_id": int(option["sentence_group_id"]),
                    "split": str(option["split"]),
                    "phase_order": int(order),
                    "phase": name,
                    "start": int(phase_start),
                    "end_exclusive": int(phase_end),
                    "end_inclusive": int(phase_end - 1),
                    "duration": int(phase_end - phase_start),
                    "stroke_marker_frame": int(option["stroke_frame"]),
                    "apex_marker_frame": int(option["apex_frame"]),
                }
            )
        if not np.all(option_coverage == 1):
            raise AssertionError(f"Option {option['option_id']} phases do not partition frames exactly once")
    if np.any(phase_codes < 0):
        raise AssertionError("At least one strict-train frame has no phase assignment")
    return rows, phase_codes


def pack_option_arrays(
    options: Sequence[Mapping[str, Any]],
    arrays: Sequence[Mapping[str, np.ndarray]],
) -> Dict[str, np.ndarray]:
    option_count = len(options)
    max_length = max(int(option["duration"]) for option in options)
    curves = np.zeros((option_count, max_length, 6), dtype=np.float32)
    curves_world_translation = np.zeros_like(curves)
    local_twists = np.zeros_like(curves)
    global_twists = np.zeros_like(curves)
    mask = np.zeros((option_count, max_length), dtype=bool)
    initial_pose = np.zeros((option_count, 6), dtype=np.float32)
    final_pose = np.zeros((option_count, 6), dtype=np.float32)
    for index, (option, option_arrays) in enumerate(zip(options, arrays)):
        length = int(option["duration"])
        curves[index, :length] = option_arrays["curve"]
        curves_world_translation[index, :length] = option_arrays["curve_world_translation"]
        local_twists[index, :length] = option_arrays["local_twist"]
        global_twists[index, :length] = option_arrays["global_twist"]
        mask[index, :length] = True
        initial_pose[index] = option_arrays["initial_pose_rel_fit"]
        final_pose[index] = option_arrays["final_pose_rel_fit"]
    return {
        "option_ids": np.arange(option_count, dtype=np.int64),
        "starts": np.asarray([int(option["start"]) for option in options], dtype=np.int64),
        "ends_exclusive": np.asarray([int(option["end_exclusive"]) for option in options], dtype=np.int64),
        "lengths": np.asarray([int(option["duration"]) for option in options], dtype=np.int64),
        "split_codes": np.asarray([int(option["split_code"]) for option in options], dtype=np.int64),
        "sentence_group_ids": np.asarray(
            [int(option["sentence_group_id"]) for option in options], dtype=np.int64
        ),
        "pose_curves_start_relative_body_translation": curves,
        "pose_curves_start_relative_world_translation_diagnostic": curves_world_translation,
        "local_body_twists_first_frame_zero": local_twists,
        "global_chronological_body_twists": global_twists,
        "valid_mask": mask,
        "initial_pose_relative_to_fit_mean": initial_pose,
        "final_pose_relative_to_fit_mean": final_pose,
    }


def summarize_counts(rows: Sequence[Mapping[str, Any]], key: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for row in rows:
        value = str(row[key])
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def main() -> None:
    args = parse_args()
    source_scene = args.source_scene.expanduser().resolve()
    semantic_path = args.semantic_segments.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    transform_path = source_scene / "transforms_train.json"
    for path in (transform_path, semantic_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    output_dir.mkdir(parents=True, exist_ok=True)

    transform_payload = load_json(transform_path)
    semantic_payload = load_json(semantic_path)
    matrices = frames_to_matrices(transform_payload["frames"], args.strict_train_frames)
    sentence_groups, semantic_segments = build_sentence_groups(
        semantic_payload,
        args.strict_train_frames,
    )
    split_boundaries = assign_sentence_group_splits(
        sentence_groups,
        args.strict_train_frames,
        args.fit_target_ratio,
        args.calib_target_ratio,
    )
    group_ids, split_codes = make_frame_assignments(sentence_groups, args.strict_train_frames)
    fit_end = int(split_boundaries["fit_end_exclusive"])
    mean_rotation, mean_translation, mean_metadata = compute_mean_pose(matrices[:fit_end])
    pose = compute_pose_states(
        matrices,
        mean_rotation,
        mean_translation,
        split_codes,
        args.translation_metric_scale,
        np.asarray(
            [str(frame.get("clip_id", "single_clip")) for frame in transform_payload["frames"][: args.strict_train_frames]],
            dtype=object,
        ),
    )
    smooth_speed = smooth_by_sentence_groups(pose["speed"], sentence_groups, args.smooth_width)
    fit_speed = smooth_speed[:fit_end]
    peak_floor = float(np.percentile(fit_speed, args.peak_floor_quantile))

    options: List[Dict[str, Any]] = []
    option_arrays: List[Dict[str, np.ndarray]] = []
    option_coverage = np.zeros(args.strict_train_frames, dtype=np.int64)
    for group in sentence_groups:
        intervals = segment_sentence_group(
            int(group["start"]),
            int(group["end_exclusive"]),
            smooth_speed,
            peak_floor,
            args.min_option_frames,
            args.max_option_frames,
            args.peak_min_gap,
        )
        for start, end in intervals:
            row, arrays = option_raw_metrics(
                len(options),
                group,
                start,
                end,
                pose,
                mean_rotation,
                mean_translation,
                args.translation_metric_scale,
            )
            options.append(row)
            option_arrays.append(arrays)
            option_coverage[start:end] += 1
    if not np.all(option_coverage == 1):
        raise AssertionError("Real-motion options do not cover strict-train frames exactly once")

    label_thresholds = fit_and_assign_option_labels(
        options,
        option_arrays,
        args.carrier_quantile,
        args.salience_quantile,
    )
    phase_rows, phase_codes = build_phase_rows(options, args.stroke_half_width)
    packed_arrays = pack_option_arrays(options, option_arrays)

    option_ids_per_frame = np.full(args.strict_train_frames, -1, dtype=np.int64)
    stroke_markers = np.zeros(args.strict_train_frames, dtype=bool)
    apex_markers = np.zeros(args.strict_train_frames, dtype=bool)
    for option in options:
        start = int(option["start"])
        end = int(option["end_exclusive"])
        option_ids_per_frame[start:end] = int(option["option_id"])
        stroke_markers[int(option["stroke_frame"])] = True
        apex_markers[int(option["apex_frame"])] = True
    if np.any(option_ids_per_frame < 0):
        raise AssertionError("Frame-to-option assignment is incomplete")

    phase_name_by_code = {0: "preparation", 1: "stroke", 2: "recovery"}
    frame_rows: List[Dict[str, Any]] = []
    acceleration_norm = np.linalg.norm(pose["acceleration"], axis=1)
    for frame in range(args.strict_train_frames):
        frame_rows.append(
            {
                "frame": int(frame),
                "split": ("fit", "calib", "test")[int(split_codes[frame])],
                "split_code": int(split_codes[frame]),
                "sentence_group_id": int(group_ids[frame]),
                "option_id": int(option_ids_per_frame[frame]),
                "phase": phase_name_by_code[int(phase_codes[frame])],
                "is_stroke_marker": bool(stroke_markers[frame]),
                "is_apex_marker": bool(apex_markers[frame]),
                "pose_rotvec_x": float(pose["pose_rotvec"][frame, 0]),
                "pose_rotvec_y": float(pose["pose_rotvec"][frame, 1]),
                "pose_rotvec_z": float(pose["pose_rotvec"][frame, 2]),
                "pose_trans_body_x": float(pose["pose_translation_body"][frame, 0]),
                "pose_trans_body_y": float(pose["pose_translation_body"][frame, 1]),
                "pose_trans_body_z": float(pose["pose_translation_body"][frame, 2]),
                "pose_trans_world_x": float(pose["pose_translation_world"][frame, 0]),
                "pose_trans_world_y": float(pose["pose_translation_world"][frame, 1]),
                "pose_trans_world_z": float(pose["pose_translation_world"][frame, 2]),
                "omega_x": float(pose["omega"][frame, 0]),
                "omega_y": float(pose["omega"][frame, 1]),
                "omega_z": float(pose["omega"][frame, 2]),
                "delta_trans_body_x": float(pose["delta_translation_body"][frame, 0]),
                "delta_trans_body_y": float(pose["delta_translation_body"][frame, 1]),
                "delta_trans_body_z": float(pose["delta_translation_body"][frame, 2]),
                "delta_trans_world_x": float(pose["delta_translation_world"][frame, 0]),
                "delta_trans_world_y": float(pose["delta_translation_world"][frame, 1]),
                "delta_trans_world_z": float(pose["delta_translation_world"][frame, 2]),
                "speed": float(pose["speed"][frame]),
                "smooth_speed": float(smooth_speed[frame]),
                "acceleration_norm": float(acceleration_norm[frame]),
            }
        )

    teacher_rows: List[Dict[str, Any]] = []
    for trace_index, option in enumerate(options):
        previous_option = options[trace_index - 1] if trace_index > 0 else None
        next_option = options[trace_index + 1] if trace_index + 1 < len(options) else None
        teacher_rows.append(
            {
                "trace_index": int(trace_index),
                "option_id": int(option["option_id"]),
                "previous_option_id_same_split": (
                    int(previous_option["option_id"])
                    if previous_option is not None and previous_option["split"] == option["split"]
                    else -1
                ),
                "next_option_id_same_split": (
                    int(next_option["option_id"])
                    if next_option is not None and next_option["split"] == option["split"]
                    else -1
                ),
                "split": str(option["split"]),
                "sentence_group_id": int(option["sentence_group_id"]),
                "start": int(option["start"]),
                "end_exclusive": int(option["end_exclusive"]),
                "duration": int(option["duration"]),
                "family": str(option["family"]),
                "direction": str(option["direction"]),
                "intent": str(option["intent"]),
                "amplitude_bin": str(option["amplitude_bin"]),
                "duration_bin": str(option["duration_bin"]),
                "salient": bool(option["salient"]),
                "token_key": str(option["token_key"]),
                "teacher_source": "real_chronological_strict_train_camera_motion",
                "synthetic_scripted_teacher": False,
            }
        )

    max_twist_reconstruction_error = 0.0
    max_curve_reconstruction_error = 0.0
    max_twist_translation_reconstruction_error = 0.0
    max_curve_translation_reconstruction_error = 0.0
    reset_frames = {0, fit_end, int(split_boundaries["calib_end_exclusive"])}
    for frame in range(1, args.strict_train_frames):
        if frame in reset_frames:
            continue
        reconstructed = pose["rotations"][frame - 1] @ so3_exp(pose["omega"][frame])
        max_twist_reconstruction_error = max(
            max_twist_reconstruction_error,
            geodesic_deg(reconstructed, pose["rotations"][frame]),
        )
        reconstructed_translation = (
            pose["translations"][frame - 1]
            + pose["rotations"][frame - 1] @ pose["delta_translation_body"][frame]
        )
        max_twist_translation_reconstruction_error = max(
            max_twist_translation_reconstruction_error,
            float(np.linalg.norm(reconstructed_translation - pose["translations"][frame])),
        )
    for option, arrays in zip(options, option_arrays):
        start_rotation = pose["rotations"][int(option["start"])]
        start_translation = pose["translations"][int(option["start"])]
        for local_index, rotvec in enumerate(arrays["curve"][:, :3]):
            reconstructed = start_rotation @ so3_exp(rotvec)
            target = pose["rotations"][int(option["start"]) + local_index]
            max_curve_reconstruction_error = max(
                max_curve_reconstruction_error,
                geodesic_deg(reconstructed, target),
            )
            reconstructed_translation = (
                start_translation + start_rotation @ arrays["curve"][local_index, 3:]
            )
            target_translation = pose["translations"][int(option["start"]) + local_index]
            max_curve_translation_reconstruction_error = max(
                max_curve_translation_reconstruction_error,
                float(np.linalg.norm(reconstructed_translation - target_translation)),
            )

    split_group_counts = summarize_counts(sentence_groups, "split")
    split_option_counts = summarize_counts(options, "split")
    semantic_strict_train_end = int(
        semantic_payload["stats"]["split_runs"]["strict_train"][0]["end_frame_exclusive"]
    )
    endpoint_nonzero_fraction = float(
        np.mean([float(option["endpoint_displacement"]) > 1.0e-5 for option in options])
    )
    checks = {
        "sentence_groups_partition_frames_exactly_once": True,
        "sentence_groups_do_not_cross_splits": all(
            (int(group["end_exclusive"]) <= fit_end)
            or (int(group["start"]) >= fit_end and int(group["end_exclusive"]) <= split_boundaries["calib_end_exclusive"])
            or (int(group["start"]) >= split_boundaries["calib_end_exclusive"])
            for group in sentence_groups
        ),
        "options_partition_frames_exactly_once": bool(np.all(option_coverage == 1)),
        "options_do_not_cross_sentence_groups": all(
            int(option["start"]) >= int(sentence_groups[int(option["sentence_group_id"])]["start"])
            and int(option["end_exclusive"])
            <= int(sentence_groups[int(option["sentence_group_id"])]["end_exclusive"])
            for option in options
        ),
        "options_do_not_cross_splits": all(
            np.all(split_codes[int(option["start"]) : int(option["end_exclusive"])] == int(option["split_code"]))
            for option in options
        ),
        "option_duration_bounds_respected": all(
            int(args.min_option_frames) <= int(option["duration"]) <= int(args.max_option_frames)
            for option in options
        ),
        "internal_split_boundaries_follow_complete_sentences": all(
            bool(group["terminal_punctuation_complete"])
            for group in sentence_groups
            if int(group["end_exclusive"])
            in {fit_end, int(split_boundaries["calib_end_exclusive"])}
        ),
        "phases_partition_each_option_exactly_once": bool(np.all(phase_codes >= 0)),
        "teacher_trace_is_real_chronological_options": all(
            int(row["trace_index"]) == index
            and int(row["option_id"]) == index
            and not bool(row["synthetic_scripted_teacher"])
            for index, row in enumerate(teacher_rows)
        ),
        "thresholds_fit_only_on_fit_partition": label_thresholds["threshold_source_split"] == "fit",
        "mean_pose_fit_only": True,
        "strict_train_source_slice_only": bool(
            matrices.shape[0] == int(args.strict_train_frames)
            and int(split_boundaries["test_end_exclusive"]) == int(args.strict_train_frames)
            and int(args.strict_train_frames) <= len(transform_payload["frames"])
        ),
        "no_validation_pose_frames_used": bool(
            matrices.shape[0] == int(args.strict_train_frames)
            and int(args.strict_train_frames) == semantic_strict_train_end
        ),
        "no_transforms_val_dependency": True,
        "no_round286_or_round287_output_dependency": True,
        "no_synthetic_teacher_dependency": True,
        "no_endpoint_zero_operation": all(not bool(option["endpoint_zero_applied"]) for option in options),
        "nonzero_endpoints_preserved": endpoint_nonzero_fraction > 0.50,
        "so3_twist_reconstruction": max_twist_reconstruction_error < 1.0e-5,
        "so3_option_curve_reconstruction": max_curve_reconstruction_error < 1.0e-5,
        "translation_twist_reconstruction": max_twist_translation_reconstruction_error < 1.0e-10,
        "translation_option_curve_reconstruction": max_curve_translation_reconstruction_error < 1.0e-10,
        "all_arrays_finite": all(
            np.isfinite(value).all()
            for value in packed_arrays.values()
            if np.issubdtype(value.dtype, np.number)
        ),
    }
    hard_gate_pass = bool(all(checks.values()))
    audit = {
        "schema_version": "round294a_real_motion_options_audit_v1",
        "hard_gate_pass": hard_gate_pass,
        "checks": checks,
        "counts": {
            "strict_train_frames": int(args.strict_train_frames),
            "semantic_source_segments": int(len(semantic_segments)),
            "sentence_groups": int(len(sentence_groups)),
            "sentence_groups_by_split": split_group_counts,
            "options": int(len(options)),
            "options_by_split": split_option_counts,
            "phase_intervals": int(len(phase_rows)),
            "salient_options": int(sum(bool(option["salient"]) for option in options)),
        },
        "option_distributions": {
            "family": summarize_counts(options, "family"),
            "intent": summarize_counts(options, "intent"),
            "amplitude_bin": summarize_counts(options, "amplitude_bin"),
            "duration_bin": summarize_counts(options, "duration_bin"),
            "split": split_option_counts,
        },
        "numeric_diagnostics": {
            "option_duration_min": int(min(option["duration"] for option in options)),
            "option_duration_max": int(max(option["duration"] for option in options)),
            "option_duration_mean": float(np.mean([option["duration"] for option in options])),
            "endpoint_nonzero_fraction": endpoint_nonzero_fraction,
            "max_twist_reconstruction_error_deg": max_twist_reconstruction_error,
            "max_option_curve_reconstruction_error_deg": max_curve_reconstruction_error,
            "max_twist_translation_reconstruction_error": max_twist_translation_reconstruction_error,
            "max_option_curve_translation_reconstruction_error": max_curve_translation_reconstruction_error,
            "peak_floor_fit_value": peak_floor,
            "right_censored_sentence_groups": int(
                sum(bool(group["right_censored_by_strict_train"]) for group in sentence_groups)
            ),
            "asr_internal_overlap_frames": int(
                sum(int(group["asr_internal_overlap_frames"]) for group in sentence_groups)
            ),
        },
        "split_boundaries": split_boundaries,
        "fit_only_mean_pose": {
            "fit_frame_range": [0, fit_end],
            "mean_rotation": mean_rotation,
            "mean_translation": mean_translation,
            "metadata": mean_metadata,
        },
        "fit_only_thresholds": {
            "peak_floor_quantile": float(args.peak_floor_quantile),
            "peak_floor_value": peak_floor,
            **label_thresholds,
        },
        "claim_boundary": (
            "Round294A repairs supervision and data separation only. It does not prove audio-conditioned "
            "head-motion prediction or natural free rollout."
        ),
    }

    groups_path = output_dir / "round294a_sentence_groups.csv"
    boundaries_path = output_dir / "round294a_split_boundaries.json"
    options_path = output_dir / "round294a_real_motion_options.csv"
    phases_path = output_dir / "round294a_option_phases.csv"
    frame_states_path = output_dir / "round294a_frame_states.csv"
    teacher_path = output_dir / "round294a_real_teacher_trace.csv"
    curves_path = output_dir / "round294a_option_curves.npz"
    thresholds_path = output_dir / "round294a_fit_only_thresholds.json"
    audit_path = output_dir / "round294a_audit.json"
    write_csv(groups_path, sentence_groups)
    write_json(boundaries_path, split_boundaries)
    write_csv(options_path, options)
    write_csv(phases_path, phase_rows)
    write_csv(frame_states_path, frame_rows)
    write_csv(teacher_path, teacher_rows)
    np.savez_compressed(curves_path, **packed_arrays)
    write_json(thresholds_path, audit["fit_only_thresholds"])
    write_json(audit_path, audit)

    output_paths = [
        groups_path,
        boundaries_path,
        options_path,
        phases_path,
        frame_states_path,
        teacher_path,
        curves_path,
        thresholds_path,
        audit_path,
    ]
    manifest = {
        "schema_version": "round294a_real_motion_options_manifest_v1",
        "hard_gate_pass": hard_gate_pass,
        "script": str(Path(_SRC).resolve()),
        "inputs": {
            "transforms_train": {
                "path": str(transform_path),
                "sha256": sha256_file(transform_path),
                "source_total_frames": int(len(transform_payload["frames"])),
                "used_frame_range": [0, int(args.strict_train_frames)],
            },
            "semantic_segments": {
                "path": str(semantic_path),
                "sha256": sha256_file(semantic_path),
                "role": "offline_sentence_grouping_only",
            },
        },
        "explicitly_excluded_inputs": [
            "transforms_val.json",
            "Round286B synthetic teacher",
            "Round287A synthetic teacher",
            "Round287B synthetic teacher",
            "validation/test GT motion outside strict_train prefix",
        ],
        "configuration": vars(args),
        "outputs": {path.name: sha256_file(path) for path in output_paths},
    }
    write_json(output_dir / "round294a_manifest.json", manifest)

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "hard_gate_pass": hard_gate_pass,
                "sentence_groups": len(sentence_groups),
                "split_boundaries": split_boundaries,
                "options": len(options),
                "options_by_split": split_option_counts,
                "families": summarize_counts(options, "family"),
                "endpoint_nonzero_fraction": endpoint_nonzero_fraction,
                "max_twist_reconstruction_error_deg": max_twist_reconstruction_error,
                "max_option_curve_reconstruction_error_deg": max_curve_reconstruction_error,
                "max_twist_translation_reconstruction_error": max_twist_translation_reconstruction_error,
                "max_option_curve_translation_reconstruction_error": max_curve_translation_reconstruction_error,
            },
            indent=2,
        )
    )
    if not hard_gate_pass:
        raise SystemExit("Round294A hard audit gate failed")


if __name__ == "__main__":
    main()

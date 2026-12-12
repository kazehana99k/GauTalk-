"""R9 report-only community metrics in the TalkingGaussian pose domain.

These functions define no acceptance gate.  They are deliberately separate
from Plan S's frozen G-S metrics so annex values cannot be consumed as gates.
"""

from __future__ import annotations

from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('TG/experiments/head_motion_plan_s/plan_s/community_metrics.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import math
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import argrelextrema


TG_ROOT = Path(_SRC).resolve().parents[3]
ROUND294_DIR = TG_ROOT / "experiments" / "tg_native_cue_completion"


def _so3_helpers():
    if str(ROUND294_DIR) not in sys.path:
        pass
    from gtlib.metrics.build_round294a_real_motion_options import geodesic_deg, project_so3, so3_log

    return project_so3, so3_log, geodesic_deg


def _rotations(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 3 or array.shape[1:] != (3, 3) or not np.isfinite(array).all():
        raise ValueError("rotations must be finite with shape (T,3,3)")
    if array.shape[0] < 2:
        raise ValueError("at least two frames are required")
    project_so3, _so3_log, _geodesic_deg = _so3_helpers()
    return np.stack([project_so3(row) for row in array], axis=0)


def angular_speed_deg(rotations: np.ndarray) -> np.ndarray:
    values = _rotations(rotations)
    _project_so3, _so3_log, geodesic_deg = _so3_helpers()
    return np.asarray(
        [geodesic_deg(values[index - 1], values[index]) for index in range(1, len(values))],
        dtype=np.float64,
    )


def bailando_motion_beats(rotations: np.ndarray) -> np.ndarray:
    """Detect motion beats as local minima of sigma-5 smoothed speed.

    This imports Bailando's most commonly used executable semantics into TG
    rotation space: their 24-joint kinetic velocity becomes SO(3) angular
    speed, while Gaussian sigma=5 and local-minimum detection are unchanged.
    """

    speed = angular_speed_deg(rotations)
    smoothed = gaussian_filter1d(speed, sigma=5.0)
    # Speed index j represents the transition ending at pose frame j+1.
    return np.asarray(argrelextrema(smoothed, np.less)[0] + 1, dtype=np.int64)


def bailando_beat_alignment(
    audio_beat_frames: Sequence[int],
    rotations: np.ndarray,
    *,
    sigma_frames: float = 3.0,
) -> dict[str, float | int | list[int] | str]:
    """Bailando Eq. 15 using frozen audio-side beats and TG motion beats."""

    audio_beats = np.asarray(list(audio_beat_frames), dtype=np.int64)
    motion_beats = bailando_motion_beats(rotations)
    if audio_beats.ndim != 1 or audio_beats.size == 0:
        raise ValueError("audio_beat_frames must be a nonempty one-dimensional sequence")
    if motion_beats.size == 0:
        raise ValueError("no motion beats were detected; BA is undefined")
    if sigma_frames != 3.0:
        raise ValueError("R9 locks Bailando sigma to 3 frames")
    nearest_squared = np.asarray(
        [np.min(np.square(motion_beats - beat)) for beat in audio_beats], dtype=np.float64
    )
    score = float(np.mean(np.exp(-nearest_squared / (2.0 * sigma_frames**2))))
    return {
        "metric": "BA_Bailando_TG_rotation",
        "value": score,
        "audio_beat_count": int(audio_beats.size),
        "motion_beat_count": int(motion_beats.size),
        "motion_beat_frames": motion_beats.tolist(),
        "sigma_frames": sigma_frames,
        "report_only": "true",
    }


def diffposetalk_same_input_diversity(repeated_rotations: Sequence[np.ndarray]) -> dict[str, float | int | str]:
    """Mean pairwise, framewise SO(3) distance for repeated same-input draws.

    Div = 2/[K(K-1)] sum_{i<j} (1/T) sum_t d_SO3(R_i,t,R_j,t).
    DiffPoseTalk specifies repeated generation from identical input but does not
    publish an executable formula; mean pairwise distance is the conservative,
    standard operationalization and avoids mixing Euler axes.
    """

    rows = [_rotations(row) for row in repeated_rotations]
    if len(rows) < 2:
        raise ValueError("diversity needs at least two repeated generations")
    shape = rows[0].shape
    if any(row.shape != shape for row in rows):
        raise ValueError("all repeated generations must share the same timeline")
    _project_so3, _so3_log, geodesic_deg = _so3_helpers()
    pair_means: list[float] = []
    for left in range(len(rows)):
        for right in range(left + 1, len(rows)):
            pair_means.append(
                float(
                    np.mean(
                        [geodesic_deg(a, b) for a, b in zip(rows[left], rows[right])]
                    )
                )
            )
    return {
        "metric": "Diversity_DiffPoseTalk_same_input_TG_rotation",
        "value_deg": float(np.mean(pair_means)),
        "repeat_count": len(rows),
        "frame_count": int(shape[0]),
        "pair_count": len(pair_means),
        "report_only": "true",
    }


def vasa_delta_p(rotations: np.ndarray) -> dict[str, float | int | str]:
    """VASA-1 delta-P: mean pose-angle difference between adjacent frames."""

    speed = angular_speed_deg(rotations)
    return {
        "metric": "DeltaP_VASA1_TG_rotation",
        "value_deg_per_frame": float(np.mean(speed)),
        "adjacent_pair_count": int(speed.size),
        "report_only": "true",
    }


def _neutral_relative_squared_rotation_norm(rotations: np.ndarray) -> np.ndarray:
    values = _rotations(rotations)
    _project_so3, so3_log, _geodesic_deg = _so3_helpers()
    neutral = values[0]
    tangents = np.stack([so3_log(neutral.T @ row) for row in values], axis=0)
    # CodeTalker's released code computes sum(square(motion_xyz)) without sqrt.
    return np.sum(np.square(tangents), axis=1)


def codetalker_fdd_tg_pose(
    target_rotations: np.ndarray,
    generated_rotations: np.ndarray,
) -> dict[str, float | int | str]:
    """CodeTalker FDD recomputed in neutral-relative TG rotation space.

    FDD_TG = std_t ||log(R_target,0^T R_target,t)||_2^2
             - std_t ||log(R_gen,0^T R_gen,t)||_2^2.
    The signed target-minus-generated convention and squared-norm executable
    semantics match CodeTalker's released ``main/cal_metric.py``.
    """

    target = _neutral_relative_squared_rotation_norm(target_rotations)
    generated = _neutral_relative_squared_rotation_norm(generated_rotations)
    if target.shape != generated.shape:
        raise ValueError("target and generated FDD timelines must have equal length")
    target_dyn = float(np.std(target, ddof=0))
    generated_dyn = float(np.std(generated, ddof=0))
    return {
        "metric": "FDD_CodeTalker_recomputed_TG_rotation",
        "value_signed_rad2": target_dyn - generated_dyn,
        "target_dynamics_rad2": target_dyn,
        "generated_dynamics_rad2": generated_dyn,
        "frame_count": int(target.size),
        "report_only": "true",
    }


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).ravel()
    b = np.asarray(right, dtype=np.float64).ravel()
    if a.shape != b.shape or a.size == 0:
        raise ValueError("embedding vectors must be nonempty and equally shaped")
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if not math.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("embedding norm is zero or nonfinite")
    return float(np.dot(a, b) / denominator)

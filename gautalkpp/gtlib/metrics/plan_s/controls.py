"""Seeded, per-clip audio-control generators for paired Plan S evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ClipSlice:
    clip_id: str
    start: int
    stop: int


@dataclass(frozen=True)
class ControlResult:
    mode: str
    seed: int
    values: np.ndarray
    clip_slices: tuple[ClipSlice, ...]
    shift_frames: int
    block_frames: int


def validate_clip_slices(length: int, clips: Sequence[ClipSlice]) -> tuple[ClipSlice, ...]:
    values = tuple(clips)
    if not values:
        raise ValueError("At least one clip slice is required")
    previous_stop = 0
    for clip in values:
        if not (0 <= int(clip.start) < int(clip.stop) <= int(length)):
            raise ValueError(f"Invalid clip slice: {clip}")
        if int(clip.start) < previous_stop:
            raise ValueError("Clip slices overlap or are not sorted")
        previous_stop = int(clip.stop)
    return values


def _block_permutation(values: np.ndarray, block_frames: int, rng: np.random.Generator) -> np.ndarray:
    blocks = [values[start : start + block_frames] for start in range(0, len(values), block_frames)]
    order = rng.permutation(len(blocks))
    return np.concatenate([blocks[int(index)] for index in order], axis=0)


def make_control(
    normal_values: np.ndarray,
    clips: Sequence[ClipSlice],
    *,
    mode: str,
    seed: int,
    silence_value: np.ndarray | float = 0.0,
    shift_frames: int = 25,
    block_frames: int = 25,
    smoke_legacy_constant: bool = False,
) -> ControlResult:
    """Create a control without crossing clip boundaries.

    ``silence_value`` must be produced by the same feature extractor on a
    silent waveform for formal experiments.  A numeric constant is accepted
    only for legacy artifact smoke tests.
    """

    source = np.asarray(normal_values)
    if source.ndim < 1:
        raise ValueError("Control source must have a time dimension")
    clip_values = validate_clip_slices(source.shape[0], clips)
    if int(block_frames) < 1:
        raise ValueError("block_frames must be positive")
    output = source.copy()
    rng = np.random.default_rng(int(seed))
    if mode == "normal_audio":
        pass
    elif mode == "zero_audio":
        silence = np.asarray(silence_value)
        if silence.ndim == 0:
            if not bool(smoke_legacy_constant):
                raise AssertionError(
                    "Formal zero_audio requires a same-extractor silence trace; "
                    "scalar constants are smoke-only"
                )
            for clip in clip_values:
                output[clip.start : clip.stop] = silence
        else:
            if silence.shape != source.shape:
                raise ValueError(
                    f"Formal silence trace must match source shape {source.shape}, got {silence.shape}"
                )
            for clip in clip_values:
                output[clip.start : clip.stop] = silence[clip.start : clip.stop]
    elif mode == "shuffled_audio_same_timing":
        for clip in clip_values:
            output[clip.start : clip.stop] = _block_permutation(
                source[clip.start : clip.stop], int(block_frames), rng
            )
    elif mode == "time_shift_audio":
        for clip in clip_values:
            output[clip.start : clip.stop] = np.roll(
                source[clip.start : clip.stop], int(shift_frames), axis=0
            )
    else:
        raise ValueError(f"Unknown control mode: {mode}")
    return ControlResult(
        mode=mode,
        seed=int(seed),
        values=output,
        clip_slices=clip_values,
        shift_frames=int(shift_frames),
        block_frames=int(block_frames),
    )


def split_marginals_preserved(normal: np.ndarray, controlled: np.ndarray, clips: Sequence[ClipSlice]) -> bool:
    normal_values = np.asarray(normal)
    control_values = np.asarray(controlled)
    if normal_values.shape != control_values.shape:
        return False
    for clip in clips:
        left = np.sort(normal_values[clip.start : clip.stop].reshape(-1))
        right = np.sort(control_values[clip.start : clip.stop].reshape(-1))
        if not np.array_equal(left, right):
            return False
    return True

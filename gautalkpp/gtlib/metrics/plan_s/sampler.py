"""Lambda-scaled release/content sampling with exact zero restoration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class LambdaZeroProof:
    logits_bitwise_equal: bool
    release_logits_bitwise_equal: bool
    sampled_indices_equal: bool
    seeds: tuple[int, ...]

    @property
    def passed(self) -> bool:
        return (
            self.logits_bitwise_equal
            and self.release_logits_bitwise_equal
            and self.sampled_indices_equal
        )


@dataclass(frozen=True)
class SampleBatch:
    lambda_value: float
    temperature: float
    seeds: tuple[int, ...]
    indices: np.ndarray


@dataclass(frozen=True)
class CalibrationCandidate:
    lambda_value: float
    temperature: float
    expected_audio_utility: float
    naturalness_pass: bool
    split_role: str
    sample_count: int


def select_calibration_candidate(
    candidates: Sequence[CalibrationCandidate],
) -> CalibrationCandidate:
    """Choose a safe expected-result configuration from calib rows only."""

    rows = tuple(candidates)
    if not rows:
        raise ValueError("Calibration candidate table is empty")
    if any(row.split_role != "calib" for row in rows):
        raise ValueError("Lambda and temperature selection accepts calib rows only")
    if any(int(row.sample_count) < 20 for row in rows):
        raise ValueError("Each calibration configuration needs at least 20 samples")
    legal = [row for row in rows if row.naturalness_pass]
    if not legal:
        raise ValueError("No calibration configuration passes naturalness")
    return max(
        legal,
        key=lambda row: (
            float(row.expected_audio_utility),
            -float(row.lambda_value),
            -abs(float(row.temperature) - 1.0),
        ),
    )


class LambdaTemperatureSampler:
    """Apply one lambda to both release and content audio evidence.

    The history/seam line supplies ``history_logits`` and
    ``history_release_logits``.  Audio supplies additive evidence.  At lambda
    zero this class deliberately returns copies of the history arrays without
    arithmetic, which makes exact restoration testable with ``array_equal``.
    """

    def __init__(self, temperature: float) -> None:
        if not np.isfinite(temperature) or float(temperature) <= 0.0:
            raise ValueError("Temperature must be finite and positive")
        self.temperature = float(temperature)

    @staticmethod
    def fuse_logits(
        history_logits: np.ndarray,
        audio_logits: np.ndarray,
        lambda_value: float,
    ) -> np.ndarray:
        history = np.asarray(history_logits, dtype=np.float64)
        audio = np.asarray(audio_logits, dtype=np.float64)
        if history.shape != audio.shape:
            raise ValueError("History and audio content logits must have identical shapes")
        if not np.isfinite(lambda_value) or float(lambda_value) < 0.0:
            raise ValueError("Lambda must be finite and non-negative")
        if float(lambda_value) == 0.0:
            return history.copy()
        return history + float(lambda_value) * audio

    @staticmethod
    def fuse_release_logits(
        history_release_logits: np.ndarray,
        audio_release_evidence: np.ndarray,
        lambda_value: float,
    ) -> np.ndarray:
        history = np.asarray(history_release_logits, dtype=np.float64)
        audio = np.asarray(audio_release_evidence, dtype=np.float64)
        if history.shape != audio.shape:
            raise ValueError("History and audio release arrays must have identical shapes")
        if not np.isfinite(lambda_value) or float(lambda_value) < 0.0:
            raise ValueError("Lambda must be finite and non-negative")
        if float(lambda_value) == 0.0:
            return history.copy()
        return history + float(lambda_value) * audio

    @staticmethod
    def first_release(logits: np.ndarray) -> int:
        values = np.asarray(logits, dtype=np.float64)
        if values.ndim != 1 or values.size == 0:
            raise ValueError("Release logits must be a nonempty vector")
        legal = np.flatnonzero(values >= 0.0)
        if legal.size == 0:
            raise ValueError("History urgency must make the final legal exit releasable")
        return int(legal[0])

    def sample_index(self, logits: np.ndarray, seed: int) -> int:
        values = np.asarray(logits, dtype=np.float64)
        if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
            raise ValueError("Candidate logits must be a finite nonempty vector")
        scaled = values / self.temperature
        scaled -= float(np.max(scaled))
        probabilities = np.exp(np.clip(scaled, -60.0, 0.0))
        probabilities /= float(probabilities.sum())
        rng = np.random.default_rng(int(seed))
        return int(rng.choice(values.size, p=probabilities))

    def sample_batch(
        self,
        history_logits: np.ndarray,
        audio_logits: np.ndarray,
        lambda_value: float,
        seeds: Sequence[int],
        minimum_samples: int = 20,
    ) -> SampleBatch:
        seed_values = tuple(int(seed) for seed in seeds)
        if len(seed_values) < int(minimum_samples):
            raise ValueError(f"Expected at least {minimum_samples} stochastic samples")
        if len(set(seed_values)) != len(seed_values):
            raise ValueError("Sampling seeds must be unique")
        fused = self.fuse_logits(history_logits, audio_logits, lambda_value)
        indices = np.asarray(
            [self.sample_index(fused, seed) for seed in seed_values], dtype=np.int64
        )
        return SampleBatch(float(lambda_value), self.temperature, seed_values, indices)

    def prove_lambda_zero(
        self,
        history_logits: np.ndarray,
        audio_logits: np.ndarray,
        history_release_logits: np.ndarray,
        audio_release_evidence: np.ndarray,
        seeds: Iterable[int],
    ) -> LambdaZeroProof:
        seed_values = tuple(int(seed) for seed in seeds)
        fused = self.fuse_logits(history_logits, audio_logits, 0.0)
        fused_release = self.fuse_release_logits(
            history_release_logits, audio_release_evidence, 0.0
        )
        history_samples = np.asarray(
            [self.sample_index(np.asarray(history_logits), seed) for seed in seed_values]
        )
        zero_samples = np.asarray([self.sample_index(fused, seed) for seed in seed_values])
        return LambdaZeroProof(
            logits_bitwise_equal=bool(np.array_equal(fused, np.asarray(history_logits))),
            release_logits_bitwise_equal=bool(
                np.array_equal(fused_release, np.asarray(history_release_logits))
            ),
            sampled_indices_equal=bool(np.array_equal(history_samples, zero_samples)),
            seeds=seed_values,
        )


def history_urgency(length: int) -> np.ndarray:
    """Monotone history-only urgency: negative until the last legal exit."""

    if int(length) < 1:
        raise ValueError("Urgency length must be positive")
    values = np.arange(int(length), dtype=np.float64) - float(int(length) - 1)
    return values / max(float(int(length) - 1), 1.0)

"""Strictly causal 24-channel prosody hazard interface for Plan S."""

from __future__ import annotations

from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('TG/experiments/head_motion_plan_s/plan_s/hazard.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol

import numpy as np


TG_ROOT = Path(_SRC).resolve().parents[3]
LEGACY_DIR = TG_ROOT / "experiments" / "tg_native_cue_completion"
SLOW_STATE_ROUTER_STATUS = "interface_only_not_implemented_in_plan_s_v1"


class SlowStateRouter(Protocol):
    """Optional future interface; the Plan S v1 main line supplies no implementation."""

    def route(self, causal_history: np.ndarray) -> np.ndarray:
        """Return a slow-state distribution using current/past frames only."""
        ...


@dataclass(frozen=True)
class CausalityAudit:
    passed: bool
    feature_count: int
    lookahead_frames: int
    centered_audio: bool
    noncausal_features: tuple[str, ...]
    evidence: Mapping[str, Any]


@dataclass(frozen=True)
class FrozenHazard:
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    coefficient: np.ndarray
    intercept: float
    feature_names: tuple[str, ...]
    release_min_lead: int
    release_max_lead: int

    @classmethod
    def load(cls, path: Path) -> "FrozenHazard":
        payload = np.load(path, allow_pickle=False)
        coefficient = np.asarray(payload["logistic_coef"], dtype=np.float64).reshape(-1)
        names = tuple(str(value) for value in payload["feature_names"])
        if coefficient.size != len(names):
            raise ValueError("Hazard coefficient and feature-name dimensions differ")
        return cls(
            scaler_mean=np.asarray(payload["scaler_mean"], dtype=np.float64),
            scaler_scale=np.asarray(payload["scaler_scale"], dtype=np.float64),
            coefficient=coefficient,
            intercept=float(np.asarray(payload["logistic_intercept"]).reshape(-1)[0]),
            feature_names=names,
            release_min_lead=int(np.asarray(payload["release_min_lead"]).reshape(-1)[0]),
            release_max_lead=int(np.asarray(payload["release_max_lead"]).reshape(-1)[0]),
        )

    def predict_proba(self, causal_features: np.ndarray) -> np.ndarray:
        values = np.asarray(causal_features, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.coefficient.size:
            raise ValueError(
                f"Expected (T,{self.coefficient.size}) causal features, got {values.shape}"
            )
        scale = np.maximum(self.scaler_scale, 1.0e-12)
        standardized = (values - self.scaler_mean) / scale
        logits = standardized @ self.coefficient + self.intercept
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))


def audit_causality(manifest_path: Path, schema_path: Path, expected_dim: int = 24) -> CausalityAudit:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    features = schema.get("features", [])
    noncausal = tuple(
        str(feature.get("name", f"feature_{index}"))
        for index, feature in enumerate(features)
        if not bool(feature.get("causal", False))
    )
    lookahead = max(
        int(manifest.get("lookahead_frames", -1)),
        int(schema.get("lookahead_frames", -1)),
        max((int(feature.get("lookahead_frames", -1)) for feature in features), default=-1),
    )
    centered = bool(manifest.get("centered_audio", True)) or bool(
        schema.get("centered_audio", True)
    )
    passed = (
        lookahead == 0
        and not centered
        and not noncausal
        and int(expected_dim) == 24
    )
    return CausalityAudit(
        passed=passed,
        feature_count=int(expected_dim),
        lookahead_frames=lookahead,
        centered_audio=centered,
        noncausal_features=noncausal,
        evidence={
            "manifest": str(manifest_path.resolve()),
            "schema": str(schema_path.resolve()),
            "raw_schema_feature_count": len(features),
            "plan_s_derived_feature_count": int(expected_dim),
        },
    )


def build_features_with_round294c(
    raw_prosody: np.ndarray,
    fit_end: int,
    calib_end: int,
    strict_end: int,
    reset_frames: tuple[int, ...] = (),
) -> tuple[np.ndarray, tuple[str, ...], Mapping[str, float]]:
    """Wrap the frozen Round294C 24-channel feature construction."""

    if str(LEGACY_DIR) not in sys.path:
        pass
    from gtlib.metrics.run_round294c_prosody_switch_hazard import build_fit_safe_causal_prosody

    values, names, thresholds = build_fit_safe_causal_prosody(
        raw_prosody, int(fit_end), int(calib_end), int(strict_end)
    )
    if values.shape[1] != 24:
        raise ValueError(f"Round294C causal feature count changed: {values.shape[1]}")
    if reset_frames:
        values, frozen_names = build_features_with_frozen_thresholds(
            raw_prosody, fit_end, calib_end, strict_end, thresholds,
            reset_frames=reset_frames,
        )
        if tuple(names) != tuple(frozen_names):
            raise AssertionError("Round294C feature names changed in reset-aware path")
    return values, tuple(names), thresholds


def build_features_with_frozen_thresholds(
    raw_prosody: np.ndarray,
    fit_end: int,
    calib_end: int,
    strict_end: int,
    thresholds: Mapping[str, float],
    reset_frames: tuple[int, ...] = (),
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Apply Round294C's exact 24-D recipe using externally fit thresholds.

    This is the formal silence-control path: threshold statistics come from the
    person's normal fit audio and are never re-estimated on silence.
    """
    if str(LEGACY_DIR) not in sys.path:
        pass
    from gtlib.metrics.run_round294c_prosody_switch_hazard import make_run_features

    raw = np.asarray(raw_prosody[: int(strict_end)], dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 30 or raw.shape[0] != int(strict_end):
        raise ValueError(f"Expected ({strict_end},30) raw prosody, got {raw.shape}")
    energy = float(thresholds["energy_log_rms_p35"])
    f0_conf = float(thresholds["f0_confidence_p60"])
    onset_flux = float(thresholds["spectral_flux_p85"])
    voiced = (raw[:, 1] > energy) & (raw[:, 13] > f0_conf)
    silence = raw[:, 1] <= energy
    onset = raw[:, 20] >= onset_flux
    derived: list[np.ndarray] = []
    derived_names: list[str] = []
    boundaries = tuple(sorted({0, int(fit_end), int(calib_end), *map(int, reset_frames)}))
    for name, flag in (("voiced", voiced), ("silence", silence), ("onset", onset)):
        run, since = make_run_features(flag, boundaries)
        derived.extend([run, since])
        derived_names.extend(
            [f"fit_safe_{name}_run_seconds", f"fit_safe_time_since_{name}_seconds"]
        )
    voiced_onset = np.zeros(int(strict_end), dtype=np.float64)
    voiced_offset = np.zeros(int(strict_end), dtype=np.float64)
    voiced_onset[1:] = np.maximum(voiced[1:].astype(float) - voiced[:-1].astype(float), 0.0)
    voiced_offset[1:] = np.maximum(voiced[:-1].astype(float) - voiced[1:].astype(float), 0.0)
    for boundary in boundaries:
        if 0 <= boundary < int(strict_end):
            voiced_onset[boundary] = voiced_offset[boundary] = 0.0
    indices = [1, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 20, 26]
    names = [
        "log_rms", "delta_log_rms", "delta2_log_rms", "causal_energy_mean_0p5s",
        "causal_energy_std_0p5s", "causal_energy_mean_1p0s", "causal_energy_local_z_1p0s",
        "f0_hz", "log_f0", "delta_log_f0", "f0_confidence", "spectral_flux", "zcr",
    ]
    values = np.column_stack(
        [raw[:, indices], voiced.astype(float), silence.astype(float), onset.astype(float),
         *derived, voiced_onset, voiced_offset]
    )
    all_names = tuple(names + ["fit_safe_voiced", "fit_safe_silence", "fit_safe_onset"]
                      + derived_names + ["fit_safe_voiced_onset", "fit_safe_voiced_offset"])
    if values.shape != (int(strict_end), 24) or not np.isfinite(values).all():
        raise ValueError("Formal causal prosody construction failed")
    return values, all_names


def fit_person_hazard(
    raw_prosody: np.ndarray,
    options: list[Mapping[str, str]],
    *,
    fit_end: int,
    calib_end: int,
    strict_end: int,
    logistic_c: float = 0.0001,
    release_min_lead: int = 2,
    release_max_lead: int = 8,
    reset_frames: tuple[int, ...] = (),
) -> tuple[FrozenHazard, np.ndarray, Mapping[str, float]]:
    """Fit the frozen Round294C logistic body; coefficients/scaler are per person."""
    if str(LEGACY_DIR) not in sys.path:
        pass
    from gtlib.metrics.run_round294c_prosody_switch_hazard import build_release_labels
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    features, names, thresholds = build_features_with_round294c(
        raw_prosody, fit_end, calib_end, strict_end, reset_frames=reset_frames
    )
    labels = build_release_labels(
        options, strict_end, fit_end, calib_end, release_min_lead, release_max_lead
    )
    for boundary in sorted(set(map(int, reset_frames))):
        labels[max(0, boundary - int(release_max_lead)) : boundary] = 0
    scaler = StandardScaler().fit(features[:fit_end])
    classifier = LogisticRegression(
        C=float(logistic_c), class_weight="balanced", max_iter=5000,
        random_state=294, solver="lbfgs",
    ).fit(scaler.transform(features[:fit_end]), labels[:fit_end])
    frozen = FrozenHazard(
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
        coefficient=np.asarray(classifier.coef_[0], dtype=np.float64),
        intercept=float(classifier.intercept_[0]),
        feature_names=tuple(names),
        release_min_lead=int(release_min_lead),
        release_max_lead=int(release_max_lead),
    )
    return frozen, labels, thresholds


def centered_logit_evidence(probability: np.ndarray, fit_center_probability: float) -> np.ndarray:
    """Convert hazard probabilities to bounded, fit-centered audio evidence."""

    values = np.clip(np.asarray(probability, dtype=np.float64), 1.0e-6, 1.0 - 1.0e-6)
    center = float(np.clip(fit_center_probability, 1.0e-6, 1.0 - 1.0e-6))
    logits = np.log(values / (1.0 - values))
    center_logit = np.log(center / (1.0 - center))
    return np.clip(logits - center_logit, -3.0, 3.0)

#!/usr/bin/env python3
"""Round294C: modulate the frozen motion prior with a causal prosody hazard.

The primary hazard predicts whether a salient motion stroke will occur 2-8
frames in the future using only current/past raw prosody. All derived thresholds
and normalization are refit on Round294A fit frames. The frozen Round294B
codebook, transition matrix, fit-member decoder, and state safety are reused.

Qwen3.6 motion permission is evaluated only as an offline development upper
bound. It never enters the primary causal row.
"""

from __future__ import annotations

from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('TG/experiments/tg_native_cue_completion/run_round294c_prosody_switch_hazard.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from gtlib.metrics import train_eval_round294b_motion_only_prior as r294b
from gtlib.metrics.build_round294a_real_motion_options import project_so3, so3_exp


ROOT = Path(_SRC).resolve().parents[2]
DEFAULT_ROUND294A = ROOT / "outputs/tg_native_stage1/macron/round294a_real_motion_options_20260711"
DEFAULT_ROUND294B = ROOT / "outputs/tg_native_stage1/macron/round294b_motion_only_prior_20260711"
DEFAULT_PROSODY = ROOT / "data_cues/tg_native_stage1/macron/features/prosody_p0"
DEFAULT_QWEN = (
    ROOT
    / "data_cues/tg_native_stage1/macron/features/pragmatic_event_qwen36_27b_motion_permission_5fps"
)
DEFAULT_OUTPUT_DIR = ROOT / "outputs/tg_native_stage1/macron/round294c_prosody_switch_hazard_20260711"


@dataclass
class FrozenScaler:
    mean_: np.ndarray
    scale_: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float64) - self.mean_) / self.scale_


@dataclass
class FrozenPCA:
    mean_: np.ndarray
    components_: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float64) - self.mean_) @ self.components_.T


@dataclass
class FrozenKMeans:
    cluster_centers_: np.ndarray

    def predict(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        distances = np.sum((values[:, None, :] - self.cluster_centers_[None, :, :]) ** 2, axis=2)
        return np.argmin(distances, axis=1).astype(np.int64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round294a_dir", type=Path, default=DEFAULT_ROUND294A)
    parser.add_argument("--round294b_dir", type=Path, default=DEFAULT_ROUND294B)
    parser.add_argument("--prosody_dir", type=Path, default=DEFAULT_PROSODY)
    parser.add_argument("--qwen_dir", type=Path, default=DEFAULT_QWEN)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--context_frames", type=int, default=25)
    parser.add_argument("--release_min_lead", type=int, default=2)
    parser.add_argument("--release_max_lead", type=int, default=8)
    parser.add_argument("--timeshift_frames", type=int, default=125)
    parser.add_argument("--control_seed", type=int, default=294003)
    parser.add_argument("--calib_seeds", default="291,292,293")
    parser.add_argument(
        "--test_seeds",
        default=(
            "294,295,296,297,298,300,301,302,303,304,305,306,307,308,309,"
            "310,311,312,313,314,315,316,317,318,319"
        ),
    )
    parser.add_argument("--translation_metric_scale", type=float, default=45.0)
    return parser.parse_args()


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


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


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=json_default) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_int_list(value: str) -> List[int]:
    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


def logit(probability: np.ndarray | float) -> np.ndarray:
    value = np.clip(np.asarray(probability, dtype=np.float64), 1.0e-6, 1.0 - 1.0e-6)
    return np.log(value / (1.0 - value))


def sigmoid(value: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(value, dtype=np.float64), -30.0, 30.0)))


def make_run_features(flag: np.ndarray, split_boundaries: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    flag = np.asarray(flag, dtype=bool)
    run_seconds = np.zeros(flag.shape[0], dtype=np.float64)
    time_since_seconds = np.zeros(flag.shape[0], dtype=np.float64)
    reset_frames = set(int(value) for value in split_boundaries)
    run = 0
    time_since = 25_000
    for frame in range(flag.shape[0]):
        if frame in reset_frames:
            run = 0
            time_since = 25_000
        if flag[frame]:
            run += 1
            time_since = 0
        else:
            run = 0
            time_since += 1
        run_seconds[frame] = min(float(run) / 25.0, 5.0)
        time_since_seconds[frame] = min(float(time_since) / 25.0, 5.0)
    return run_seconds, time_since_seconds


def build_fit_safe_causal_prosody(
    raw_prosody: np.ndarray,
    fit_end: int,
    calib_end: int,
    strict_end: int,
) -> Tuple[np.ndarray, List[str], Dict[str, float]]:
    raw = np.asarray(raw_prosody[:strict_end], dtype=np.float64)
    raw_indices = [1, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 20, 26]
    raw_names = [
        "log_rms",
        "delta_log_rms",
        "delta2_log_rms",
        "causal_energy_mean_0p5s",
        "causal_energy_std_0p5s",
        "causal_energy_mean_1p0s",
        "causal_energy_local_z_1p0s",
        "f0_hz",
        "log_f0",
        "delta_log_f0",
        "f0_confidence",
        "spectral_flux",
        "zcr",
    ]
    energy_threshold = float(np.percentile(raw[:fit_end, 1], 35.0))
    f0_conf_threshold = float(np.percentile(raw[:fit_end, 13], 60.0))
    onset_threshold = float(np.percentile(raw[:fit_end, 20], 85.0))
    voiced = (raw[:, 1] > energy_threshold) & (raw[:, 13] > f0_conf_threshold)
    silence = raw[:, 1] <= energy_threshold
    onset = raw[:, 20] >= onset_threshold
    derived: List[np.ndarray] = []
    derived_names: List[str] = []
    for name, flag in (("voiced", voiced), ("silence", silence), ("onset", onset)):
        run, since = make_run_features(flag, (0, fit_end, calib_end))
        derived.extend([run, since])
        derived_names.extend([f"fit_safe_{name}_run_seconds", f"fit_safe_time_since_{name}_seconds"])
    voiced_onset = np.zeros(strict_end, dtype=np.float64)
    voiced_offset = np.zeros(strict_end, dtype=np.float64)
    voiced_onset[1:] = np.maximum(voiced[1:].astype(float) - voiced[:-1].astype(float), 0.0)
    voiced_offset[1:] = np.maximum(voiced[:-1].astype(float) - voiced[1:].astype(float), 0.0)
    for boundary in (fit_end, calib_end):
        voiced_onset[boundary] = 0.0
        voiced_offset[boundary] = 0.0
    features = np.column_stack(
        [
            raw[:, raw_indices],
            voiced.astype(float),
            silence.astype(float),
            onset.astype(float),
            *derived,
            voiced_onset,
            voiced_offset,
        ]
    )
    names = raw_names + ["fit_safe_voiced", "fit_safe_silence", "fit_safe_onset"] + derived_names + [
        "fit_safe_voiced_onset",
        "fit_safe_voiced_offset",
    ]
    return features, names, {
        "threshold_source_split": "fit",
        "energy_log_rms_p35": energy_threshold,
        "f0_confidence_p60": f0_conf_threshold,
        "spectral_flux_p85": onset_threshold,
    }


def build_release_labels(
    options: Sequence[Mapping[str, str]],
    strict_end: int,
    fit_end: int,
    calib_end: int,
    min_lead: int,
    max_lead: int,
) -> np.ndarray:
    labels = np.zeros(strict_end, dtype=np.int64)
    ranges = ((0, fit_end), (fit_end, calib_end), (calib_end, strict_end))
    for option in options:
        if option["salient"].lower() != "true":
            continue
        stroke = int(option["stroke_frame"])
        split_start, split_end = next((a, b) for a, b in ranges if a <= stroke < b)
        start = max(split_start, stroke - int(max_lead))
        end = min(split_end, stroke - int(min_lead) + 1)
        if end > start:
            labels[start:end] = 1
    return labels


def make_control_signal(
    signal: np.ndarray,
    mode: str,
    split_ranges: Sequence[Tuple[int, int]],
    seed: int,
    shift_frames: int,
    zero_value: float,
) -> np.ndarray:
    output = np.asarray(signal, dtype=np.float64).copy()
    if mode == "normal":
        return output
    if mode == "zero":
        output.fill(float(zero_value))
        return output
    rng = np.random.default_rng(int(seed))
    for start, end in split_ranges:
        if mode == "shuffle":
            output[start:end] = output[start:end][rng.permutation(end - start)]
        elif mode == "timeshift":
            output[start:end] = np.roll(output[start:end], int(shift_frames))
        else:
            raise ValueError(mode)
    return output


def build_qwen_permission(qwen_npz: Path, strict_end: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    payload = np.load(qwen_npz)
    names = [str(value) for value in payload["feature_names"]]
    index = {name: names.index(name) for name in names}
    features = np.asarray(payload["features"], dtype=np.float64)
    motion = np.maximum.reduce(
        [
            features[:, index["pe_motion_nod"]],
            features[:, index["pe_motion_head_shake"]],
            features[:, index["pe_motion_head_tilt"]],
            features[:, index["pe_motion_return_to_neutral"]],
        ]
    )
    permission_5fps = (
        motion
        + 0.35 * features[:, index["pe_focus_salience"]]
        + 0.20 * features[:, index["pe_speech_emphasis"]]
        + 0.20 * features[:, index["pe_speech_contrast"]]
        + 0.15 * features[:, index["pe_focus_type_boundary"]]
        - 0.20 * features[:, index["pe_interaction_hold_turn"]]
    )
    permission = np.zeros(strict_end, dtype=np.float64)
    coverage = np.zeros(strict_end, dtype=np.int64)
    for token, (start, end) in enumerate(zip(payload["frame25_start"], payload["frame25_end"])):
        start = int(start)
        end = min(strict_end - 1, int(end))
        if start >= strict_end:
            break
        permission[start : end + 1] = permission_5fps[token]
        coverage[start : end + 1] += 1
    if np.any(coverage > 1):
        raise ValueError("Qwen 5fps-to-25fps permission overlaps frames")
    uncovered = np.flatnonzero(coverage == 0)
    for frame in uncovered:
        if frame <= 0:
            following = np.flatnonzero(coverage[frame + 1 :] == 1)
            if following.size == 0:
                raise ValueError("Qwen permission has no valid neighbor for an uncovered frame")
            permission[frame] = permission[frame + 1 + int(following[0])]
        else:
            permission[frame] = permission[frame - 1]
        coverage[frame] = 1
    return permission, {
        "feature_names_used": [
            "pe_motion_nod",
            "pe_motion_head_shake",
            "pe_motion_head_tilt",
            "pe_motion_return_to_neutral",
            "pe_focus_salience",
            "pe_speech_emphasis",
            "pe_speech_contrast",
            "pe_focus_type_boundary",
            "pe_interaction_hold_turn",
        ],
        "source_fps": 5,
        "target_fps": 25,
        "offline_upper_bound": True,
        "right_censored_forward_filled_frames": uncovered.tolist(),
    }


def reconstruct_frozen_codec(
    codebook_path: Path,
    split_codes: np.ndarray,
) -> r294b.Codec:
    payload = np.load(codebook_path)
    assignments = np.asarray(payload["option_assignments"], dtype=np.int64)
    fit_option_ids = np.asarray(payload["fit_option_ids"], dtype=np.int64)
    if not np.all(split_codes[fit_option_ids] == 0):
        raise ValueError("Frozen Round294B codebook contains non-fit options")
    codebook_size = int(payload["kmeans_centers"].shape[0])
    members = {
        token: fit_option_ids[assignments[fit_option_ids] == token]
        for token in range(codebook_size)
    }
    if any(values.size == 0 for values in members.values()):
        raise ValueError("Frozen codebook has an empty fit token")
    return r294b.Codec(
        codebook_size=codebook_size,
        scaler=FrozenScaler(np.asarray(payload["scaler_mean"]), np.asarray(payload["scaler_scale"])),
        pca=FrozenPCA(np.asarray(payload["pca_mean"]), np.asarray(payload["pca_components"])),
        kmeans=FrozenKMeans(np.asarray(payload["kmeans_centers"])),
        option_assignments=assignments,
        medoid_option_ids=np.asarray(payload["medoid_option_ids"], dtype=np.int64),
        cluster_members=members,
        transition=np.asarray(payload["transition"], dtype=np.float64),
        unigram=np.asarray(payload["unigram"], dtype=np.float64),
        fit_option_ids=fit_option_ids,
        fit_feature_latents=np.empty((0, 0), dtype=np.float64),
    )


def event_f1(generated: Sequence[int], target: Sequence[int], tolerance: int) -> Tuple[float, float, float]:
    generated_values = sorted(int(value) for value in generated)
    target_values = sorted(int(value) for value in target)
    used: set[int] = set()
    matches = 0
    for event in generated_values:
        candidates = [
            (abs(event - target), index)
            for index, target in enumerate(target_values)
            if index not in used and abs(event - target) <= int(tolerance)
        ]
        if candidates:
            _distance, index = min(candidates)
            used.add(index)
            matches += 1
    precision = float(matches / len(generated_values)) if generated_values else 0.0
    recall = float(matches / len(target_values)) if target_values else 0.0
    f1 = 2.0 * precision * recall / max(precision + recall, 1.0e-12)
    return precision, recall, f1


def choose_conditioned_member(
    token: int,
    codec: r294b.Codec,
    current_rotation: np.ndarray,
    current_translation: np.ndarray,
    previous_twist_metric: np.ndarray,
    previous_option_id: int,
    desired_release: float,
    member_hazard_weight: float,
    lead_weight: float,
    option_drive: np.ndarray,
    option_stroke_local: np.ndarray,
    curves: np.ndarray,
    twists: np.ndarray,
    lengths: np.ndarray,
    mean_rotation: np.ndarray,
    mean_translation: np.ndarray,
    pose_center: np.ndarray,
    pose_scale: np.ndarray,
    twist_scale: np.ndarray,
    translation_scale: float,
    seam_weight: float,
    state_weight: float,
    rng: np.random.Generator,
) -> int:
    members = np.asarray(codec.cluster_members[token], dtype=np.int64)
    costs: List[float] = []
    for option_id in members:
        seam, state_risk = r294b.candidate_penalties(
            int(option_id),
            current_rotation,
            current_translation,
            previous_twist_metric,
            curves,
            twists,
            lengths,
            mean_rotation,
            mean_translation,
            pose_center,
            pose_scale,
            twist_scale,
            translation_scale,
        )
        repetition = 0.75 if int(option_id) == int(previous_option_id) else 0.0
        lead_error = max(abs(float(option_stroke_local[option_id]) - 5.0) - 3.0, 0.0) / 5.0
        costs.append(
            float(seam_weight) * seam
            + float(state_weight) * state_risk
            + repetition
            - float(member_hazard_weight) * float(desired_release) * float(option_drive[option_id])
            + float(lead_weight) * max(float(desired_release), 0.0) * lead_error
        )
    costs_array = np.asarray(costs, dtype=np.float64)
    best_order = np.argsort(costs_array)[: min(4, members.size)]
    choice = r294b.softmax_sample(-costs_array[best_order], rng, temperature=0.60)
    return int(members[best_order[choice]])


def rollout_conditioned_prior(
    codec: r294b.Codec,
    config: Mapping[str, Any],
    context_rotations: np.ndarray,
    context_translations: np.ndarray,
    rollout_frames: int,
    absolute_split_start: int,
    hazard_signal: np.ndarray,
    normal_hazard_signal: np.ndarray,
    hazard_fit_center_logit: float,
    hazard_weight: float,
    member_hazard_weight: float,
    lead_weight: float,
    token_drive: np.ndarray,
    option_drive: np.ndarray,
    option_salient: np.ndarray,
    option_stroke_local: np.ndarray,
    curves: np.ndarray,
    twists: np.ndarray,
    lengths: np.ndarray,
    feature_steps: int,
    mean_rotation: np.ndarray,
    mean_translation: np.ndarray,
    pose_center: np.ndarray,
    pose_scale: np.ndarray,
    twist_scale: np.ndarray,
    translation_scale: float,
    seed: int,
) -> Dict[str, Any]:
    context_frames = int(context_rotations.shape[0])
    rng = np.random.default_rng(int(seed))
    rotations = np.empty((int(rollout_frames), 3, 3), dtype=np.float64)
    translations = np.empty((int(rollout_frames), 3), dtype=np.float64)
    rotations[:context_frames] = context_rotations
    translations[:context_frames] = context_translations
    context_feature = r294b.context_motion_feature(
        context_rotations, context_translations, feature_steps, translation_scale
    )
    latent = codec.pca.transform(codec.scaler.transform(context_feature[None, :]))
    previous_token = int(codec.kmeans.predict(latent)[0])
    previous_option_id = -1
    current_rotation = rotations[context_frames - 1]
    current_translation = translations[context_frames - 1]
    previous_twist = r294b.trajectory_body_twists(context_rotations, context_translations)[-1]
    previous_twist_metric = r294b.metricize(previous_twist, translation_scale)
    same_token_run = 1
    cursor = context_frames
    token_trace: List[int] = []
    option_trace: List[int] = []
    boundary_frames: List[int] = []
    decision_frames: List[int] = []
    generated_strokes: List[int] = []
    decision_hazard: List[float] = []
    decision_normal_hazard: List[float] = []
    selected_salience: List[int] = []
    while cursor < int(rollout_frames):
        decision_local = cursor - 1
        decision_absolute = absolute_split_start + decision_local
        probability = float(hazard_signal[decision_absolute])
        desired = float(np.clip(float(logit(probability)) - float(hazard_fit_center_logit), -3.0, 3.0))
        scores = np.log(np.maximum(codec.transition[previous_token], 1.0e-12))
        for token in range(codec.codebook_size):
            medoid = int(codec.medoid_option_ids[token])
            seam, state_risk = r294b.candidate_penalties(
                medoid,
                current_rotation,
                current_translation,
                previous_twist_metric,
                curves,
                twists,
                lengths,
                mean_rotation,
                mean_translation,
                pose_center,
                pose_scale,
                twist_scale,
                translation_scale,
            )
            scores[token] -= float(config["seam_weight"]) * seam + float(config["state_weight"]) * state_risk
            scores[token] += float(hazard_weight) * desired * float(token_drive[token])
            if token == previous_token:
                scores[token] -= float(config["repeat_penalty"]) * float(same_token_run)
        token = r294b.softmax_sample(scores, rng, float(config["temperature"]))
        option_id = choose_conditioned_member(
            token,
            codec,
            current_rotation,
            current_translation,
            previous_twist_metric,
            previous_option_id,
            desired,
            member_hazard_weight,
            lead_weight,
            option_drive,
            option_stroke_local,
            curves,
            twists,
            lengths,
            mean_rotation,
            mean_translation,
            pose_center,
            pose_scale,
            twist_scale,
            translation_scale,
            float(config["seam_weight"]),
            float(config["state_weight"]),
            rng,
        )
        length = int(lengths[option_id])
        phrase_twists = np.asarray(twists[option_id, 1:length], dtype=np.float64).copy()
        blend_count = min(int(config["blend_frames"]), phrase_twists.shape[0])
        for blend_index in range(blend_count):
            alpha = float(blend_index + 1) / float(blend_count)
            phrase_twists[blend_index] = (1.0 - alpha) * previous_twist + alpha * phrase_twists[blend_index]

        generated_stroke = decision_local + int(option_stroke_local[option_id])
        if generated_stroke < int(rollout_frames):
            generated_strokes.append(int(generated_stroke))
        boundary_frames.append(int(cursor))
        decision_frames.append(int(decision_local))
        decision_hazard.append(probability)
        decision_normal_hazard.append(float(normal_hazard_signal[decision_absolute]))
        selected_salience.append(int(option_salient[option_id]))
        token_trace.append(int(token))
        option_trace.append(int(option_id))
        for body_twist in phrase_twists:
            if cursor >= int(rollout_frames):
                break
            next_translation = current_translation + current_rotation @ body_twist[3:]
            next_rotation = project_so3(current_rotation @ so3_exp(body_twist[:3]))
            rotations[cursor] = next_rotation
            translations[cursor] = next_translation
            current_rotation = next_rotation
            current_translation = next_translation
            previous_twist = body_twist
            previous_twist_metric = r294b.metricize(previous_twist, translation_scale)
            cursor += 1
        same_token_run = same_token_run + 1 if token == previous_token else 1
        previous_token = token
        previous_option_id = option_id
    return {
        "rotations": rotations,
        "translations": translations,
        "eval_start_local": context_frames,
        "tokens": np.asarray(token_trace, dtype=np.int64),
        "option_ids": np.asarray(option_trace, dtype=np.int64),
        "boundaries_local": np.asarray(boundary_frames, dtype=np.int64),
        "decision_frames_local": np.asarray(decision_frames, dtype=np.int64),
        "generated_strokes_local": np.asarray(generated_strokes, dtype=np.int64),
        "decision_hazard": np.asarray(decision_hazard, dtype=np.float64),
        "decision_normal_hazard": np.asarray(decision_normal_hazard, dtype=np.float64),
        "selected_salience": np.asarray(selected_salience, dtype=np.int64),
    }


def target_strokes_for_split(
    options: Sequence[Mapping[str, str]],
    split: str,
    split_start: int,
    context_frames: int,
) -> List[int]:
    return [
        int(option["stroke_frame"]) - int(split_start)
        for option in options
        if option["split"] == split
        and option["salient"].lower() == "true"
        and int(option["stroke_frame"]) >= int(split_start) + int(context_frames)
    ]


def condition_metrics(
    rollout: Mapping[str, Any],
    target_strokes: Sequence[int],
) -> Dict[str, float]:
    generated = np.asarray(rollout.get("generated_strokes_local", []), dtype=np.int64)
    selected_salience = np.asarray(rollout.get("selected_salience", []), dtype=np.int64)
    if selected_salience.size == generated.size:
        generated_salient = generated[selected_salience.astype(bool)]
    else:
        generated_salient = generated
    metrics: Dict[str, float] = {}
    for tolerance in (5, 10, 15):
        precision, recall, f1 = event_f1(generated_salient, target_strokes, tolerance)
        metrics[f"event_precision_tol{tolerance}"] = precision
        metrics[f"event_recall_tol{tolerance}"] = recall
        metrics[f"event_f1_tol{tolerance}"] = f1
    metrics["generated_salient_event_count"] = int(generated_salient.size)
    metrics["target_salient_event_count"] = int(len(target_strokes))
    metrics["event_count_log_ratio_error"] = float(
        abs(math.log((generated_salient.size + 1.0) / (len(target_strokes) + 1.0)))
    )
    decision_normal = np.asarray(rollout.get("decision_normal_hazard", []), dtype=np.float64)
    if decision_normal.size and selected_salience.size == decision_normal.size and np.any(selected_salience):
        event_mean = float(np.mean(decision_normal[selected_salience.astype(bool)]))
        overall_mean = float(np.mean(decision_normal))
        metrics["normal_release_score_at_generated_events"] = event_mean
        metrics["normal_release_alignment_lift"] = event_mean - overall_mean
    else:
        metrics["normal_release_score_at_generated_events"] = 0.0
        metrics["normal_release_alignment_lift"] = 0.0
    decision_used = np.asarray(rollout.get("decision_hazard", []), dtype=np.float64)
    if (
        decision_used.size > 2
        and selected_salience.size == decision_used.size
        and np.std(selected_salience) > 0
        and np.std(decision_used) > 1.0e-12
    ):
        metrics["used_hazard_selected_salience_corr"] = float(
            np.corrcoef(decision_used, selected_salience)[0, 1]
        )
    else:
        metrics["used_hazard_selected_salience_corr"] = 0.0
    return metrics


def aggregate(rows: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> Dict[str, float]:
    output: Dict[str, float] = {}
    for key in keys:
        values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        output[f"{key}_mean"] = float(np.mean(values))
        output[f"{key}_std"] = float(np.std(values))
    return output


def paired_bootstrap_advantage(
    rows: Sequence[Mapping[str, Any]],
    primary_method: str,
    control_method: str,
    metric: str,
    seed: int,
) -> Dict[str, float]:
    primary = {
        int(row["seed"]): float(row[metric])
        for row in rows
        if row["method"] == primary_method
    }
    control = {
        int(row["seed"]): float(row[metric])
        for row in rows
        if row["method"] == control_method
    }
    paired_seeds = sorted(set(primary) & set(control))
    advantage = np.asarray(
        [primary[paired_seed] - control[paired_seed] for paired_seed in paired_seeds],
        dtype=np.float64,
    )
    rng = np.random.default_rng(int(seed))
    bootstrap = np.asarray(
        [rng.choice(advantage, size=advantage.size, replace=True).mean() for _index in range(20_000)],
        dtype=np.float64,
    )
    return {
        "paired_seed_count": int(advantage.size),
        "mean_advantage": float(np.mean(advantage)),
        "median_advantage": float(np.median(advantage)),
        "win_rate": float(np.mean(advantage > 0.0)),
        "bootstrap_95_ci_low": float(np.percentile(bootstrap, 2.5)),
        "bootstrap_95_ci_high": float(np.percentile(bootstrap, 97.5)),
        "bootstrap_seed": int(seed),
    }


def main() -> None:
    args = parse_args()
    round294a = args.round294a_dir.expanduser().resolve()
    round294b = args.round294b_dir.expanduser().resolve()
    prosody_dir = args.prosody_dir.expanduser().resolve()
    qwen_dir = args.qwen_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "round294a_options": round294a / "round294a_real_motion_options.csv",
        "round294a_curves": round294a / "round294a_option_curves.npz",
        "round294a_frames": round294a / "round294a_frame_states.csv",
        "round294a_splits": round294a / "round294a_split_boundaries.json",
        "round294a_audit": round294a / "round294a_audit.json",
        "round294b_codebook": round294b / "round294b_selected_codebook.npz",
        "round294b_config": round294b / "round294b_selected_config.json",
        "round294b_audit": round294b / "round294b_audit.json",
        "prosody": prosody_dir / "prosody_25fps.npy",
        "prosody_schema": prosody_dir / "prosody_schema.json",
        "prosody_manifest": prosody_dir / "feature_family_manifest.json",
        "qwen": qwen_dir / "pragmatic_event_features_5fps.npz",
        "qwen_manifest": qwen_dir / "feature_family_manifest.json",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    round294b_audit = json.loads(paths["round294b_audit"].read_text(encoding="utf-8"))
    if not bool(round294b_audit["hard_gate_pass"]):
        raise RuntimeError("Round294B hard gate did not pass")
    prosody_manifest = json.loads(paths["prosody_manifest"].read_text(encoding="utf-8"))
    prosody_schema = json.loads(paths["prosody_schema"].read_text(encoding="utf-8"))
    if bool(prosody_manifest["centered_audio"]) or int(prosody_manifest["lookahead_frames"]) != 0:
        raise ValueError("Primary prosody source is not causal")
    if any(not bool(feature["causal"]) for feature in prosody_schema["features"]):
        raise ValueError("Prosody schema contains a noncausal channel")
    qwen_manifest = json.loads(paths["qwen_manifest"].read_text(encoding="utf-8"))
    if "upper_bound" not in str(qwen_manifest["claim_scope"]):
        raise ValueError("Qwen feature must remain an offline upper bound")

    options = read_csv(paths["round294a_options"])
    frame_rows = read_csv(paths["round294a_frames"])
    split_boundaries = json.loads(paths["round294a_splits"].read_text(encoding="utf-8"))
    round294a_audit = json.loads(paths["round294a_audit"].read_text(encoding="utf-8"))
    arrays = np.load(paths["round294a_curves"])
    curves = np.asarray(arrays["pose_curves_start_relative_body_translation"], dtype=np.float64)
    twists = np.asarray(arrays["local_body_twists_first_frame_zero"], dtype=np.float64)
    lengths = np.asarray(arrays["lengths"], dtype=np.int64)
    split_codes = np.asarray(arrays["split_codes"], dtype=np.int64)
    fit_end = int(split_boundaries["fit_end_exclusive"])
    calib_end = int(split_boundaries["calib_end_exclusive"])
    strict_end = int(split_boundaries["test_end_exclusive"])
    split_ranges = ((0, fit_end), (fit_end, calib_end), (calib_end, strict_end))
    split_named = {"fit": split_ranges[0], "calib": split_ranges[1], "test": split_ranges[2]}
    mean_rotation = np.asarray(round294a_audit["fit_only_mean_pose"]["mean_rotation"], dtype=np.float64)
    mean_translation = np.asarray(round294a_audit["fit_only_mean_pose"]["mean_translation"], dtype=np.float64)
    target_rotations, target_translations = r294b.reconstruct_ground_truth(
        frame_rows, mean_rotation, mean_translation
    )
    frozen_codec = reconstruct_frozen_codec(paths["round294b_codebook"], split_codes)
    selected_config = json.loads(paths["round294b_config"].read_text(encoding="utf-8"))["selected_config"]
    if int(selected_config["codebook_size"]) != frozen_codec.codebook_size:
        raise ValueError("Round294B selected config and codebook disagree")

    raw_prosody = np.load(paths["prosody"])
    causal_features, causal_feature_names, fit_safe_thresholds = build_fit_safe_causal_prosody(
        raw_prosody, fit_end, calib_end, strict_end
    )
    release_labels = build_release_labels(
        options,
        strict_end,
        fit_end,
        calib_end,
        args.release_min_lead,
        args.release_max_lead,
    )
    feature_scaler = StandardScaler().fit(causal_features[:fit_end])
    standardized_features = feature_scaler.transform(causal_features)
    logistic_candidates: List[Dict[str, Any]] = []
    for regularization in (0.0001, 0.001, 0.01, 0.1):
        model = LogisticRegression(
            C=float(regularization),
            class_weight="balanced",
            max_iter=5000,
            random_state=294,
        ).fit(standardized_features[:fit_end], release_labels[:fit_end])
        score = model.predict_proba(standardized_features)[:, 1]
        logistic_candidates.append(
            {
                "C": float(regularization),
                "model": model,
                "score": score,
                "calib_ap": float(average_precision_score(release_labels[fit_end:calib_end], score[fit_end:calib_end])),
            }
        )
    selected_hazard = max(logistic_candidates, key=lambda row: (row["calib_ap"], -row["C"]))
    hazard_model: LogisticRegression = selected_hazard["model"]
    normal_signal = np.asarray(selected_hazard["score"], dtype=np.float64)
    zero_probability = float(hazard_model.predict_proba(np.zeros((1, causal_features.shape[1])))[:, 1][0])
    prosody_signals = {
        mode: make_control_signal(
            normal_signal,
            mode,
            split_ranges,
            args.control_seed,
            args.timeshift_frames,
            zero_probability,
        )
        for mode in ("normal", "zero", "shuffle", "timeshift")
    }
    fit_hazard_center_logit = float(logit(np.mean(normal_signal[:fit_end])))

    qwen_permission, qwen_metadata = build_qwen_permission(paths["qwen"], strict_end)
    qwen_mean = float(np.mean(qwen_permission[:fit_end]))
    qwen_std = max(float(np.std(qwen_permission[:fit_end])), 1.0e-6)
    qwen_z = (qwen_permission - qwen_mean) / qwen_std
    qwen_weight_candidates: List[Dict[str, float]] = []
    for weight in (0.10, 0.25, 0.50, 1.00):
        score = sigmoid(logit(normal_signal) + float(weight) * qwen_z)
        qwen_weight_candidates.append(
            {
                "weight": float(weight),
                "calib_ap": float(
                    average_precision_score(release_labels[fit_end:calib_end], score[fit_end:calib_end])
                ),
            }
        )
    selected_qwen_weight = max(qwen_weight_candidates, key=lambda row: (row["calib_ap"], -row["weight"]))
    qwen_controls = {
        mode: make_control_signal(
            qwen_z,
            mode,
            split_ranges,
            args.control_seed + 36,
            args.timeshift_frames,
            0.0,
        )
        for mode in ("normal", "shuffle", "timeshift")
    }
    qwen_signals = {
        mode: sigmoid(logit(normal_signal) + selected_qwen_weight["weight"] * signal)
        for mode, signal in qwen_controls.items()
    }
    semantic_only_signals = {
        mode: sigmoid(logit(zero_probability) + selected_qwen_weight["weight"] * signal)
        for mode, signal in qwen_controls.items()
    }

    classifier_rows: List[Dict[str, Any]] = []
    all_score_rows = {
        "prosody_normal": prosody_signals["normal"],
        "prosody_zero": prosody_signals["zero"],
        "prosody_shuffle": prosody_signals["shuffle"],
        "prosody_timeshift": prosody_signals["timeshift"],
        "qwen_upper": qwen_signals["normal"],
        "qwen_shuffle": qwen_signals["shuffle"],
        "qwen_timeshift": qwen_signals["timeshift"],
        "semantic_only": semantic_only_signals["normal"],
        "semantic_shuffle": semantic_only_signals["shuffle"],
        "semantic_timeshift": semantic_only_signals["timeshift"],
    }
    for method, score in all_score_rows.items():
        for split, (start, end) in split_named.items():
            labels = release_labels[start:end]
            values = score[start:end]
            classifier_rows.append(
                {
                    "method": method,
                    "split": split,
                    "frame_count": int(end - start),
                    "positive_prevalence": float(np.mean(labels)),
                    "average_precision": float(average_precision_score(labels, values)),
                    "roc_auc": float(roc_auc_score(labels, values)),
                    "score_mean": float(np.mean(values)),
                    "score_std": float(np.std(values)),
                }
            )

    option_salient = np.asarray([row["salient"].lower() == "true" for row in options], dtype=np.float64)
    option_amplitude = np.asarray([float(row["amplitude_score"]) for row in options], dtype=np.float64)
    option_stroke_local = np.asarray([int(row["stroke_local"]) for row in options], dtype=np.int64)
    fit_ids = np.flatnonzero(split_codes == 0)
    amplitude_mean = float(np.mean(option_amplitude[fit_ids]))
    amplitude_std = max(float(np.std(option_amplitude[fit_ids])), 1.0e-6)
    fit_salience_rate = float(np.mean(option_salient[fit_ids]))
    salience_scale = max(math.sqrt(fit_salience_rate * (1.0 - fit_salience_rate)), 1.0e-3)
    option_drive = (
        0.75 * (option_salient - fit_salience_rate) / salience_scale
        + 0.25 * (option_amplitude - amplitude_mean) / amplitude_std
    )
    token_drive = np.asarray(
        [float(np.mean(option_drive[frozen_codec.cluster_members[token]])) for token in range(frozen_codec.codebook_size)],
        dtype=np.float64,
    )

    fit_pose_metric = r294b.trajectory_pose_metric(
        target_rotations[:fit_end],
        target_translations[:fit_end],
        mean_rotation,
        mean_translation,
        args.translation_metric_scale,
    )
    pose_center = np.mean(fit_pose_metric, axis=0)
    pose_scale = np.maximum(np.std(fit_pose_metric, axis=0), 1.0e-3)
    fit_pose_low = np.percentile(fit_pose_metric, 0.5, axis=0)
    fit_pose_high = np.percentile(fit_pose_metric, 99.5, axis=0)
    fit_twists_metric = r294b.metricize(
        r294b.trajectory_body_twists(target_rotations[:fit_end], target_translations[:fit_end]),
        args.translation_metric_scale,
    )
    twist_scale = np.maximum(np.std(fit_twists_metric, axis=0), 1.0e-3)
    fit_acceleration = np.diff(fit_twists_metric, axis=0, prepend=fit_twists_metric[:1])
    fit_dynamic = np.concatenate([fit_twists_metric, fit_acceleration], axis=1)
    dynamic_center = np.mean(fit_dynamic, axis=0)
    dynamic_scale = np.maximum(np.std(fit_dynamic, axis=0), 1.0e-3)
    feature_steps = 16

    calib_seeds = parse_int_list(args.calib_seeds)
    test_seeds = parse_int_list(args.test_seeds)
    hazard_configs = [
        {"hazard_weight": hazard_weight, "member_hazard_weight": member_weight, "lead_weight": 0.25}
        for hazard_weight in (0.25, 0.50, 1.00)
        for member_weight in (0.25, 0.50, 1.00)
    ]
    calib_start, calib_stop = split_named["calib"]
    calib_target_strokes = target_strokes_for_split(
        options, "calib", calib_start, args.context_frames
    )
    calib_rows: List[Dict[str, Any]] = []
    for config_id, hazard_config in enumerate(hazard_configs):
        for seed in calib_seeds:
            rollout = rollout_conditioned_prior(
                frozen_codec,
                selected_config,
                target_rotations[calib_start : calib_start + args.context_frames],
                target_translations[calib_start : calib_start + args.context_frames],
                calib_stop - calib_start,
                calib_start,
                prosody_signals["normal"],
                normal_signal,
                fit_hazard_center_logit,
                hazard_config["hazard_weight"],
                hazard_config["member_hazard_weight"],
                hazard_config["lead_weight"],
                token_drive,
                option_drive,
                option_salient,
                option_stroke_local,
                curves,
                twists,
                lengths,
                feature_steps,
                mean_rotation,
                mean_translation,
                pose_center,
                pose_scale,
                twist_scale,
                args.translation_metric_scale,
                seed,
            )
            motion_metrics = r294b.evaluate_rollout(
                rollout,
                target_rotations,
                target_translations,
                calib_start,
                calib_stop,
                mean_rotation,
                mean_translation,
                fit_pose_low,
                fit_pose_high,
                dynamic_center,
                dynamic_scale,
                args.translation_metric_scale,
            )
            conditional = condition_metrics(rollout, calib_target_strokes)
            objective = (
                r294b.selection_objective(motion_metrics)
                + 0.40 * conditional["event_count_log_ratio_error"]
                + 0.40 * (1.0 - conditional["event_f1_tol10"])
            )
            calib_rows.append(
                {
                    "config_id": config_id,
                    "seed": seed,
                    **hazard_config,
                    **motion_metrics,
                    **conditional,
                    "conditioned_objective": float(objective),
                }
            )
    config_summaries: List[Dict[str, Any]] = []
    for config_id, config in enumerate(hazard_configs):
        rows = [row for row in calib_rows if int(row["config_id"]) == config_id]
        config_summaries.append(
            {
                "config_id": config_id,
                **config,
                **aggregate(
                    rows,
                    (
                        "conditioned_objective",
                        "event_f1_tol10",
                        "event_count_log_ratio_error",
                        "motion_variance_ratio",
                        "fit_range_oob_fraction",
                        "used_hazard_selected_salience_corr",
                    ),
                ),
            }
        )
    selected_hazard_config = min(config_summaries, key=lambda row: row["conditioned_objective_mean"])

    test_start, test_stop = split_named["test"]
    test_target_strokes = target_strokes_for_split(options, "test", test_start, args.context_frames)
    rollout_methods = {
        "prosody_normal": prosody_signals["normal"],
        "prosody_zero": prosody_signals["zero"],
        "prosody_shuffle": prosody_signals["shuffle"],
        "prosody_timeshift": prosody_signals["timeshift"],
        "qwen_upper": qwen_signals["normal"],
        "qwen_shuffle": qwen_signals["shuffle"],
        "qwen_timeshift": qwen_signals["timeshift"],
        "semantic_only": semantic_only_signals["normal"],
        "semantic_shuffle": semantic_only_signals["shuffle"],
        "semantic_timeshift": semantic_only_signals["timeshift"],
    }
    test_rows: List[Dict[str, Any]] = []
    saved_primary_rollouts: Dict[str, Dict[str, Any]] = {}
    for method, signal in rollout_methods.items():
        for seed in test_seeds:
            rollout = rollout_conditioned_prior(
                frozen_codec,
                selected_config,
                target_rotations[test_start : test_start + args.context_frames],
                target_translations[test_start : test_start + args.context_frames],
                test_stop - test_start,
                test_start,
                signal,
                normal_signal,
                fit_hazard_center_logit,
                float(selected_hazard_config["hazard_weight"]),
                float(selected_hazard_config["member_hazard_weight"]),
                float(selected_hazard_config["lead_weight"]),
                token_drive,
                option_drive,
                option_salient,
                option_stroke_local,
                curves,
                twists,
                lengths,
                feature_steps,
                mean_rotation,
                mean_translation,
                pose_center,
                pose_scale,
                twist_scale,
                args.translation_metric_scale,
                seed,
            )
            motion_metrics = r294b.evaluate_rollout(
                rollout,
                target_rotations,
                target_translations,
                test_start,
                test_stop,
                mean_rotation,
                mean_translation,
                fit_pose_low,
                fit_pose_high,
                dynamic_center,
                dynamic_scale,
                args.translation_metric_scale,
            )
            conditional = condition_metrics(rollout, test_target_strokes)
            test_rows.append(
                {
                    "method": method,
                    "seed": seed,
                    **motion_metrics,
                    **conditional,
                    "distributional_objective": r294b.selection_objective(motion_metrics),
                }
            )
            if seed == test_seeds[0]:
                saved_primary_rollouts[method] = rollout

    for seed in test_seeds:
        rollout = r294b.rollout_codebook_prior(
            frozen_codec,
            "markov",
            str(selected_config["decoder_mode"]),
            target_rotations[test_start : test_start + args.context_frames],
            target_translations[test_start : test_start + args.context_frames],
            test_stop - test_start,
            curves,
            twists,
            lengths,
            feature_steps,
            mean_rotation,
            mean_translation,
            pose_center,
            pose_scale,
            twist_scale,
            args.translation_metric_scale,
            float(selected_config["seam_weight"]),
            float(selected_config["state_weight"]),
            float(selected_config["temperature"]),
            float(selected_config["repeat_penalty"]),
            int(selected_config["blend_frames"]),
            seed,
        )
        motion_metrics = r294b.evaluate_rollout(
            rollout,
            target_rotations,
            target_translations,
            test_start,
            test_stop,
            mean_rotation,
            mean_translation,
            fit_pose_low,
            fit_pose_high,
            dynamic_center,
            dynamic_scale,
            args.translation_metric_scale,
        )
        prior_decisions = np.asarray(rollout["boundaries_local"], dtype=np.int64) - 1
        prior_option_ids = np.asarray(rollout["option_ids"], dtype=np.int64)
        prior_strokes = prior_decisions + option_stroke_local[prior_option_ids]
        valid = prior_strokes < (test_stop - test_start)
        prior_trace = {
            "generated_strokes_local": prior_strokes[valid],
            "selected_salience": option_salient[prior_option_ids][valid].astype(np.int64),
            "decision_normal_hazard": normal_signal[
                test_start + prior_decisions[valid]
            ],
            "decision_hazard": np.zeros(int(np.sum(valid)), dtype=np.float64),
        }
        test_rows.append(
            {
                "method": "prior_only",
                "seed": seed,
                **motion_metrics,
                **condition_metrics(prior_trace, test_target_strokes),
                "distributional_objective": r294b.selection_objective(motion_metrics),
            }
        )
        if seed == test_seeds[0]:
            saved_primary_rollouts["prior_only"] = rollout
    if "prosody_normal" not in saved_primary_rollouts:
        raise AssertionError("Primary prosody rollout was not saved")
    saved_primary = saved_primary_rollouts["prosody_normal"]

    summary_keys = (
        "distributional_objective",
        "motion_variance_ratio",
        "speed_wasserstein_normalized",
        "acceleration_wasserstein_normalized",
        "jerk_wasserstein_normalized",
        "motion_spectral_distance",
        "motion_feature_frechet",
        "generated_timer_score",
        "fit_range_oob_fraction",
        "event_f1_tol5",
        "event_f1_tol10",
        "event_f1_tol15",
        "generated_salient_event_count",
        "event_count_log_ratio_error",
        "normal_release_alignment_lift",
        "used_hazard_selected_salience_corr",
    )
    test_summaries: List[Dict[str, Any]] = []
    for method in ("prior_only", *rollout_methods.keys()):
        rows = [row for row in test_rows if row["method"] == method]
        test_summaries.append({"method": method, "runs": len(rows), **aggregate(rows, summary_keys)})
    summary_by_method = {row["method"]: row for row in test_summaries}
    classifier_test = {
        row["method"]: row
        for row in classifier_rows
        if row["split"] == "test"
    }
    best_primary_control_ap = max(
        float(classifier_test["prosody_zero"]["average_precision"]),
        float(classifier_test["prosody_shuffle"]["average_precision"]),
        float(classifier_test["prosody_timeshift"]["average_precision"]),
    )
    best_primary_control_auc = max(
        float(classifier_test["prosody_zero"]["roc_auc"]),
        float(classifier_test["prosody_shuffle"]["roc_auc"]),
        float(classifier_test["prosody_timeshift"]["roc_auc"]),
    )
    normal_summary = summary_by_method["prosody_normal"]
    prior_summary = summary_by_method["prior_only"]
    control_summaries = [
        summary_by_method["prosody_zero"],
        summary_by_method["prosody_shuffle"],
        summary_by_method["prosody_timeshift"],
    ]
    best_control_f1 = max(float(row["event_f1_tol10_mean"]) for row in control_summaries)
    max_control_count = max(float(row["generated_salient_event_count_mean"]) for row in control_summaries)
    min_control_count = min(float(row["generated_salient_event_count_mean"]) for row in control_summaries)
    normal_count = float(normal_summary["generated_salient_event_count_mean"])
    paired_policy_response = {
        control: paired_bootstrap_advantage(
            test_rows,
            "prosody_normal",
            control,
            "normal_release_alignment_lift",
            294_300 + index,
        )
        for index, control in enumerate(
            ("prosody_zero", "prosody_shuffle", "prosody_timeshift")
        )
    }
    paired_exact_event_f1 = {
        control: paired_bootstrap_advantage(
            test_rows,
            "prosody_normal",
            control,
            "event_f1_tol10",
            294_310 + index,
        )
        for index, control in enumerate(
            ("prosody_zero", "prosody_shuffle", "prosody_timeshift", "prior_only")
        )
    }
    gate_checks = {
        "round294b_gate_passed": bool(round294b_audit["hard_gate_pass"]),
        "primary_features_strictly_causal": True,
        "derived_thresholds_fit_only": fit_safe_thresholds["threshold_source_split"] == "fit",
        "qwen_is_offline_upper_bound_only": True,
        "future_target_not_available_to_generator": True,
        "prosody_release_ap_beats_controls": float(classifier_test["prosody_normal"]["average_precision"])
        >= best_primary_control_ap + 0.05,
        "prosody_release_auc_beats_controls": float(classifier_test["prosody_normal"]["roc_auc"])
        >= best_primary_control_auc + 0.05,
        "prosody_rollout_preserves_motion_distribution": float(normal_summary["distributional_objective_mean"])
        <= 1.25 * float(prior_summary["distributional_objective_mean"]),
        "prosody_policy_response_paired_ci_positive": all(
            float(row["bootstrap_95_ci_low"]) > 0.0
            for row in paired_policy_response.values()
        ),
        "prosody_selected_salience_correlation_positive": float(
            normal_summary["used_hazard_selected_salience_corr_mean"]
        )
        > 0.05,
        "matched_count_controls": min_control_count > 0.0
        and abs(normal_count - 0.5 * (max_control_count + min_control_count))
        <= 0.20 * max(normal_count, 1.0),
    }
    diagnostic_checks = {
        "prosody_event_timing_mean_beats_controls": float(
            normal_summary["event_f1_tol10_mean"]
        )
        > best_control_f1,
        "prosody_exact_event_f1_paired_ci_positive_vs_all_controls": all(
            float(row["bootstrap_95_ci_low"]) > 0.0
            for row in paired_exact_event_f1.values()
        ),
        "qwen_upper_improves_classifier_ap": float(
            classifier_test["qwen_upper"]["average_precision"]
        )
        > float(classifier_test["prosody_normal"]["average_precision"]),
    }
    hard_gate_pass = bool(all(gate_checks.values()))

    hazard_model_path = output_dir / "round294c_hazard_model.npz"
    np.savez_compressed(
        hazard_model_path,
        scaler_mean=feature_scaler.mean_,
        scaler_scale=feature_scaler.scale_,
        logistic_coef=hazard_model.coef_,
        logistic_intercept=hazard_model.intercept_,
        logistic_C=np.asarray([selected_hazard["C"]], dtype=np.float64),
        feature_names=np.asarray(causal_feature_names),
        release_min_lead=np.asarray([args.release_min_lead], dtype=np.int64),
        release_max_lead=np.asarray([args.release_max_lead], dtype=np.int64),
    )
    score_path = output_dir / "round294c_hazard_scores_25fps.npz"
    np.savez_compressed(
        score_path,
        release_labels=release_labels,
        prosody_normal=prosody_signals["normal"],
        prosody_zero=prosody_signals["zero"],
        prosody_shuffle=prosody_signals["shuffle"],
        prosody_timeshift=prosody_signals["timeshift"],
        qwen_upper=qwen_signals["normal"],
        qwen_shuffle=qwen_signals["shuffle"],
        qwen_timeshift=qwen_signals["timeshift"],
        semantic_only=semantic_only_signals["normal"],
        semantic_shuffle=semantic_only_signals["shuffle"],
        semantic_timeshift=semantic_only_signals["timeshift"],
    )
    primary_path = output_dir / "round294c_primary_test_rollout.npz"
    np.savez_compressed(
        primary_path,
        rotations=saved_primary["rotations"],
        translations=saved_primary["translations"],
        tokens=saved_primary["tokens"],
        option_ids=saved_primary["option_ids"],
        boundaries_local=saved_primary["boundaries_local"],
        decision_frames_local=saved_primary["decision_frames_local"],
        generated_strokes_local=saved_primary["generated_strokes_local"],
        decision_hazard=saved_primary["decision_hazard"],
        selected_salience=saved_primary["selected_salience"],
        seed=np.asarray([test_seeds[0]], dtype=np.int64),
        context_frames=np.asarray([args.context_frames], dtype=np.int64),
    )
    all_primary_path = output_dir / "round294c_primary_test_rollouts_all.npz"
    all_primary_payload: Dict[str, np.ndarray] = {
        "methods": np.asarray(sorted(saved_primary_rollouts)),
        "seed": np.asarray([test_seeds[0]], dtype=np.int64),
        "context_frames": np.asarray([args.context_frames], dtype=np.int64),
        "test_start": np.asarray([test_start], dtype=np.int64),
        "test_stop": np.asarray([test_stop], dtype=np.int64),
    }
    for method, rollout in saved_primary_rollouts.items():
        all_primary_payload[f"{method}__rotations"] = np.asarray(rollout["rotations"], dtype=np.float64)
        all_primary_payload[f"{method}__translations"] = np.asarray(rollout["translations"], dtype=np.float64)
        all_primary_payload[f"{method}__tokens"] = np.asarray(rollout["tokens"], dtype=np.int64)
        all_primary_payload[f"{method}__option_ids"] = np.asarray(rollout["option_ids"], dtype=np.int64)
        all_primary_payload[f"{method}__boundaries_local"] = np.asarray(
            rollout["boundaries_local"], dtype=np.int64
        )
    np.savez_compressed(all_primary_path, **all_primary_payload)
    classifier_path = output_dir / "round294c_hazard_classifier_metrics.csv"
    calib_path = output_dir / "round294c_calib_sweep.csv"
    calib_summary_path = output_dir / "round294c_calib_config_summary.csv"
    test_path = output_dir / "round294c_test_metrics.csv"
    test_summary_path = output_dir / "round294c_test_summary.csv"
    audit_path = output_dir / "round294c_audit.json"
    write_csv(classifier_path, classifier_rows)
    write_csv(calib_path, calib_rows)
    write_csv(calib_summary_path, sorted(config_summaries, key=lambda row: row["conditioned_objective_mean"]))
    write_csv(test_path, test_rows)
    write_csv(test_summary_path, test_summaries)
    audit = {
        "schema_version": "round294c_prosody_switch_hazard_audit_v1",
        "hard_gate_pass": hard_gate_pass,
        "gate_checks": gate_checks,
        "diagnostic_checks": diagnostic_checks,
        "selected_hazard_classifier": {
            "C": selected_hazard["C"],
            "calib_ap": selected_hazard["calib_ap"],
            "release_target": f"salient stroke expected in +{args.release_min_lead}..+{args.release_max_lead} frames",
            "feature_dim": len(causal_feature_names),
            "feature_names": causal_feature_names,
            "fit_safe_thresholds": fit_safe_thresholds,
        },
        "selected_hazard_rollout_config": selected_hazard_config,
        "qwen_upper_bound": {
            "claim_scope": qwen_manifest["claim_scope"],
            "selected_positive_weight": selected_qwen_weight,
            "weight_candidates": qwen_weight_candidates,
            "permission_metadata": qwen_metadata,
            "fit_mean": qwen_mean,
            "fit_std": qwen_std,
        },
        "classifier_test_metrics": classifier_test,
        "paired_policy_response_audit": paired_policy_response,
        "paired_exact_event_f1_diagnostic": paired_exact_event_f1,
        "test_summary": test_summaries,
        "protocol": {
            "motion_prior_frozen": True,
            "primary_feature_scope": "causal_current_and_past_audio_only",
            "qwen_primary": False,
            "qwen_scope": "offline_development_upper_bound",
            "normalizer_and_threshold_fit_split": "fit",
            "hazard_config_selection_split": "calib",
            "final_reporting_split": "test",
            "test_seeds": test_seeds,
            "controls": ["zero", "shuffle", "timeshift"],
        },
        "claim_boundary": (
            "Passing Round294C supports weak causal prosody modulation of a frozen motion prior. "
            "It does not establish semantic causality, exact source-motion recovery, or rendered naturalness."
        ),
    }
    write_json(audit_path, audit)
    output_paths = [
        hazard_model_path,
        score_path,
        primary_path,
        all_primary_path,
        classifier_path,
        calib_path,
        calib_summary_path,
        test_path,
        test_summary_path,
        audit_path,
    ]
    manifest = {
        "schema_version": "round294c_prosody_switch_hazard_manifest_v1",
        "hard_gate_pass": hard_gate_pass,
        "script": str(Path(_SRC).resolve()),
        "inputs": {name: {"path": str(path), "sha256": sha256_file(path)} for name, path in paths.items()},
        "frozen_round294b_codebook_sha256": sha256_file(paths["round294b_codebook"]),
        "qwen_role": "offline_upper_bound_only",
        "configuration": vars(args),
        "outputs": {path.name: sha256_file(path) for path in output_paths},
    }
    write_json(output_dir / "round294c_manifest.json", manifest)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "hard_gate_pass": hard_gate_pass,
                "gate_checks": gate_checks,
                "diagnostic_checks": diagnostic_checks,
                "selected_hazard_classifier": {
                    "C": selected_hazard["C"],
                    "calib_ap": selected_hazard["calib_ap"],
                },
                "selected_hazard_rollout_config": selected_hazard_config,
                "classifier_test_metrics": classifier_test,
                "test_summary": test_summaries,
            },
            indent=2,
            default=json_default,
        )
    )
    if not hard_gate_pass:
        raise SystemExit("Round294C hard gate failed; audit before Round294D")


if __name__ == "__main__":
    main()

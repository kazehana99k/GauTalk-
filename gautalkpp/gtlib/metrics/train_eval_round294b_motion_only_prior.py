#!/usr/bin/env python3
"""Train and evaluate a real motion-only codec/prior for Round294B.

The codec is fitted only on Round294A fit options. It standardizes and projects
continuous body-local pose/twist curves, then learns a K-means codebook whose
decoder prototypes are real fit medoids (or fit members of the selected code).
The prior is a smoothed first-order token transition model augmented only with
past motion state, seam continuity, and fit-range safety. It consumes no audio,
transcript, semantic label, target option boundary, or future target motion.

Calib selects a configuration from predeclared candidates. Test is evaluated
after freezing the selected configuration, using a fixed primary seed and four
fixed robustness seeds. Exact pose reconstruction is diagnostic only.
"""

from __future__ import annotations

from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('TG/experiments/tg_native_cue_completion/train_eval_round294b_motion_only_prior.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from gtlib.metrics.build_round294a_real_motion_options import geodesic_deg, project_so3, so3_exp, so3_log


ROOT = Path(_SRC).resolve().parents[2]
DEFAULT_ROUND294A = (
    ROOT / "outputs/tg_native_stage1/macron/round294a_real_motion_options_20260711"
)
DEFAULT_OUTPUT_DIR = (
    ROOT / "outputs/tg_native_stage1/macron/round294b_motion_only_prior_20260711"
)


@dataclass
class Codec:
    codebook_size: int
    scaler: StandardScaler
    pca: PCA
    kmeans: KMeans
    option_assignments: np.ndarray
    medoid_option_ids: np.ndarray
    cluster_members: Dict[int, np.ndarray]
    transition: np.ndarray
    unigram: np.ndarray
    fit_option_ids: np.ndarray
    fit_feature_latents: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round294a_dir", type=Path, default=DEFAULT_ROUND294A)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--context_frames", type=int, default=25)
    parser.add_argument("--feature_steps", type=int, default=16)
    parser.add_argument("--pca_components", type=int, default=24)
    parser.add_argument("--translation_metric_scale", type=float, default=45.0)
    parser.add_argument("--codebook_sizes", default="8,12,16")
    parser.add_argument("--calib_seeds", default="291,292,293")
    parser.add_argument(
        "--test_seeds",
        default=(
            "294,295,296,297,298,300,301,302,303,304,305,306,307,308,309,"
            "310,311,312,313,314,315,316,317,318,319"
        ),
    )
    parser.add_argument("--transition_alpha", type=float, default=0.5)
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


def parse_int_list(text: str) -> List[int]:
    return [int(item.strip()) for item in str(text).split(",") if item.strip()]


def resample(sequence: np.ndarray, steps: int) -> np.ndarray:
    sequence = np.asarray(sequence, dtype=np.float64)
    if sequence.shape[0] == 1:
        return np.repeat(sequence, int(steps), axis=0)
    old_axis = np.linspace(0.0, 1.0, sequence.shape[0])
    new_axis = np.linspace(0.0, 1.0, int(steps))
    return np.stack(
        [np.interp(new_axis, old_axis, sequence[:, channel]) for channel in range(sequence.shape[1])],
        axis=1,
    )


def metricize(values: np.ndarray, translation_scale: float) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return np.concatenate([np.rad2deg(array[..., :3]), float(translation_scale) * array[..., 3:]], axis=-1)


def option_feature(
    curve: np.ndarray,
    twist: np.ndarray,
    steps: int,
    translation_scale: float,
) -> np.ndarray:
    curve_metric = metricize(curve, translation_scale)
    twist_metric = metricize(twist, translation_scale)
    curve_resampled = resample(curve_metric, steps)
    twist_resampled = resample(twist_metric, steps)
    speed = np.linalg.norm(twist_metric, axis=1)
    displacement = np.linalg.norm(curve_metric, axis=1)
    summary = np.asarray(
        [
            float(curve.shape[0]) / 25.0,
            float(np.max(displacement)),
            float(displacement[-1]),
            float(np.max(speed)),
            float(np.sqrt(np.mean(speed * speed))),
            float(np.mean(speed)),
        ],
        dtype=np.float64,
    )
    return np.concatenate([curve_resampled.reshape(-1), twist_resampled.reshape(-1), summary])


def reconstruct_ground_truth(
    frame_rows: Sequence[Mapping[str, str]],
    mean_rotation: np.ndarray,
    mean_translation: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    rotations: List[np.ndarray] = []
    translations: List[np.ndarray] = []
    for expected_frame, row in enumerate(frame_rows):
        if int(row["frame"]) != expected_frame:
            raise ValueError("Round294A frame-state rows are not chronological")
        rotvec = np.asarray(
            [row["pose_rotvec_x"], row["pose_rotvec_y"], row["pose_rotvec_z"]],
            dtype=np.float64,
        )
        body_translation = np.asarray(
            [row["pose_trans_body_x"], row["pose_trans_body_y"], row["pose_trans_body_z"]],
            dtype=np.float64,
        )
        rotations.append(mean_rotation @ so3_exp(rotvec))
        translations.append(mean_translation + mean_rotation @ body_translation)
    return np.stack(rotations, axis=0), np.stack(translations, axis=0)


def trajectory_body_twists(rotations: np.ndarray, translations: np.ndarray) -> np.ndarray:
    frame_count = rotations.shape[0]
    twists = np.zeros((frame_count, 6), dtype=np.float64)
    for frame in range(1, frame_count):
        twists[frame, :3] = so3_log(rotations[frame - 1].T @ rotations[frame])
        twists[frame, 3:] = rotations[frame - 1].T @ (translations[frame] - translations[frame - 1])
    return twists


def trajectory_pose_metric(
    rotations: np.ndarray,
    translations: np.ndarray,
    mean_rotation: np.ndarray,
    mean_translation: np.ndarray,
    translation_scale: float,
) -> np.ndarray:
    rotvec = np.stack([so3_log(mean_rotation.T @ rotation) for rotation in rotations], axis=0)
    trans_body = (mean_rotation.T @ (translations - mean_translation[None, :]).T).T
    return metricize(np.concatenate([rotvec, trans_body], axis=1), translation_scale)


def context_motion_feature(
    rotations: np.ndarray,
    translations: np.ndarray,
    steps: int,
    translation_scale: float,
) -> np.ndarray:
    base_rotation = rotations[0]
    base_translation = translations[0]
    curve_rot = np.stack([so3_log(base_rotation.T @ rotation) for rotation in rotations], axis=0)
    curve_trans = (base_rotation.T @ (translations - base_translation[None, :]).T).T
    curve = np.concatenate([curve_rot, curve_trans], axis=1)
    twist = trajectory_body_twists(rotations, translations)
    return option_feature(curve, twist, steps, translation_scale)


def fit_codec(
    codebook_size: int,
    features: np.ndarray,
    split_codes: np.ndarray,
    pca_components: int,
    transition_alpha: float,
    random_state: int,
) -> Codec:
    fit_option_ids = np.flatnonzero(split_codes == 0)
    fit_features = features[fit_option_ids]
    scaler = StandardScaler().fit(fit_features)
    scaled_fit = scaler.transform(fit_features)
    components = min(int(pca_components), scaled_fit.shape[0] - 1, scaled_fit.shape[1])
    pca = PCA(n_components=components, random_state=random_state).fit(scaled_fit)
    fit_latents = pca.transform(scaled_fit)
    kmeans = KMeans(
        n_clusters=int(codebook_size),
        n_init=30,
        max_iter=500,
        random_state=random_state,
    ).fit(fit_latents)
    all_latents = pca.transform(scaler.transform(features))
    assignments = kmeans.predict(all_latents).astype(np.int64)

    medoids = np.zeros(codebook_size, dtype=np.int64)
    members: Dict[int, np.ndarray] = {}
    for token in range(codebook_size):
        local_indices = np.flatnonzero(kmeans.labels_ == token)
        if local_indices.size == 0:
            raise AssertionError(f"Empty K-means token {token}")
        distances = np.linalg.norm(fit_latents[local_indices] - kmeans.cluster_centers_[token], axis=1)
        medoids[token] = int(fit_option_ids[local_indices[int(np.argmin(distances))]])
        members[token] = fit_option_ids[local_indices]

    counts = np.full((codebook_size, codebook_size), float(transition_alpha), dtype=np.float64)
    fit_tokens = assignments[fit_option_ids]
    for previous, current in zip(fit_tokens[:-1], fit_tokens[1:]):
        counts[int(previous), int(current)] += 1.0
    transition = counts / counts.sum(axis=1, keepdims=True)
    unigram_counts = np.bincount(fit_tokens, minlength=codebook_size).astype(np.float64) + float(transition_alpha)
    unigram = unigram_counts / unigram_counts.sum()
    return Codec(
        codebook_size=codebook_size,
        scaler=scaler,
        pca=pca,
        kmeans=kmeans,
        option_assignments=assignments,
        medoid_option_ids=medoids,
        cluster_members=members,
        transition=transition,
        unigram=unigram,
        fit_option_ids=fit_option_ids,
        fit_feature_latents=fit_latents,
    )


def codec_diagnostics(
    codec: Codec,
    features: np.ndarray,
    split_codes: np.ndarray,
    curves: np.ndarray,
    twists: np.ndarray,
    lengths: np.ndarray,
    feature_steps: int,
    translation_scale: float,
) -> List[Dict[str, Any]]:
    latents = codec.pca.transform(codec.scaler.transform(features))
    rows: List[Dict[str, Any]] = []
    for split, code in (("fit", 0), ("calib", 1), ("test", 2)):
        indices = np.flatnonzero(split_codes == code)
        assigned = codec.option_assignments[indices]
        centers = codec.kmeans.cluster_centers_[assigned]
        errors = np.linalg.norm(latents[indices] - centers, axis=1)
        counts = np.bincount(assigned, minlength=codec.codebook_size).astype(np.float64)
        probabilities = counts[counts > 0] / max(float(counts.sum()), 1.0)
        perplexity = float(np.exp(-np.sum(probabilities * np.log(probabilities)))) if probabilities.size else 0.0
        curve_nmse: List[float] = []
        twist_nmse: List[float] = []
        endpoint_errors: List[float] = []
        duration_relative_errors: List[float] = []
        for option_id in indices:
            token = int(codec.option_assignments[option_id])
            medoid_id = int(codec.medoid_option_ids[token])
            target_length = int(lengths[option_id])
            medoid_length = int(lengths[medoid_id])
            target_curve = resample(
                metricize(curves[option_id, :target_length], translation_scale), feature_steps
            )
            decoded_curve = resample(
                metricize(curves[medoid_id, :medoid_length], translation_scale), feature_steps
            )
            target_twist = resample(
                metricize(twists[option_id, :target_length], translation_scale), feature_steps
            )
            decoded_twist = resample(
                metricize(twists[medoid_id, :medoid_length], translation_scale), feature_steps
            )
            curve_nmse.append(
                float(np.mean((decoded_curve - target_curve) ** 2) / max(np.mean(target_curve**2), 1.0e-6))
            )
            twist_nmse.append(
                float(np.mean((decoded_twist - target_twist) ** 2) / max(np.mean(target_twist**2), 1.0e-6))
            )
            endpoint_errors.append(float(np.linalg.norm(decoded_curve[-1] - target_curve[-1])))
            duration_relative_errors.append(
                float(abs(medoid_length - target_length) / max(target_length, 1))
            )
        rows.append(
            {
                "codebook_size": int(codec.codebook_size),
                "split": split,
                "option_count": int(indices.size),
                "quantization_l2_mean": float(np.mean(errors)),
                "quantization_l2_p95": float(np.percentile(errors, 95.0)),
                "used_tokens": int(np.count_nonzero(counts)),
                "token_perplexity": perplexity,
                "medoid_curve_nmse_mean": float(np.mean(curve_nmse)),
                "medoid_twist_nmse_mean": float(np.mean(twist_nmse)),
                "medoid_endpoint_error_mean": float(np.mean(endpoint_errors)),
                "medoid_duration_relative_error_mean": float(np.mean(duration_relative_errors)),
            }
        )
    return rows


def softmax_sample(scores: np.ndarray, rng: np.random.Generator, temperature: float) -> int:
    logits = np.asarray(scores, dtype=np.float64) / max(float(temperature), 1.0e-4)
    logits -= float(np.max(logits))
    probabilities = np.exp(np.clip(logits, -60.0, 0.0))
    probabilities /= probabilities.sum()
    return int(rng.choice(np.arange(probabilities.size), p=probabilities))


def compose_endpoint(
    rotation: np.ndarray,
    translation: np.ndarray,
    curve: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    return (
        project_so3(rotation @ so3_exp(curve[-1, :3])),
        translation + rotation @ curve[-1, 3:],
    )


def candidate_penalties(
    option_id: int,
    current_rotation: np.ndarray,
    current_translation: np.ndarray,
    previous_twist_metric: np.ndarray,
    curves: np.ndarray,
    twists: np.ndarray,
    lengths: np.ndarray,
    mean_rotation: np.ndarray,
    mean_translation: np.ndarray,
    pose_center: np.ndarray,
    pose_scale: np.ndarray,
    twist_scale: np.ndarray,
    translation_metric_scale: float,
) -> Tuple[float, float]:
    length = int(lengths[option_id])
    curve = np.asarray(curves[option_id, :length], dtype=np.float64)
    option_twists = np.asarray(twists[option_id, :length], dtype=np.float64)
    first_index = 1 if length > 1 else 0
    first_twist_metric = metricize(option_twists[first_index], translation_metric_scale)
    seam = float(np.mean(((first_twist_metric - previous_twist_metric) / twist_scale) ** 2))
    end_rotation, end_translation = compose_endpoint(current_rotation, current_translation, curve)
    end_state = trajectory_pose_metric(
        end_rotation[None, ...],
        end_translation[None, ...],
        mean_rotation,
        mean_translation,
        translation_metric_scale,
    )[0]
    standardized = (end_state - pose_center) / pose_scale
    state_risk = float(np.mean(np.maximum(np.abs(standardized) - 2.5, 0.0) ** 2))
    return seam, state_risk


def choose_option_member(
    token: int,
    codec: Codec,
    decoder_mode: str,
    current_rotation: np.ndarray,
    current_translation: np.ndarray,
    previous_twist_metric: np.ndarray,
    previous_option_id: int,
    curves: np.ndarray,
    twists: np.ndarray,
    lengths: np.ndarray,
    mean_rotation: np.ndarray,
    mean_translation: np.ndarray,
    pose_center: np.ndarray,
    pose_scale: np.ndarray,
    twist_scale: np.ndarray,
    translation_metric_scale: float,
    seam_weight: float,
    state_weight: float,
    rng: np.random.Generator,
) -> int:
    if decoder_mode == "medoid":
        return int(codec.medoid_option_ids[token])
    members = np.asarray(codec.cluster_members[token], dtype=np.int64)
    costs: List[float] = []
    for option_id in members:
        seam, state_risk = candidate_penalties(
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
            translation_metric_scale,
        )
        repetition = 0.75 if int(option_id) == int(previous_option_id) else 0.0
        costs.append(float(seam_weight) * seam + float(state_weight) * state_risk + repetition)
    costs_array = np.asarray(costs, dtype=np.float64)
    best_order = np.argsort(costs_array)[: min(4, members.size)]
    local_scores = -costs_array[best_order]
    choice = softmax_sample(local_scores, rng, temperature=0.60)
    return int(members[best_order[choice]])


def rollout_codebook_prior(
    codec: Codec,
    mode: str,
    decoder_mode: str,
    context_rotations: np.ndarray,
    context_translations: np.ndarray,
    rollout_frames: int,
    curves: np.ndarray,
    twists: np.ndarray,
    lengths: np.ndarray,
    features_steps: int,
    mean_rotation: np.ndarray,
    mean_translation: np.ndarray,
    pose_center: np.ndarray,
    pose_scale: np.ndarray,
    twist_scale: np.ndarray,
    translation_metric_scale: float,
    seam_weight: float,
    state_weight: float,
    temperature: float,
    repeat_penalty: float,
    blend_frames: int,
    seed: int,
) -> Dict[str, Any]:
    context_frames = int(context_rotations.shape[0])
    if context_translations.shape[0] != context_frames:
        raise ValueError("Rotation and translation context lengths differ")
    if int(rollout_frames) <= context_frames:
        raise ValueError("Split is shorter than context")
    rng = np.random.default_rng(int(seed))
    generated_rotations = np.empty((int(rollout_frames), 3, 3), dtype=np.float64)
    generated_translations = np.empty((int(rollout_frames), 3), dtype=np.float64)
    generated_rotations[:context_frames] = context_rotations
    generated_translations[:context_frames] = context_translations

    context_feature = context_motion_feature(
        generated_rotations[:context_frames],
        generated_translations[:context_frames],
        features_steps,
        translation_metric_scale,
    )
    context_latent = codec.pca.transform(codec.scaler.transform(context_feature[None, :]))
    previous_token = int(codec.kmeans.predict(context_latent)[0])
    previous_option_id = -1
    current_rotation = generated_rotations[context_frames - 1]
    current_translation = generated_translations[context_frames - 1]
    context_twists = trajectory_body_twists(
        generated_rotations[:context_frames], generated_translations[:context_frames]
    )
    previous_twist = context_twists[-1]
    previous_twist_metric = metricize(previous_twist, translation_metric_scale)
    same_token_run = 1
    cursor = context_frames
    token_trace: List[int] = []
    option_trace: List[int] = []
    boundary_frames: List[int] = []

    while cursor < int(rollout_frames):
        base_probabilities = (
            codec.transition[previous_token] if mode == "markov" else codec.unigram
        )
        token_scores = np.log(np.maximum(base_probabilities, 1.0e-12))
        for token in range(codec.codebook_size):
            medoid_id = int(codec.medoid_option_ids[token])
            seam, state_risk = candidate_penalties(
                medoid_id,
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
                translation_metric_scale,
            )
            token_scores[token] -= float(seam_weight) * seam + float(state_weight) * state_risk
            if token == previous_token:
                token_scores[token] -= float(repeat_penalty) * float(same_token_run)
        token = softmax_sample(token_scores, rng, temperature)
        option_id = choose_option_member(
            token,
            codec,
            decoder_mode,
            current_rotation,
            current_translation,
            previous_twist_metric,
            previous_option_id,
            curves,
            twists,
            lengths,
            mean_rotation,
            mean_translation,
            pose_center,
            pose_scale,
            twist_scale,
            translation_metric_scale,
            seam_weight,
            state_weight,
            rng,
        )
        length = int(lengths[option_id])
        phrase_twists = np.asarray(twists[option_id, 1:length], dtype=np.float64).copy()
        if phrase_twists.shape[0] == 0:
            raise AssertionError(f"Option {option_id} has no generative twist frames")
        blend_count = min(int(blend_frames), phrase_twists.shape[0])
        for blend_index in range(blend_count):
            alpha = float(blend_index + 1) / float(blend_count)
            phrase_twists[blend_index] = (
                (1.0 - alpha) * previous_twist + alpha * phrase_twists[blend_index]
            )

        boundary_frames.append(int(cursor))
        token_trace.append(int(token))
        option_trace.append(int(option_id))
        for body_twist in phrase_twists:
            if cursor >= int(rollout_frames):
                break
            next_translation = current_translation + current_rotation @ body_twist[3:]
            next_rotation = project_so3(current_rotation @ so3_exp(body_twist[:3]))
            generated_rotations[cursor] = next_rotation
            generated_translations[cursor] = next_translation
            current_rotation = next_rotation
            current_translation = next_translation
            previous_twist = body_twist
            previous_twist_metric = metricize(previous_twist, translation_metric_scale)
            cursor += 1
        same_token_run = same_token_run + 1 if token == previous_token else 1
        previous_token = token
        previous_option_id = option_id

    return {
        "rotations": generated_rotations,
        "translations": generated_translations,
        "eval_start_local": int(context_frames),
        "tokens": np.asarray(token_trace, dtype=np.int64),
        "option_ids": np.asarray(option_trace, dtype=np.int64),
        "boundaries_local": np.asarray(boundary_frames, dtype=np.int64),
    }


def fit_ar2(metric_twists: np.ndarray, ridge: float = 1.0e-2) -> Dict[str, np.ndarray]:
    values = np.asarray(metric_twists, dtype=np.float64)
    center = values.mean(axis=0)
    scale = np.maximum(values.std(axis=0), 1.0e-4)
    normalized = (values - center) / scale
    x = np.concatenate(
        [normalized[1:-1], normalized[:-2], np.ones((normalized.shape[0] - 2, 1))],
        axis=1,
    )
    y = normalized[2:]
    regularizer = float(ridge) * np.eye(x.shape[1], dtype=np.float64)
    regularizer[-1, -1] = 0.0
    weights = np.linalg.solve(x.T @ x + regularizer, x.T @ y)
    lower = np.percentile(normalized, 1.0, axis=0)
    upper = np.percentile(normalized, 99.0, axis=0)
    return {"center": center, "scale": scale, "weights": weights, "lower": lower, "upper": upper}


def rollout_ar2(
    model: Mapping[str, np.ndarray],
    context_rotations: np.ndarray,
    context_translations: np.ndarray,
    rollout_frames: int,
    translation_scale: float,
) -> Dict[str, Any]:
    context_frames = int(context_rotations.shape[0])
    if context_translations.shape[0] != context_frames or int(rollout_frames) <= context_frames:
        raise ValueError("Invalid AR2 rollout context")
    rotations = np.empty((int(rollout_frames), 3, 3), dtype=np.float64)
    translations = np.empty((int(rollout_frames), 3), dtype=np.float64)
    rotations[:context_frames] = context_rotations
    translations[:context_frames] = context_translations
    context_twists = metricize(
        trajectory_body_twists(rotations[:context_frames], translations[:context_frames]),
        translation_scale,
    )
    history = (context_twists - model["center"]) / model["scale"]
    current_rotation = rotations[context_frames - 1]
    current_translation = translations[context_frames - 1]
    for cursor in range(context_frames, int(rollout_frames)):
        x = np.concatenate([history[-1], history[-2], np.ones(1)])
        normalized = np.clip(x @ model["weights"], model["lower"], model["upper"])
        metric_twist = normalized * model["scale"] + model["center"]
        body_twist = np.concatenate(
            [np.deg2rad(metric_twist[:3]), metric_twist[3:] / float(translation_scale)]
        )
        next_translation = current_translation + current_rotation @ body_twist[3:]
        next_rotation = project_so3(current_rotation @ so3_exp(body_twist[:3]))
        rotations[cursor] = next_rotation
        translations[cursor] = next_translation
        current_rotation = next_rotation
        current_translation = next_translation
        history = np.vstack([history, normalized])
    return {
        "rotations": rotations,
        "translations": translations,
        "eval_start_local": int(context_frames),
        "tokens": np.empty(0, dtype=np.int64),
        "option_ids": np.empty(0, dtype=np.int64),
        "boundaries_local": np.empty(0, dtype=np.int64),
    }


def rollout_hold(
    context_rotations: np.ndarray,
    context_translations: np.ndarray,
    rollout_frames: int,
) -> Dict[str, Any]:
    context_frames = int(context_rotations.shape[0])
    if context_translations.shape[0] != context_frames or int(rollout_frames) <= context_frames:
        raise ValueError("Invalid hold rollout context")
    rotations = np.empty((int(rollout_frames), 3, 3), dtype=np.float64)
    translations = np.empty((int(rollout_frames), 3), dtype=np.float64)
    rotations[:context_frames] = context_rotations
    translations[:context_frames] = context_translations
    rotations[context_frames:] = rotations[context_frames - 1]
    translations[context_frames:] = translations[context_frames - 1]
    return {
        "rotations": rotations,
        "translations": translations,
        "eval_start_local": int(context_frames),
        "tokens": np.empty(0, dtype=np.int64),
        "option_ids": np.empty(0, dtype=np.int64),
        "boundaries_local": np.empty(0, dtype=np.int64),
    }


def rollout_train_replay(
    context_rotations: np.ndarray,
    context_translations: np.ndarray,
    rollout_frames: int,
    fit_rotations: np.ndarray,
    fit_translations: np.ndarray,
    seed: int,
) -> Dict[str, Any]:
    context_frames = int(context_rotations.shape[0])
    generated_count = int(rollout_frames) - context_frames
    if context_translations.shape[0] != context_frames or generated_count <= 0:
        raise ValueError("Invalid train-replay context")
    fit_twists = trajectory_body_twists(fit_rotations, fit_translations)
    max_start = fit_twists.shape[0] - generated_count
    if max_start <= 1:
        raise ValueError("Fit trajectory is too short for train replay")
    rng = np.random.default_rng(int(seed))
    source_start = int(rng.integers(1, max_start + 1))
    source_twists = fit_twists[source_start : source_start + generated_count]
    rotations = np.empty((int(rollout_frames), 3, 3), dtype=np.float64)
    translations = np.empty((int(rollout_frames), 3), dtype=np.float64)
    rotations[:context_frames] = context_rotations
    translations[:context_frames] = context_translations
    current_rotation = rotations[context_frames - 1]
    current_translation = translations[context_frames - 1]
    for offset, body_twist in enumerate(source_twists, start=context_frames):
        next_translation = current_translation + current_rotation @ body_twist[3:]
        next_rotation = project_so3(current_rotation @ so3_exp(body_twist[:3]))
        rotations[offset] = next_rotation
        translations[offset] = next_translation
        current_rotation = next_rotation
        current_translation = next_translation
    return {
        "rotations": rotations,
        "translations": translations,
        "eval_start_local": int(context_frames),
        "tokens": np.empty(0, dtype=np.int64),
        "option_ids": np.empty(0, dtype=np.int64),
        "boundaries_local": np.empty(0, dtype=np.int64),
        "source_start_fit_frame": source_start,
    }


def quantile_wasserstein_normalized(generated: np.ndarray, target: np.ndarray) -> float:
    quantiles = np.linspace(0.0, 1.0, 201)
    generated_q = np.quantile(np.asarray(generated, dtype=np.float64), quantiles)
    target_q = np.quantile(np.asarray(target, dtype=np.float64), quantiles)
    denominator = max(float(np.mean(np.abs(target_q))), 1.0e-4)
    return float(np.mean(np.abs(generated_q - target_q)) / denominator)


def spectral_distance(generated_velocity: np.ndarray, target_velocity: np.ndarray, fps: float = 25.0) -> float:
    length = min(generated_velocity.shape[0], target_velocity.shape[0])
    generated = generated_velocity[:length] - generated_velocity[:length].mean(axis=0, keepdims=True)
    target = target_velocity[:length] - target_velocity[:length].mean(axis=0, keepdims=True)
    frequencies = np.fft.rfftfreq(length, d=1.0 / fps)
    keep = (frequencies > 0.0) & (frequencies <= 4.0)
    distances: List[float] = []
    for channel in range(generated.shape[1]):
        generated_psd = np.abs(np.fft.rfft(generated[:, channel])) ** 2
        target_psd = np.abs(np.fft.rfft(target[:, channel])) ** 2
        generated_band = generated_psd[keep]
        target_band = target_psd[keep]
        if float(target_band.sum()) < 1.0e-12:
            continue
        if float(generated_band.sum()) < 1.0e-12:
            distances.append(1.0)
            continue
        generated_band /= max(float(generated_band.sum()), 1.0e-12)
        target_band /= float(target_band.sum())
        distances.append(float(0.5 * np.sum(np.abs(generated_band - target_band))))
    return float(np.mean(distances)) if distances else 0.0


def periodicity_score(speed: np.ndarray, min_lag: int = 10, max_lag: int = 150) -> float:
    values = np.asarray(speed, dtype=np.float64)
    values = values - values.mean()
    variance = float(np.dot(values, values))
    if variance < 1.0e-12:
        return 1.0
    correlations: List[float] = []
    for lag in range(min_lag, min(max_lag, values.size - 2) + 1):
        correlations.append(float(np.dot(values[:-lag], values[lag:]) / variance))
    if not correlations:
        return 0.0
    array = np.asarray(correlations, dtype=np.float64)
    return float(max(0.0, np.max(array) - np.median(array)))


def covariance_sqrt(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    return (vectors * np.sqrt(np.clip(values, 0.0, None))[None, :]) @ vectors.T


def gaussian_frechet(generated: np.ndarray, target: np.ndarray) -> float:
    generated = np.asarray(generated, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mean_g = generated.mean(axis=0)
    mean_t = target.mean(axis=0)
    covariance_g = np.cov(generated, rowvar=False) + 1.0e-6 * np.eye(generated.shape[1])
    covariance_t = np.cov(target, rowvar=False) + 1.0e-6 * np.eye(target.shape[1])
    sqrt_t = covariance_sqrt(covariance_t)
    middle = covariance_sqrt(sqrt_t @ covariance_g @ sqrt_t)
    return float(
        np.dot(mean_g - mean_t, mean_g - mean_t)
        + np.trace(covariance_g + covariance_t - 2.0 * middle)
    )


def evaluate_rollout(
    rollout: Mapping[str, Any],
    target_rotations: np.ndarray,
    target_translations: np.ndarray,
    split_start: int,
    split_end: int,
    mean_rotation: np.ndarray,
    mean_translation: np.ndarray,
    fit_pose_low: np.ndarray,
    fit_pose_high: np.ndarray,
    dynamic_center: np.ndarray,
    dynamic_scale: np.ndarray,
    translation_scale: float,
) -> Dict[str, float]:
    generated_rotations = np.asarray(rollout["rotations"], dtype=np.float64)
    generated_translations = np.asarray(rollout["translations"], dtype=np.float64)
    eval_start = int(rollout["eval_start_local"])
    target_r = target_rotations[split_start:split_end]
    target_t = target_translations[split_start:split_end]
    if generated_rotations.shape != target_r.shape or generated_translations.shape != target_t.shape:
        raise ValueError("Generated and target trajectory lengths differ")
    generated_twist = metricize(
        trajectory_body_twists(generated_rotations, generated_translations), translation_scale
    )[eval_start:]
    target_twist = metricize(trajectory_body_twists(target_r, target_t), translation_scale)[eval_start:]
    generated_acceleration = np.diff(generated_twist, axis=0, prepend=generated_twist[:1])
    target_acceleration = np.diff(target_twist, axis=0, prepend=target_twist[:1])
    generated_jerk = np.diff(generated_acceleration, axis=0, prepend=generated_acceleration[:1])
    target_jerk = np.diff(target_acceleration, axis=0, prepend=target_acceleration[:1])
    generated_speed = np.linalg.norm(generated_twist, axis=1)
    target_speed = np.linalg.norm(target_twist, axis=1)
    generated_accel_norm = np.linalg.norm(generated_acceleration, axis=1)
    target_accel_norm = np.linalg.norm(target_acceleration, axis=1)
    generated_jerk_norm = np.linalg.norm(generated_jerk, axis=1)
    target_jerk_norm = np.linalg.norm(target_jerk, axis=1)
    generated_pose = trajectory_pose_metric(
        generated_rotations[eval_start:],
        generated_translations[eval_start:],
        mean_rotation,
        mean_translation,
        translation_scale,
    )
    target_pose = trajectory_pose_metric(
        target_r[eval_start:],
        target_t[eval_start:],
        mean_rotation,
        mean_translation,
        translation_scale,
    )
    variance_ratio = float(
        np.mean(np.var(generated_twist, axis=0))
        / max(float(np.mean(np.var(target_twist, axis=0))), 1.0e-10)
    )
    pose_nmse = float(
        np.mean((generated_pose - target_pose) ** 2)
        / max(float(np.mean(np.var(target_pose, axis=0))), 1.0e-8)
    )
    oob = np.logical_or(generated_pose < fit_pose_low[None, :], generated_pose > fit_pose_high[None, :])
    dynamic_generated = np.concatenate([generated_twist, generated_acceleration], axis=1)
    dynamic_target = np.concatenate([target_twist, target_acceleration], axis=1)
    dynamic_generated = (dynamic_generated - dynamic_center) / dynamic_scale
    dynamic_target = (dynamic_target - dynamic_center) / dynamic_scale
    boundaries = np.asarray(rollout["boundaries_local"], dtype=np.int64) - eval_start
    boundaries = boundaries[(boundaries >= 0) & (boundaries < generated_accel_norm.size)]
    if boundaries.size:
        seam_acceleration_ratio = float(
            np.percentile(generated_accel_norm[boundaries], 95.0)
            / max(float(np.percentile(generated_accel_norm, 95.0)), 1.0e-6)
        )
    else:
        seam_acceleration_ratio = 0.0
    geodesic = np.asarray(
        [
            geodesic_deg(generated_rotations[eval_start + index], target_r[eval_start + index])
            for index in range(target_pose.shape[0])
        ],
        dtype=np.float64,
    )
    tokens = np.asarray(rollout["tokens"], dtype=np.int64)
    return {
        "eval_frames": int(target_pose.shape[0]),
        "finite": float(
            np.isfinite(generated_rotations).all() and np.isfinite(generated_translations).all()
        ),
        "state_nmse_diagnostic": pose_nmse,
        "rotation_geodesic_mean_deg_diagnostic": float(np.mean(geodesic)),
        "translation_l2_mean_diagnostic": float(
            np.mean(np.linalg.norm(generated_translations[eval_start:] - target_t[eval_start:], axis=1))
        ),
        "motion_variance_ratio": variance_ratio,
        "motion_variance_ratio_error": float(abs(math.log(max(variance_ratio, 1.0e-10)))),
        "speed_wasserstein_normalized": quantile_wasserstein_normalized(generated_speed, target_speed),
        "acceleration_wasserstein_normalized": quantile_wasserstein_normalized(
            generated_accel_norm, target_accel_norm
        ),
        "jerk_wasserstein_normalized": quantile_wasserstein_normalized(
            generated_jerk_norm, target_jerk_norm
        ),
        "motion_spectral_distance": spectral_distance(generated_twist, target_twist),
        "motion_feature_frechet": gaussian_frechet(dynamic_generated, dynamic_target),
        "generated_timer_score": periodicity_score(generated_speed),
        "target_timer_score": periodicity_score(target_speed),
        "timer_score_error": float(abs(periodicity_score(generated_speed) - periodicity_score(target_speed))),
        "fit_range_oob_fraction": float(np.mean(oob)),
        "seam_acceleration_ratio": seam_acceleration_ratio,
        "generated_speed_mean": float(np.mean(generated_speed)),
        "target_speed_mean": float(np.mean(target_speed)),
        "generated_speed_p95": float(np.percentile(generated_speed, 95.0)),
        "target_speed_p95": float(np.percentile(target_speed, 95.0)),
        "generated_jerk_p95": float(np.percentile(generated_jerk_norm, 95.0)),
        "target_jerk_p95": float(np.percentile(target_jerk_norm, 95.0)),
        "token_count": int(tokens.size),
        "unique_token_count": int(np.unique(tokens).size) if tokens.size else 0,
    }


def selection_objective(metrics: Mapping[str, float]) -> float:
    seam_excess = max(float(metrics["seam_acceleration_ratio"]) - 1.25, 0.0)
    return float(
        1.25 * float(metrics["motion_variance_ratio_error"])
        + 1.00 * float(metrics["speed_wasserstein_normalized"])
        + 0.60 * float(metrics["acceleration_wasserstein_normalized"])
        + 0.30 * float(metrics["jerk_wasserstein_normalized"])
        + 1.00 * float(metrics["motion_spectral_distance"])
        + 0.50 * float(metrics["timer_score_error"])
        + 4.00 * float(metrics["fit_range_oob_fraction"])
        + 0.35 * seam_excess
        + 0.05 * math.log1p(max(float(metrics["motion_feature_frechet"]), 0.0))
    )


def aggregate_rows(rows: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> Dict[str, float]:
    output: Dict[str, float] = {}
    for key in keys:
        values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        output[f"{key}_mean"] = float(np.mean(values))
        output[f"{key}_std"] = float(np.std(values))
    return output


def main() -> None:
    args = parse_args()
    round294a_dir = args.round294a_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    required = [
        round294a_dir / "round294a_real_motion_options.csv",
        round294a_dir / "round294a_option_curves.npz",
        round294a_dir / "round294a_frame_states.csv",
        round294a_dir / "round294a_split_boundaries.json",
        round294a_dir / "round294a_audit.json",
        round294a_dir / "round294a_manifest.json",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    round294a_audit = json.loads(required[4].read_text(encoding="utf-8"))
    if not bool(round294a_audit["hard_gate_pass"]):
        raise RuntimeError("Round294A hard gate did not pass")
    options = read_csv(required[0])
    frame_rows = read_csv(required[2])
    split_boundaries = json.loads(required[3].read_text(encoding="utf-8"))
    arrays = np.load(required[1])
    curves = np.asarray(arrays["pose_curves_start_relative_body_translation"], dtype=np.float64)
    twists = np.asarray(arrays["local_body_twists_first_frame_zero"], dtype=np.float64)
    lengths = np.asarray(arrays["lengths"], dtype=np.int64)
    split_codes = np.asarray(arrays["split_codes"], dtype=np.int64)
    if len(options) != curves.shape[0] or len(frame_rows) != int(split_boundaries["strict_train_frames"]):
        raise ValueError("Round294A artifact counts are inconsistent")

    mean_rotation = np.asarray(round294a_audit["fit_only_mean_pose"]["mean_rotation"], dtype=np.float64)
    mean_translation = np.asarray(round294a_audit["fit_only_mean_pose"]["mean_translation"], dtype=np.float64)
    target_rotations, target_translations = reconstruct_ground_truth(
        frame_rows, mean_rotation, mean_translation
    )
    fit_end = int(split_boundaries["fit_end_exclusive"])
    calib_end = int(split_boundaries["calib_end_exclusive"])
    strict_end = int(split_boundaries["test_end_exclusive"])
    split_ranges = {"fit": (0, fit_end), "calib": (fit_end, calib_end), "test": (calib_end, strict_end)}

    features = np.stack(
        [
            option_feature(
                curves[index, : int(lengths[index])],
                twists[index, : int(lengths[index])],
                args.feature_steps,
                args.translation_metric_scale,
            )
            for index in range(curves.shape[0])
        ],
        axis=0,
    )
    fit_pose_metric = trajectory_pose_metric(
        target_rotations[:fit_end],
        target_translations[:fit_end],
        mean_rotation,
        mean_translation,
        args.translation_metric_scale,
    )
    fit_pose_center = np.mean(fit_pose_metric, axis=0)
    fit_pose_scale = np.maximum(np.std(fit_pose_metric, axis=0), 1.0e-3)
    fit_pose_low = np.percentile(fit_pose_metric, 0.5, axis=0)
    fit_pose_high = np.percentile(fit_pose_metric, 99.5, axis=0)
    fit_twists_raw = trajectory_body_twists(target_rotations[:fit_end], target_translations[:fit_end])
    fit_twists_metric = metricize(fit_twists_raw, args.translation_metric_scale)
    twist_scale = np.maximum(np.std(fit_twists_metric, axis=0), 1.0e-3)
    fit_acceleration = np.diff(fit_twists_metric, axis=0, prepend=fit_twists_metric[:1])
    fit_dynamic = np.concatenate([fit_twists_metric, fit_acceleration], axis=1)
    dynamic_center = np.mean(fit_dynamic, axis=0)
    dynamic_scale = np.maximum(np.std(fit_dynamic, axis=0), 1.0e-3)

    codebook_sizes = parse_int_list(args.codebook_sizes)
    calib_seeds = parse_int_list(args.calib_seeds)
    test_seeds = parse_int_list(args.test_seeds)
    if not codebook_sizes or not calib_seeds or not test_seeds:
        raise ValueError("Codebook sizes and seed lists must be nonempty")
    codecs = {
        size: fit_codec(
            size,
            features,
            split_codes,
            args.pca_components,
            args.transition_alpha,
            random_state=29400 + size,
        )
        for size in codebook_sizes
    }
    codec_rows: List[Dict[str, Any]] = []
    for codec in codecs.values():
        codec_rows.extend(
            codec_diagnostics(
                codec,
                features,
                split_codes,
                curves,
                twists,
                lengths,
                args.feature_steps,
                args.translation_metric_scale,
            )
        )

    predeclared_configs: List[Dict[str, Any]] = []
    for size in codebook_sizes:
        for seam_weight in (0.35, 0.80):
            for state_weight in (1.0, 2.5):
                for temperature in (0.80, 1.00):
                    predeclared_configs.append(
                        {
                            "codebook_size": int(size),
                            "seam_weight": float(seam_weight),
                            "state_weight": float(state_weight),
                            "temperature": float(temperature),
                            "repeat_penalty": 0.35,
                            "blend_frames": 3,
                            "decoder_mode": "member",
                        }
                    )

    calib_rows: List[Dict[str, Any]] = []
    calib_start, calib_stop = split_ranges["calib"]
    for config_id, config in enumerate(predeclared_configs):
        codec = codecs[int(config["codebook_size"])]
        per_config: List[Dict[str, Any]] = []
        for seed in calib_seeds:
            rollout = rollout_codebook_prior(
                codec,
                "markov",
                str(config["decoder_mode"]),
                target_rotations[calib_start : calib_start + args.context_frames],
                target_translations[calib_start : calib_start + args.context_frames],
                calib_stop - calib_start,
                curves,
                twists,
                lengths,
                args.feature_steps,
                mean_rotation,
                mean_translation,
                fit_pose_center,
                fit_pose_scale,
                twist_scale,
                args.translation_metric_scale,
                float(config["seam_weight"]),
                float(config["state_weight"]),
                float(config["temperature"]),
                float(config["repeat_penalty"]),
                int(config["blend_frames"]),
                seed,
            )
            metrics = evaluate_rollout(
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
            row = {
                "config_id": int(config_id),
                "seed": int(seed),
                **config,
                **metrics,
                "selection_objective": selection_objective(metrics),
            }
            calib_rows.append(row)
            per_config.append(row)

    config_summaries: List[Dict[str, Any]] = []
    objective_keys = [
        "selection_objective",
        "motion_variance_ratio",
        "speed_wasserstein_normalized",
        "acceleration_wasserstein_normalized",
        "jerk_wasserstein_normalized",
        "motion_spectral_distance",
        "fit_range_oob_fraction",
        "seam_acceleration_ratio",
        "generated_timer_score",
        "unique_token_count",
    ]
    for config_id, config in enumerate(predeclared_configs):
        rows = [row for row in calib_rows if int(row["config_id"]) == config_id]
        config_summaries.append(
            {"config_id": int(config_id), **config, **aggregate_rows(rows, objective_keys)}
        )
    selected_summary = min(config_summaries, key=lambda row: float(row["selection_objective_mean"]))
    selected_config = {
        key: selected_summary[key]
        for key in (
            "config_id",
            "codebook_size",
            "seam_weight",
            "state_weight",
            "temperature",
            "repeat_penalty",
            "blend_frames",
            "decoder_mode",
        )
    }
    selected_codec = codecs[int(selected_config["codebook_size"])]

    ar2_model = fit_ar2(fit_twists_metric)
    test_start, test_stop = split_ranges["test"]
    test_rows: List[Dict[str, Any]] = []
    saved_primary: Dict[str, Any] | None = None
    for method in ("motion_markov", "iid_codebook", "medoid_markov"):
        for seed in test_seeds:
            rollout = rollout_codebook_prior(
                selected_codec,
                "iid" if method == "iid_codebook" else "markov",
                "medoid" if method == "medoid_markov" else str(selected_config["decoder_mode"]),
                target_rotations[test_start : test_start + args.context_frames],
                target_translations[test_start : test_start + args.context_frames],
                test_stop - test_start,
                curves,
                twists,
                lengths,
                args.feature_steps,
                mean_rotation,
                mean_translation,
                fit_pose_center,
                fit_pose_scale,
                twist_scale,
                args.translation_metric_scale,
                float(selected_config["seam_weight"]),
                float(selected_config["state_weight"]),
                float(selected_config["temperature"]),
                float(selected_config["repeat_penalty"]),
                int(selected_config["blend_frames"]),
                seed,
            )
            metrics = evaluate_rollout(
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
            test_rows.append(
                {
                    "method": method,
                    "seed": int(seed),
                    **metrics,
                    "selection_objective_diagnostic": selection_objective(metrics),
                }
            )
            if method == "motion_markov" and seed == test_seeds[0]:
                saved_primary = rollout

    for seed in test_seeds:
        rollout = rollout_train_replay(
            target_rotations[test_start : test_start + args.context_frames],
            target_translations[test_start : test_start + args.context_frames],
            test_stop - test_start,
            target_rotations[:fit_end],
            target_translations[:fit_end],
            seed,
        )
        metrics = evaluate_rollout(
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
        test_rows.append(
            {
                "method": "train_replay_reference",
                "seed": int(seed),
                "source_start_fit_frame": int(rollout["source_start_fit_frame"]),
                **metrics,
                "selection_objective_diagnostic": selection_objective(metrics),
            }
        )

    deterministic_rollouts = {
        "hold": rollout_hold(
            target_rotations[test_start : test_start + args.context_frames],
            target_translations[test_start : test_start + args.context_frames],
            test_stop - test_start,
        ),
        "ar2": rollout_ar2(
            ar2_model,
            target_rotations[test_start : test_start + args.context_frames],
            target_translations[test_start : test_start + args.context_frames],
            test_stop - test_start,
            args.translation_metric_scale,
        ),
    }
    for method, rollout in deterministic_rollouts.items():
        metrics = evaluate_rollout(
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
        test_rows.append(
            {
                "method": method,
                "seed": -1,
                **metrics,
                "selection_objective_diagnostic": selection_objective(metrics),
            }
        )
    if saved_primary is None:
        raise AssertionError("Primary motion-only rollout was not saved")

    aggregate_metric_keys = [
        "selection_objective_diagnostic",
        "motion_variance_ratio",
        "motion_variance_ratio_error",
        "speed_wasserstein_normalized",
        "acceleration_wasserstein_normalized",
        "jerk_wasserstein_normalized",
        "motion_spectral_distance",
        "motion_feature_frechet",
        "generated_timer_score",
        "target_timer_score",
        "timer_score_error",
        "fit_range_oob_fraction",
        "seam_acceleration_ratio",
        "state_nmse_diagnostic",
        "rotation_geodesic_mean_deg_diagnostic",
        "translation_l2_mean_diagnostic",
        "unique_token_count",
    ]
    test_summary: List[Dict[str, Any]] = []
    for method in (
        "motion_markov",
        "iid_codebook",
        "medoid_markov",
        "train_replay_reference",
        "hold",
        "ar2",
    ):
        rows = [row for row in test_rows if row["method"] == method]
        test_summary.append({"method": method, "runs": len(rows), **aggregate_rows(rows, aggregate_metric_keys)})
    summary_by_method = {row["method"]: row for row in test_summary}
    primary_rows = [row for row in test_rows if row["method"] == "motion_markov"]
    primary_mean = summary_by_method["motion_markov"]
    iid_mean = summary_by_method["iid_codebook"]
    hold_mean = summary_by_method["hold"]

    markov_by_seed = {
        int(row["seed"]): row for row in test_rows if row["method"] == "motion_markov"
    }
    iid_by_seed = {
        int(row["seed"]): row for row in test_rows if row["method"] == "iid_codebook"
    }
    paired_seeds = sorted(set(markov_by_seed) & set(iid_by_seed))
    paired_advantage = np.asarray(
        [
            float(iid_by_seed[seed]["selection_objective_diagnostic"])
            - float(markov_by_seed[seed]["selection_objective_diagnostic"])
            for seed in paired_seeds
        ],
        dtype=np.float64,
    )
    bootstrap_rng = np.random.default_rng(294_002)
    bootstrap_means = np.asarray(
        [
            bootstrap_rng.choice(paired_advantage, size=paired_advantage.size, replace=True).mean()
            for _index in range(20_000)
        ],
        dtype=np.float64,
    )
    paired_history_audit = {
        "paired_seed_count": int(paired_advantage.size),
        "markov_objective_advantage_mean": float(np.mean(paired_advantage)),
        "markov_objective_advantage_median": float(np.median(paired_advantage)),
        "markov_win_rate": float(np.mean(paired_advantage > 0.0)),
        "bootstrap_95_ci_low": float(np.percentile(bootstrap_means, 2.5)),
        "bootstrap_95_ci_high": float(np.percentile(bootstrap_means, 97.5)),
        "bootstrap_seed": 294_002,
        "bootstrap_samples": 20_000,
    }

    gate_checks = {
        "round294a_gate_passed": bool(round294a_audit["hard_gate_pass"]),
        "fit_only_codec_training": bool(np.all(split_codes[selected_codec.fit_option_ids] == 0)),
        "no_audio_or_semantic_inputs": True,
        "test_free_rollout_uses_only_initial_context": True,
        "all_primary_rollouts_finite": all(float(row["finite"]) == 1.0 for row in primary_rows),
        "nonflat_motion_variance": 0.25
        <= float(primary_mean["motion_variance_ratio_mean"])
        <= 2.50,
        "bounded_fit_range_drift": float(primary_mean["fit_range_oob_fraction_mean"]) <= 0.08,
        "bounded_jerk_distribution": float(primary_mean["jerk_wasserstein_normalized_mean"])
        <= 1.50,
        "bounded_spectral_distance": float(primary_mean["motion_spectral_distance_mean"])
        <= 0.85,
        "non_timer_collapse": float(primary_mean["generated_timer_score_mean"])
        <= max(0.45, float(primary_mean["target_timer_score_mean"]) + 0.15),
        "token_diversity": float(primary_mean["unique_token_count_mean"])
        >= max(4.0, 0.30 * float(selected_codec.codebook_size)),
        "history_prior_beats_hold": float(primary_mean["selection_objective_diagnostic_mean"])
        < float(hold_mean["selection_objective_diagnostic_mean"]),
        "history_prior_beats_iid": float(primary_mean["selection_objective_diagnostic_mean"])
        < float(iid_mean["selection_objective_diagnostic_mean"]),
        "history_prior_paired_win_rate": float(paired_history_audit["markov_win_rate"])
        >= 0.60,
        "history_prior_paired_bootstrap_ci_positive": float(
            paired_history_audit["bootstrap_95_ci_low"]
        )
        > 0.0,
    }
    hard_gate_pass = bool(all(gate_checks.values()))

    selected_codec_path = output_dir / "round294b_selected_codebook.npz"
    np.savez_compressed(
        selected_codec_path,
        scaler_mean=selected_codec.scaler.mean_,
        scaler_scale=selected_codec.scaler.scale_,
        pca_mean=selected_codec.pca.mean_,
        pca_components=selected_codec.pca.components_,
        pca_explained_variance_ratio=selected_codec.pca.explained_variance_ratio_,
        kmeans_centers=selected_codec.kmeans.cluster_centers_,
        option_assignments=selected_codec.option_assignments,
        medoid_option_ids=selected_codec.medoid_option_ids,
        transition=selected_codec.transition,
        unigram=selected_codec.unigram,
        fit_option_ids=selected_codec.fit_option_ids,
    )
    primary_path = output_dir / "round294b_primary_test_rollout.npz"
    np.savez_compressed(
        primary_path,
        rotations=saved_primary["rotations"],
        translations=saved_primary["translations"],
        tokens=saved_primary["tokens"],
        option_ids=saved_primary["option_ids"],
        boundaries_local=saved_primary["boundaries_local"],
        split_start=np.asarray([test_start], dtype=np.int64),
        split_end=np.asarray([test_stop], dtype=np.int64),
        context_frames=np.asarray([args.context_frames], dtype=np.int64),
        seed=np.asarray([test_seeds[0]], dtype=np.int64),
    )
    codec_metrics_path = output_dir / "round294b_codec_metrics.csv"
    calib_path = output_dir / "round294b_calib_sweep.csv"
    calib_summary_path = output_dir / "round294b_calib_config_summary.csv"
    test_metrics_path = output_dir / "round294b_test_metrics.csv"
    test_summary_path = output_dir / "round294b_test_summary.csv"
    selected_config_path = output_dir / "round294b_selected_config.json"
    audit_path = output_dir / "round294b_audit.json"
    write_csv(codec_metrics_path, codec_rows)
    write_csv(calib_path, calib_rows)
    write_csv(calib_summary_path, sorted(config_summaries, key=lambda row: row["selection_objective_mean"]))
    write_csv(test_metrics_path, test_rows)
    write_csv(test_summary_path, test_summary)
    write_json(
        selected_config_path,
        {
            "selected_from_split": "calib",
            "selection_rule": "minimum mean predeclared distributional objective across fixed calib seeds",
            "selected_config": selected_config,
            "selected_calib_summary": selected_summary,
            "predeclared_candidate_count": len(predeclared_configs),
            "calib_seeds": calib_seeds,
            "test_seeds_frozen_after_selection": test_seeds,
        },
    )
    audit = {
        "schema_version": "round294b_motion_only_prior_audit_v1",
        "hard_gate_pass": hard_gate_pass,
        "gate_checks": gate_checks,
        "selected_config": selected_config,
        "selected_calib_summary": selected_summary,
        "test_summary": test_summary,
        "paired_history_vs_iid_audit": paired_history_audit,
        "protocol": {
            "codec_fit_split": "fit",
            "configuration_selection_split": "calib",
            "final_reporting_split": "test",
            "context_frames": int(args.context_frames),
            "test_target_options_used_at_inference": False,
            "test_target_durations_used_at_inference": False,
            "test_target_phases_used_at_inference": False,
            "audio_features_used": False,
            "semantic_features_used": False,
            "qwen_used": False,
            "primary_seed": int(test_seeds[0]),
            "robustness_seeds": test_seeds,
            "right_censored_final_transition_scored": False,
        },
        "metric_roles": {
            "primary": [
                "motion_variance_ratio_error",
                "speed_wasserstein_normalized",
                "acceleration_wasserstein_normalized",
                "jerk_wasserstein_normalized",
                "motion_spectral_distance",
                "motion_feature_frechet",
                "generated_timer_score",
                "fit_range_oob_fraction",
                "seam_acceleration_ratio",
            ],
            "diagnostic_only": [
                "state_nmse_diagnostic",
                "rotation_geodesic_mean_deg_diagnostic",
                "translation_l2_mean_diagnostic",
            ],
        },
        "claim_boundary": (
            "Passing Round294B demonstrates a real fit-only motion prior can sustain bounded, non-flat, "
            "continuous free rollout. It does not demonstrate audio, prosody, or semantic control."
        ),
    }
    write_json(audit_path, audit)
    output_paths = [
        selected_codec_path,
        primary_path,
        codec_metrics_path,
        calib_path,
        calib_summary_path,
        test_metrics_path,
        test_summary_path,
        selected_config_path,
        audit_path,
    ]
    manifest = {
        "schema_version": "round294b_motion_only_prior_manifest_v1",
        "hard_gate_pass": hard_gate_pass,
        "script": str(Path(_SRC).resolve()),
        "inputs": {path.name: {"path": str(path), "sha256": sha256_file(path)} for path in required},
        "explicitly_excluded_inputs": [
            "audio features",
            "prosody features",
            "ASR/Qwen semantic features",
            "test option boundaries during rollout",
            "test option durations during rollout",
            "test phase labels during rollout",
        ],
        "configuration": vars(args),
        "outputs": {path.name: sha256_file(path) for path in output_paths},
    }
    write_json(output_dir / "round294b_manifest.json", manifest)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "hard_gate_pass": hard_gate_pass,
                "selected_config": selected_config,
                "gate_checks": gate_checks,
                "test_summary": test_summary,
            },
            indent=2,
            default=json_default,
        )
    )
    if not hard_gate_pass:
        raise SystemExit("Round294B hard gate failed; audit before changing the method")


if __name__ == "__main__":
    main()

"""Build a leakage-controlled TG-native cue dataset artifact.

This is Stage 1 Worker A code. It does not modify TalkingGaussian renderer,
training scripts, checkpoints, or source scene files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

import numpy as np
import pandas as pd
import torch


AU_COLUMNS = ("AU01_r", "AU04_r", "AU05_r", "AU06_r", "AU07_r", "AU45_r")
AU_NAMES = ("AU01", "AU04", "AU05", "AU06", "AU07", "AU45")
FPS = 25.0
EPS = 1.0e-6


def set_reproducibility(seed: int) -> Dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.set_float32_matmul_precision("highest")
        matmul_precision = torch.get_float32_matmul_precision()
    except Exception:
        matmul_precision = "unavailable"
    return {
        "python_seed": seed,
        "numpy_seed": seed,
        "torch_cpu_seed": seed,
        "torch_cuda_seed": seed,
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "torch_deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "torch_float32_matmul_precision": matmul_precision,
        "dataloader_worker_seed_policy": "not_used_dataset_builder",
        "so3_fp32_deterministic_reduction": True,
        "nondeterministic_ops": [],
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, default=json_default) + "\n",
        encoding="utf-8",
    )


def stable_json_hash(data: Mapping[str, Any]) -> str:
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), default=json_default).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def strip_column_map(columns: Iterable[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for name in columns:
        out[str(name).strip()] = str(name)
    return out


def load_au6(path: Path) -> Tuple[np.ndarray, Dict[str, str]]:
    df = pd.read_csv(path)
    key_map = strip_column_map(df.columns)
    missing = [name for name in AU_COLUMNS if name not in key_map]
    if missing:
        raise KeyError(f"Missing AU columns in {path}: {missing}")
    arrays = []
    resolved: Dict[str, str] = {}
    for name in AU_COLUMNS:
        actual = key_map[name]
        resolved[name] = actual
        values = df[actual].to_numpy(dtype=np.float32)
        if name == "AU45_r":
            values = np.clip(values, 0.0, 2.0)
        arrays.append(values[:, None])
    return np.concatenate(arrays, axis=1).astype(np.float32), resolved


def euler_to_rotmat(euler: np.ndarray) -> np.ndarray:
    euler = np.asarray(euler, dtype=np.float64)
    theta = euler[:, 0]
    phi = euler[:, 1]
    psi = euler[:, 2]
    n = euler.shape[0]
    one = np.ones(n, dtype=np.float64)
    zero = np.zeros(n, dtype=np.float64)

    rot_x = np.stack(
        [
            np.stack([one, zero, zero], axis=1),
            np.stack([zero, np.cos(theta), -np.sin(theta)], axis=1),
            np.stack([zero, np.sin(theta), np.cos(theta)], axis=1),
        ],
        axis=1,
    )
    rot_y = np.stack(
        [
            np.stack([np.cos(phi), zero, np.sin(phi)], axis=1),
            np.stack([zero, one, zero], axis=1),
            np.stack([-np.sin(phi), zero, np.cos(phi)], axis=1),
        ],
        axis=1,
    )
    rot_z = np.stack(
        [
            np.stack([np.cos(psi), np.sin(psi), zero], axis=1),
            np.stack([-np.sin(psi), np.cos(psi), zero], axis=1),
            np.stack([zero, zero, one], axis=1),
        ],
        axis=1,
    )
    return (rot_x @ (rot_y @ rot_z)).astype(np.float32)


def project_so3(rot: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(rot.astype(np.float64))
    out = u @ vt
    if np.linalg.det(out) < 0:
        u[:, -1] *= -1
        out = u @ vt
    return out.astype(np.float32)


def geodesic_angle(rot_a: np.ndarray, rot_b: np.ndarray) -> np.ndarray:
    rel = np.matmul(np.swapaxes(rot_a, -1, -2), rot_b)
    tr = np.trace(rel, axis1=-2, axis2=-1)
    cos = np.clip((tr - 1.0) * 0.5, -1.0, 1.0)
    return np.arccos(cos).astype(np.float32)


def so3_log(rot: np.ndarray) -> np.ndarray:
    rot = np.asarray(rot, dtype=np.float64)
    tr = np.trace(rot, axis1=-2, axis2=-1)
    cos_theta = np.clip((tr - 1.0) * 0.5, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    vee = np.stack(
        [
            rot[..., 2, 1] - rot[..., 1, 2],
            rot[..., 0, 2] - rot[..., 2, 0],
            rot[..., 1, 0] - rot[..., 0, 1],
        ],
        axis=-1,
    )
    out = np.zeros_like(vee, dtype=np.float64)
    small = theta < 1.0e-5
    regular = ~small
    if np.any(small):
        out[small] = 0.5 * vee[small]
    if np.any(regular):
        denom = 2.0 * np.sin(theta[regular])
        denom = np.where(np.abs(denom) < 1.0e-8, np.sign(denom) * 1.0e-8, denom)
        out[regular] = (theta[regular] / denom)[:, None] * vee[regular]
    return out.astype(np.float32)


def rot6d_from_rotmat(rot: np.ndarray) -> np.ndarray:
    return rot[:, :, :2].transpose(0, 2, 1).reshape(rot.shape[0], 6).astype(np.float32)


def split_local_unwrap(euler: np.ndarray, split_indices: Mapping[str, np.ndarray]) -> np.ndarray:
    out = euler.copy().astype(np.float32)
    for indices in split_indices.values():
        if len(indices):
            out[indices] = np.unwrap(euler[indices], axis=0).astype(np.float32)
    return out


def diff_split_local(values: np.ndarray, split_indices: Mapping[str, np.ndarray], fps: float = FPS) -> np.ndarray:
    out = np.zeros_like(values, dtype=np.float32)
    for indices in split_indices.values():
        if len(indices) > 1:
            out[indices[1:]] = (values[indices[1:]] - values[indices[:-1]]) * float(fps)
    return out


def wrapped_diff_split_local(euler: np.ndarray, split_indices: Mapping[str, np.ndarray], fps: float = FPS) -> np.ndarray:
    out = np.zeros_like(euler, dtype=np.float32)
    for indices in split_indices.values():
        if len(indices) > 1:
            delta = euler[indices[1:]] - euler[indices[:-1]]
            delta = (delta + np.pi) % (2.0 * np.pi) - np.pi
            out[indices[1:]] = delta * float(fps)
    return out


def so3_delta_split_local(rot: np.ndarray, split_indices: Mapping[str, np.ndarray]) -> np.ndarray:
    out = np.zeros((rot.shape[0], 3), dtype=np.float32)
    for indices in split_indices.values():
        if len(indices) > 1:
            rel = np.matmul(np.swapaxes(rot[indices[:-1]], -1, -2), rot[indices[1:]])
            out[indices[1:]] = so3_log(rel)
    return out


def second_diff_split_local(values: np.ndarray, split_indices: Mapping[str, np.ndarray], fps: float = FPS) -> np.ndarray:
    return diff_split_local(values, split_indices, fps=fps)


def load_transforms(scene_dir: Path) -> Dict[int, np.ndarray]:
    frames: Dict[int, np.ndarray] = {}
    for name in ("transforms_train.json", "transforms_val.json"):
        path = scene_dir / name
        data = json.loads(path.read_text(encoding="utf-8"))
        for frame in data["frames"]:
            img_id = int(frame["img_id"])
            if img_id in frames:
                raise ValueError(f"Duplicate img_id {img_id} in transform json files")
            frames[img_id] = np.asarray(frame["transform_matrix"], dtype=np.float32)
    return frames


def load_split_ids(scene_dir: Path, n_frames: int) -> Dict[str, np.ndarray]:
    train = json.loads((scene_dir / "transforms_train.json").read_text(encoding="utf-8"))["frames"]
    val = json.loads((scene_dir / "transforms_val.json").read_text(encoding="utf-8"))["frames"]
    tg_train = np.asarray([int(f["img_id"]) for f in train], dtype=np.int64)
    tg_val = np.asarray([int(f["img_id"]) for f in val], dtype=np.int64)
    if len(tg_train) + len(tg_val) != n_frames:
        raise ValueError(f"Transform frame count {len(tg_train)+len(tg_val)} != track frame count {n_frames}")
    strict_cut = int(len(tg_train) * 0.7)
    return {
        "tg_train": tg_train,
        "tg_val": tg_val,
        "strict_train": tg_train[:strict_cut],
        "strict_val": tg_train[strict_cut:],
        "strict_test": tg_val,
    }


def make_split_labels(n_frames: int, split_ids: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    tg_split = np.full(n_frames, "none", dtype="<U12")
    strict_split = np.full(n_frames, "none", dtype="<U12")
    tg_split[split_ids["tg_train"]] = "train"
    tg_split[split_ids["tg_val"]] = "val"
    strict_split[split_ids["strict_train"]] = "train"
    strict_split[split_ids["strict_val"]] = "val"
    strict_split[split_ids["strict_test"]] = "test"
    if np.any(tg_split == "none") or np.any(strict_split == "none"):
        raise ValueError("Some frames are not assigned to a split")
    return tg_split, strict_split


def boundary_masks(n_frames: int, split_ids: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    residual = np.ones(n_frames, dtype=np.bool_)
    accel = np.ones(n_frames, dtype=np.bool_)
    jerk = np.ones(n_frames, dtype=np.bool_)
    boundary = np.ones(n_frames, dtype=np.bool_)
    for key in ("strict_train", "strict_val", "strict_test"):
        idx = split_ids[key]
        if len(idx):
            residual[idx[:1]] = False
            accel[idx[:2]] = False
            jerk[idx[:3]] = False
            boundary[idx[:3]] = False
    return {
        "residual_valid_mask": residual,
        "acceleration_valid_mask": accel,
        "jerk_valid_mask": jerk,
        "boundary_valid_mask": boundary,
    }


def reconstruct_transforms(euler: np.ndarray, trans_raw: np.ndarray) -> np.ndarray:
    rot = euler_to_rotmat(euler)
    rot_inv = np.swapaxes(rot, 1, 2)
    trans_render = trans_raw.astype(np.float32) / 10.0
    trans_inv = -np.matmul(rot_inv, trans_render[:, :, None])[:, :, 0]
    pose = np.tile(np.eye(4, dtype=np.float32), (euler.shape[0], 1, 1))
    pose[:, :3, :3] = rot_inv
    pose[:, :3, 3] = trans_inv
    return pose


def transform_check(scene_dir: Path, reconstructed: np.ndarray) -> Dict[str, Any]:
    json_frames = load_transforms(scene_dir)
    img_ids = np.asarray(sorted(json_frames.keys()), dtype=np.int64)
    json_pose = np.stack([json_frames[int(i)] for i in img_ids], axis=0)
    pred_pose = reconstructed[img_ids]
    rot_err = geodesic_angle(pred_pose[:, :3, :3], json_pose[:, :3, :3])
    trans_abs = np.linalg.norm(pred_pose[:, :3, 3] - json_pose[:, :3, 3], axis=1)
    trans_den = np.maximum(np.linalg.norm(json_pose[:, :3, 3], axis=1), EPS)
    trans_rel = trans_abs / trans_den
    matrix_abs = np.max(np.abs(pred_pose - json_pose), axis=(1, 2))
    rotation_threshold = 1.0e-3
    translation_abs_threshold = 1.0e-5
    matrix_abs_threshold = 1.0e-5
    return {
        "num_frames_checked": int(len(img_ids)),
        "img_id_min": int(img_ids.min()),
        "img_id_max": int(img_ids.max()),
        "rotation_geodesic_max": float(rot_err.max()),
        "rotation_geodesic_mean": float(rot_err.mean()),
        "translation_abs_max": float(trans_abs.max()),
        "translation_abs_mean": float(trans_abs.mean()),
        "translation_rel_max": float(trans_rel.max()),
        "translation_rel_mean": float(trans_rel.mean()),
        "matrix_abs_max": float(matrix_abs.max()),
        "pass": bool(
            rot_err.max() < rotation_threshold
            and trans_abs.max() < translation_abs_threshold
            and matrix_abs.max() < matrix_abs_threshold
        ),
        "rotation_geodesic_threshold": rotation_threshold,
        "translation_abs_threshold": translation_abs_threshold,
        "matrix_abs_threshold": matrix_abs_threshold,
        "note": "Geodesic error is reported, but matrix_abs guards exact TG JSON reconstruction because float32 near-identity acos can amplify tiny matrix differences.",
    }


def train_mean_rotation(rot: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    return project_so3(rot[train_idx].astype(np.float64).mean(axis=0))


def basic_stats(values: np.ndarray) -> Dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": np.mean(arr, axis=0),
        "std": np.std(arr, axis=0),
        "min": np.min(arr, axis=0),
        "max": np.max(arr, axis=0),
    }


def dynamic_energy(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    return np.mean(arr * arr, axis=0)


def outside_train_envelope(values: np.ndarray, train_idx: np.ndarray, eval_idx: np.ndarray) -> float:
    train = np.asarray(values[train_idx], dtype=np.float64)
    eval_values = np.asarray(values[eval_idx], dtype=np.float64)
    lo = np.percentile(train, 1, axis=0)
    hi = np.percentile(train, 99, axis=0)
    outside = (eval_values < lo) | (eval_values > hi)
    return float(outside.mean())


def quality_report(
    au6: np.ndarray,
    rotmat: np.ndarray,
    trans_raw: np.ndarray,
    omega_so3: np.ndarray,
    vel_trans_raw: np.ndarray,
    au_residual: np.ndarray,
    split_ids: Mapping[str, np.ndarray],
) -> Dict[str, Any]:
    train_idx = split_ids["strict_train"]
    mean_rot = train_mean_rotation(rotmat, train_idx)
    rot_dist = geodesic_angle(np.broadcast_to(mean_rot[None], rotmat.shape), rotmat)[:, None]
    groups = {
        "AU6": au6,
        "rotation_geodesic_from_train_mean": rot_dist,
        "trans_raw": trans_raw,
        "omega_so3": omega_so3,
        "vel_trans_raw": vel_trans_raw,
    }
    report: Dict[str, Any] = {
        "fps": FPS,
        "splits": {},
        "outside_train_1_99_percentile": {},
    }
    for split in ("strict_train", "strict_val", "strict_test"):
        idx = split_ids[split]
        report["splits"][split] = {
            "num_frames": int(len(idx)),
            "start_frame": int(idx[0]),
            "end_frame": int(idx[-1]),
            "groups": {name: basic_stats(values[idx]) for name, values in groups.items()},
            "dynamic_energy": {
                "AU_residual": dynamic_energy(au_residual[idx]),
                "omega_so3": dynamic_energy(omega_so3[idx]),
                "vel_trans_raw": dynamic_energy(vel_trans_raw[idx]),
            },
            "start_pose": {
                "trans_raw": trans_raw[idx[0]],
                "rotation_geodesic_from_train_mean": float(rot_dist[idx[0], 0]),
            },
            "end_pose": {
                "trans_raw": trans_raw[idx[-1]],
                "rotation_geodesic_from_train_mean": float(rot_dist[idx[-1], 0]),
            },
        }
        if split != "strict_train":
            report["outside_train_1_99_percentile"][split] = {
                name: outside_train_envelope(values, train_idx, idx) for name, values in groups.items()
            }
    return report


def normalizer_payload(
    cue_npz_hash: str,
    split_ids: Mapping[str, np.ndarray],
    state12: np.ndarray,
    state15: np.ndarray,
    velocity12: np.ndarray,
    au6: np.ndarray,
    omega_so3: np.ndarray,
    vel_trans_raw: np.ndarray,
) -> Dict[str, Any]:
    train_idx = split_ids["strict_train"]

    def stats(values: np.ndarray) -> Dict[str, Any]:
        train = np.asarray(values[train_idx], dtype=np.float64)
        return {
            "mean": train.mean(axis=0).astype(np.float32),
            "std": np.maximum(train.std(axis=0).astype(np.float32), EPS),
            "p01": np.percentile(train, 1, axis=0).astype(np.float32),
            "p99": np.percentile(train, 99, axis=0).astype(np.float32),
        }

    payload = {
        "normalizer_version": "tg_native_stage1_v1",
        "created_from_split": "strict_train",
        "source_cue_arrays_sha256": cue_npz_hash,
        "strict_train_indices": split_ids["strict_train"],
        "eps": EPS,
        "state12_model": stats(state12),
        "state15_so3": stats(state15),
        "velocity12_so3": stats(velocity12),
        "velocity9_so3": {
            "deprecated_alias_for": "velocity12_so3",
            **stats(velocity12),
        },
        "AU6": stats(au6),
        "omega_so3": stats(omega_so3),
        "vel_trans_raw": stats(vel_trans_raw),
    }
    payload["normalizer_snapshot_hash"] = stable_json_hash(payload)
    return payload


def metric_registry() -> Dict[str, Any]:
    higher_is_better = {
        "blink_onset_f1_tol2",
        "turning_point_f1",
        "lagged_audio_motion_xcorr_peak",
        "audio_motion_coherence",
        "phase_randomized_audio_gain",
        "phase_shuffled_motion_rejection",
        "cross_scale_temporal_rejection",
        "temporal_capacity_parity_pass",
    }
    diagnostic_only = {
        "motion_feature_frechet",
        "lagged_audio_motion_xcorr_peak",
        "lag_at_peak_frames",
        "audio_motion_coherence",
        "desync_sweep_auc",
        "phase_randomized_audio_gain",
        "phase_shuffled_motion_rejection",
        "cross_scale_temporal_rejection",
        "long_horizon_representation_drift_error",
        "temporal_capacity_parity_pass",
    }

    def entry(name: str, role: str, split: str, gate_bearing: bool) -> Dict[str, Any]:
        return {
            "role": role,
            "split": split,
            "gate_bearing": gate_bearing,
            "formula_version": "stage1_v1",
            "direction": "higher" if name in higher_is_better else "lower",
            "mask_policy": "strict boundary/residual/jerk masks from cue artifact as applicable",
            "diagnostic_only": bool(name in diagnostic_only and not gate_bearing),
        }

    validation_gate = [
        "state_nmse",
        "au_state_nmse",
        "pose_state_nmse",
        "expr5_dynamic_mae",
        "blink_onset_f1_tol2",
        "rotation_geodesic_mae",
        "trans_raw_mae",
        "pose_velocity_mae",
        "pose_drift_3s",
        "pose_jerk",
        "motion_spectral_distance",
        "motion_variance_ratio_error",
        "pose_energy_spectrum_slope_error",
        "phase_shuffled_motion_rejection",
        "cross_scale_temporal_rejection",
    ]
    training_log = [
        "loss_total",
        "loss_state",
        "loss_dynamic",
        "loss_blink",
        "grad_norm_AU",
        "grad_norm_omega_so3",
        "grad_norm_vel_trans_raw",
        "peak_gpu_memory",
    ]
    final_report = validation_gate + [
        "desync_sweep_auc",
        "phase_randomized_audio_gain",
        "lagged_audio_motion_xcorr_peak",
        "lag_at_peak_frames",
        "audio_motion_coherence",
        "long_horizon_representation_drift_error",
    ]

    metrics: Dict[str, Dict[str, Any]] = {}
    for name in training_log:
        metrics[name] = entry(name, "training_log_metric", "train", False)
    for name in validation_gate:
        metrics[name] = entry(name, "validation_gate_metric", "strict_val", True)
    for name in final_report:
        metrics.setdefault(name, entry(name, "final_report_metric", "strict_test", False))
    return {
        "metric_registry_version": "stage1_v1",
        "frozen_before_training": True,
        "coherence": {
            "formula": "magnitude_squared_coherence",
            "window_length": 128,
            "hop_length": 64,
            "window": "hann",
            "bands_hz_25fps": {"low": [0.1, 1.0], "mid": [1.0, 4.0], "high": [4.0, 12.5]},
            "default_pairs": [
                "energy_vs_AU_residual_energy",
                "f0_vs_omega_so3_norm",
                "voicing_vs_vel_trans_raw_norm",
            ],
        },
        "metrics": metrics,
    }


def write_frame_table(path: Path, n_frames: int, tg_split: np.ndarray, strict_split: np.ndarray, masks: Mapping[str, np.ndarray]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "frame_idx",
                "img_id",
                "tg_split",
                "strict_split",
                "boundary_valid",
                "residual_valid",
                "acceleration_valid",
                "jerk_valid",
            ]
        )
        for i in range(n_frames):
            writer.writerow(
                [
                    i,
                    i,
                    tg_split[i],
                    strict_split[i],
                    int(masks["boundary_valid_mask"][i]),
                    int(masks["residual_valid_mask"][i]),
                    int(masks["acceleration_valid_mask"][i]),
                    int(masks["jerk_valid_mask"][i]),
                ]
            )


def audio_reports(scene_dir: Path, out_dir: Path, n_frames: int) -> Tuple[str | None, str | None]:
    aud = scene_dir / "aud.wav"
    aud_hu = scene_dir / "aud_hu.npy"
    if not aud_hu.exists():
        return None, None
    features = np.load(aud_hu)
    feature_hash = sha256_file(aud_hu)
    source_hash = sha256_file(aud) if aud.exists() else None
    extraction_manifest = {
        "feature_extraction_manifest_version": "stage1_v1",
        "extractor": "TalkingGaussian data_utils/hubert.py",
        "feature_file": str(aud_hu),
        "feature_sha256": feature_hash,
        "source_wav": str(aud) if aud.exists() else None,
        "source_wav_sha256": source_hash,
        "feature_shape": list(features.shape),
        "feature_dtype": str(features.dtype),
        "extraction_scope": "existing_full_wav_artifact",
        "model_context": "HuBERT transformer features; treat as global/bidirectional context for Stage 1 claims",
        "tg_loader_context": "dataset_readers.get_audio_features(att_mode=2) uses frames [t-4, t+3] after feature extraction",
        "left_context_frames": 4,
        "right_context_frames": 3,
        "lookahead_frames": 4,
        "claim_scope": "development_upper_bound",
        "split_boundary_policy": "existing artifact; downstream windows must clip/pad within strict split",
        "global_context_risk": True,
    }
    extraction_manifest["feature_extraction_manifest_hash"] = stable_json_hash(extraction_manifest)
    extraction_path = out_dir / "feature_extraction_manifest.json"
    write_json(extraction_path, extraction_manifest)

    alignment = {
        "audio_alignment_report_version": "stage1_v1",
        "feature_file": str(aud_hu),
        "feature_sha256": feature_hash,
        "feature_shape": list(features.shape),
        "video_fps": FPS,
        "num_video_frames": n_frames,
        "num_feature_frames": int(features.shape[0]),
        "mapping_method": "one HuBERT feature row per TG video frame",
        "frame_center_time_formula": "t_frame = (frame_idx + 0.5) / video_fps",
        "feature_center_time_formula": "approximated as same frame center for existing TG aud_hu.npy",
        "feature_extraction_manifest": str(extraction_path),
        "feature_extraction_manifest_hash": extraction_manifest["feature_extraction_manifest_hash"],
        "lookahead_frames": 4,
        "claim_scope": "development_upper_bound",
        "sample_mappings": [
            {
                "frame_idx": int(i),
                "feature_idx": int(i),
                "t_frame": float((i + 0.5) / FPS),
            }
            for i in [0, min(1, n_frames - 1), n_frames // 2, n_frames - 1]
        ],
    }
    alignment["audio_alignment_report_hash"] = stable_json_hash(alignment)
    alignment_path = out_dir / "audio_alignment_report.json"
    write_json(alignment_path, alignment)
    return str(alignment_path), str(extraction_path)


def build(scene_dir: Path, out_dir: Path, seed: int) -> None:
    reproducibility = set_reproducibility(seed)

    out_dir.mkdir(parents=True, exist_ok=True)

    track_path = scene_dir / "track_params.pt"
    au_path = scene_dir / "au.csv"
    if not track_path.exists():
        raise FileNotFoundError(track_path)
    if not au_path.exists():
        raise FileNotFoundError(au_path)

    track = torch.load(track_path, map_location="cpu")
    euler_raw = track["euler"].detach().cpu().numpy().astype(np.float32)
    trans_raw = track["trans"].detach().cpu().numpy().astype(np.float32)
    focal = track["focal"].detach().cpu().numpy().astype(np.float32)
    n_frames = int(euler_raw.shape[0])
    au6, au_column_map = load_au6(au_path)
    if au6.shape[0] != n_frames:
        raise ValueError(f"AU frame count {au6.shape[0]} != track frame count {n_frames}")

    split_ids = load_split_ids(scene_dir, n_frames)
    strict_splits = {k: split_ids[k] for k in ("strict_train", "strict_val", "strict_test")}
    tg_split, strict_split = make_split_labels(n_frames, split_ids)
    masks = boundary_masks(n_frames, split_ids)

    euler_cont = split_local_unwrap(euler_raw, strict_splits)
    rotmat_raw = euler_to_rotmat(euler_raw)
    rot6d = rot6d_from_rotmat(rotmat_raw)
    so3_log_delta = so3_delta_split_local(rotmat_raw, strict_splits)
    omega_so3 = so3_log_delta * FPS
    vel_trans_raw = diff_split_local(trans_raw, strict_splits, fps=FPS)
    au_residual = diff_split_local(au6, strict_splits, fps=1.0)
    euler_velocity_wrapped = wrapped_diff_split_local(euler_raw, strict_splits, fps=FPS)
    pose_velocity6 = np.concatenate([euler_velocity_wrapped, vel_trans_raw], axis=1).astype(np.float32)
    pose_acceleration6 = second_diff_split_local(pose_velocity6, strict_splits, fps=FPS)
    pose_jerk6 = second_diff_split_local(pose_acceleration6, strict_splits, fps=FPS)

    state12_model = np.concatenate([au6, euler_cont, trans_raw], axis=1).astype(np.float32)
    state15_so3 = np.concatenate([au6, rot6d, trans_raw], axis=1).astype(np.float32)
    velocity12_so3 = np.concatenate([au_residual, omega_so3, vel_trans_raw], axis=1).astype(np.float32)
    trans_render = (trans_raw / 10.0).astype(np.float32)

    reconstructed = reconstruct_transforms(euler_raw, trans_raw)
    transform_report = transform_check(scene_dir, reconstructed)
    if not transform_report["pass"]:
        raise RuntimeError(f"Transform reconstruction failed: {transform_report}")

    cue_npz_path = out_dir / "cue_arrays.npz"
    np.savez_compressed(
        cue_npz_path,
        frame_ids=np.arange(n_frames, dtype=np.int64),
        AU6=au6,
        euler_raw=euler_raw,
        euler_cont=euler_cont,
        trans_raw=trans_raw,
        trans_render=trans_render,
        rotmat_raw=rotmat_raw,
        rot6d=rot6d,
        so3_log_delta=so3_log_delta,
        omega_so3=omega_so3,
        vel_trans_raw=vel_trans_raw,
        au_residual=au_residual,
        state12_model=state12_model,
        state15_so3=state15_so3,
        velocity12_so3=velocity12_so3,
        velocity9_so3=velocity12_so3,
        pose_velocity6=pose_velocity6,
        pose_acceleration6=pose_acceleration6,
        pose_jerk6=pose_jerk6,
        tg_split=tg_split,
        strict_split=strict_split,
        strict_train_idx=split_ids["strict_train"],
        strict_val_idx=split_ids["strict_val"],
        strict_test_idx=split_ids["strict_test"],
        tg_train_idx=split_ids["tg_train"],
        tg_val_idx=split_ids["tg_val"],
        boundary_valid_mask=masks["boundary_valid_mask"],
        residual_valid_mask=masks["residual_valid_mask"],
        acceleration_valid_mask=masks["acceleration_valid_mask"],
        jerk_valid_mask=masks["jerk_valid_mask"],
        focal=focal,
    )
    cue_npz_hash = sha256_file(cue_npz_path)

    normalizer = normalizer_payload(
        cue_npz_hash,
        split_ids,
        state12_model,
        state15_so3,
        velocity12_so3,
        au6,
        omega_so3,
        vel_trans_raw,
    )
    write_json(out_dir / "normalizer_train.json", normalizer)

    metric = metric_registry()
    metric["normalizer_snapshot_hash"] = normalizer["normalizer_snapshot_hash"]
    metric["metric_registry_hash"] = stable_json_hash(metric)
    write_json(out_dir / "metric_registry.json", metric)

    write_frame_table(out_dir / "frame_table.csv", n_frames, tg_split, strict_split, masks)
    audio_alignment_path, feature_manifest_path = audio_reports(scene_dir, out_dir, n_frames)

    quality = quality_report(au6, rotmat_raw, trans_raw, omega_so3, vel_trans_raw, au_residual, split_ids)
    quality["normalizer_snapshot_hash"] = normalizer["normalizer_snapshot_hash"]
    quality["cue_arrays_sha256"] = cue_npz_hash
    write_json(out_dir / "quality_report.json", quality)

    write_json(out_dir / "transform_check.json", transform_report)
    write_json(
        out_dir / "splits.json",
        {
            "split_protocol_version": "stage1_v1",
            "tg_train": split_ids["tg_train"],
            "tg_val": split_ids["tg_val"],
            "strict_train": split_ids["strict_train"],
            "strict_val": split_ids["strict_val"],
            "strict_test": split_ids["strict_test"],
            "boundary_valid_mask_rule": "first 3 frames of each strict split invalid for generic derivative/history metrics",
        },
    )
    write_json(
        out_dir / "schema.json",
        {
            "schema_version": "tg_native_stage1_v1",
            "scene_dir": str(scene_dir),
            "num_frames": n_frames,
            "fps": FPS,
            "au_names": AU_NAMES,
            "au_column_map": au_column_map,
            "pose_source": "track_params.pt euler/trans",
            "rotation_order": "rot_x @ (rot_y @ rot_z)",
            "trans_render": "trans_raw / 10",
            "arrays": {
                "state12_model": "[AU6, euler_cont3, trans_raw3]",
                "state15_so3": "[AU6, rot6d6, trans_raw3]",
                "velocity12_so3": "[AU residual6, omega_so3_3, vel_trans_raw3]",
                "velocity9_so3": "deprecated alias for velocity12_so3 kept for backward compatibility",
                "rot6d": "first two columns of rotmat_raw, column-major flattened",
                "so3_log_delta": "split-local log(R[t-1]^T R[t]), first split frame zero",
                "omega_so3": "per-second angular velocity, fps * so3_log_delta",
            },
            "cue_arrays_sha256": cue_npz_hash,
            "normalizer_snapshot_hash": normalizer["normalizer_snapshot_hash"],
            "metric_registry_hash": metric["metric_registry_hash"],
            "audio_alignment_report": audio_alignment_path,
            "feature_extraction_manifest": feature_manifest_path,
        },
    )
    write_json(
        out_dir / "build_manifest.json",
        {
            "builder": "experiments/tg_native_cue_completion/build_tg_native_dataset.py",
            "builder_version": "stage1_v1",
            "scene_dir": str(scene_dir),
            "output_dir": str(out_dir),
            "seed": seed,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "amp_mode": "none",
            "reproducibility": reproducibility,
            "input_hashes": {
                "track_params.pt": sha256_file(track_path),
                "au.csv": sha256_file(au_path),
                "transforms_train.json": sha256_file(scene_dir / "transforms_train.json"),
                "transforms_val.json": sha256_file(scene_dir / "transforms_val.json"),
            },
            "output_hashes": {
                "cue_arrays.npz": cue_npz_hash,
                "normalizer_train.json": sha256_file(out_dir / "normalizer_train.json"),
                "metric_registry.json": sha256_file(out_dir / "metric_registry.json"),
            },
        },
    )

    print(f"[OK] wrote TG-native cue dataset to {out_dir}")
    print(f"[OK] frames={n_frames} cue_sha256={cue_npz_hash}")
    print(f"[OK] normalizer_hash={normalizer['normalizer_snapshot_hash']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build TG-native Stage 1 cue dataset.")
    parser.add_argument("--scene_dir", type=Path, default=Path("TalkingGaussian/data/macron"))
    parser.add_argument("--output_dir", type=Path, default=Path("TalkingGaussian/data_cues/tg_native_stage1/macron"))
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build(args.scene_dir.resolve(), args.output_dir.resolve(), int(args.seed))


if __name__ == "__main__":
    main()

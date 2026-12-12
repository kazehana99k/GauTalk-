"""Extract causal P0 prosody features aligned to TG-native 25 FPS frames.

The extractor is intentionally conservative:
- frame time is t=(frame_idx+0.5)/25
- every short-time feature window ends at that frame time
- split-local windows are clipped at strict split boundaries
- train-only statistics define VAD threshold and normalizer

This script does not modify TalkingGaussian renderer, checkpoints, or scene
source files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch

from gtlib.metrics.build_tg_native_dataset import EPS, FPS, set_reproducibility, sha256_file, stable_json_hash, write_json


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_mono_wav(path: Path) -> Tuple[np.ndarray, int]:
    audio, sr = sf.read(path, always_2d=True)
    audio = audio.astype(np.float32).mean(axis=1)
    if np.max(np.abs(audio)) > 1.0:
        audio = audio / max(float(np.max(np.abs(audio))), EPS)
    return audio, int(sr)


def split_lookup(n_frames: int, cues: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, Dict[str, Tuple[int, int]]]:
    labels = np.full(n_frames, "none", dtype="<U12")
    bounds: Dict[str, Tuple[int, int]] = {}
    for name in ("strict_train", "strict_val", "strict_test"):
        idx = np.asarray(cues[f"{name}_idx"], dtype=np.int64)
        labels[idx] = name
        bounds[name] = (int(idx[0]), int(idx[-1]))
    if np.any(labels == "none"):
        raise ValueError("Some frames are not assigned to strict splits")
    return labels, bounds


def sample_bounds_for_frame(
    frame_idx: int,
    sr: int,
    window_ms: float,
    split_bounds: Mapping[str, Tuple[int, int]],
    labels: np.ndarray,
) -> Tuple[int, int]:
    split = str(labels[frame_idx])
    split_start_frame, _ = split_bounds[split]
    split_start_sample = int(math.floor((split_start_frame / FPS) * sr))
    end = int(math.floor(((frame_idx + 0.5) / FPS) * sr))
    start = end - int(round(window_ms * 0.001 * sr))
    return max(start, split_start_sample, 0), max(end, 0)


def window_audio(audio: np.ndarray, start: int, end: int) -> np.ndarray:
    start = max(start, 0)
    end = min(max(end, start), len(audio))
    if end <= start:
        return np.zeros(1, dtype=np.float32)
    return audio[start:end].astype(np.float32)


def rms(window: np.ndarray) -> float:
    return float(np.sqrt(np.mean(window.astype(np.float64) ** 2) + EPS))


def zero_crossing_rate(window: np.ndarray) -> float:
    if len(window) < 2:
        return 0.0
    signs = np.signbit(window)
    return float(np.mean(signs[1:] != signs[:-1]))


def autocorr_f0(window: np.ndarray, sr: int, fmin: float = 50.0, fmax: float = 500.0) -> Tuple[float, float, float]:
    x = window.astype(np.float64)
    x = x - np.mean(x)
    energy = float(np.mean(x * x))
    if len(x) < int(sr / fmin) + 2 or energy < 1.0e-8:
        return 0.0, 0.0, 0.0
    corr = np.correlate(x, x, mode="full")[len(x) - 1 :]
    corr0 = max(float(corr[0]), EPS)
    lag_min = max(int(sr / fmax), 1)
    lag_max = min(int(sr / fmin), len(corr) - 1)
    if lag_max <= lag_min:
        return 0.0, 0.0, 0.0
    segment = corr[lag_min : lag_max + 1]
    lag = int(np.argmax(segment) + lag_min)
    confidence = float(corr[lag] / corr0)
    if confidence <= 0.0:
        return 0.0, confidence, 0.0
    return float(sr / lag), confidence, float(lag)


def spectral_flux(current: np.ndarray, previous: np.ndarray, n_fft: int = 512) -> float:
    if len(current) < 2 or len(previous) < 2:
        return 0.0
    cur = np.abs(np.fft.rfft(current * np.hanning(len(current)), n=n_fft))
    prev = np.abs(np.fft.rfft(previous * np.hanning(len(previous)), n=n_fft))
    cur = cur / max(float(np.linalg.norm(cur)), EPS)
    prev = prev / max(float(np.linalg.norm(prev)), EPS)
    diff = np.maximum(cur - prev, 0.0)
    return float(np.mean(diff))


def split_local_delta(values: np.ndarray, labels: np.ndarray) -> np.ndarray:
    out = np.zeros_like(values, dtype=np.float32)
    for split in ("strict_train", "strict_val", "strict_test"):
        idx = np.flatnonzero(labels == split)
        if len(idx) > 1:
            out[idx[1:]] = values[idx[1:]] - values[idx[:-1]]
    return out


def split_local_rolling(values: np.ndarray, labels: np.ndarray, frames: int, op: str) -> np.ndarray:
    out = np.zeros_like(values, dtype=np.float32)
    for split in ("strict_train", "strict_val", "strict_test"):
        idx = np.flatnonzero(labels == split)
        for local, frame in enumerate(idx):
            start = max(0, local - frames + 1)
            data = values[idx[start : local + 1]]
            if op == "mean":
                out[frame] = float(np.mean(data))
            elif op == "std":
                out[frame] = float(np.std(data))
            elif op == "max":
                out[frame] = float(np.max(data))
            elif op == "sum":
                out[frame] = float(np.sum(data))
            else:
                raise ValueError(op)
    return out


def run_lengths(flag: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    true_len = np.zeros_like(flag, dtype=np.float32)
    false_len = np.zeros_like(flag, dtype=np.float32)
    for split in ("strict_train", "strict_val", "strict_test"):
        idx = np.flatnonzero(labels == split)
        t_count = 0
        f_count = 0
        for frame in idx:
            if bool(flag[frame]):
                t_count += 1
                f_count = 0
            else:
                f_count += 1
                t_count = 0
            true_len[frame] = t_count / FPS
            false_len[frame] = f_count / FPS
    return true_len, false_len


def time_since_event(event: np.ndarray, labels: np.ndarray, default_seconds: float = 10.0) -> np.ndarray:
    out = np.zeros_like(event, dtype=np.float32)
    for split in ("strict_train", "strict_val", "strict_test"):
        idx = np.flatnonzero(labels == split)
        last = None
        for local, frame in enumerate(idx):
            if bool(event[frame]):
                last = local
                out[frame] = 0.0
            elif last is None:
                out[frame] = default_seconds
            else:
                out[frame] = float((local - last) / FPS)
    return out


def build_features(audio: np.ndarray, sr: int, n_frames: int, labels: np.ndarray, split_bounds: Mapping[str, Tuple[int, int]]) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    rms40 = np.zeros(n_frames, dtype=np.float32)
    zcr40 = np.zeros(n_frames, dtype=np.float32)
    f0 = np.zeros(n_frames, dtype=np.float32)
    f0_conf = np.zeros(n_frames, dtype=np.float32)
    flux = np.zeros(n_frames, dtype=np.float32)

    for i in range(n_frames):
        s40, e40 = sample_bounds_for_frame(i, sr, 40.0, split_bounds, labels)
        cur40 = window_audio(audio, s40, e40)
        rms40[i] = rms(cur40)
        zcr40[i] = zero_crossing_rate(cur40)

        s80, e80 = sample_bounds_for_frame(i, sr, 80.0, split_bounds, labels)
        cur80 = window_audio(audio, s80, e80)
        f0[i], f0_conf[i], _ = autocorr_f0(cur80, sr)

        prev_start = max(s40 - (e40 - s40), 0)
        prev40 = window_audio(audio, prev_start, s40)
        flux[i] = spectral_flux(cur40, prev40)

    log_rms = np.log(np.maximum(rms40, EPS)).astype(np.float32)
    db_rms = (20.0 * np.log10(np.maximum(rms40, EPS))).astype(np.float32)
    log_rms_delta = split_local_delta(log_rms, labels)
    log_rms_delta2 = split_local_delta(log_rms_delta, labels)

    log_f0 = np.log(np.maximum(f0, 1.0)).astype(np.float32)
    log_f0[f0 <= 0.0] = 0.0
    log_f0_delta = split_local_delta(log_f0, labels)

    train_mask = labels == "strict_train"
    energy_threshold = float(np.percentile(log_rms[train_mask], 35))
    f0_conf_threshold = float(np.percentile(f0_conf[train_mask], 60))
    voiced = ((log_rms > energy_threshold) & (f0_conf > f0_conf_threshold)).astype(np.float32)
    silence = (1.0 - voiced).astype(np.float32)
    voiced_run, silence_run = run_lengths(voiced > 0.5, labels)
    time_since_voiced = time_since_event(voiced > 0.5, labels)
    time_since_silence = time_since_event(silence > 0.5, labels)

    flux_train = flux[train_mask]
    onset_threshold = float(np.percentile(flux_train, 85))
    onset_flag = ((flux > onset_threshold) & (voiced > 0.5)).astype(np.float32)
    time_since_onset = time_since_event(onset_flag > 0.5, labels)

    phrase_boundary_200ms = (silence_run >= 0.2).astype(np.float32)
    phrase_boundary_400ms = (silence_run >= 0.4).astype(np.float32)
    phrase_boundary_800ms = (silence_run >= 0.8).astype(np.float32)

    roll_05 = int(round(0.5 * FPS))
    roll_10 = int(round(1.0 * FPS))
    log_rms_mean_05 = split_local_rolling(log_rms, labels, roll_05, "mean")
    log_rms_std_05 = split_local_rolling(log_rms, labels, roll_05, "std")
    log_rms_max_05 = split_local_rolling(log_rms, labels, roll_05, "max")
    log_rms_mean_10 = split_local_rolling(log_rms, labels, roll_10, "mean")
    log_rms_std_10 = split_local_rolling(log_rms, labels, roll_10, "std")
    local_z_10 = (log_rms - log_rms_mean_10) / np.maximum(log_rms_std_10, EPS)
    onset_rate_05 = split_local_rolling(onset_flag, labels, roll_05, "sum") / 0.5
    voiced_ratio_05 = split_local_rolling(voiced, labels, roll_05, "mean")
    voiced_ratio_10 = split_local_rolling(voiced, labels, roll_10, "mean")

    arrays = [
        rms40,
        log_rms,
        db_rms,
        log_rms_delta,
        log_rms_delta2,
        log_rms_mean_05,
        log_rms_std_05,
        log_rms_max_05,
        log_rms_mean_10,
        local_z_10,
        f0,
        log_f0,
        log_f0_delta,
        f0_conf,
        voiced,
        silence,
        voiced_run,
        silence_run,
        time_since_voiced,
        time_since_silence,
        flux,
        onset_flag,
        time_since_onset,
        onset_rate_05,
        voiced_ratio_05,
        voiced_ratio_10,
        zcr40,
        phrase_boundary_200ms,
        phrase_boundary_400ms,
        phrase_boundary_800ms,
    ]
    names = [
        "rms_40ms",
        "log_rms_40ms",
        "db_rms_40ms",
        "log_rms_delta_1f",
        "log_rms_delta2_1f",
        "log_rms_rollmean_0p5s",
        "log_rms_rollstd_0p5s",
        "log_rms_rollmax_0p5s",
        "log_rms_rollmean_1p0s",
        "log_rms_local_z_1p0s",
        "f0_hz_acorr_80ms",
        "log_f0_hz_acorr_80ms",
        "log_f0_delta_1f",
        "f0_conf_acorr_80ms",
        "voiced_flag_train_threshold",
        "silence_flag_train_threshold",
        "voiced_run_seconds",
        "silence_run_seconds",
        "time_since_voiced_seconds",
        "time_since_silence_seconds",
        "spectral_flux_40ms",
        "onset_flag_train_threshold",
        "time_since_onset_seconds",
        "onset_rate_0p5s",
        "voiced_ratio_0p5s",
        "voiced_ratio_1p0s",
        "zcr_40ms",
        "pause_boundary_200ms",
        "pause_boundary_400ms",
        "pause_boundary_800ms",
    ]
    features = np.stack(arrays, axis=1).astype(np.float32)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    schema_features: List[Dict[str, Any]] = []
    for idx, name in enumerate(names):
        schema_features.append(
            {
                "name": name,
                "index": idx,
                "causal": True,
                "claim_scope": "causal_deployment_candidate",
                "lookahead_ms": 0,
                "lookahead_frames": 0,
                "latency_ms": 0,
                "normalizer_fit_split": "strict_train",
            }
        )
    stats = {
        "energy_threshold_log_rms_train_p35": energy_threshold,
        "f0_conf_threshold_train_p60": f0_conf_threshold,
        "onset_threshold_flux_train_p85": onset_threshold,
        "voiced_fraction_all": float(voiced.mean()),
        "voiced_fraction_train": float(voiced[train_mask].mean()),
        "feature_dim": int(features.shape[1]),
    }
    return features, schema_features, stats


def normalizer_payload(features: np.ndarray, train_idx: np.ndarray, source_hash: str, schema_hash: str) -> Dict[str, Any]:
    train = features[train_idx].astype(np.float64)
    payload = {
        "prosody_normalizer_version": "prosody_25fps_v1",
        "fit_split": "strict_train",
        "source_prosody_sha256": source_hash,
        "source_schema_sha256": schema_hash,
        "mean": train.mean(axis=0).astype(np.float32),
        "std": np.maximum(train.std(axis=0).astype(np.float32), EPS),
        "p01": np.percentile(train, 1, axis=0).astype(np.float32),
        "p99": np.percentile(train, 99, axis=0).astype(np.float32),
    }
    payload["normalizer_snapshot_hash"] = stable_json_hash(payload)
    return payload


def extract(args: argparse.Namespace) -> None:
    reproducibility = set_reproducibility(args.seed)
    scene_dir = args.scene_dir.resolve()
    artifact_dir = args.artifact_dir.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with np.load(artifact_dir / "cue_arrays.npz", allow_pickle=False) as loaded:
        cues = {k: loaded[k] for k in loaded.files}
    base_schema = load_json(artifact_dir / "schema.json")
    n_frames = int(base_schema["num_frames"])
    labels, bounds = split_lookup(n_frames, cues)
    train_idx = np.asarray(cues["strict_train_idx"], dtype=np.int64)

    wav_path = scene_dir / "aud.wav"
    audio, sr = read_mono_wav(wav_path)
    features, schema_features, extraction_stats = build_features(audio, sr, n_frames, labels, bounds)

    prosody_path = out_dir / "prosody_25fps.npy"
    np.save(prosody_path, features)
    prosody_hash = sha256_file(prosody_path)

    schema = {
        "schema_version": "prosody_25fps_v1",
        "feature_family": "prosody",
        "claim_scope": "causal_deployment_candidate",
        "num_frames": n_frames,
        "feature_dim": int(features.shape[1]),
        "video_fps": FPS,
        "audio_sample_rate": sr,
        "source_wav": str(wav_path),
        "source_wav_sha256": sha256_file(wav_path),
        "prosody_file": str(prosody_path),
        "prosody_sha256": prosody_hash,
        "frame_time_formula": "t_frame=(frame_idx+0.5)/25",
        "window_policy": "all short-time windows end at frame center; no future samples relative to frame center",
        "split_boundary_policy": "clip windows and rolling state within strict split; counters reset at strict split boundaries",
        "lookahead_ms": 0,
        "lookahead_frames": 0,
        "centered_audio": False,
        "utterance_level_normalization": False,
        "uses_asr_or_transcript": False,
        "features": schema_features,
        "extraction_stats": extraction_stats,
        "reproducibility": reproducibility,
    }
    schema["schema_hash"] = stable_json_hash(schema)
    write_json(out_dir / "prosody_schema.json", schema)

    normalizer = normalizer_payload(features, train_idx, prosody_hash, schema["schema_hash"])
    write_json(out_dir / "prosody_normalizer_train.json", normalizer)

    manifest = {
        "feature_family_manifest_version": "stage1_v1",
        "feature_family": "prosody",
        "claim_scope": "causal_deployment_candidate",
        "artifact_dir": str(artifact_dir),
        "scene_dir": str(scene_dir),
        "prosody_file": str(prosody_path),
        "prosody_sha256": prosody_hash,
        "prosody_schema": str(out_dir / "prosody_schema.json"),
        "prosody_schema_hash": schema["schema_hash"],
        "prosody_normalizer": str(out_dir / "prosody_normalizer_train.json"),
        "prosody_normalizer_hash": normalizer["normalizer_snapshot_hash"],
        "extractor": "experiments/tg_native_cue_completion/extract_prosody_features.py",
        "extractor_version": "prosody_25fps_v1",
        "tooling": {
            "soundfile": sf.__version__,
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
        "lookahead_ms": 0,
        "lookahead_frames": 0,
        "centered_audio": False,
        "bidirectional_audio_encoder": False,
        "offline_asr": False,
        "utterance_level_normalization": False,
        "normalizer_fit_split": "strict_train",
        "split_boundary_policy": schema["split_boundary_policy"],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "reproducibility": reproducibility,
    }
    manifest["feature_family_manifest_hash"] = stable_json_hash(manifest)
    write_json(out_dir / "feature_family_manifest.json", manifest)

    report = {
        "pass": bool(features.shape == (n_frames, len(schema_features)) and np.isfinite(features).all()),
        "num_frames": n_frames,
        "feature_dim": int(features.shape[1]),
        "prosody_sha256": prosody_hash,
        "schema_hash": schema["schema_hash"],
        "normalizer_snapshot_hash": normalizer["normalizer_snapshot_hash"],
        "manifest_hash": manifest["feature_family_manifest_hash"],
        "stats": extraction_stats,
    }
    write_json(out_dir / "prosody_quality_report.json", report)
    if not report["pass"]:
        raise RuntimeError(report)

    print(f"[OK] wrote prosody features to {out_dir}")
    print(f"[OK] shape={features.shape} hash={prosody_hash}")
    print(f"[OK] normalizer={normalizer['normalizer_snapshot_hash']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract causal P0 prosody features for TG-native Stage 1.")
    parser.add_argument("--scene_dir", type=Path, default=Path("TalkingGaussian/data/macron"))
    parser.add_argument("--artifact_dir", type=Path, default=Path("TalkingGaussian/data_cues/tg_native_stage1/macron"))
    parser.add_argument("--output_dir", type=Path, default=Path("TalkingGaussian/data_cues/tg_native_stage1/macron/features/prosody_p0"))
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    extract(parse_args())

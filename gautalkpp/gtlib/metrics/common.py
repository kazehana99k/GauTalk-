#!/usr/bin/env python3
"""R90/E1 shared definitions.

Everything here is copied from, or imported from, the frozen K2/294A/294C code so that
Macron numbers are bit-comparable with K2_AUDIO_TIMING_PILLAR.md:

  * 24-D causal prosody  -> run_round294c_prosody_switch_hazard.build_fit_safe_causal_prosody
  * 30-D prosody primitives -> tg_native_cue_completion/extract_prosody_features.py
  * release labels       -> run_round294c_prosody_switch_hazard.build_release_labels
  * velocity-peak segmentation -> build_round294a_real_motion_options.segment_sentence_group
  * 5-D kinematics arm   -> K2 section 2.5  (smooth_speed, causal means 12/25, speed-mean, accel)
  * AP / AUC             -> sklearn.metrics (K2 cross-checked handwritten == sklearn to 1e-12)
"""
from __future__ import annotations
from gtlib import paths as _gtpaths
import sys, math, json, csv
from pathlib import Path
import numpy as np

TG = Path(_gtpaths.src('TG'))
CUE = TG / 'experiments/tg_native_cue_completion'
pass
sys.dont_write_bytecode = True

from gtlib.metrics import run_round294c_prosody_switch_hazard as r294c          # noqa: E402
from gtlib.metrics import build_round294a_real_motion_options as r294a          # noqa: E402
from gtlib.metrics import extract_prosody_features as epf                       # noqa: E402

FPS = 25.0
MACRON_ENDS = (3552, 4413, 5556)          # fit_end, calib_end, test_end  (294A split boundaries)
MIN_OPT, MAX_OPT = 8, 75                  # 294A --min/max_option_frames
SMOOTH_WIDTH = 7                          # 294A --smooth_width
PEAK_MIN_GAP = 10                         # 294A --peak_min_gap
PEAK_FLOOR_PCT = 45.0                     # 294A --speed_peak_percentile
SALIENT_PCT = 65.0                        # 294A --salient_percentile
REL_MIN_LEAD, REL_MAX_LEAD = 2, 8         # 294C --release_min/max_lead
TRANS_SCALE = 45.0                        # 294A --translation_metric_scale


# ---------------------------------------------------------------- prosody (audio)
def prosody24(raw30, split_ends):
    """294C's 24-D fit-safe causal feature block, verbatim."""
    fit_end, calib_end, end = split_ends
    f, names, meta = r294c.build_fit_safe_causal_prosody(raw30, fit_end, calib_end, end)
    return f, names, meta


# ---------------------------------------------------------------- pose -> speed
def moving_average(x, width):
    return r294a.moving_average(np.asarray(x, dtype=np.float64), int(width))


def pose_speed(euler_deg, trans=None, trans_scale=0.0, groups=None):
    """Frame-wise 'speed' and 'smooth_speed' with 294A's definition.

    294A uses  v(t) = [rad2deg(so3_log(R_{t-1}^T R_t)) , 45 * R_{t-1}^T (p_t - p_{t-1})]
               speed = ||v||,  smooth_speed = moving_average(speed, 7) inside each group.
    Here euler_deg is (T,3) in degrees; we use the finite-difference of the rotation
    matrices, which is the same quantity.  trans_scale=0 gives the rotation-only variant.
    """
    from scipy.spatial.transform import Rotation as Rot
    T = len(euler_deg)
    R = Rot.from_euler('xyz', np.deg2rad(euler_deg)).as_matrix()
    omega = np.zeros((T, 3))
    dtr = np.zeros((T, 3))
    for t in range(1, T):
        omega[t] = r294a.so3_log(R[t - 1].T @ R[t])
        if trans is not None:
            dtr[t] = R[t - 1].T @ (trans[t] - trans[t - 1])
    v = np.concatenate([np.rad2deg(omega), float(trans_scale) * dtr], axis=1)
    speed = np.linalg.norm(v, axis=1)
    accel = np.zeros_like(v)
    accel[1:] = v[1:] - v[:-1]
    accel_norm = np.linalg.norm(accel, axis=1)
    if groups is None:
        groups = [{'start': 0, 'end_exclusive': T}]
    smooth = np.zeros(T)
    for g in groups:
        s, e = int(g['start']), int(g['end_exclusive'])
        smooth[s:e] = moving_average(speed[s:e], SMOOTH_WIDTH)
    return speed, smooth, accel_norm, v


# ---------------------------------------------------------------- segmentation
def segment(smooth_speed, groups, peak_floor):
    opts = []
    for g in groups:
        for a, b in r294a.segment_sentence_group(int(g['start']), int(g['end_exclusive']),
                                                 smooth_speed, float(peak_floor),
                                                 MIN_OPT, MAX_OPT, PEAK_MIN_GAP):
            opts.append((a, b))
    return sorted(opts)


def option_stats(opts, R, trans, trans_scale, speed):
    """294A's option_raw_metrics quantities that the label rule needs, verbatim:
    stroke_frame = argmax of the option-LOCAL metric twist speed (local_twist[0] := 0),
    amplitude_score = max ||metric_curve|| where metric_curve(t) is the pose of frame t
    expressed relative to the option's FIRST frame, and speed_peak = max local speed."""
    rows = []
    for (a, b) in opts:
        loc = speed[a:b].copy()
        loc[0] = 0.0
        disp = np.empty(b - a)
        for k in range(b - a):
            rv = np.rad2deg(r294a.so3_log(R[a].T @ R[a + k]))
            if trans is not None:
                tb = float(trans_scale) * (R[a].T @ (trans[a + k] - trans[a]))
                disp[k] = np.linalg.norm(np.concatenate([rv, tb]))
            else:
                disp[k] = np.linalg.norm(rv)
        rows.append({'start': a, 'end_exclusive': b, 'duration': b - a,
                     'stroke_frame': a + int(np.argmax(loc)),
                     'amplitude_score': float(np.max(disp)),
                     'speed_peak': float(np.max(loc))})
    return rows


def mark_salient(rows, fit_end, pct=SALIENT_PCT):
    amp = np.array([r['amplitude_score'] for r in rows if r['start'] < fit_end])
    spk = np.array([r['speed_peak'] for r in rows if r['start'] < fit_end])
    ta, ts = np.percentile(amp, pct), np.percentile(spk, pct)
    for r in rows:
        r['salient'] = bool(r['amplitude_score'] >= ta or r['speed_peak'] >= ts)
    return rows, float(ta), float(ts)


def release_labels(rows, split_ends):
    fit_end, calib_end, end = split_ends
    opts = [{'salient': str(r['salient']), 'stroke_frame': str(r['stroke_frame'])} for r in rows]
    return r294c.build_release_labels(opts, end, fit_end, calib_end, REL_MIN_LEAD, REL_MAX_LEAD)


# ---------------------------------------------------------------- 5-D kinematics arm
def causal_mean(x, w):
    c = np.cumsum(np.r_[0.0, x]); i = np.arange(len(x))
    lo = np.maximum(0, i - w + 1)
    return (c[i + 1] - c[lo]) / (i + 1 - lo)


def kin5(smooth_speed, accel_norm):
    """K2 section 2.5 arm A1, verbatim: smooth speed, 12/25-frame causal means,
    speed minus 25-frame mean, acceleration norm."""
    s = np.asarray(smooth_speed, dtype=np.float64)
    return np.column_stack([s, causal_mean(s, 12), causal_mean(s, 25),
                            s - causal_mean(s, 25), np.asarray(accel_norm, dtype=np.float64)])


KIN5_NAMES = ['smooth_speed', 'causal_mean_12', 'causal_mean_25', 'speed_minus_mean25', 'accel_norm']


# ---------------------------------------------------------------- metrics
def ap(y, s):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s))


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def moving_block_boot(y, scores_a, scores_b, idx_lo, idx_hi, L=50, B=4000, seed=20260913):
    """K2's paired moving-block bootstrap on a contiguous evaluation range."""
    rng = np.random.default_rng(seed)
    n = idx_hi - idx_lo
    nb = int(math.ceil(n / L))
    starts = np.arange(idx_lo, idx_hi - L + 1)
    out = []
    for _ in range(B):
        s = rng.choice(starts, nb)
        i = np.concatenate([np.arange(x, x + L) for x in s])[:n]
        if y[i].sum() == 0:
            continue
        a = ap(y[i], scores_a[i])
        out.append(a - (ap(y[i], scores_b[i]) if scores_b is not None else y[i].mean()))
    a = np.asarray(out)
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)), float(np.mean(a <= 0)), len(a)


# ---------------------------------------------------------------- single-block prosody
def prosody24_single(raw30):
    """294C's 24-D fit-safe block for one continuous block.  We append one duplicated
    dummy frame so the function's `voiced_onset[fit_end]=0` writes land in range, then
    drop it; thresholds are taken over exactly the real frames."""
    T = raw30.shape[0]
    padded = np.vstack([raw30, raw30[-1:]])
    f, names, meta = r294c.build_fit_safe_causal_prosody(padded, T, T, T + 1)
    return f[:T], names, meta

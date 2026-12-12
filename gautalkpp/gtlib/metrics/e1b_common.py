#!/usr/bin/env python3
"""R90/E1b shared definitions.

Everything that E1 already froze is IMPORTED, never rewritten:
  * so3_log / so3_exp / project_so3 / moving_average / segment_sentence_group
        <- build_round294a_real_motion_options   (via E1's scripts/common.py)
  * the 8-75 frame velocity-peak segmentation, the p45 peak floor, the p65 salience rule,
    the [stroke-8, stroke-2] release label, the 5-D kinematics arm, the 24-D causal prosody
        <- E1's scripts/common.py, unchanged
  * the event amplitude definition  amp = max_t || rad2deg(so3_log(R_b^T R_t)) ||
        <- E1's code, unchanged

What E1b adds is only the instrument layer:
  * OF_EULER_CONVENTION -- OpenFace's own Euler2RotationMatrix is Rx@Ry@Rz, i.e. scipy's
    INTRINSIC 'XYZ'.  E1 used scipy's lowercase (extrinsic) 'xyz' = Rz@Ry@Rx.  Both are
    computed here and the difference is reported, because it is an instrument error, not a
    behavioural one.  Source: OpenFace/lib/local/Utilities/include/RotationHelpers.h:47-67.
  * karcher_mean    -- the chordal/Karcher mean rotation used as R_rest (294A's own
    compute_mean_pose, imported).
  * fit_headframe   -- the single fixed head-model rotation B that takes one tracker's
    rest-relative rotations into the other's:  Q_of,t ~= B^T Q_bfm,t B.  Two trackers that
    agree about the motion but disagree about where the head's axes point differ by exactly
    this one rotation, so it must be removed before per-frame rotation differences and
    per-axis directions can be compared at all.
"""
from __future__ import annotations
from gtlib import paths as _gtpaths
import sys, math, json
from pathlib import Path
import numpy as np

E1 = Path(_gtpaths.src('R90/E1_TIMING_TRANSFER'))
pass
sys.dont_write_bytecode = True
from gtlib.metrics import common as C                                  # noqa: E402  (E1's frozen definitions)
from gtlib.metrics.common import r294a                            # noqa: E402  (294A itself)
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

FPS = 25.0
MACRON_ENDS = C.MACRON_ENDS                          # (3552, 4413, 5556)
REF_ENDS = (4352, 5272, 5803)
MACRON_SCENE = Path(_gtpaths.src('TG/data/macron/transforms_train.json'))
REF_SCENE = Path(_gtpaths.src('TG/experiments/head_motion_plan_s/outputs/person_pipeline/' + _gtpaths.fname('ref_name').capitalize() + '_r28/fit_inputs/motion_scene/transforms_train.json'))
MIN_CONF = 0.75


# --------------------------------------------------------------- readers
def of_rotations(csv_path, convention='XYZ', n=None):
    """OpenFace csv -> (R[T,3,3], ok[T], conf[T], jaw_width[T]).

    convention='XYZ' is OpenFace's OWN Euler2RotationMatrix (Rx@Ry@Rz);
    convention='xyz' is what E1 used (scipy extrinsic, Rz@Ry@Rx).
    """
    import pandas as pd
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    if n is not None:
        df = df.iloc[:n]
    eul = np.column_stack([df['pose_Rx'], df['pose_Ry'], df['pose_Rz']]).astype(np.float64)
    ok = (df['success'].values == 1) & (df['confidence'].values >= MIN_CONF)
    idx = np.arange(len(ok))
    for j in range(3):                                   # E1's short-gap interpolation
        eul[:, j] = np.interp(idx, idx[ok], eul[ok, j])
    R = Rot.from_euler(convention, eul).as_matrix()
    jaw = None
    if 'x_0' in df.columns:
        jaw = np.abs(df['x_16'].values - df['x_0'].values)
    return R, ok, df['confidence'].values.astype(np.float64), jaw


def scene_rotations(path, n):
    """transforms_train.json -> R[n,3,3], the BFM four-stage tracker's rotations, read with
    294A's own frames_to_matrices (which asserts contiguous img_id/aud_id)."""
    payload = json.load(open(path))
    M = r294a.frames_to_matrices(payload['frames'], n)
    return np.stack([r294a.project_so3(m[:3, :3]) for m in M], axis=0)


# --------------------------------------------------------------- SO(3) helpers
def karcher_mean(R):
    """294A's compute_mean_pose rotation part: chordal init + Karcher iterations."""
    rot, _, meta = r294a.compute_mean_pose(np.concatenate(
        [R, np.zeros((len(R), 3, 1))], axis=2))            # pad to 3x4; translation unused
    return rot, meta


def rest_relative(R, R_rest):
    """Q_t = R_rest^T R_t -- pose expressed as a rotation away from the person's rest pose,
    in the rest pose's own (head) axes.  Translation is discarded throughout E1b."""
    return np.einsum('ij,tjk->tik', R_rest.T, R)


def geo_deg(A, B):
    rel = np.einsum('tji,tjk->tik', A, B)
    cos = np.clip((np.trace(rel, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0)
    return np.rad2deg(np.arccos(cos))


def logs(R):
    return np.stack([r294a.so3_log(m) for m in R], axis=0)


def omega(R):
    """Per-frame body angular increment log(R_{t-1}^T R_t), radians, omega[0]=0."""
    T = len(R)
    w = np.zeros((T, 3))
    for t in range(1, T):
        w[t] = r294a.so3_log(R[t - 1].T @ R[t])
    return w


def fit_headframe(Qa, Qb, iters=200, seed=0):
    """Find B minimising sum_t ||Qb_t - B^T Qa_t B||_F^2 (Qb ~= B^T Qa B).

    Parameterised as B = exp(v); optimised with scipy least_squares from several starts
    (including the 24 axis-permutation/sign rotations, which is where tracker head-frame
    conventions actually differ).  Returns (B, rms_deg_before, rms_deg_after)."""
    from scipy.optimize import least_squares
    from itertools import permutations, product

    def resid(v):
        B = r294a.so3_exp(v)
        P = np.einsum('ij,tjk,kl->til', B.T, Qa, B)
        return (P - Qb).ravel()

    starts = [np.zeros(3)]
    for p in permutations(range(3)):
        for sg in product((1.0, -1.0), repeat=3):
            M = np.zeros((3, 3))
            for i in range(3):
                M[i, p[i]] = sg[i]
            if abs(np.linalg.det(M) - 1.0) > 1e-9:
                continue
            starts.append(r294a.so3_log(M))
    best = None
    for s in starts:
        try:
            r = least_squares(resid, s, method='lm', max_nfev=iters * 3)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    v = best.x
    B = r294a.so3_exp(v)
    before = float(np.sqrt(np.mean(geo_deg(Qa, Qb) ** 2)))
    P = np.einsum('ij,tjk,kl->til', B.T, Qa, B)
    after = float(np.sqrt(np.mean(geo_deg(P, Qb) ** 2)))
    return B, before, after


# --------------------------------------------------------------- E1's event pipeline, rotation only
def segment_rotation_only(R, T=None):
    """E1's HDTF treatment with translation discarded (its 'rot' sensitivity arm):
    single sentence group, speed = ||rad2deg(omega)||, smooth width 7, peak floor p45,
    294A's segment_sentence_group, salience p65 over the whole span."""
    T = len(R) if T is None else T
    R = R[:T]
    w = omega(R)
    speed = np.linalg.norm(np.rad2deg(w), axis=1)
    acc = np.zeros_like(w)
    acc[1:] = np.rad2deg(w[1:]) - np.rad2deg(w[:-1])
    accn = np.linalg.norm(acc, axis=1)
    smooth = C.moving_average(speed, C.SMOOTH_WIDTH)
    groups = [{'start': 0, 'end_exclusive': T}]
    floor = float(np.percentile(smooth, C.PEAK_FLOOR_PCT))
    opts = C.segment(smooth, groups, floor)
    rows = C.option_stats(opts, R, None, 0.0, speed)
    rows, ta, ts = C.mark_salient(rows, T)
    return {'rows': rows, 'speed': speed, 'smooth': smooth, 'accn': accn,
            'kin5': C.kin5(smooth, accn), 'peak_floor': floor, 'salient_thr': (ta, ts),
            'omega': w, 'n_opt': len(rows), 'n_salient': int(sum(r['salient'] for r in rows))}


def event_amp_dir(R, rows, R_rest=None, salient_only=True):
    """E1 section 5, verbatim amplitude/direction, optionally expressed in the REST head frame.

    amp  = max_t || rad2deg(so3_log(R_b^T R_t)) ||        (b = option start)
    peak = signed per-axis extremum of that log-map
    dir  = 6-way class (dominant |axis| x sign)

    With R_rest given, the log-map vector is pushed into the rest frame:
        w_t = (R_rest^T R_b) v_t ,   v_t = so3_log(R_b^T R_t)
    which leaves ||w_t|| = ||v_t|| (so the amplitude is IDENTICAL -- E1's amplitude is
    already rest-invariant) and changes only the axis decomposition, i.e. the direction.
    `amp_rest` is the genuinely new rest-referenced quantity: the excursion away from the
    person's own rest pose, max_t || rad2deg(so3_log(R_rest^T R_t)) ||.
    """
    amp, amp_rest, dirc, prop, bfr = [], [], [], [], []
    for r in rows:
        if salient_only and not r['salient']:
            continue
        a, b = r['start'], r['end_exclusive']
        V = np.stack([np.rad2deg(r294a.so3_log(R[a].T @ R[a + t])) for t in range(b - a)])
        if R_rest is not None:
            Qb = R_rest.T @ R[a]
            W = V @ Qb.T                                   # w = Qb v, row-vector form
            Vr = np.stack([np.rad2deg(r294a.so3_log(R_rest.T @ R[a + t])) for t in range(b - a)])
            amp_rest.append(float(np.max(np.linalg.norm(Vr, axis=1))))
        else:
            W = V
            amp_rest.append(float('nan'))
        amp.append(float(np.max(np.linalg.norm(V, axis=1))))
        pk = np.array([W[np.argmax(np.abs(W[:, j])), j] for j in range(3)])
        j = int(np.argmax(np.abs(pk)))
        dirc.append(j * 2 + (0 if pk[j] >= 0 else 1))
        prop.append(np.abs(pk) / max(np.abs(pk).sum(), 1e-9))
        bfr.append(a)
    return (np.array(amp), np.array(amp_rest), np.array(dirc, dtype=int),
            np.array(prop), np.array(bfr, dtype=int))


# --------------------------------------------------------------- regression / gain
def gains(x, y):
    """Gain of reading y w.r.t. reading x over matched events.

    OLS y~x is attenuated by noise in x and OLS x~y is inflated, so both are reported
    together with their geometric mean (the errors-in-variables / Deming slope under equal
    relative noise) and two scale-free ratios."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    A = np.column_stack([x, np.ones(n)])
    s_yx, b_yx = np.linalg.lstsq(A, y, rcond=None)[0]
    B = np.column_stack([y, np.ones(n)])
    s_xy, b_xy = np.linalg.lstsq(B, x, rcond=None)[0]
    r = float(np.corrcoef(x, y)[0, 1])
    pred = s_yx * x + b_yx
    r2 = float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
    # through-origin slope
    s0 = float(np.sum(x * y) / np.sum(x * x))
    return {'n': int(n), 'slope_ols_y_on_x': float(s_yx), 'intercept': float(b_yx), 'r2': r2,
            'slope_inv_ols_x_on_y': float(1.0 / s_xy) if s_xy != 0 else float('nan'),
            'slope_geomean': float(np.sqrt(s_yx / s_xy)) if s_xy > 0 and s_yx > 0 else float('nan'),
            'slope_through_origin': s0, 'pearson_r': r,
            'ratio_of_means': float(y.mean() / x.mean()),
            'ratio_of_medians': float(np.median(y) / np.median(x)),
            'mean_x': float(x.mean()), 'mean_y': float(y.mean()),
            'median_x': float(np.median(x)), 'median_y': float(np.median(y))}


def match_events(rows_a, rows_b, tol, salient_only=True):
    """Greedy 1-1 matching of stroke frames within +-tol frames (nearest first)."""
    A = sorted(r['stroke_frame'] for r in rows_a if (r['salient'] or not salient_only))
    Bs = sorted(r['stroke_frame'] for r in rows_b if (r['salient'] or not salient_only))
    pairs = sorted(((abs(a - b), a, b) for a in A for b in Bs if abs(a - b) <= tol))
    ua, ub, m = set(), set(), []
    for d, a, b in pairs:
        if a in ua or b in ub:
            continue
        ua.add(a); ub.add(b); m.append((a, b, d))
    na, nb, nm = len(A), len(Bs), len(m)
    return {'n_a': na, 'n_b': nb, 'n_matched': nm,
            'recall_a_in_b': nm / max(na, 1), 'recall_b_in_a': nm / max(nb, 1),
            'f1': 2 * nm / max(na + nb, 1),
            'jaccard': nm / max(na + nb - nm, 1),
            'median_abs_offset_frames': float(np.median([d for _, _, d in m])) if m else float('nan')}


def still_frames(smooth, pct=20.0, min_run=25):
    """Contiguous runs of >= min_run frames whose smoothed angular speed is below the pct-th
    percentile of the reference ruler.  Returns a boolean mask."""
    thr = float(np.percentile(smooth, pct))
    low = smooth < thr
    mask = np.zeros(len(low), bool)
    i = 0
    while i < len(low):
        if low[i]:
            j = i
            while j < len(low) and low[j]:
                j += 1
            if j - i >= min_run:
                mask[i:j] = True
            i = j
        else:
            i += 1
    return mask, thr


def boot_ci(vals, stat, B=4000, seed=20260913):
    rng = np.random.default_rng(seed)
    v = np.asarray(vals, float)
    out = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(B)]
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))

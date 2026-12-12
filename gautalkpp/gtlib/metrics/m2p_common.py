#!/usr/bin/env python3
"""R91 / M2 stage 1 (audio-free cross-person prior) -- shared layer.

Data       : M1's EMICA/FLAME canonical representation, M1_NORMALIZATION/canon/<person>.npz
             (R_rel = R_rest^T R_t on the head's own axes; trans = (t - mean t)/interocular).
Rulers     : NOTHING about the event definition is re-written here.  E1's velocity-peak
             segmentation, E1b's amplitude / 6-way direction and match_events, E1c's band split
             and paired statistics are all imported from R90's frozen scripts.
This module adds only: (a) the 12-D M2 input (6 canonical + 6 first difference, per-person
amplitude z-score), (b) the E1 ruler applied to a *generated* canonical trajectory, and
(c) the plan_s seam gate re-expressed on the channels the canonical representation carries.
"""
from __future__ import annotations
from gtlib import paths as _gtpaths
import sys, json, math
from pathlib import Path
import numpy as np

R90 = Path(_gtpaths.src('R90'))
R91 = Path(_gtpaths.src('R91'))
M1 = R91 / 'M1_NORMALIZATION'
OUT = R91 / 'M2_PRIOR'
for p in (R90 / 'E1_TIMING_TRANSFER/scripts', R90 / 'E1b_NORMALIZATION/scripts',
          R90 / 'E1c_LOSO_GRU/scripts'):
    pass
sys.dont_write_bytecode = True

from gtlib.metrics import common as C                      # noqa: E402  E1: moving_average/segment/option_stats/...
from gtlib.metrics import e1b_common as E                  # noqa: E402  E1b: karcher/rest_relative/event_amp_dir/...
from gtlib.metrics import e1c_common as K                  # noqa: E402  E1c: bands/wilcoxon/dist/boot_median_ci
from gtlib.metrics.common import r294a                # noqa: E402
from scipy.spatial.transform import Rotation as Rot   # noqa: E402

FPS = 25.0
WIN = 25                                # 1 s generation window
RETR = 12                               # 0.5 s retrieval segment (A1 section 4.3 -> 0.90 deg)
SCALES = (1, 5, 25)                     # multi-scale residual schedule (ARTalk-shaped, shrunk)
CODES = 256                             # codebook entries
CDIM = 64                               # codebook dim
HELD = ('macron', _gtpaths.fname('ref_name'))              # held-out identities (never in the prior's training pool)
SUBJ4 = ('macron', _gtpaths.fname('ref_name'), 'hdtf_CathyMcMorrisRodgers1', 'hdtf_JeffFlake')
SEEDS = (294, 295, 296)                 # R90's seeds, unchanged


# --------------------------------------------------------------------- the 12-D M2 input
def load_person(name):
    """canon npz -> dict with the canonical arrays in DEGREES / head-size units."""
    d = np.load(M1 / 'canon' / (name + '.npz'), allow_pickle=True)
    rot = np.rad2deg(d['rotvec'].astype(np.float64))        # [T,3] deg, head's own axes
    tr = d['trans_norm'].astype(np.float64)                 # [T,3] head-size units
    T = len(rot)
    f, c = K.bands(T)                                       # E1c 294A split 0.6393 / 0.7943
    return {'name': name, 'T': T, 'f': int(f), 'c': int(c),
            'rot': rot, 'tr': tr, 'R_t': d['R_t'].astype(np.float64),
            'R_rest': d['R_rest'].astype(np.float64), 'R_rel': d['R_rel'].astype(np.float64),
            'interocular': float(d['head_size_interocular'])}


def diffs(rot, tr):
    dr = np.zeros_like(rot); dr[1:] = rot[1:] - rot[:-1]
    dt = np.zeros_like(tr); dt[1:] = tr[1:] - tr[:-1]
    return dr, dt


def scalars(p):
    """The four per-person AMPLITUDE scalars, estimated on the person's own FIT BAND only.

    One scalar per block (not per channel): the 3-vector shape and therefore E1b's 6-way
    direction structure is untouched, only the scale leaves -> it is M4/the implementation
    layer that owns the scale.  This is the m2_common / M1 convention, not a per-axis z-score.
    """
    f = p['f']
    rot, tr = p['rot'][:f], p['tr'][:f]
    dr, dt = diffs(p['rot'], p['tr'])
    rms = lambda x: float(max(np.sqrt(np.mean(np.sum(x ** 2, 1))), 1e-9))
    return {'s_a': rms(rot), 's_t': rms(tr), 's_da': rms(dr[1:f]), 's_dt': rms(dt[1:f])}


def featurise(p, s=None):
    """[T,12] = [rot/s_a (3), trans/s_t (3), d rot/s_da (3), d trans/s_dt (3)]."""
    s = s or scalars(p)
    dr, dt = diffs(p['rot'], p['tr'])
    X = np.concatenate([p['rot'] / s['s_a'], p['tr'] / s['s_t'],
                        dr / s['s_da'], dt / s['s_dt']], 1)
    return X.astype(np.float32), s


def defeat(X, s):
    """[T,12] z-space -> (rot_deg[T,3], trans[T,3]) in the person's own physical units."""
    return X[:, 0:3] * s['s_a'], X[:, 3:6] * s['s_t']


# --------------------------------------------------------------------- the E1 ruler, on any trajectory
def rot_to_R(rot_deg):
    return Rot.from_rotvec(np.deg2rad(rot_deg)).as_matrix()


def speed_deg(rot_deg):
    """||so3_log(R_{t-1}^T R_t)|| in deg/frame -- E1b's omega(), rest-invariant."""
    Q = rot_to_R(rot_deg)
    rel = np.einsum('tji,tjk->tik', Q[:-1], Q[1:])
    w = np.zeros(len(Q))
    w[1:] = np.rad2deg(np.linalg.norm(Rot.from_matrix(rel).as_rotvec(), axis=1))
    return w, Q


def event_rows(rot_deg, thr=None):
    """E1's velocity-peak pipeline (smooth 7, floor pct, 8-75 frame options, salience), applied
    to an arbitrary canonical rotation trajectory.  thr=None -> self-normalising (E1b behaviour)."""
    T = len(rot_deg)
    speed, Q = speed_deg(rot_deg)
    smooth = C.moving_average(speed, C.SMOOTH_WIDTH)
    groups = [{'start': 0, 'end_exclusive': T}]
    floor = float(np.percentile(smooth, C.PEAK_FLOOR_PCT)) if thr is None else float(thr[0])
    rows = C.option_stats(C.segment(smooth, groups, floor), Q, None, 0.0, speed)
    if thr is None:
        rows, ta, ts = C.mark_salient(rows, T)
    else:
        ta, ts = float(thr[1]), float(thr[2])
        for r in rows:
            r['salient'] = bool(r['amplitude_score'] >= ta or r['speed_peak'] >= ts)
    strokes = np.array(sorted(r['stroke_frame'] for r in rows if r['salient']), int)
    return {'rows': rows, 'Q': Q, 'speed': speed, 'smooth': smooth,
            'thr': (floor, ta, ts), 'strokes': strokes}


def amp_dir(Q, rows):
    """E1 section 5 amplitude + 6-way direction; Q is already rest-relative so R_rest = I."""
    amp, amp_rest, dirc, prop, bfr = E.event_amp_dir(Q, rows, R_rest=np.eye(3), salient_only=True)
    return np.asarray(amp, float), np.asarray(dirc, int)


def js_divergence(p, q, base=2.0):
    p = np.asarray(p, float); q = np.asarray(q, float)
    p = p / max(p.sum(), 1e-12); q = q / max(q.sum(), 1e-12)
    m = 0.5 * (p + q)

    def kl(x, y):
        s = x > 0
        return float(np.sum(x[s] * np.log(x[s] / np.maximum(y[s], 1e-12))))
    return (0.5 * kl(p, m) + 0.5 * kl(q, m)) / np.log(base)


def dir_hist(dirc, n=6):
    h = np.zeros(n)
    for d in np.asarray(dirc, int):
        if 0 <= d < n:
            h[d] += 1
    return h


def to_rows(frames):
    return [{'stroke_frame': int(t), 'salient': True} for t in frames]


# --------------------------------------------------------------------- plan_s seam gate
def seam_thresholds(p, percentile=99.5):
    """plan_s memory_builder._seam_thresholds recipe (percentile=99.5, the plan_s default),
    re-expressed on the channels the FLAME canonical representation carries.

    Kept  : rotation_deg      geodesic angle between adjacent rotations, deg
            translation       ||delta trans|| in head-size units (plan_s uses scene units)
            acceleration_zrms rms of (motion step_t - step_{t-1}) / twist_scale,
                              twist_scale = p90 |step| per channel, floored at 1e-5 (r294d3)
    Degenerate (declared, exactly plan_s's own mechanism for absent channels):
            neck_zrms, appearance_rms -- there is no neck pose and no renderer in M2.
    Estimated on the person's own FIT BAND only.
    """
    f = p['f']
    R = rot_to_R(p['rot'][:f])
    rel = np.einsum('tji,tjk->tik', R[:-1], R[1:])
    rot_deg = np.rad2deg(np.linalg.norm(Rot.from_matrix(rel).as_rotvec(), axis=1))
    trans = np.linalg.norm(np.diff(p['tr'][:f], axis=0), axis=1)
    step = np.concatenate([np.rad2deg(Rot.from_matrix(rel).as_rotvec()),
                           np.diff(p['tr'][:f], axis=0)], 1)          # [f-1,6] motion step
    twist = np.maximum(np.percentile(np.abs(step), 90, axis=0), 1e-5)
    acc = np.sqrt(np.mean(((step[1:] - step[:-1]) / twist) ** 2, axis=1))
    return {'percentile': percentile, 'rotation_deg': float(np.percentile(rot_deg, percentile)),
            'translation': float(np.percentile(trans, percentile)),
            'acceleration_zrms': float(np.percentile(acc, percentile)),
            'twist_scale': twist.tolist(),
            'degenerate_seam_channels': ['appearance_rms', 'neck_zrms']}


def seam_components(rot_deg, tr, i, twist):
    """The seam is the transition i-1 -> i inside a concatenated trajectory (i >= 2)."""
    Ra = rot_to_R(rot_deg[i - 2:i + 1])                     # three rotations: i-2, i-1, i
    rv = lambda a, b: np.rad2deg(Rot.from_matrix(Ra[a].T @ Ra[b]).as_rotvec())
    s0 = np.concatenate([rv(0, 1), tr[i - 1] - tr[i - 2]])  # motion step (i-2 -> i-1)
    s1 = np.concatenate([rv(1, 2), tr[i] - tr[i - 1]])      # motion step (i-1 -> i)
    return {'rotation_deg': float(np.linalg.norm(rv(1, 2))),
            'translation': float(np.linalg.norm(tr[i] - tr[i - 1])),
            'acceleration_zrms': float(np.sqrt(np.mean(((s1 - s0) / np.asarray(twist)) ** 2)))}


def seam_compatible(comp, thr):
    """plan_s PolicySelector.compatible(): every non-degenerate channel <= its threshold."""
    return all(float(comp[k]) <= float(thr[k])
               for k in ('rotation_deg', 'translation', 'acceleration_zrms'))


# --------------------------------------------------------------------- misc
def wasserstein(a, b):
    from scipy.stats import wasserstein_distance
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or not len(b):
        return float('nan')
    return float(wasserstein_distance(a, b))


def people_all():
    return sorted(x.stem for x in (M1 / 'canon').glob('*.npz'))


def pool30():
    return [x for x in people_all() if x not in SUBJ4]


def jdump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, default=float))

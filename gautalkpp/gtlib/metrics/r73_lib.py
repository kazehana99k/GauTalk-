#!/usr/bin/env python3
"""r73 library: BEAT conversation recordings -> head rotation relative to the upper chest at 25 fps, word rows, strata, window quantities.
The low-pass / turning-point / window statements are copies of ob_base_r1/scripts/pat.py, l4c.word_table and r45_dims.ext_stats."""
from gtlib import paths as _gtpaths
import re, sys, warnings
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.io import wavfile
warnings.filterwarnings('ignore', category=wavfile.WavFileWarning)
J = Path(_gtpaths.src('J')); C73 = J / 'r73_beatpc'; D73 = Path(_gtpaths.src('RT/r73_beatpc'))
RAW = D73 / 'raw'; CONV = D73 / 'conv'; FPS = 25; SRC_FPS = 120.0
H = np.array([2.458029769758096, 2.299961397969365, 1.7304939149621639])            # reference-speaker hysteresis (ref_hyst; pitch, yaw, roll), deg
SOS = butter(4, 3.125, fs=FPS, output='sos'); SOS_AA = butter(4, 10.0, fs=SRC_FPS, output='sos'); DE = np.array([5.0, 8.0]); PREPAUSE_S = 0.15
NCOL = 27                                                                                 # Hips 6 + Spine Spine1 Spine2 Spine3 Neck Neck1 Head (3 each)
CHAIN = ('Hips', 'Spine', 'Spine1', 'Spine2', 'Spine3', 'Neck', 'Neck1', 'Head')
Q9 = ('nod', 'vp', 'rp', 'shake', 'vy', 'ry', 'tilt', 'vr', 'rr')


# ------------------------------------------------------------------ pat.py statements
def lowpass(rot):
    rot = np.asarray(rot, float)
    if len(rot) < 30: return rot.copy()
    return sosfiltfilt(SOS, rot, axis=0)


def turning_points(x, h):
    n = len(x)
    if n < 3: return np.zeros(0, int)
    tps = []; mode = 0; hi = lo = x[0]; hi_i = lo_i = 0; ev, ei = x[0], 0
    for i in range(1, n):
        v = x[i]
        if mode == 0:
            if v > hi: hi, hi_i = v, i
            if v < lo: lo, lo_i = v, i
            if hi - v >= h: tps.append(hi_i); mode = -1; ev, ei = v, i
            elif v - lo >= h: tps.append(lo_i); mode = 1; ev, ei = v, i
        elif mode == 1:
            if v > ev: ev, ei = v, i
            elif ev - v >= h: tps.append(ei); mode = -1; ev, ei = v, i
        else:
            if v < ev: ev, ei = v, i
            elif v - ev >= h: tps.append(ei); mode = 1; ev, ei = v, i
    t = np.asarray(tps, int)
    return t[(t > 0) & (t < n - 1)]


def window_q(rot, w0, w1):
    """rot [n, 3] deg (pitch, yaw, roll) at 25 fps; w0 / w1 [R] -> X [R, 9] in Q9 order (per axis: reversals >= 2, RMS speed deg/s, range deg)"""
    lp = lowpass(rot); n = len(lp); a = np.maximum(np.asarray(w0, np.int64), 1); b = np.minimum(np.asarray(w1, np.int64), n); nn = np.maximum(b - a, 1)
    v = np.diff(lp, axis=0, prepend=lp[:1]); c2 = np.cumsum(v ** 2, 0); X = np.zeros((len(a), 9))
    for ax in range(3):
        tp = turning_points(lp[:, ax], H[ax]); ntp = np.searchsorted(tp, b, 'left') - np.searchsorted(tp, a, 'left')
        X[:, 3 * ax] = (ntp >= 2); X[:, 3 * ax + 1] = np.sqrt((c2[b - 1, ax] - c2[a - 1, ax]) / nn) * FPS
        X[:, 3 * ax + 2] = [lp[i:j, ax].max() - lp[i:j, ax].min() if j > i else 0.0 for i, j in zip(a, b)]
    return X


# ------------------------------------------------------------------ BVH
def bvh_motion(path):
    """first NCOL channels of every frame [n, NCOL], frame time; asserts the joint chain and the channel order"""
    with open(path, 'r', errors='replace') as f:
        head = []
        for line in f:
            head.append(line)
            if line.startswith('MOTION'): break
        nfr = int(float(f.readline().split()[1])); ft = float(f.readline().split()[2])
        joints = [l.split()[1] for l in head if l.strip().startswith(('ROOT', 'JOINT'))]; ch = [l.split()[2:] for l in head if l.strip().startswith('CHANNELS')]
        assert tuple(joints[:8]) == CHAIN, joints[:9]
        assert ch[0] == ['Xposition', 'Yposition', 'Zposition', 'Xrotation', 'Yrotation', 'Zrotation'] and all(c == ['Xrotation', 'Yrotation', 'Zrotation'] for c in ch[1:8]), ch[:8]
        M = np.array([l.split(None, NCOL)[:NCOL] for l in f if l.strip()], dtype=np.float64)
    assert M.ndim == 2 and M.shape[1] == NCOL and len(M) >= 250, M.shape; return M, ft, nfr


def _rot(ax, a):
    c, s = np.cos(a), np.sin(a); R = np.zeros(a.shape + (3, 3)); i = ax; j = (ax + 1) % 3; k = (ax + 2) % 3
    R[..., i, i] = 1; R[..., j, j] = c; R[..., j, k] = -s; R[..., k, j] = s; R[..., k, k] = c; return R


def euler_xyz(e):
    e = np.deg2rad(e); return _rot(0, e[:, 0]) @ _rot(1, e[:, 1]) @ _rot(2, e[:, 2])


def rest_rotvec(G):
    """G [n, 3, 3] -> rotation vector (deg) of R_rest^T G, R_rest = chordal mean; components (x, y, z) = (pitch, yaw, roll)"""
    U, _, Vt = np.linalg.svd(G.mean(0)); Rr = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt; Rl = np.einsum('ij,njk->nik', Rr.T, G)
    th = np.arccos(np.clip((np.trace(Rl, axis1=1, axis2=2) - 1) / 2, -1, 1)); v = np.stack([Rl[:, 2, 1] - Rl[:, 1, 2], Rl[:, 0, 2] - Rl[:, 2, 0], Rl[:, 1, 0] - Rl[:, 0, 1]], 1)
    k = np.where(th > 1e-6, th / np.maximum(2 * np.sin(th), 1e-12), 0.5); return np.rad2deg(v * k[:, None]), float(np.rad2deg(th.max()))


def resample25(x, ft):
    fs = 1.0 / ft; assert abs(fs - SRC_FPS) < 0.5, fs; y = sosfiltfilt(SOS_AA, x, axis=0); t = np.arange(len(y)) / SRC_FPS; n25 = int(np.floor(t[-1] * FPS)) + 1; t25 = np.arange(n25) / FPS
    return np.stack([np.interp(t25, t, y[:, k]) for k in range(x.shape[1])], 1)


def head_streams(path):
    M, ft, nhdr = bvh_motion(path); E = [euler_xyz(M[:, 3 + 3 * j: 6 + 3 * j]) for j in range(8)]      # Hips .. Head
    chest = E[5] @ E[6] @ E[7]; hips = E[1] @ E[2] @ E[3] @ E[4] @ E[5] @ E[6] @ E[7]
    rc, mc = rest_rotvec(chest); rh, mh = rest_rotvec(hips)
    return resample25(rc, ft), resample25(rh, ft), dict(n_src=int(len(M)), n_hdr=int(nhdr), frame_time=ft, max_angle_chest=mc, max_angle_hips=mh)


# ------------------------------------------------------------------ text / audio
def textgrid_words(path):
    s = open(path, encoding='utf-8', errors='replace').read(); m = re.search(r'name = "words"(.*?)(?=\n\s*item \[\d+\]:|\Z)', s, re.S); assert m, path
    iv = re.findall(r'xmin = ([\d.eE+-]+)\s*\n\s*xmax = ([\d.eE+-]+)\s*\n\s*text = "([^"]*)"', m.group(1)); xmax = float(re.search(r'^xmax = ([\d.eE+-]+)', s, re.M).group(1))
    return [(float(a), float(b), t) for a, b, t in iv if t.strip()], xmax


def wav_env25(path):
    """25 fps log10(RMS + 1) envelope on the int16 scale; int16 or IEEE-float wav (float samples x 32768), mono"""
    sr, x = wavfile.read(str(path)); assert x.ndim == 1, (path, x.shape)
    x = x.astype(np.float64) * (32768.0 if x.dtype.kind == 'f' else 1.0); hop = sr // FPS; n = len(x) // hop
    return np.log10(np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1)) + 1.0), len(x) / sr


def word_rows(W, n, env):
    """W list (on_s, off_s, text) -> arrays of the usable rows: on, off, w0, w1, pt, dt, prom, prepause, first_ph, raw index (l4c.word_table statements)"""
    on = np.array([int(round(a * FPS)) for a, _, _ in W]); off = np.array([int(round(b * FPS)) for _, b, _ in W]); ph = []; cur = []
    for j in range(len(W)):
        if cur and on[j] - off[cur[-1]] >= 7.5: ph.append(cur); cur = []
        cur.append(j)
    if cur: ph.append(cur)
    R = {k: [] for k in ('j', 'on', 'off', 'w0', 'w1', 'pt', 'dt', 'prom', 'prepause', 'first_ph')}
    for p in ph:
        L = len(p)
        for i, j in enumerate(p):
            w0, w1 = on[j] - 12, off[j] + 12
            if w0 < 1 or w1 > n: continue
            pos = 0.5 if L == 1 else i / (L - 1); pt = 0 if pos < 1 / 3 else (1 if pos < 2 / 3 else 2); dt = int(np.searchsorted(DE, off[j] - on[j], 'right'))
            a_, b_ = min(on[j], len(env) - 1), min(max(off[j], on[j] + 1), len(env)); nxt = (W[j + 1][0] - W[j][1]) if j + 1 < len(W) else np.inf
            R['j'].append(j); R['on'].append(on[j]); R['off'].append(off[j]); R['w0'].append(w0); R['w1'].append(w1); R['pt'].append(pt); R['dt'].append(dt)
            R['prom'].append(float(env[a_:b_].max()) if b_ > a_ else float(env[a_])); R['prepause'].append(bool(nxt >= PREPAUSE_S)); R['first_ph'].append(i == 0)
    return {k: np.asarray(v) for k, v in R.items()}


def ok_token(t):
    return not any(c in t for c in '<[{')

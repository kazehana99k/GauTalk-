#!/usr/bin/env python3
"""r31 shared pose-metric code.
Reused read-only (imported, no statement changed):  r20_repro/scripts/r20_metrics.py  ->  ER.euler_to_R, R54.body_velocity / kinematic_features (FGD-kin),
geo_speed_deg / motion_beats / ba_terms (Bailando BA, sigma 3, == plan_s.community_metrics via r20 gate G-VEC), kin_sums / mom (FGD-kin moments), div_span
(DiffPoseTalk same-input diversity), NEUTRAL, ER.frechet.
New here: per-span flat statistic vectors aggregated per video (so a bootstrap / null replicate = weighted sum of video vectors), FD-win, within-sequence
diversity, BA_pk, per-axis speed / acceleration W1 (log-grid CDF) + JS, L1 / L1_c, std ratio."""
from gtlib import paths as _gtpaths
import sys, itertools
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import argrelextrema
J = Path ( _gtpaths.src('J') )
sys.dont_write_bytecode = True
pass
from gtlib.metrics import r20_metrics as M20                                                                 # noqa: E402  (frozen r20 copy, read-only)
ER, R54 = M20.ER, M20.R54
FPS = 25.0; WIN = 50; HOP = 25; WDIV = 50
NB = 2000; LOGLO, LOGHI = -3.0, 6.0; UE = 10 ** (LOGLO + (np.arange(NB) + 1) * (LOGHI - LOGLO) / NB)   # bin upper edges (mass placed at upper edge)
DU = np.diff(UE)
QN = ['w', 'a', 'w_p', 'w_y', 'w_r', 'a_p', 'a_y', 'a_r']; NQ = len(QN); NJS = 65
R2D = 180.0 / np.pi
# flat layout
LAY = {}
_o = 0
for name, size in (('n', 1), ('ba', 5), ('kin', 91), ('win', 1 + 18 + 324), ('wdiv', 2), ('hl', NQ * NB), ('hj', NQ * NJS), ('l1', 6), ('sd', 6), ('l1n', 1)):
    LAY[name] = slice(_o, _o + size); _o += size
FLAT = _o


def quantities(rot_deg, R):
    v = R54.body_velocity(R) * R2D                       # deg/s, body frame (r54)
    a = np.diff(v, axis=0) * FPS
    e = np.asarray(rot_deg, np.float64); de = np.diff(e, axis=0) * FPS; dde = np.diff(e, n=2, axis=0) * FPS * FPS
    return [np.linalg.norm(v, axis=1), np.linalg.norm(a, axis=1), np.abs(de[:, 0]), np.abs(de[:, 1]), np.abs(de[:, 2]), np.abs(dde[:, 0]), np.abs(dde[:, 1]), np.abs(dde[:, 2])]


def logbin(x):
    lx = np.log10(np.maximum(x, 1e-300)); b = np.ceil((lx - LOGLO) * NB / (LOGHI - LOGLO)).astype(np.int64) - 1
    return np.clip(b, 0, NB - 1)


def win_feats(e):
    n = len(e); out = []
    for s in range(0, n - WIN + 1, HOP):
        w = e[s:s + WIN]; v = np.diff(w, axis=0) * FPS; a = np.diff(w, n=2, axis=0) * FPS * FPS
        out.append(np.r_[w.mean(0), w.std(0), np.abs(v).mean(0), v.std(0), np.abs(a).mean(0), a.std(0)])
    return np.asarray(out).reshape(-1, 18)


def wdiv_terms(R):
    n = len(R); k = n // WDIV
    if k < 2: return 0.0, 0
    W = R[:k * WDIV].reshape(k, WDIV, 3, 3); s = 0.0; c = 0
    for i, j in itertools.combinations(range(k), 2):
        rel = np.einsum('tji,tjk->tik', W[i], W[j]); cc = np.clip((np.trace(rel, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0)
        s += float(np.mean(np.rad2deg(np.arccos(cc)))); c += 1
    return s, c


def span_vec(rot_deg, onset, thr_on, js_hi, real_rot=None):
    """flat statistic vector of one span.  js_hi[q] = REAL fit p99.5 of quantity q (JS upper edge)."""
    rot_deg = np.asarray(rot_deg, np.float64); n = len(rot_deg); x = np.zeros(FLAT)
    x[LAY['n']] = n
    R = ER.euler_to_R(rot_deg)
    g = M20.geo_speed_deg(R); mb = M20.motion_beats(g)
    on = np.asarray(onset, np.float64) >= thr_on; ab = np.flatnonzero(on & np.r_[True, ~on[:-1]]).astype(np.int64)
    s, k = M20.ba_terms(ab, mb); s2, _ = M20.ba_terms(ab, (mb + n // 2) % n)
    mpk = np.asarray(argrelextrema(gaussian_filter1d(g, sigma=5.0), np.greater)[0] + 1, np.int64); s3, _ = M20.ba_terms(ab, mpk)
    x[LAY['ba']] = [s, k, s2, s3, len(mb)]
    x[LAY['kin']] = M20.kin_sums(R54.kinematic_features(R, M20.NEUTRAL))
    F = win_feats(rot_deg); x[LAY['win']] = np.r_[len(F), F.sum(0), (F.T @ F).ravel()]
    x[LAY['wdiv']] = wdiv_terms(R)
    Q = quantities(rot_deg, R); hl = np.zeros((NQ, NB)); hj = np.zeros((NQ, NJS))
    for qi, q in enumerate(Q):
        hl[qi] = np.bincount(logbin(q), minlength=NB)
        b = np.minimum((q / js_hi[qi] * (NJS - 1)).astype(np.int64), NJS - 1); hj[qi] = np.bincount(b, minlength=NJS)
    x[LAY['hl']] = hl.ravel(); x[LAY['hj']] = hj.ravel()
    sd = rot_deg.std(0)
    if real_rot is not None:
        rr = np.asarray(real_rot, np.float64); d = np.abs(rot_deg - rr).sum(0); dc = np.abs((rot_deg - rot_deg.mean(0)) - (rr - rr.mean(0))).sum(0)
        x[LAY['l1']] = np.r_[d, dc]; x[LAY['sd']] = np.r_[n * sd, n * rr.std(0)]; x[LAY['l1n']] = n
    else:
        x[LAY['sd']] = np.r_[n * sd, n * sd]
    return x


def g(x, name): return x[..., LAY[name]]


def mom_k(S, d, sc):
    n = S[0]; mu = S[1:1 + d] / n; C = (S[1 + d:].reshape(d, d) - n * np.outer(mu, mu)) / (n - 1); D = 1.0 / sc
    return mu * D, C * np.outer(D, D)


def w1_log(ha, hr):
    ca = np.cumsum(ha) / max(ha.sum(), 1); cr = np.cumsum(hr) / max(hr.sum(), 1); return float(np.sum(np.abs(ca - cr)[:-1] * DU))


def js(ha, hr):
    p = ha / max(ha.sum(), 1); q = hr / max(hr.sum(), 1); m = 0.5 * (p + q)
    def kl(a, b):
        z = a > 0; return float(np.sum(a[z] * np.log2(a[z] / b[z])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def hq(h, qv):
    c = np.cumsum(h) / max(h.sum(), 1); return float(UE[min(np.searchsorted(c, qv), NB - 1)])


class RefStats:
    def __init__(self, xr, sc_kin, sc_win):
        self.x = xr; self.sc_kin = sc_kin; self.sc_win = sc_win
        self.kin = mom_k(g(xr, 'kin'), 9, sc_kin); self.win = mom_k(g(xr, 'win'), 18, sc_win)
        self.hl = g(xr, 'hl').reshape(NQ, NB); self.hj = g(xr, 'hj').reshape(NQ, NJS)


def read(x, ref):
    """metrics of an aggregated set vector x against reference ref (RefStats)."""
    o = {}; ba = g(x, 'ba'); secs = g(x, 'n')[0] / FPS
    o['BA'] = ba[0] / ba[1] if ba[1] else np.nan; o['BA_shift'] = ba[2] / ba[1] if ba[1] else np.nan; o['BA_excess'] = o['BA'] - o['BA_shift']
    o['BA_pk'] = ba[3] / ba[1] if ba[1] else np.nan; o['mbeat_per_s'] = ba[4] / secs
    o['FD_kin'] = float(ER.frechet(*mom_k(g(x, 'kin'), 9, ref.sc_kin), *ref.kin))
    wn = g(x, 'win')
    o['FD_win'] = float(ER.frechet(*mom_k(wn, 18, ref.sc_win), *ref.win)) if wn[0] > 2 else np.nan
    wd = g(x, 'wdiv'); o['WDIV'] = wd[0] / wd[1] if wd[1] else np.nan
    hl = g(x, 'hl').reshape(NQ, NB); hj = g(x, 'hj').reshape(NQ, NJS)
    for qi, q in enumerate(QN):
        o[f'W1_{q}'] = w1_log(hl[qi], ref.hl[qi]); o[f'JS_{q}'] = js(hj[qi], ref.hj[qi])
        o[f'med_{q}'] = hq(hl[qi], 0.5); o[f'p90_{q}'] = hq(hl[qi], 0.9)
    l1 = g(x, 'l1'); nn = g(x, 'l1n')[0]
    if nn > 0:
        for i, ax in enumerate('pyr'): o[f'L1_{ax}'] = l1[i] / nn; o[f'L1c_{ax}'] = l1[3 + i] / nn
        o['L1'] = l1[:3].sum() / nn / 3; o['L1c'] = l1[3:].sum() / nn / 3
    sd = g(x, 'sd')
    for i, ax in enumerate('pyr'): o[f'SDR_{ax}'] = sd[i] / sd[3 + i] if sd[3 + i] > 0 else np.nan
    return o


def apd_span(Rs):
    return M20.div_span(Rs)

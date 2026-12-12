#!/usr/bin/env python3
"""STEP 3D-FIX decode-level stiffness fixes.  New file in p3dlib
(p3dlib = byte copy of sg/p3b/build/p3blib; originals never edited).  Pure numpy functions; signal primitives are those of sg/p3d/diag/stiff.py.
  ExLib                 exemplar tables over the split 0-6 retrieval library (row order == p2b_fixlib.Realiser.LF):
                        row -> (library span, s_ex, d_ex); per library span the T1 residual stream (real translation - integrated M1 regression of the
                        real rotation) and the T2 detail stream (bandpass 1-8 Hz of real rotation - ORACLE16 own-code reconstruction)
  vreg / preg           M1 regression (stiff Ref.beta, LP angular velocity lags -4..4, edge frames padded) and its trapezoid integral / 25
  t1_translation(...)   T1: tr_from + per token (P_reg of the generated rotation minus its endpoint chord) + stretched exemplar residual (F+T convention)
  t2_detail(...)        T2: g * w * E pieces, pinned to 0 at every token start and at the last frame (piecewise-linear knot correction)
  t3_delta(...)         T3: s_ax * (m(tau) - tau) * (q(1) - q(0)) per token, m = minimum-jerk quintic; zero at tau 0
All three leave every token-start value bit-identical (T1: translation; T2 / T3: rotation)."""
import numpy as np
from gtlib.core import p2b_common as C
OC = C.OC
import sys
pass
from gtlib.sg import stiff as ST                                                                         # noqa: E402  (sg/p3d/diag/stiff.py, read-only)
STIFF_MD5 = 'b2a3fc5926a9320a301e08a71368101a'
pass
CRIT = C.J / 'SG_PHASE3D_CRITERION.md'; CRIT_MD5 = '83655868d699b8623d7e5413dae36a87'
pass
REF_FIT = C.J / 'sg/p3d/diag/out/ref_fit.npz'
JUNC_HALF = 2; MASK_SMOOTH = 5; T2_GRID = tuple(np.round(np.arange(0, 2.0001, 0.05), 2))


# ------------------------------------------------------------------ M1 regression and its integral
def vreg(rot, beta):
    """regression LP translation velocity [n, 3] from the LP angular velocity of rot (lags -4..4; frames outside [4, n-5] use edge-replicated v)"""
    v = ST.d25(ST.lowpass(np.asarray(rot, np.float64))); n = len(v); L = max(ST.LAGS)
    if n == 0: return np.zeros((0, 3))
    vp = np.pad(v, ((L, L), (0, 0)), mode='edge')
    X = np.concatenate([np.ones((n, 1))] + [vp[L + l:L + l + n] for l in ST.LAGS], 1)
    return X @ np.asarray(beta, np.float64)


def preg(rot, beta):
    """trapezoid integral of vreg / 25, P(0) = 0"""
    vr = vreg(rot, beta); P = np.zeros_like(vr)
    if len(vr) > 1: P[1:] = np.cumsum(0.5 * (vr[1:] + vr[:-1]), 0) / ST.FPS
    return P


def chord_res(x):
    """x [D+1, 3] -> x - x[0] - tau (x[-1] - x[0]), tau = j / D (D = 0 -> zeros); first value exactly 0"""
    x = np.asarray(x, np.float64); D = len(x) - 1
    if D <= 0: return np.zeros_like(x)
    tau = (np.arange(D + 1) / D)[:, None]
    return x - x[0] - tau * (x[-1] - x[0])


def stretch(r, d):
    """== ft2_common.stretch: r [D+1, 3] on tau = linspace(0, 1, D+1) -> values at tau = linspace(0, 1, d+1)[:-1] (linear); D = 0 -> zeros"""
    D = len(r) - 1
    if D <= 0: return np.zeros((d, r.shape[1]))
    tl = np.linspace(0, 1, D + 1); tg = np.linspace(0, 1, d + 1)[:-1]
    return np.stack([np.interp(tg, tl, r[:, j]) for j in range(r.shape[1])], 1)


# ------------------------------------------------------------------ exemplar library
class ExLib:
    def __init__(self, d):
        self.d = d
        for k, v in d.items(): setattr(self, k, v)

    @staticmethod
    def build(beta, log=None):
        D = C.data(); meta = D.meta
        lib_ids = [s['j'] for s in D.spans if s['split'] in C.LIB_SPLITS]
        n_sp = np.asarray([D.spans[j]['n'] for j in lib_ids], np.int64); off = np.r_[0, np.cumsum(n_sp)]
        R1 = np.zeros((int(off[-1]), 3)); E2 = np.zeros((int(off[-1]), 3)); row_sp, row_s, row_d, LF = [], [], [], []
        for q, j in enumerate(lib_ids):
            s = D.spans[j]; assert s['split'] in C.LIB_SPLITS
            pose = np.asarray(D.F['pose'][s['fs']:s['fs'] + s['n'], :6], np.float64); g = D.segs(j, ('s', 'dur', 'fine'))
            st = np.asarray(g['s'], np.int64); du = np.asarray(g['dur'], np.int64); n = s['n']
            assert st[0] == 0 and np.array_equal(st[1:], st[:-1] + du[:-1]) and st[-1] + du[-1] <= n, j
            rot, tr = pose[:, :3], pose[:, 3:6]
            R1[off[q]:off[q + 1]] = tr - preg(rot, beta)
            rec = OC.rot_from(st, du, pose[st], np.asarray(g['fine'], np.float64), g['fine'][:, 6:22], meta, n)   # ORACLE16 (alpha 1, own codes)
            E2[off[q]:off[q + 1]] = ST.bandpass(rot - rec)
            row_sp.append(np.full(len(st), q, np.int64)); row_s.append(st); row_d.append(du); LF.append(np.asarray(g['fine']))
            if log and q % 100 == 0: log('exlib', q, len(lib_ids))
        return ExLib(dict(lib_ids=np.asarray(lib_ids, np.int64), n_sp=n_sp, off=off, R1=R1, E2=E2, row_sp=np.concatenate(row_sp), row_s=np.concatenate(row_s),
                          row_d=np.concatenate(row_d), LF=np.concatenate(LF)))

    def save(self, p):
        np.savez(p, **self.d)

    @staticmethod
    def load(p):
        z = np.load(p); return ExLib({k: z[k] for k in z.files})

    def t1_res(self, r):
        """chord residual of library row r's T1 residual stream over [s_ex, min(s_ex + d_ex, n_ex - 1)]"""
        q = int(self.row_sp[r]); s = int(self.row_s[r]); d = int(self.row_d[r]); n = int(self.n_sp[q]); e = min(s + d, n - 1)
        return chord_res(self.R1[self.off[q] + s:self.off[q] + e + 1])

    def t2_piece(self, r, d):
        """d frames of the T2 detail stream from s_ex (beyond the span end: reflected index, then clipped)"""
        q = int(self.row_sp[r]); s = int(self.row_s[r]); n = int(self.n_sp[q]); idx = s + np.arange(d)
        idx = np.where(idx >= n, 2 * (n - 1) - idx, idx); idx = np.clip(idx, 0, n - 1)
        return self.E2[self.off[q] + idx]


# ------------------------------------------------------------------ T1 translation
def t1_translation(tr_sq, rot, T, Dd, rows, ex, beta, zero_res=False):
    """tr_sq [n, 3] = p2b_common.tr_from of the stream; rot [n, 3] the configuration's final rotation; T / Dd token starts / durations (stream frames,
    T[0] == 0), rows library row per token.  Returns tr_T1 [n, 3] (token-start values bit-identical to tr_sq)."""
    tr = np.array(tr_sq, np.float64, copy=True); n = len(tr); P = preg(rot, beta); t00 = int(T[0])
    for k in range(len(T)):
        s = int(T[k] - t00); d = int(Dd[k])
        if s >= n: break
        e = min(s + d, n); Dk = min(s + d, n - 1) - s; j = np.arange(e - s)
        if Dk > 0: q = P[s:e] - P[s] - (j / Dk)[:, None] * (P[s + Dk] - P[s])
        else: q = np.zeros((e - s, 3))
        r = np.zeros((e - s, 3)) if zero_res else stretch(ex.t1_res(int(rows[k])), d)[:e - s]
        tr[s:e] = tr[s:e] + (q + r)
    return tr


# ------------------------------------------------------------------ T2 detail
def t2_mask(rot_sq, T, n, P20):
    rate = np.linalg.norm(ST.d25(ST.lowpass(np.asarray(rot_sq, np.float64))), axis=1); ind = rate < P20
    for s in np.asarray(T, np.int64)[1:]:
        if 0 <= s < n: ind[max(0, s - JUNC_HALF):min(n, s + JUNC_HALF + 1)] = True
    return np.convolve(ind.astype(np.float64), np.ones(MASK_SMOOTH) / MASK_SMOOTH, mode='same')


def t2_unit(rot_sq, T, Dd, rows, ex, P20):
    """pinned detail signal at gain 1: D1 [n, 3] (0 at every token start < n and at frame n-1); T2 rotation = rot_sq + g * D1"""
    rot_sq = np.asarray(rot_sq, np.float64); n = len(rot_sq); t00 = int(T[0]); Ep = np.zeros((n, 3)); starts = []
    for k in range(len(T)):
        s = int(T[k] - t00); d = int(Dd[k])
        if s >= n: break
        e = min(s + d, n); Ep[s:e] = ex.t2_piece(int(rows[k]), d)[:e - s]; starts.append(s)
    w = t2_mask(rot_sq, np.asarray(T, np.int64) - t00, n, P20); Dr = w[:, None] * Ep
    kn = np.unique(np.r_[np.asarray(starts, np.int64), n - 1]); t = np.arange(n)
    corr = np.stack([np.interp(t, kn, Dr[kn, a]) for a in range(3)], 1)
    D1 = Dr - corr; D1[kn] = Dr[kn] - Dr[kn]                                                 # exact zeros at the knots (interp returns fp[i] at xp[i])
    return D1, w


def t2_unit_bl(rot_sq, T, Dd, rows, ex, P20):
    """AMENDMENT 2 (protocol_fix_amend2.json): band-limited T2 detail at gain 1: D1 = bandpass_1-8Hz(w * E) over the whole stream (stiff.SOS_BP, zero phase);
    no per-token pinning (the knot pinning of t2_unit put 34-35 % of the added energy below 0.5 Hz and failed G-T2-BAND).  E pieces and mask w as t2_unit."""
    rot_sq = np.asarray(rot_sq, np.float64); n = len(rot_sq); t00 = int(T[0]); Ep = np.zeros((n, 3))
    for k in range(len(T)):
        s = int(T[k] - t00); d = int(Dd[k])
        if s >= n: break
        e = min(s + d, n); Ep[s:e] = ex.t2_piece(int(rows[k]), d)[:e - s]
    w = t2_mask(rot_sq, np.asarray(T, np.int64) - t00, n, P20)
    return ST.bandpass(w[:, None] * Ep), w


def t2_apply(rot_sq, D1, g):
    if float(g) == 0.0: return rot_sq
    return np.asarray(rot_sq, np.float64) + float(g) * D1


# ------------------------------------------------------------------ T3 minimum-jerk endpoint interpolation
def minjerk(tau):
    return tau ** 3 * (10 - 15 * tau + 6 * tau ** 2)


def t3_delta(T, Dd, Fi, co, meta, n, s_ax=(1.0, 1.0, 1.0)):
    """per-frame rotation increment of T3 over the realised rotation: s_ax * (m(tau) - tau) * (q(1) - q(0)), q = tk F + (pm + co pv) (rot_from_alpha's q)"""
    pm, pv, NP = np.asarray(meta['pm'], float), np.asarray(meta['pv'], float), int(meta['npath']); tk = np.linspace(0, 1, NP)
    out = np.zeros((n, 3)); t00 = int(T[0]); Fi = np.asarray(Fi, float); s_ax = np.asarray(s_ax, np.float64)
    for k in range(len(T)):
        s = int(T[k] - t00); d = int(Dd[k])
        if s >= n: break
        res = (pm + co[k] @ pv).reshape(NP, 3); q = tk[:, None] * Fi[k, None, :3] + res; dq = q[-1] - q[0]
        tau = np.linspace(0, 1, d + 1)[:-1]; e = min(s + d, n)
        out[s:e] = ((minjerk(tau) - tau)[:, None] * dq[None] * s_ax[None])[:e - s]
    return out


def t3_apply(rot_sq, delta):
    return np.asarray(rot_sq, np.float64) + delta


# ------------------------------------------------------------------ invariants
def starts_equal(a, b, T, n):
    s = np.asarray(T, np.int64) - int(T[0]); s = s[s < n]
    return bool(np.array_equal(np.asarray(a)[s], np.asarray(b)[s]))

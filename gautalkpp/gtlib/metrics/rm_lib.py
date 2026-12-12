#!/usr/bin/env python3
"""r10/measure (STAGE A1 MEASURE, real-human range of the reference speaker's head motion) -- shared code.
Read-only use of the frozen scorer library (r1/registry/scripts/evalreg.py -> erlib == sg/p4d/fix/d4lib): data access, Real7, the realisation chain
(p2c_lib.rot_from_alpha -> p3b_core.apply_sax -> p3c_core.hermite_blend -> p2b_common.tr_from / d4_t2c -> p3d_fix.t1_translation).  Nothing under r1 / sg is written.
Statistics are computed on the low-passed signal (stiff.lowpass == pat.lowpass, 4th-order Butterworth 3.125 Hz, zero phase) for REAL and generated streams alike.
Splits: thresholds / envelopes from REAL splits 0-6 only; split 7 for the comparison; split 8 / 9 are not used here."""
from gtlib import paths as _gtpaths   # root directories and data-file names (gtlib.paths)
import os, sys, json, time, hashlib
from pathlib import Path
J = Path(_gtpaths.src('J')); M = J / 'r10/measure'; OUT = M / 'out'
pass
import numpy as np                                                                         # noqa: E402
from scipy.signal import find_peaks                                                        # noqa: E402
from gtlib.metrics import evalreg as ER                                                                       # noqa: E402  (read-only, frozen 416e6797)
_L = ER.libs(); C, B3, C3, FX3, FL, P3, T2, ST = (_L[k] for k in ('C', 'B3', 'C3', 'FX3', 'FL', 'P3', 'T2', 'ST'))
from gtlib.core import p2c_lib as PL                                                                       # noqa: E402  (erlib copy, first on sys.path)
from gtlib.core import p4_common as P4C                                                                    # noqa: E402  (erlib copy; PA() = sg/p4/attr/p4attr.py md5-checked)
OC = C.OC
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
FPS = 25; WINS = (50, 100); HOLD_MIN = 3
SEM_FILE = J / 'sg/p3/sem/feats' / _gtpaths.fname('sem_frames')   # reference-speaker semantic frames (set by the caller)
THR_FILE = OUT / 'thresholds_fit.json'
ARMS = dict(
    G4=(J / 'sg/p4/train/gen/s7/P4E3_k3_true_cfg1.5_g3.npz', 'own0'),
    G4s=(J / 'sg/p4d/fix/gen/s7/D4t085s_k3_true_cfg1.5_g3.npz', 'own0'),
    SEM=(J / 'sg/p3c/seam/gen/s7/GEMBMLM3C_wc0_k3_true_cfg1_g3.npz', 'own2'),
    KR0Tt100=(Path(_gtpaths.src('RT/kinr/gen/s7/KR0Tt100_k3_true_cfg1.5_g3.npz')), 'own0'),
)
G4_STAGES = ('chord', 'ex_a1', 'ex_a12', 'sax', 'final', 'final_trSQ')
WCOLS = ('unit', 'span', 'draw', 'widx',
         'std_p', 'std_y', 'std_r', 'rng_p', 'rng_y', 'rng_r', 'sp10', 'sp50', 'sp90', 'sp99', 'ac50', 'ac90',
         'still', 'hold_max', 'n_hold', 'rev_y', 'rev_p', 'rev_r', 'rev_y2', 'rev_p2', 'rev_any', 'pk_rate', 'sc_f', 'dom_f',
         'std_tx', 'std_ty', 'tsp90', 'rev_tx', 'ctx_vad', 'ctx_env', 'ctx_neg', 'ctx_on')
TCOLS = ('unit', 'span', 'draw', 'dur', 'd_p', 'd_y', 'd_r', 's_YD', 's_logns1', 's_logpeak', 'r_YD', 'r_ns', 'r_logpeak')
HB = dict(sp=(1.0, 200), ac=(10.0, 200), hold=(1, 500), ipi=(1, 500), rvi=(1, 500))          # (bin width, n bins incl. overflow)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def jdump(o, p):
    json.dump(o, open(p, 'w'), indent=1, ensure_ascii=False, default=lambda x: x.tolist() if hasattr(x, 'tolist') else (float(x) if np.isscalar(x) else str(x)))


_SEM = {}


def sem_neg():
    if 'S' not in _SEM: _SEM['S'] = np.load(SEM_FILE, mmap_mode='r')
    return _SEM['S']


def span_ctx(j):
    """per-frame context of cache span j: vad (pa[:,0] > 0.5), env_z (pa[:,1]), onset (pa[:,2]), lexical NEG flag (sem_frames col 0 L_NEG > 0.5)"""
    D = C.data(); s = D.spans[j]; a, b = s['fs'], s['fs'] + s['n']; pa = np.asarray(D.F['pa'][a:b], np.float64)
    neg = np.asarray(sem_neg()[a:b, 0], np.float32) > 0.5
    return np.c_[(pa[:, 0] > 0.5).astype(np.float64), pa[:, 1], pa[:, 2], neg.astype(np.float64)]


# ------------------------------------------------------------------ frame features of one stream
def schmitt_events(x, h):
    """frames at which the sign of x flips, counting only samples with |x| > h (== jitter.reversals event positions)"""
    idx = np.flatnonzero(np.abs(x) > h)
    if len(idx) < 2: return np.zeros(0, np.int64)
    s = np.sign(x[idx]); ch = np.flatnonzero(s[1:] != s[:-1]) + 1
    return idx[ch].astype(np.int64)


def runs(b):
    """start, length of runs of True in a bool vector"""
    x = np.r_[0, b.astype(np.int8), 0]; d = np.diff(x); s = np.flatnonzero(d == 1); e = np.flatnonzero(d == -1)
    return s, e - s


def longest_run_rows(B):
    c = np.cumsum(B, axis=1); r = np.maximum.accumulate(np.where(~B, c, 0), axis=1); return (c - r).max(1)


def frame_feats(rot, tr, thr):
    rot = np.asarray(rot, np.float64); tr = np.asarray(tr, np.float64)
    lr = ST.lowpass(rot); v = ST.d25(lr); a = ST.d25(v); lt = ST.lowpass(tr[:, :2]); vt = ST.d25(lt)
    sp = np.linalg.norm(v, axis=1); ac = np.linalg.norm(a, axis=1); tsp = np.linalg.norm(vt, axis=1)
    still = sp < thr['still_speed']
    h1, h2 = thr['rev_h1'], thr['rev_h2']
    ev = {ax: schmitt_events(v[:, i], h1[i]) for i, ax in enumerate('pyr')}
    ev2 = {ax: schmitt_events(v[:, i], h2[i]) for i, ax in ((0, 'p'), (1, 'y'))}
    evtx = schmitt_events(vt[:, 0], thr['rev_htx'])
    pk, _ = find_peaks(sp, prominence=thr['peak_prom'], distance=3)
    hs, hl = runs(still)
    return dict(lr=lr, v=v, sp=sp, ac=ac, lt=lt, tsp=tsp, still=still, ev=ev, ev2=ev2, evtx=evtx, pk=pk, hs=hs, hl=hl, n=len(rot))


FREQ = {W: np.fft.rfftfreq(W, 1.0 / FPS) for W in WINS}; HANN = {W: np.hanning(W) for W in WINS}
FMASK = {W: (FREQ[W] >= 0.25) & (FREQ[W] <= 5.0) for W in WINS}


def window_rows(ff, ctx, W, ids4):
    n = ff['n']; nw = n // W
    if nw == 0: return np.zeros((0, len(WCOLS)), np.float32)
    m = nw * W; R = lambda x: x[:m].reshape(nw, W, *x.shape[1:]); sec = W / FPS
    lrw = R(ff['lr']); spw = R(ff['sp']); acw = R(ff['ac']); stw = R(ff['still'])
    cnt = lambda e: np.bincount(np.asarray(e, np.int64) // W, minlength=nw + 1)[:nw] / sec
    hold_starts = ff['hs'][ff['hl'] >= HOLD_MIN]
    evany = np.unique(np.r_[ff['ev']['y'], ff['ev']['p']])
    V = R(ff['v']); V = V - V.mean(1, keepdims=True); P = (np.abs(np.fft.rfft(V * HANN[W][None, :, None], axis=1)) ** 2).sum(2)[:, FMASK[W]]
    f = FREQ[W][FMASK[W]]; Ps = P.sum(1); sc = np.where(Ps > 0, (P * f[None]).sum(1) / np.maximum(Ps, 1e-30), np.nan); dom = f[np.argmax(P, 1)]
    ltw = R(ff['lt']); tsw = R(ff['tsp']); cw = R(ctx)
    cols = [np.full(nw, ids4[0]), np.full(nw, ids4[1]), np.full(nw, ids4[2]), np.arange(nw),
            *lrw.std(1).T, *np.ptp(lrw, axis=1).T, *np.percentile(spw, [10, 50, 90, 99], axis=1), *np.percentile(acw, [50, 90], axis=1),
            stw.mean(1), longest_run_rows(stw) / FPS, cnt(hold_starts), cnt(ff['ev']['y']), cnt(ff['ev']['p']), cnt(ff['ev']['r']),
            cnt(ff['ev2']['y']), cnt(ff['ev2']['p']), cnt(evany), cnt(ff['pk']), sc, dom,
            ltw[:, :, 0].std(1), ltw[:, :, 1].std(1), np.percentile(tsw, 90, axis=1), cnt(ff['evtx']),
            cw[:, :, 0].mean(1), cw[:, :, 1].mean(1), (cw[:, :, 3].max(1) > 0).astype(float), cw[:, :, 2].sum(1) / sec]
    return np.stack(cols, 1).astype(np.float32)


class Coll:
    def __init__(self, units, thr):
        self.units = list(units); self.ui = {u: i for i, u in enumerate(self.units)}; self.thr = thr; nU = len(self.units)
        self.rows = {W: [] for W in WINS}; self.tok = []
        self.H = {k: np.zeros((nU, nb), np.int64) for k, (_, nb) in HB.items()}; self.nfr = np.zeros(nU, np.int64)

    def add(self, unit, span, draw, rot, tr, ctx, tok=None):
        ff = frame_feats(rot, tr, self.thr); u = self.ui[unit]
        for W in WINS: self.rows[W].append(window_rows(ff, ctx, W, (u, span, draw)))
        b = lambda x, w, nb: np.bincount(np.minimum((np.asarray(x, np.float64) / w).astype(np.int64), nb - 1), minlength=nb)
        self.H['sp'][u] += b(ff['sp'], *HB['sp']); self.H['ac'][u] += b(ff['ac'], *HB['ac'])
        self.H['hold'][u] += b(ff['hl'], *HB['hold']); self.H['ipi'][u] += b(np.diff(ff['pk']), *HB['ipi']); self.H['rvi'][u] += b(np.diff(ff['ev']['y']), *HB['rvi'])
        self.nfr[u] += ff['n']
        if tok is not None: self.tok.append(np.c_[np.full(len(tok), u), np.full(len(tok), span), np.full(len(tok), draw), tok].astype(np.float32))

    def arrays(self, prefix):
        d = {f'{prefix}__rows{W}': (np.concatenate(self.rows[W], 0) if self.rows[W] else np.zeros((0, len(WCOLS)), np.float32)) for W in WINS}
        for k, v in self.H.items(): d[f'{prefix}__H_{k}'] = v
        d[f'{prefix}__nfr'] = self.nfr
        if self.tok: d[f'{prefix}__tok'] = np.concatenate(self.tok, 0)
        return d


def realised_attrs(rot, s0, du):
    """p4attr.seg_attrs of the given rotation on token / segment windows (s < n - 1); returns [S, 3] (YD, ns, logpeak), NaN rows where not computable"""
    PA = P4C.PA()
    n = len(rot); out = np.full((len(s0), 3), np.nan); ok = (s0 < n - 1) & (du > 0)
    if ok.any():
        a = PA.seg_attrs(rot, s0[ok], du[ok]); out[ok] = np.c_[a['YD'], a['ns'], a['logpeak']]
    return out


def chord_rot(T, Dd, P0, Fi, n):
    """token skeleton: P0[k, :3] + tau Fi[k, :3] over each token (no exemplar detail; == rot_from_alpha with res = 0), last value held"""
    traj = np.full((n, 3), np.nan); t00 = T[0]; P0 = np.asarray(P0, np.float64); Fi = np.asarray(Fi, np.float64)
    for k in range(len(T)):
        s = int(T[k] - t00); d = int(Dd[k])
        if s >= n: break
        tau = np.arange(d) / d; e = min(s + d, n); traj[s:e] = (P0[k, :3][None] + tau[:, None] * Fi[k, None, :3])[:e - s]
    bad = np.isnan(traj).any(1)
    if bad.any() and (~bad).any(): last = np.flatnonzero(~bad)[-1]; traj[last + 1:] = traj[last]
    return traj


def real_chord(rot, st, n):
    """real skeleton: piecewise-linear interpolation of the real rotation through the real segment starts (+ last frame)"""
    kn = np.unique(np.r_[np.asarray(st, np.int64), n - 1]); kn = kn[kn < n]
    return np.stack([np.interp(np.arange(n), kn, rot[kn, a]) for a in range(3)], 1)

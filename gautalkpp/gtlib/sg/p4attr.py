#!/usr/bin/env python3
"""p4attr -- SG PHASE 4 STEP P4-ATTR key module.
Semantic-expressive segment attributes, their split 0-6 standardisation, the extended retrieval key KX and the current SEM realisation stack.

Import (any phase-4 script):
    from gtlib.sg import p4attr as PA
  It imports p2b_common / p3_common / p3b_core / p3c_core / p3d_fix from whichever library copy is first on sys.path; if none is, the byte copies in
  sg/p3d/fix/p3dlib are used (appended to sys.path).

Attributes (PLAN section 1; computed on a span's rotation stream rot [n, 3] deg (pitch, yaw, roll); segment k = frames [s, e), e = s + d, ee = min(e, n-1)):
  YD       sum_{f=s+1..ee} v2[f, yaw] / max(sum (v2[f, pitch] + v2[f, yaw]), 1e-12),  v = diff(pat.lowpass(rot)) (first frame 0)
           (== ob_base_r2 evr2_units.attrs YD == pat.Stream(rot, h).window(s+1, ee+1)['yd'], the scorer's yd on the segment frames)
  logpeak  log(pk + 1), pk = max_{f=s+1..ee} |v[f]| x 25 (deg/s)                     (== evr2_units.attrs logpeak)
  ns       min(#turning points + 1, 5) of lp6[s:ee+1, ax] with hysteresis HS[ax]; lp6 = sosfiltfilt(labeller-A 6 Hz SOS, rot) over the span (n > 15),
           ax = argmax ptp(rot[s:ee+1]), HS = [1.0, 1.25, 1.5]                        (== evr2_units.attrs ns_raw, R2's HS rule)
  logns1   log(ns + 1)   (the key / MDN quantity)
  Attribute vector order everywhere: A = [YD, logns1, logpeak] (raw); z(A) = (A - MU) / SD with MU / SD from all split 0-6 segments (out/<data file>).

Extended key (PLAN section 3): KX(F, A) = [KYDK.K0(F), w_YD z(YD), w_NS z(logns1), w_PK z(logpeak)]; primary w = (1, 1, 1) (frozen, W_PRIMARY).
  Zero-weight columns are dropped, so w = (0, 0, 0) is exactly KYDK.K0 (cells, fallback and KD-tree identical to p2b_common.KYDK).

API
  seg_attrs(rot, starts, durs)              -> dict YD, ns, logns1, logpeak, pk, ax, ntp3 per segment of ONE span
  span_attr_matrix(rot, starts, durs)       -> [S, 3] raw A of one span (for realised / generated streams: self-check of the realised attributes)
  load_attrs() / load_stats()               -> full-length cache-order arrays (61,353 rows; split 8 rows NaN / -1, valid mask) / dict(MU, SD, ...)
  attr_rows(rows) -> [len(rows), 3] raw A;  zA(A, stats=None) -> standardised;  unzA(Z, stats=None) -> raw;  stats_from_rows(rows) (CV folds)
  KeyLibX(LF, LD, LB, fsd, K, LA, w)        extended-key library (KYDK cell rules); .index(Fi, A, dr, bk, mask=None) -> library rows (-1 where not queried);
                                            .paths(...) -> (co [.., 16], ix);  .key(F, A)
  library_x(c_slot, K, w=W_PRIMARY)         -> (KeyLibX over split 0-6 (rows in p2b_common.library order), linfo)
  sem_cal() / realise_sem(t, d, P0, F, co, meta, n, B, cal=None, k=3) -> (rot_SQ, rot_S2): current SEM realisation stack
                                            (p3b_core.realise_cal with the fit-split calibration CAL_GEMBMLM_cfg1_ge3_own2 + p3c_core.hermite_blend k 3)
  t1_translation(t, d, P0, F, rot, rows, n) -> T1 translation (p3d_fix.t1_translation with exlib.npz and the ref_fit beta)"""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/sg/p4/attr/p4attr.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import os, sys, json, hashlib
from pathlib import Path
import numpy as np
from gtlib import heldout as _HO                                                        # held-out (split 8, 9) rows of per-segment tables are filled, never read
from scipy.signal import butter, sosfiltfilt

J = Path ( _gtpaths.src('J') )
HERE = Path(_SRC).resolve().parent; OUT = HERE / 'out'
P3DLIB = J / 'sg/p3d/fix/p3dlib'
os.environ.setdefault('P3_OUT', str(HERE))                                                 # p2b_common output root if nobody set one (this module writes nothing)
if str(P3DLIB) not in sys.path: pass
from gtlib.core import p2b_common as C                                                                     # noqa: E402  (read-only import)
from gtlib.core import p3_common as P3                                                                     # noqa: E402
OC = C.OC; pat = C.pat
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()

CRIT = J / 'SG_PHASE4_CRITERION.md'; CRIT_MD5 = '06b6478e86fab19fafe59c9135269004'
pass
FPS = 25
HS = np.array([1.0, 1.25, 1.5])                                                            # == ob_base_r2 evr2_common.HS (0.5 x labeller A A_min)
SOS6 = butter(4, 6.0, fs=FPS, output='sos')                                                # == ob_hgr hgr_rules.SOS (labeller A 6 Hz low-pass; gate G-ATTR-R2)
NS_CAP = 5
ANAMES = ('YD', 'logns1', 'logpeak')
W_PRIMARY = (1.0, 1.0, 1.0)
ATTR_FILE = OUT / 'attr_seg.npz'; STATS_FILE = OUT / _gtpaths.fname('attr_stats')
CAL_SEM = J / 'sg/p3b/select/calib/main/CAL_GEMBMLM_cfg1_ge3_own2.json'; CAL_SEM_MD5 = '686be3714661f02f618a714872b0924c'
EXLIB = J / 'sg/p3d/fix/out/exlib.npz'
REF_FIT = J / 'sg/p3d/diag/out/ref_fit.npz'
K_S2 = 3                                                                                   # 3C SELECT_seam.json 58597a05: w_c 0, k 3 (both arms)


# ------------------------------------------------------------------ attributes
def seg_attrs(rot, starts, durs):
    """attributes of every segment of ONE span stream (PLAN section 1).  rot [n, 3] deg; starts / durs [S] span-local frames."""
    rot = np.asarray(rot, np.float64); n = len(rot); st = np.asarray(starts, np.int64); du = np.asarray(durs, np.int64); S = len(st)
    lp = pat.lowpass(rot); v = np.diff(lp, axis=0, prepend=lp[:1]); v2 = v ** 2
    lp6 = sosfiltfilt(SOS6, rot, axis=0) if n > 15 else rot
    out = dict(YD=np.full(S, np.nan), ns=np.zeros(S, np.int64), logpeak=np.full(S, np.nan), pk=np.full(S, np.nan), ax=np.zeros(S, np.int64),
               ntp3=np.zeros((S, 3), np.int64))
    for k in range(S):
        s = int(st[k]); e = s + int(du[k]); ee = min(e, n - 1)
        assert 0 <= s < ee, (s, e, n)
        En = v2[s + 1:ee + 1].sum(0); out['YD'][k] = float(En[1] / max(En[0] + En[1], 1e-12))
        pk = float(np.sqrt(v2[s + 1:ee + 1].sum(1)).max() * FPS); out['pk'][k] = pk; out['logpeak'][k] = float(np.log(pk + 1.0))
        ax = int(np.argmax(np.ptp(rot[s:ee + 1], axis=0))); out['ax'][k] = ax
        for a in range(3): out['ntp3'][k, a] = len(pat.turning_points(lp6[s:ee + 1, a], HS[a]))
        out['ns'][k] = int(min(out['ntp3'][k, ax] + 1, NS_CAP))
    out['logns1'] = np.log(out['ns'] + 1.0)
    return out


def span_attr_matrix(rot, starts, durs):
    a = seg_attrs(rot, starts, durs); return np.stack([a[k] for k in ANAMES], 1)


# ------------------------------------------------------------------ saved tables
_T = {}


def load_attrs(check=True):
    if 'A' not in _T:
        z = _HO.load_npz_per_segment(_HO.register(ATTR_FILE)); d = {k: z[k] for k in z.files}
        if check:
            st = load_stats(); pass
        _T['A'] = d
    return _T['A']


def load_stats():
    if 'S' not in _T:
        js = json.load(open(STATS_FILE)); js['MU'] = np.asarray(js['MU'], np.float64); js['SD'] = np.asarray(js['SD'], np.float64); _T['S'] = js
    return _T['S']


def attr_rows(rows):
    d = load_attrs(); rows = np.asarray(rows, np.int64); assert d['valid'][rows].all(), 'attribute rows outside split 0-7 requested'
    return np.stack([d[k][rows] for k in ANAMES], 1).astype(np.float64)


def zA(A, stats=None):
    s = load_stats() if stats is None else stats; return (np.asarray(A, np.float64) - np.asarray(s['MU'])) / np.asarray(s['SD'])


def unzA(Z, stats=None):
    s = load_stats() if stats is None else stats; return np.asarray(Z, np.float64) * np.asarray(s['SD']) + np.asarray(s['MU'])


def stats_from_rows(rows):
    """MU / SD (ddof 0) of the raw attributes over the given cache rows (main line: all split 0-6 segments == out/<data file>; a CV fold must
    pass its own fit-split rows so that no held-out segment enters the standardisation)"""
    A = attr_rows(rows); return dict(MU=A.mean(0), SD=A.std(0), n=int(len(A)))


# ------------------------------------------------------------------ extended-key retrieval library
class KeyLibX:
    """p2b_common.KYDK (w = 0 key, K classes, (class, bk) cells, nearest-bk fallback else 'any') with the key extended by w * z(A).
    LA [n_lib, 3] raw attributes of the library rows (order of LF).  Zero-weight attribute columns are dropped (w = 0 -> exactly KYDK)."""
    def __init__(self, LF, LD, LB, fsd, K, LA, w=W_PRIMARY, flag=None, stats=None):
        from scipy.spatial import cKDTree
        self.stats = load_stats() if stats is None else dict(MU=np.asarray(stats['MU'], np.float64), SD=np.asarray(stats['SD'], np.float64))
        self.LF = np.asarray(LF); self.LD = np.asarray(LD); self.LB = np.asarray(LB); self.sd = np.asarray(fsd); self.K = int(K)
        self.w = np.asarray(w, np.float64); assert self.w.shape == (3,)
        self.use = np.flatnonzero(self.w != 0); self.LA = np.asarray(LA, np.float64); assert self.LA.shape == (len(self.LF), 3)
        self.flag = np.ones(len(self.LF), bool) if flag is None else np.asarray(flag, bool)
        self.cell = {}; self.members = {}
        for d in range(self.K):
            for b in range(5):
                m = np.flatnonzero((self.LD == d) & (self.LB == b) & self.flag)
                if len(m): self.cell[(d, b)] = (cKDTree(self.key(self.LF[m], self.LA[m])), m); self.members[(d, b)] = m
        self.fallback = {}
        for d in range(self.K):
            for b in range(5):
                if (d, b) not in self.cell:
                    cand = [(abs(bb - b), bb) for bb in range(5) if (d, bb) in self.cell]
                    self.fallback[(d, b)] = (d, min(cand)[1]) if cand else 'any'
        ma = np.flatnonzero(self.flag); self.cell['any'] = (cKDTree(self.key(self.LF[ma], self.LA[ma])), ma); self.members['any'] = ma
        self.n_query = 0; self.n_fallback = 0

    def K0(self, F):
        sd = self.sd
        return np.c_[F[:, :3] / sd[:3], 0.5 * F[:, 3:6] / sd[3:6], F[:, 25:26] / sd[25], F[:, 24:25] / sd[24]]

    def key(self, F, A):
        k0 = self.K0(F)
        if not len(self.use): return k0
        return np.c_[k0, zA(A, self.stats)[:, self.use] * self.w[self.use][None]]

    def cell_of(self, d, b):
        if (d, b) in self.cell: return (d, b), False
        return self.fallback[(d, b)], True

    def query(self, F, A, d, b):
        c, fb = self.cell_of(d, b); t, m = self.cell[c]
        self.n_query += len(F); self.n_fallback += len(F) * int(fb)
        return m[t.query(self.key(F, A))[1]]

    def index(self, Fi, A, dr, bk, mask=None):
        """library row per token (any leading shape [...]); Fi [..., >=26] raw fine, A [..., 3] raw attributes; -1 where not queried"""
        Fi = np.asarray(Fi); A = np.asarray(A, np.float64); dr = np.asarray(dr); bk = np.asarray(bk)
        ix = np.full(dr.shape, -1, np.int64); sel = np.ones(dr.shape, bool) if mask is None else np.asarray(mask, bool)
        for d in range(self.K):
            for b in range(5):
                m = sel & (dr == d) & (bk == b)
                if not m.any(): continue
                ix[m] = self.query(Fi[m][:, :26], A[m], d, b)
        return ix

    def paths(self, Fi, A, dr, bk, mask=None):
        co = np.zeros(np.asarray(dr).shape + (16,), np.asarray(Fi).dtype); ix = self.index(Fi, A, dr, bk, mask); m = ix >= 0; co[m] = self.LF[ix[m], 6:22]
        return co, ix

    def empty_cells(self):
        return sorted(self.fallback)


def library_x(c_slot, K, w=W_PRIMARY, splits=None, stats=None):
    """extended-key library over the fit splits (default P3.FIT = 0-6), rows in p2b_common.library order; returns (KeyLibX, linfo).
    stats None -> out/<data file> (split 0-6); a CV fold passes stats_from_rows(<its fit rows>)."""
    splits = P3.FIT if splits is None else tuple(int(x) for x in splits)
    assert not set(splits) & {8, 9}, splits
    D = C.data(); ids = [s['j'] for s in D.spans if s['split'] in splits]
    LF, LD, LB, _ = OC.library(D, ids)
    LC = np.concatenate([C.span_slot(c_slot, j) for j in ids]); assert len(LC) == len(LF)
    rows = np.concatenate([np.arange(D.spans[j]['ss'], D.spans[j]['ss'] + D.spans[j]['nseg']) for j in ids])
    return KeyLibX(LF, LC, LB, D.meta['fsd'], K, attr_rows(rows), w=w, stats=stats), dict(ids=ids, rows=rows)


# ------------------------------------------------------------------ current SEM realisation stack
def sem_cal():
    from gtlib.core import p3b_core as B3
    pass
    return B3.Cal.load(CAL_SEM)


def realise_sem(t, d, P0, F, co, meta, n, B, cal=None, k=K_S2):
    """(rot_SQ, rot_S2): p3b_core.realise_cal(alpha_d, s_ax of the fit-split calibration, slow base B) then p3c_core.hermite_blend(k) at the token starts"""
    from gtlib.core import p3b_core as B3
    from gtlib.core import p3c_core as C3
    cal = sem_cal() if cal is None else cal
    r_sq = B3.realise_cal(t, d, P0, F, co, meta, int(n), cal, B, c=1.0)
    return r_sq, C3.hermite_blend(r_sq, np.asarray(t, np.int64), int(k))


_X = {}


def t1_translation(t, d, P0, F, rot, rows, n):
    """T1 translation of a token stream (p3d_fix.t1_translation on top of p2b_common.tr_from), exemplar rows = library rows of the tokens"""
    from gtlib.core import p3d_fix as FX3
    if 'ex' not in _X:
        pass
        _X['ex'] = FX3.ExLib.load(EXLIB); _X['beta'] = FX3.ST.Ref.load(REF_FIT).beta
    tr = C.tr_from(t, d, P0, F, int(n))
    return tr, FX3.t1_translation(tr, rot, t, d, np.asarray(rows, np.int64), _X['ex'], _X['beta'])


def provenance():
    from gtlib.core import p3b_core; from gtlib.core import p3c_core; from gtlib.core import p3d_fix
    mods = dict(p2b_common=C, p3_common=P3, p3b_core=p3b_core, p3c_core=p3c_core, p3d_fix=p3d_fix)
    return {k: dict(file=str(m.__file__), md5=fmd5(m.__file__)) for k, m in mods.items()} | dict(p4attr=dict(file=str(__file__), md5=fmd5(__file__)))

#!/usr/bin/env python3
"""STEP P4-BUILD common pieces.  New file in p4lib
(p4lib = byte copy of sg/p3d/fix/p3dlib + p4_*.py; originals never edited).  Imports whichever p3_common / p2b_common copy is first on sys.path.
  criteria       PHASE4 + 8 parent files asserted (full md5) on import
  attributes     segment attributes A = [YD, log(ns+1), logpeak] (STEP P4-ATTR definitions, sg/p4/attr/out/attr_seg.npz + <data file>, split 0-6 mu / sd);
                 load_attr() -> dict(A [61353, 3] float64 (NaN where invalid), ok, mu, sd, src, md5, provisional); z(A) = (A - mu) / sd
                 env P4_ATTR_DIR overrides the directory (smoke fallback sg/p4/build/attr_prov, flagged provisional)
  KYDK4          extended retrieval library: key KX(F, A) = [KYDK.K0(F), w * z(A)] (P4-ATTR: w = 1), cells (class, bk), fallback rule and KD-tree nearest
                 neighbour exactly as KYDK; no attributes / w == 0 -> the parent KYDK.index (bit-exact)."""
from gtlib import paths as _gtpaths   # root directories and data-file names (gtlib.paths)
import os, json
from pathlib import Path
import numpy as np
from gtlib import heldout as _HO                                                        # held-out (split 8, 9) rows of per-segment tables are filled, never read
from gtlib.core import p3_common as P3
C = P3.C; OC = C.OC; J = C.J
CRIT = J / 'SG_PHASE4_CRITERION.md'; CRIT_MD5 = '06b6478e86fab19fafe59c9135269004'
pass
PARENTS = {'SG_PHASE3D_CRITERION.md': '83655868d699b8623d7e5413dae36a87', 'SG_PHASE3C_CRITERION.md': 'c8604aa9b52390e088233986ffdc031d',
           'SG_PHASE3B_ADDENDUM.md': 'd75232fdc0af017da9905e8dcdfff49f', 'SG_PHASE3_SEM_ADDENDUM.md': '5544f46298113c4eae820a8ddb3fdd1b',
           'SG_PHASE3_CRITERION.md': 'c3e729593a856112b9d52d1c04393137', 'SG_PHASE2C_ERRATUM1.md': '207ad01a19bff17880af054aa8c26a3b',
           'SG_PHASE2B_CRITERION.md': '7dbd5d484c510d172d81bbb81e963174', 'SG_PHASE2_CLAR1.md': '0b7b4f1a1dc2701aaf313768c7326e7d'}
for _f, _m in PARENTS.items():
    pass
BUILD = J / 'sg/p4/build'; PLAN_MD5 = 'ad9f1bcdfce4feddef21a18a53a647fa'
ATTR_DIR_MAIN = J / 'sg/p4/attr'; ATTR_DIR = Path(os.environ.get('P4_ATTR_DIR') or ATTR_DIR_MAIN)
ATTR_NAMES = ('YD', 'logns1', 'logpeak'); NA = 3
KEY_W = 1.0                                                                                # P4-ATTR frozen key weight
CONFIRMED = J / 'sg/p3/sem/assoc/out/confirmed.json'; CONFIRMED_MD5 = '1a33d5f77f164914ec8ef235a364e599'
SEM_CAL = J / 'sg/p3b/select/calib/main/CAL_GEMBMLM_cfg1_ge3_own2.json'; SEM_CAL_MD5 = '686be3714661f02f618a714872b0924c'
SEM_FULL_S7 = J / 'sg/p3c/seam/gen/s7/GEMBMLM3C_wc0_k3_true_cfg1_g3.npz'; SEM_FULL_S7_MD5 = 'd849481b9f2f9d4d66e961cb064fc386'
SEM_FULL_K0_S7 = J / 'sg/p3c/seam/gen/s7/GEMBMLM3C_wc0_k0_true_cfg1_g3.npz'
EXLIB = J / 'sg/p3d/fix/out/exlib.npz'
REF_FIT = J / 'sg/p3d/diag/out/ref_fit.npz'
MLM_RUNS = J / 'sg/p3/armsB/mlm/runs'; GEMB_RUNS_A = J / 'sg/p3/armsA/runs'
K_BLEND = 3                                                                                # 3C SELECT_seam: w_c 0, k 3
log = C.log; dump = C.dump; fmd5 = C.fmd5; amd5 = C.amd5




# ------------------------------------------------------------------ segment attributes (P4-ATTR contract)
_ATTR = {}
STATS_REL = 'out/' + _gtpaths.fname('attr_stats')   # statistics file of an attribute directory, relative to it (gauhead/redirect.py sets it)


def _read_stats(p):
    js = json.load(open(p))
    for kmu, ksd in (('MU', 'SD'), ('mu', 'sd'), ('mu', 'sigma'), ('mean', 'std')):
        if kmu in js and (ksd in js):
            mu, sd = js[kmu], js[ksd]
            if isinstance(mu, dict): mu = [mu[n] for n in ATTR_NAMES]; sd = [sd[n] for n in ATTR_NAMES]
            return np.asarray(mu, np.float64), np.asarray(sd, np.float64), js
    if all(n in js for n in ATTR_NAMES):                                                  # {name: {mu, sd}}
        g = lambda d, ks: next(d[k] for k in ks if k in d)
        mu = [g(js[n], ('mu', 'mean')) for n in ATTR_NAMES]; sd = [g(js[n], ('sd', 'sigma', 'std')) for n in ATTR_NAMES]
        return np.asarray(mu, np.float64), np.asarray(sd, np.float64), js
    raise KeyError(f'cannot find mu / sd for {ATTR_NAMES} in {p}')


MAIN_FIT = (0, 1, 2, 3, 4, 5, 6)


def fit_stats(A, ok, spl, fit):
    """mu / sd (ddof 0) of the raw attributes over the valid segments of the fit splits, cache order (== p4attr.stats_from_rows on those rows)"""
    m = ok & np.isin(spl, list(fit)); X = A[m]; return X.mean(0), X.std(0), int(m.sum())


def load_attr(attr_dir=None):
    """A [NSEG_ALL, 3] float64 = [YD, log(ns+1), logpeak] (NaN where not valid), ok mask, mu / sd, z table (0 where not ok), provenance.
    Standardisation: main line (P3.FIT == 0-6) -> <data file> values exactly (P4-ATTR frozen; computed fit-row stats recorded as a self-check);
    any other fit set (CV fold: $P3_FIT) -> mu / sd recomputed over that fold's fit-split segments only (no held-out segment enters the standardisation)."""
    d = Path(attr_dir) if attr_dir else ATTR_DIR
    if str(d) not in _ATTR:
        seg = d / 'out/attr_seg.npz'; sts = d / STATS_REL; assert seg.exists() and sts.exists(), f'attribute table missing in {d}'
        z = _HO.load_npz_per_segment(_HO.register(seg)); A = np.stack([np.asarray(z[n], np.float64) for n in ATTR_NAMES], 1); assert A.shape == (C.NSEG_ALL, NA), A.shape
        ok = np.asarray(z['valid'], bool) & np.isfinite(A).all(1)
        mu_f, sd_f, js = _read_stats(sts); assert np.all(sd_f > 0)
        D = C.data(); spl = np.repeat(np.asarray([s['split'] for s in D.spans]), [s['nseg'] for s in D.spans])
        assert not ok[spl >= 8].any(), 'attribute rows of split 8 / 9 must not be valid'
        fit = tuple(int(x) for x in P3.FIT); assert not set(fit) & {8, 9}
        mu_c, sd_c, n_fit = fit_stats(np.nan_to_num(A), ok, spl, fit)
        if fit == MAIN_FIT:
            mu, sd = mu_f, sd_f; stats_src = f'{Path(STATS_REL).name} (P4-ATTR, split 0-6)'
        else:
            mu, sd = mu_c, sd_c; stats_src = f'recomputed over the fit splits {list(fit)} (CV fold)'
        Z = np.where(ok[:, None], (np.nan_to_num(A) - mu) / sd, 0.0)
        prov = bool(js.get('provisional', False)) or d.resolve() != ATTR_DIR_MAIN.resolve()
        _ATTR[str(d)] = dict(A=np.where(ok[:, None], A, np.nan), ok=ok, mu=mu, sd=sd, Z=Z, src=str(d), provisional=prov, fit=list(fit), stats_src=stats_src,
                             stats_selfcheck=dict(fit_rows=n_fit, mu_maxdiff_vs_file=float(np.abs(mu_c - mu_f).max()), sd_maxdiff_vs_file=float(np.abs(sd_c - sd_f).max())),
                             md5={'attr_seg.npz': fmd5(seg), Path(STATS_REL).name: fmd5(sts)}, n_ok=int(ok.sum()), n_ok_fit=n_fit)
    return _ATTR[str(d)]


def attr_tag(at):
    return dict(src=at['src'], provisional=at['provisional'], md5=at['md5'], mu=at['mu'].tolist(), sd=at['sd'].tolist(), n_ok=at['n_ok'], fit=at.get('fit'),
                stats_src=at.get('stats_src'), stats_selfcheck=at.get('stats_selfcheck'))


# ------------------------------------------------------------------ extended retrieval library
class KYDK4(C.KYDK):
    """KYDK with the key KX(F, A) = [K0(F), w * z(A)].  Built from an existing KYDK (same rows, cells, fallbacks, flags; trees rebuilt on KX).
    LZ [n_lib, 3] = z(A) of the library rows (0 where the attribute is missing; count recorded in n_missing)."""
    def __init__(self, base, LZ, w=KEY_W, missing=None):
        from scipy.spatial import cKDTree
        self.__dict__.update({k: v for k, v in base.__dict__.items()}); self.base = base
        self.LZ = np.asarray(LZ, np.float64); assert self.LZ.shape == (len(self.LF), NA); self.w = float(w); self.n_missing = int(0 if missing is None else missing)
        self.cellx = {}
        for c, m in base.members.items(): self.cellx[c] = (cKDTree(self.KX(self.LF[m], self.LZ[m])), m)

    def KX(self, F, Z):
        return np.c_[self.K0(np.asarray(F)), self.w * np.asarray(Z, np.float64)]

    def query_x(self, F, Z, d, b):
        c, fb = self.cell_of(d, b); t, m = self.cellx[c]
        self.n_query += len(F); self.n_fallback += len(F) * int(fb)
        return m[t.query(self.KX(F, Z))[1]]

    def index_x(self, Fi, Zi, dr, bk, mask=None):
        """library row per token [B, S] (-1 where not queried) by the extended key (w_e 0 body decode); Zi [B, S, 3] = z of the sampled attributes"""
        if self.w == 0 or Zi is None: return C.KYDK.index(self, Fi, dr, bk, mask, 0.0, None)
        ix = np.full(dr.shape, -1, np.int64); sel = np.ones(dr.shape, bool) if mask is None else mask
        for d in range(self.K):
            for b in range(5):
                m = sel & (dr == d) & (bk == b)
                if not m.any(): continue
                ix[m] = self.query_x(Fi[m][:, :26], Zi[m], d, b)
        return ix

    def paths_x(self, Fi, Zi, dr, bk, mask=None):
        co = np.zeros(Fi.shape[:2] + (16,), Fi.dtype); ix = self.index_x(Fi, Zi, dr, bk, mask); m = ix >= 0; co[m] = self.LF[ix[m], 6:22]
        return co, ix


def library4_own(lib, linfo, at, w=KEY_W):
    """KYDK4 (this step's own implementation, used by gate G4-KEY) over the rows of an existing P3.library (linfo['rows'] = cache segment index of every row)"""
    rows = np.asarray(linfo['rows']); ok = at['ok'][rows]
    return KYDK4(lib, at['Z'][rows], w, missing=int((~ok).sum()))


# ------------------------------------------------------------------ the P4-ATTR key module (production retrieval)
PA_MD5 = '35c0656d4faaeaf881bd66dc496f294a'; ATTR_SEG_MD5 = '7a8bb0190e4c6713ea17dfc0cf295acf'; ATTR_STATS_MD5 = 'b4f286e96c97c5c3266bf24085d63a10'
_PA = {}


def PA():
    """sg/p4/attr/p4attr.py (35c0656d), imported once (it resolves p2b_common / p3_common / ... from this library copy, first on sys.path)"""
    if 'm' not in _PA:
        import sys
        p = ATTR_DIR_MAIN / 'p4attr.py'; pass
        if str(ATTR_DIR_MAIN) not in sys.path: pass
        from gtlib.sg import p4attr                                                                      # noqa: E402
        _PA['m'] = p4attr
    return _PA['m']


class ExtLib:
    """production extended-key retrieval = p4attr.KeyLibX (frozen w = W_PRIMARY) built on the rows of an existing P3.library, in z space:
    LA = z(A) of the library rows and stats MU 0 / SD 1, so KeyLibX.key(F, Z) = [K0(F), w * Z] with Z = z(A) bit-exact (x - 0 = x, x / 1 = x).
    paths_x(Fi, Z, dr, bk, mask) == KeyLibX.paths with the sampled z-space attributes."""
    def __init__(self, lib, linfo, at):
        pa = PA(); rows = np.asarray(linfo['rows']); ok = at['ok'][rows]; self.n_missing = int((~ok).sum()); assert self.n_missing == 0, 'library rows without attributes'
        self.kl = pa.KeyLibX(lib.LF, lib.LD, lib.LB, lib.sd, lib.K, at['Z'][rows], w=pa.W_PRIMARY, stats=dict(MU=np.zeros(NA), SD=np.ones(NA)))
        self.w = list(pa.W_PRIMARY); self.LF = self.kl.LF

    @property
    def n_query(self): return self.kl.n_query

    @property
    def n_fallback(self): return self.kl.n_fallback

    def paths_x(self, Fi, Zi, dr, bk, mask=None):
        return self.kl.paths(Fi, Zi, dr, bk, mask)

    def index_x(self, Fi, Zi, dr, bk, mask=None):
        return self.kl.index(Fi, Zi, dr, bk, mask)


def library4(lib, linfo, at):
    if at['src'] == str(ATTR_DIR_MAIN) or Path(at['src']).resolve() == ATTR_DIR_MAIN.resolve():
        pass
    return ExtLib(lib, linfo, at)

#!/usr/bin/env python3
"""STEP 4D-FIX T2C: segment net translation from the rotation.
New file in d4lib (byte copies of sg/p4c/fix/c4lib otherwise).  Pure numpy.
  fit_t2c(splits)      real token segments of the given fit splits (never 7 / 8 / 9): end points == c2conv.token_deltas (s < n - 1, e = min(s + dur, n - 1)),
                       OLS dtr(x,y,z) ~ drot(pitch,yaw,roll) + 1 (== c2conv.seg_ols / conv.json estimator); B_seg = slope [3 rot x 3 tr] (intercept dropped when
                       applied); residual scale s_eps = 1.4826 MAD per translation axis (robust); descriptive extras (pooled std, correlation, duration bins,
                       cumulative-variance ratio).
  xi(k, i, n_tok)      standard normals of stream (draw k, span i): default_rng([20261010, k, i]).standard_normal((n_tok, 3))
  t2c_inputs(...)      P0' / Fi' copies with columns 3:6 replaced: dtr'_k = (r[e_k] - r[t_k]) @ B_seg + g * s_eps * xi_k, P0'_k = P0_0 + sum_{j<k} dtr'_j
  translation(mode,..) 'sampled' -> p2b_common.tr_from(t, du, P0, Fi, n) (the original call);  't2c' -> tr_from(t, du, P0', Fi', n).  T1 is applied by the caller.
Inputs are never modified (copies only); the rotation is only read."""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/r1/registry/erlib/d4_t2c.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import json, hashlib, time
from pathlib import Path
import numpy as np
from gtlib.core import p2b_common as C

FIT_SPLITS = (0, 1, 2, 3, 4, 5, 6)
XI_SEED = 20261010
MAD_K = 1.4826
KIND = 'p4d_t2c_fit'
CRIT4D_MD5 = '9b412760228014e05c8dccb1414331ad'
pass


def token_deltas(rot, tr, starts, durs):
    """== c2conv.token_deltas: segment end-point deltas [drot, dtr] of one stream (starts relative to the stream)"""
    rot = np.asarray(rot, np.float64); tr = np.asarray(tr, np.float64); n = len(rot); s = np.asarray(starts, np.int64); d = np.asarray(durs, np.int64)
    k = (s >= 0) & (s < n - 1); s, d = s[k], d[k]; e = np.minimum(np.minimum(s + d, n), n - 1)
    return np.c_[rot[e] - rot[s], tr[e] - tr[s]], (e - s)


def seg_ols_full(F):
    """== c2conv.seg_ols with intercept and residuals returned"""
    X = np.c_[F[:, :3], np.ones(len(F))]; b = np.linalg.lstsq(X, F[:, 3:6], rcond=None)[0]; r = F[:, 3:6] - X @ b
    return b[:3], b[3], r, (1 - r.var(0) / F[:, 3:6].var(0))


def fit_t2c(splits=FIT_SPLITS, allowed=FIT_SPLITS, log=None):
    splits = tuple(sorted({int(s) for s in splits}))
    assert not set(splits) & {7, 8, 9}, 'T2C fit never reads split 7 / 8 / 9'
    assert set(splits) <= set(allowed), (splits, allowed)
    t0 = time.time(); D = C.data(); F, L, per_split, span_rows = [], [], {}, []
    for s in D.spans:
        if s['split'] not in splits: continue
        j = s['j']; assert D.spans[j] is s and s['split'] in splits and s['split'] not in (7, 8, 9)
        P = np.asarray(D.F['pose'][s['fs']:s['fs'] + s['n'], :6], np.float64); g = D.segs(j, ('s', 'dur'))
        Fi, Li = token_deltas(P[:, :3], P[:, 3:6], g['s'], g['dur']); F.append(Fi); L.append(Li); span_rows.append(len(Fi))
        per_split[int(s['split'])] = per_split.get(int(s['split']), 0) + 1
    F = np.concatenate(F); L = np.concatenate(L); B, icpt, r, r2 = seg_ols_full(F)
    med = np.median(r, 0); mad = MAD_K * np.median(np.abs(r - med), 0)
    so = np.r_[0, np.cumsum(span_rows)]; ratio = []; rng = np.random.default_rng(0)
    for q in range(len(span_rows)):
        e = r[so[q]:so[q + 1]]; m = len(e)
        if m > 20:
            a = np.cumsum(e, 0).var(0); b_ = np.cumsum(e[rng.permutation(m)], 0).var(0); ratio.append(a / np.maximum(b_, 1e-18))
    bins = {}
    for lo, hi in ((0, 9), (9, 13), (13, 20), (20, 10 ** 6)):
        k = (L >= lo) & (L < hi)
        if k.any(): bins[f'{lo}-{hi}'] = dict(n=int(k.sum()), res_sd=r[k].std(0).tolist(), dtr_sd=F[k, 3:6].std(0).tolist())
    out = dict(kind=KIND, criterion4d_md5=CRIT4D_MD5, splits=list(splits), n_spans=int(len(span_rows)), spans_per_split=per_split, n_segments=int(len(F)),
               B_seg=B.tolist(), B_rows='rot axes (pitch, yaw, roll)', B_cols='translation axes (x, y, z)', intercept_dropped=icpt.tolist(), r2=r2.tolist(),
               s_eps=mad.tolist(), s_eps_def='1.4826 * median |r - median(r)| per translation axis (robust residual scale)', res_median=med.tolist(),
               res_sd_pooled=r.std(0).tolist(), res_corr=np.corrcoef(r.T).tolist(), dtr_sd=F[:, 3:6].std(0).tolist(), res_sd_by_seglen=bins,
               cumvar_ratio_median=(np.median(np.asarray(ratio), 0).tolist() if ratio else None),
               endpoint_rule='s < n - 1, e = min(s + dur, n - 1) (== c2conv.token_deltas)', estimator='OLS dtr ~ drot + 1 (== c2conv.seg_ols / conv.json); slope applied, intercept dropped',
               xi=dict(seed=XI_SEED, rule='default_rng([20261010, k, i]).standard_normal((n_tok, 3)); k = seed index * 4 + draw, i = span index'),
               code_md5=C.fmd5(__file__), secs=round(time.time() - t0, 1))
    if log: log('fit_t2c', splits, len(F), np.round(B, 5).tolist(), np.round(mad, 4).tolist())
    return out


def save_fit(fit, p):
    json.dump(fit, open(p, 'w'), indent=1)


class Fit:
    def __init__(self, js, src=None, md5=None, scale='robust'):
        assert js.get('kind') == KIND, src
        assert not set(js['splits']) & {7, 8, 9}
        self.js = js; self.src = src; self.md5 = md5; self.B = np.asarray(js['B_seg'], np.float64)
        self.scale_kind = scale; self.s = np.asarray(js['s_eps'] if scale == 'robust' else js['res_sd_pooled'], np.float64)
        assert self.B.shape == (3, 3) and self.s.shape == (3,)

    @staticmethod
    def load(p, scale='robust'):
        return Fit(json.load(open(p)), src=str(p), md5=C.fmd5(p), scale=scale)

    def tag(self):
        return dict(src=self.src, md5=self.md5, scale=self.scale_kind, s_eps=self.s.tolist(), B_seg=self.B.tolist(), splits=self.js['splits'])


def xi(k, i, n_tok):
    return np.random.default_rng([XI_SEED, int(k), int(i)]).standard_normal((int(n_tok), 3))


def t2c_inputs(t, du, P0, Fi, rot, n, fit, g, xi_=None):
    """-> P0' [K, *] float64 copy, Fi' [K, *] float64 copy (columns 3:6 replaced), dtr' [K, 3]"""
    t64 = np.asarray(t, np.int64); s = t64 - int(t64[0]); d = np.asarray(du, np.int64); rot = np.asarray(rot, np.float64); K = len(s)
    assert K >= 1 and (s >= 0).all() and (s < n).all() and len(rot) == n
    e = np.minimum(s + d, n - 1); dtr = (rot[e] - rot[s]) @ fit.B
    if float(g) != 0.0:
        assert xi_ is not None and len(xi_) >= K; dtr = dtr + float(g) * (np.asarray(xi_, np.float64)[:K] * fit.s[None])
    P0n = np.array(P0, np.float64, copy=True); Fin = np.array(Fi, np.float64, copy=True)
    P0n[:, 3:6] = np.asarray(P0, np.float64)[0, 3:6][None] + np.r_[np.zeros((1, 3)), np.cumsum(dtr, 0)[:-1]]
    Fin[:, 3:6] = dtr
    return P0n, Fin, dtr


def translation(mode, t, du, P0, Fi, rot, n, fit=None, g=0.0, xi_=None):
    if mode == 'sampled': return C.tr_from(t, du, P0, Fi, n)
    assert mode == 't2c' and fit is not None, mode
    P0n, Fin, _ = t2c_inputs(t, du, P0, Fi, rot, n, fit, g, xi_)
    return C.tr_from(t, du, P0n, Fin, n)


def knots_ok(tr_sq, t, P0n, n):
    """token-start values of tr_from(P0', Fi') == P0'[:, 3:6] exactly"""
    s = np.asarray(t, np.int64) - int(np.asarray(t, np.int64)[0]); k = s < n
    return bool(np.array_equal(np.asarray(tr_sq)[s[k]], np.asarray(P0n, np.float64)[k, 3:6]))

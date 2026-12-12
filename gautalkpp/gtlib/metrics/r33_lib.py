#!/usr/bin/env python3
"""r33 stream-metric code: per-span flat sufficient-statistic vectors (summed per video, so a bootstrap / null replicate is a
weighted sum of video vectors) for P-FID / P-FID-d / P-FID-c (radians), learned FGD (4 frozen AEs) and CCA (lag 0 / lagged).  Frechet = r20/r31 ER.frechet."""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/r33_morestd/scripts/r33_lib.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import sys
from pathlib import Path
import numpy as np
HERE = Path(_SRC).resolve().parent; pass; sys.dont_write_bytecode = True
from gtlib.metrics import r33_common as K                                                                     # noqa: E402
pass
from gtlib.metrics import r31_lib as L31                                                                      # noqa: E402  (read-only)
ER = L31.ER
D2R = np.pi / 180.0
AEV = [('raw', 0), ('raw', 1), ('raw', 2), ('cen', 0)]; AEN = ['FGD', 'FGD_s1', 'FGD_s2', 'FGD_c']; LAT = 32; W = 50; HOP = 25
LAGS = (-10, -5, 0, 5, 10); LM = 10
LAY = {}; _o = 0
for name, size in (('pf', 13), ('pfd', 13), ('pfc', 13), *[(a, 1 + LAT + LAT * LAT) for a in AEN], ('cca', 4)):
    LAY[name] = slice(_o, _o + size); _o += size
FLAT = _o


def mom_sums(F):
    F = np.asarray(F, np.float64); return np.r_[len(F), F.sum(0), (F.T @ F).ravel()]


def mom(S, d):
    n = S[0]; mu = S[1:1 + d] / n; C = (S[1 + d:].reshape(d, d) - n * np.outer(mu, mu)) / (n - 1); return mu, C


class Enc:
    def __init__(self):
        import torch
        from gtlib.metrics.r33_ae import AE
        self.torch = torch; self.m = []
        for v, s in AEV:
            ck = torch.load(K.RT33 / 'ae' / f'AE_{v}_s{s}.pt', map_location='cpu', weights_only=False)
            m = AE(); m.load_state_dict(ck['state']); m.eval(); self.m.append((v, m, np.asarray(ck['mu']), np.asarray(ck['sd'])))
        torch.set_num_threads(2)

    def __call__(self, rot_deg):
        r = np.asarray(rot_deg, np.float64); n = len(r)
        if n < W: return [np.zeros((0, LAT))] * len(self.m)
        Xw = np.stack([r[a:a + W] for a in range(0, n - W + 1, HOP)]); out = []
        for v, m, mu, sd in self.m:
            X = Xw - Xw.mean(1, keepdims=True) if v == 'cen' else Xw
            x = self.torch.from_numpy(((X - mu) / sd).transpose(0, 2, 1).astype(np.float32))
            with self.torch.no_grad(): out.append(m.enc(x).numpy().astype(np.float64))
        return out


def cca1(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0); n = len(X)
    Cxx = X.T @ X / n; Cyy = Y.T @ Y / n; Cxy = X.T @ Y / n
    Cxx = Cxx + 1e-6 * np.trace(Cxx) / len(Cxx) * np.eye(len(Cxx)); Cyy = Cyy + 1e-6 * np.trace(Cyy) / len(Cyy) * np.eye(len(Cyy))
    def isq(C):
        w, V = np.linalg.eigh(C); w = np.maximum(w, 1e-12 * w.max()); return (V / np.sqrt(w)) @ V.T
    return float(np.clip(np.linalg.svd(isq(Cxx) @ Cxy @ isq(Cyy), compute_uv=False)[0], 0, 1))


def cca_terms(rot_deg, ctx):
    r = np.asarray(rot_deg, np.float64); c = np.asarray(ctx, np.float64)[:, :3]; n = len(r)
    if np.ptp(r, axis=0).max() < 1e-9: return np.zeros(4)                 # constant motion: CCA undefined, span carries no weight
    X = np.c_[c, np.diff(c[:, 1], prepend=c[0, 1])]; Y = np.c_[r - r.mean(0), np.diff(r, axis=0, prepend=r[:1])]
    rho0 = cca1(X, Y)
    t = np.arange(LM, n - LM); XL = np.concatenate([X[t + l] for l in LAGS], 1); rhol = cca1(XL, Y[t])
    return np.array([rho0 * n, rhol * len(t), n, len(t)])


def span_vec(rot_deg, ctx, enc):
    r = np.asarray(rot_deg, np.float64); x = np.zeros(FLAT); rr = r * D2R
    x[LAY['pf']] = mom_sums(rr); x[LAY['pfd']] = mom_sums(np.diff(rr, axis=0)); x[LAY['pfc']] = mom_sums(rr - rr.mean(0))
    for a, Z in zip(AEN, enc(r)): x[LAY[a]] = mom_sums(Z) if len(Z) else 0.0
    if ctx is not None: x[LAY['cca']] = cca_terms(r, ctx)
    return x


def ref_of(x):
    o = {k: mom(x[LAY[k]], 3) for k in ('pf', 'pfd', 'pfc')}
    for a in AEN: o[a] = mom(x[LAY[a]], LAT)
    return o


def read(x, ref, gt=None):
    """metrics of aggregated vector x against reference moments ref (ref_of of REAL fit); gt = ref_of(REAL s7 aggregate) for P-FID-GT."""
    o = {}
    for k, nm in (('pf', 'P_FID'), ('pfd', 'P_FID_d'), ('pfc', 'P_FID_c')): o[nm] = ER.frechet(*mom(x[LAY[k]], 3), *ref[k])
    if gt is not None: o['P_FID_GT'] = ER.frechet(*mom(x[LAY['pf']], 3), *gt['pf'])
    for a in AEN:
        s = x[LAY[a]]; o[a] = ER.frechet(*mom(s, LAT), *ref[a]) if s[0] > LAT + 1 else np.nan
    c = x[LAY['cca']]; o['CCA'] = c[0] / c[2] if c[2] > 0 else np.nan; o['CCA_lag'] = c[1] / c[3] if c[3] > 0 else np.nan
    return o


def video_vectors(rot, off, ctx_all, vix, nv, enc, with_cca=True):
    """rot [n_frames, 3] (one draw); off span offsets; vix span -> video index"""
    V = np.zeros((nv, FLAT))
    for s in range(len(off) - 1):
        V[vix[s]] += span_vec(rot[off[s]:off[s + 1]], ctx_all[off[s]:off[s + 1]] if with_cca else None, enc)
    return V

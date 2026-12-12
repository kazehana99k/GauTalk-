#!/usr/bin/env python3
"""r10/train LD library (2 item 4, 3, 4.3; plan 2.1 (a)).  Import AFTER rt_common (library on sys.path).
Learned realisation layer LD: per token k, per axis a   g_ka = exp(b_a + W2 . GELU(W1 . x_k))   (2 layers, width 32, W2 zero-init, b = log 1.2 for R / H,
axis scale s = exp(sigma) (3 parameters, sigma = log CAL4 s_ax for R / H).  NO clip, NO bound, NO hand-set value anywhere (only AdamW weight decay).
  token features x_k (numpy feats_np / torch feats_t, same formulas):  drot / fsd (3), log ramp speed log(|drot| 25 / dur + 0.1), log dur, bk one-hot (5),
      class one-hot (4), sampled attribute z(YD, log(ns+1), logpeak) (3), exemplar drot / fsd (3), log exemplar detail RMS, log((|ex drot| + .01) / (|drot| + .01));
      H / HD: + [VAD share of the token frames, mean envelope z (pa[:,1]) of the token frames, pause-head probability, activity state one-hot (3)] with zero-init weights.
      Continuous features are standardised with constants from the fit token library (ref/LD_FEAT_STATS.json).
  numpy twin (generation / scoring):  rot_from_gains3 (== p2c_lib.rot_from_alpha with alpha -> per-token per-axis gains, same statement order) or
      rot_full_gains (D2a full-resolution exemplar residual) -> p3b_core.apply_sax(s) -> p3c_core.hermite_blend(k 3)  (S2 / T1 / T2C unchanged downstream).
  torch proxy (training): crop plans (numpy, constants) + realise_t: traj = P0[kf] + x Fi3[kf] + c0 + G[kf] * det; r = B + s (traj - B); Hermite S2 as a
      fixed linear operator (6 source frames per modified frame); differentiable in G (LD), s, P0 chain and Fi3 (token drot).
Library modes: 'pca' = exlib PCA16 path codes (LF[row, 6:22]); 'full' = the exemplar's own frames (span, a, b = min(a + dur, n - 1)) of the cache pose."""
import math, json
import numpy as np
import torch
import torch.nn as nn
from scipy.special import erf
from gtlib.core import p3_common as P3
C = P3.C; OC = C.OC
from gtlib.core import p3b_core as B3                                                                      # noqa: E402
from gtlib.core import p3c_core as C3                                                                      # noqa: E402
FPS = 25
BASE_FEATS = ('drot_p', 'drot_y', 'drot_r', 'lramp', 'ldur', 'bk0', 'bk1', 'bk2', 'bk3', 'bk4', 'c0', 'c1', 'c2', 'c3', 'zYD', 'zns', 'zlp',
              'ex_p', 'ex_y', 'ex_r', 'lexrms', 'lexratio')
H_FEATS = ('vad', 'env', 'pause_p', 's0', 's1', 's2')
CONT = (0, 1, 2, 3, 4, 14, 15, 16, 17, 18, 19, 20, 21)
EPS_RAMP = 0.1; EPS_RAT = 0.01; EPS_RMS = 1e-3


# ------------------------------------------------------------------ library-side constants
class LibConst:
    """per library row: exemplar drot / fsd, log detail RMS (pca and full), full-resolution residual frames (concatenated) + source pointer"""
    def __init__(self, LF, rows_cache, meta, full=True):
        D = C.data(); self.LF = np.asarray(LF, np.float64); self.fsd = np.asarray(meta['fsd'], np.float64)
        pm, pv, NP = np.asarray(meta['pm'], float), np.asarray(meta['pv'], float), int(meta['npath']); self.NP = NP; self.tk = np.linspace(0, 1, NP)
        res = (pm[None] + self.LF[:, 6:22] @ pv).reshape(-1, NP, 3); self.res = res
        lin = res[:, :1] + self.tk[None, :, None] * (res[:, -1:] - res[:, :1]); self.dk = res - lin                     # detail knots (endpoint chord removed)
        self.lexrms_pca = np.log(np.sqrt((self.dk ** 2).mean((1, 2))) + EPS_RMS)
        self.exd = self.LF[:, :3] / self.fsd[:3]; self.exn = np.linalg.norm(self.LF[:, :3], axis=1)
        self.rows_cache = np.asarray(rows_cache, np.int64)
        if full:
            seg2span = np.repeat(np.arange(len(D.spans)), [s['nseg'] for s in D.spans]); S_s = np.asarray(D.S['s']); S_d = np.asarray(D.S['dur'])
            src = []; off = [0]; RR = []; rms = np.zeros(len(self.LF))
            for i, r in enumerate(self.rows_cache):
                j = int(seg2span[r]); sp = D.spans[j]; n = sp['n']; a = int(S_s[r]); b = min(a + int(S_d[r]), n - 1)
                Q = np.asarray(D.F['pose'][sp['fs'] + a:sp['fs'] + b + 1, :3], np.float64); L = b - a
                rr = Q - Q[0] - np.linspace(0, 1, L + 1)[:, None] * (Q[-1] - Q[0]) if L >= 1 else np.zeros((1, 3))
                RR.append(rr); off.append(off[-1] + len(rr)); src.append((j, a, b)); rms[i] = np.sqrt((rr ** 2).mean())
            self.RR = np.concatenate(RR); self.Roff = np.asarray(off[:-1], np.int64); self.RL = np.asarray([len(x) - 1 for x in RR], np.int64)
            self.src = np.asarray(src, np.int64); self.lexrms_full = np.log(rms + EPS_RMS)

    def full_resid(self, row, d):
        """resampled residual [d, 3] of library row `row` for a query of duration d (== probe p9_full.realise_full)"""
        L = int(self.RL[row]); o = int(self.Roff[row])
        if L < 1: return np.zeros((d, 3))
        res = self.RR[o:o + L + 1]; tq = np.linspace(0, L, d + 1)[:-1]
        return np.stack([np.interp(tq, np.arange(L + 1), res[:, c]) for c in range(3)], 1)


def gelu_np(x):
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


# ------------------------------------------------------------------ features
def feats_np(Fi, dur, bk, cls, att, rows, LC, mode, K4=4, extra=None):
    """numpy token features [S, 22 (+6)] (unstandardised)"""
    Fi = np.asarray(Fi, np.float64); dur = np.asarray(dur, np.float64); rows = np.asarray(rows, np.int64); S = len(dur)
    dr = Fi[:, :3]; nrm = np.linalg.norm(dr, axis=1)
    X = np.zeros((S, len(BASE_FEATS)))
    X[:, 0:3] = dr / LC.fsd[:3]; X[:, 3] = np.log(nrm * FPS / dur + EPS_RAMP); X[:, 4] = np.log(dur)
    X[np.arange(S), 5 + np.asarray(bk, np.int64)] = 1.0; X[np.arange(S), 10 + np.asarray(cls, np.int64)] = 1.0
    X[:, 14:17] = np.asarray(att, np.float64); X[:, 17:20] = LC.exd[rows]
    X[:, 20] = (LC.lexrms_pca if mode == 'pca' else LC.lexrms_full)[rows]; X[:, 21] = np.log((LC.exn[rows] + EPS_RAT) / (nrm + EPS_RAT))
    if extra is not None: X = np.c_[X, np.asarray(extra, np.float64)]
    return X


def feats_t(dr, dur_f, bk_oh, cls_oh, att, rows, LCt, mode, extra=None):
    """torch twin of feats_np: dr [S,3] raw drot, dur_f [S] float durations (straight-through allowed), bk_oh [S,5], cls_oh [S,4] float, att [S,3], rows long"""
    nrm = torch.sqrt((dr ** 2).sum(-1) + 1e-30)
    cols = [dr / LCt['fsd3'], torch.log(nrm * FPS / dur_f + EPS_RAMP)[:, None], torch.log(dur_f)[:, None], bk_oh, cls_oh, att, LCt['exd'][rows],
            LCt['lexrms_' + mode][rows][:, None], torch.log((LCt['exn'][rows] + EPS_RAT) / (nrm + EPS_RAT))[:, None]]
    if extra is not None: cols.append(extra)
    return torch.cat(cols, -1)


def libconst_t(LC, device, full=True):
    T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=device)
    d = dict(fsd3=T(LC.fsd[:3]), exd=T(LC.exd), exn=T(LC.exn), lexrms_pca=T(LC.lexrms_pca))
    if full and hasattr(LC, 'lexrms_full'): d['lexrms_full'] = T(LC.lexrms_full)
    return d


class FeatStats:
    def __init__(self, mu, sd, names):
        self.mu = np.asarray(mu, np.float64); self.sd = np.asarray(sd, np.float64); self.names = list(names)

    @staticmethod
    def fit(X, names):
        mu = np.zeros(X.shape[1]); sd = np.ones(X.shape[1]); c = [i for i in CONT if i < X.shape[1]]
        mu[c] = X[:, c].mean(0); sd[c] = X[:, c].std(0); return FeatStats(mu, sd, names)

    def apply_np(self, X):
        return (X - self.mu[:X.shape[1]]) / self.sd[:X.shape[1]]

    def apply_t(self, X):
        mu = torch.as_tensor(self.mu[:X.shape[1]], dtype=X.dtype, device=X.device); sd = torch.as_tensor(self.sd[:X.shape[1]], dtype=X.dtype, device=X.device)
        return (X - mu) / sd


# ------------------------------------------------------------------ LD module
class LD(nn.Module):
    def __init__(self, nin_base=len(BASE_FEATS), n_extra=0, nh=32, b0=math.log(1.2), sig0=(0.0, 0.0, 0.0), seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(int(seed)); self.nin = nin_base + n_extra; self.n_extra = n_extra; self.nh = nh
        W1 = torch.empty(nh, nin_base, dtype=torch.float64); bound = 1.0 / math.sqrt(nin_base)
        W1.uniform_(-bound, bound, generator=g); b1 = torch.empty(nh, dtype=torch.float64).uniform_(-bound, bound, generator=g)
        if n_extra: W1 = torch.cat([W1, torch.zeros(nh, n_extra, dtype=torch.float64)], 1)                   # new inputs: zero-initialised weights
        self.W1 = nn.Parameter(W1); self.b1 = nn.Parameter(b1); self.W2 = nn.Parameter(torch.zeros(3, nh, dtype=torch.float64))
        self.b = nn.Parameter(torch.full((3,), float(b0), dtype=torch.float64)); self.sig = nn.Parameter(torch.as_tensor(np.asarray(sig0, np.float64)))

    def gains(self, x):
        return torch.exp(self.b + torch.nn.functional.gelu(x @ self.W1.T + self.b1) @ self.W2.T)

    def sax(self):
        return torch.exp(self.sig)

    def export(self):
        return {k: v.detach().cpu().numpy().copy() for k, v in self.state_dict().items()}

    def load_np(self, d):
        self.load_state_dict({k: torch.as_tensor(np.asarray(d[k], np.float64)) for k in ('W1', 'b1', 'W2', 'b', 'sig')})

    def extend(self, n_extra):
        """LD -> LD_H: append zero-weight input columns (the H features), every existing parameter kept"""
        m = LD(self.nin, 0, self.nh); m.n_extra = n_extra; m.nin = self.nin + n_extra
        with torch.no_grad():
            m.W1 = nn.Parameter(torch.cat([self.W1.detach().clone(), torch.zeros(self.nh, n_extra, dtype=torch.float64)], 1)); m.b1 = nn.Parameter(self.b1.detach().clone())
            m.W2 = nn.Parameter(self.W2.detach().clone()); m.b = nn.Parameter(self.b.detach().clone()); m.sig = nn.Parameter(self.sig.detach().clone())
        return m


class LDnp:
    """numpy twin of LD (float64): parameters from an LD npz / export dict"""
    def __init__(self, d, stats=None, mode='pca'):
        self.W1 = np.asarray(d['W1'], np.float64); self.b1 = np.asarray(d['b1'], np.float64); self.W2 = np.asarray(d['W2'], np.float64)
        self.b = np.asarray(d['b'], np.float64); self.sig = np.asarray(d['sig'], np.float64); self.stats = stats; self.mode = mode

    def gains(self, Xs):
        return np.exp(self.b[None] + gelu_np(Xs @ self.W1.T + self.b1[None]) @ self.W2.T)

    def sax(self):
        return np.exp(self.sig)


def const_ld(alpha, s_ax):
    """constant gains (G-NOLIM run check): W1 / W2 zero, b = log alpha (exp(log) rounding) - for the exact-constant check use realise with G given directly"""
    return dict(W1=np.zeros((32, len(BASE_FEATS))), b1=np.zeros(32), W2=np.zeros((3, 32)), b=np.full(3, math.log(alpha)), sig=np.log(np.asarray(s_ax, np.float64)))


# ------------------------------------------------------------------ numpy twin (full streams)
def rot_from_gains3(T, Dd, P0, Fi, co, meta, n, G):
    """== p2c_lib.rot_from_alpha with alpha -> G[k] (3 per-axis gains per token); same statements (G[k] == alpha for every axis -> bit-identical)"""
    pm, pv, NP = np.asarray(meta['pm'], float), np.asarray(meta['pv'], float), int(meta['npath']); tk = np.linspace(0, 1, NP)
    traj = np.full((n, 3), np.nan); t00 = T[0]; P0 = np.asarray(P0, float); Fi = np.asarray(Fi, float); G = np.asarray(G, np.float64)
    for k in range(len(T)):
        s = int(T[k] - t00); d = int(Dd[k])
        if s >= n: break
        res = (pm + co[k] @ pv).reshape(NP, 3); q = tk[:, None] * Fi[k, None, :3] + res
        lin = q[:1] + tk[:, None] * (q[-1:] - q[:1]); q = lin + G[k][None, :] * (q - lin)
        tau = np.linspace(0, 1, d + 1)[:-1]; e = min(s + d, n)
        traj[s:e] = P0[k, :3] + np.stack([np.interp(tau, tk, q[:, j]) for j in range(3)], 1)[:e - s]
    bad = np.isnan(traj).any(1)
    if bad.any() and (~bad).any(): last = np.flatnonzero(~bad)[-1]; traj[last + 1:] = traj[last]
    return traj


def rot_full_gains(T, Dd, P0, Fi, rows, LC, n, G):
    """D2a: P0 + tau drot + G[k] * resampled exemplar residual (full-resolution frames of the library row), last value held"""
    traj = np.full((n, 3), np.nan); t00 = T[0]; P0 = np.asarray(P0, float); Fi = np.asarray(Fi, float); G = np.asarray(G, np.float64)
    for k in range(len(T)):
        s = int(T[k] - t00); d = int(Dd[k])
        if s >= n: break
        tau = np.linspace(0, 1, d + 1)[:-1]; e = min(s + d, n); rr = LC.full_resid(int(rows[k]), d)
        traj[s:e] = (P0[k, :3][None] + tau[:, None] * Fi[k, None, :3] + G[k][None, :] * rr)[:e - s]
    bad = np.isnan(traj).any(1)
    if bad.any() and (~bad).any(): last = np.flatnonzero(~bad)[-1]; traj[last + 1:] = traj[last]
    return traj


def realise_np(T, Dd, P0, Fi, rows, LC, meta, n, B, G, s, mode, k=3):
    """LD realisation of one stream: gains -> axis scale about the slow base -> S2 Hermite (k).  Returns (r0 before S2, r)"""
    if mode == 'pca': r = rot_from_gains3(T, Dd, P0, Fi, LC.LF[np.asarray(rows, np.int64), 6:22].astype(np.float32), meta, n, G)
    else: r = rot_full_gains(T, Dd, P0, Fi, rows, LC, n, G)
    r0 = B3.apply_sax(r, B, [float(x) for x in s])
    return r0, C3.hermite_blend(r0, np.asarray(T, np.int64) - int(T[0]), k)


# ------------------------------------------------------------------ crop plans (torch proxy constants)
def _herm_ops(n, starts, k=3):
    """S2 Hermite of an n-frame crop as a linear operator: modified frame f <- sum_j w_j r[src_j] (6 sources), from the ORIGINAL r (== C3.hermite_blend)"""
    st, J, kA, kB, mR, mL = C3.blend_windows(n, starts, k); F_, S_, W_ = [], [], []
    for Jr, kr in zip(J[mR], kB[mR]):
        i = Jr + kr; lo = max(i - 1, 0); hi = min(i + 1, n - 1)
        for j in range(1, k):
            if kr <= j: continue
            h00, h10, h01, h11 = C3._h(j / kr); L_ = float(kr)
            F_.append(Jr + j); S_.append([Jr, Jr + 1, Jr - 1, Jr + kr, hi, lo]); W_.append([h00, h10 * L_ / 2.0, -h10 * L_ / 2.0, h01, h11 * L_ / (hi - lo), -h11 * L_ / (hi - lo)])
    for Jl, kl in zip(J[mL], kA[mL]):
        i = Jl - kl; lo = max(i - 1, 0); hi = min(i + 1, n - 1)
        for j in range(1, k):
            if kl <= j: continue
            h00, h10, h01, h11 = C3._h(j / kl); L_ = float(kl)
            F_.append(Jl - kl + j); S_.append([Jl - kl, hi, lo, Jl, Jl + 1, Jl - 1]); W_.append([h00, h10 * L_ / (hi - lo), -h10 * L_ / (hi - lo), h01, h11 * L_ / 2.0, -h11 * L_ / 2.0])
    return np.asarray(F_, np.int64).reshape(-1), np.asarray(S_, np.int64).reshape(-1, 6), np.asarray(W_, np.float64).reshape(-1, 6)


def crop_plan(t, du, rows, k0, LC, mode, nfr=384, k=3):
    """tokens k0.. of one stream (absolute starts t, durations du, library rows), crop [t[k0], t[k0] + nfr).  Requires the tokens to cover the crop.
    Returns kf (token index relative to k0, per frame), x, c0 [nfr,3], det [nfr,3], ntok, Hermite ops (local frames)."""
    t = np.asarray(t, np.int64); du = np.asarray(du, np.int64); s0 = int(t[k0]); kf = np.full(nfr, -1, np.int64); x = np.zeros(nfr); c0 = np.zeros((nfr, 3)); det = np.zeros((nfr, 3))
    kk = k0
    while kk < len(t) and t[kk] - s0 < nfr:
        s = int(t[kk] - s0); d = int(du[kk]); e = min(s + d, nfr); m = e - s; tau = np.linspace(0, 1, d + 1)[:-1][:m]; r = int(rows[kk])
        kf[s:e] = kk - k0; x[s:e] = tau
        if mode == 'pca':
            tk = LC.tk; i0 = np.clip(np.searchsorted(tk, tau, side='right') - 1, 0, LC.NP - 2); w = (tau - tk[i0]) / (tk[i0 + 1] - tk[i0])
            dk = LC.dk[r]; det[s:e] = dk[i0] + w[:, None] * (dk[i0 + 1] - dk[i0]); rs = LC.res[r]; c0[s:e] = rs[0][None] + tau[:, None] * (rs[-1] - rs[0])[None]
        else:
            det[s:e] = LC.full_resid(r, d)[:m]
        kk += 1
    assert (kf >= 0).all(), 'crop not covered'
    hf, hs, hw = _herm_ops(nfr, t[k0:kk] - s0, k)
    return dict(kf=kf, x=x, c0=c0, det=det, ntok=kk - k0, hf=hf, hs=hs, hw=hw)


def stack_plans(plans):
    """concatenate crop plans: global frame / token indices (token index = offset of each crop's first token in the concatenated token list)"""
    nfr = len(plans[0]['x']); to = np.cumsum([0] + [p['ntok'] for p in plans])[:-1]
    out = dict(kf=np.concatenate([p['kf'] + o for p, o in zip(plans, to)]), x=np.concatenate([p['x'] for p in plans]), c0=np.concatenate([p['c0'] for p in plans]),
               det=np.concatenate([p['det'] for p in plans]), hf=np.concatenate([p['hf'] + i * nfr for i, p in enumerate(plans)]),
               hs=np.concatenate([p['hs'] + i * nfr for i, p in enumerate(plans)]), hw=np.concatenate([p['hw'] for p in plans]), ntok=int(sum(p['ntok'] for p in plans)),
               ncrop=len(plans), nfr=nfr, tok_off=to)
    return out


def plan_t(pl, device):
    T = lambda a, dt=torch.float64: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)
    return dict(kf=T(pl['kf'], torch.long), x=T(pl['x'])[:, None], c0=T(pl['c0']), det=T(pl['det']), hf=T(pl['hf'], torch.long), hs=T(pl['hs'], torch.long),
                hw=T(pl['hw']), ncrop=pl['ncrop'], nfr=pl['nfr'])


def realise_t(pt, P0, Fi3, G, s, B):
    """torch proxy: P0 [ntok,3], Fi3 [ntok,3] (token drot), G [ntok,3] gains, s [3] axis scale, B [ncrop*nfr, 3] slow base -> [ncrop, nfr, 3] float64"""
    kf = pt['kf']; traj = P0[kf] + pt['x'] * Fi3[kf] + pt['c0'] + G[kf] * pt['det']
    r = B + s[None] * (traj - B)
    out = r.clone(); out[pt['hf']] = (pt['hw'][:, :, None] * r[pt['hs']]).sum(1)
    return out.reshape(pt['ncrop'], pt['nfr'], 3)

#!/usr/bin/env python3
"""r10/train range-loss block L_R.  Pure torch (float64); the same code computes the generated batch, the real
reference pool and the real-vs-real null (so the null is in the exact units of the loss).
Signal: realised rotation crops R [N, 384, 3] -> exact linear low-pass operator (kl_lib.lowpass_matrix(384) == sosfiltfilt(butter(4, 3.125 Hz, fs 25)))
-> velocity d25 (np.gradient x 25) -> interior frames [16, 368).  Soft still m_t = sigmoid((P20 - |v_t|) / (0.1 P20)), P20 = 5.372 deg/s.
Statistic vectors (per term j, components l):
  Q      log quantiles of |v| over every interior frame of the batch, l in (.05 .1 .2 .3 .5 .7 .9 .95 .99)
  QA     log quantiles of |v_axis| (pitch, yaw, roll) x (.1 .25 .5 .75 .9)
  ST     mean m_t over all interior frames
  ST_sil mean m_t over interior frames inside silence runs (VAD pa[:,0] > 0.5 false for >= 10 frames)
  LH     mean over t of prod_{w=0..12} m_{t+w} (13-frame soft long still, t..t+12 interior)
  CW     10 / 50 / 90 % quantiles over the batch of the 125-frame-window means of m_t (2 non-overlapping windows per crop interior)
  AMP    log of the batch mean (over crops) of the per-crop std of the low-passed rotation (interior), per axis
  BP     log of the batch mean of per-crop band powers of the de-meaned interior low-passed velocity x periodic Hann(352): 0.3-1 and 1-2 Hz (p, y, r), 2-3 Hz (p, y)
  SIL_TOK (H / HD only, token level) log(mean |drot| of silent tokens / mean |drot| of voiced tokens); silent token = >= 80 % of its frames in silence runs
Delta = stat(generated batch) - stat(real reference pool).  Hinge (criterion 4.2): L_j = mean_l relu(|Delta_l - m_jl| / s_jl - c)^2, (m, s) = real-vs-real null
of the same batch shape; c = 1 (stage D), 0.5 (stage G).  L_R = sum_j L_j (weights 1)."""
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt
FPS = 25; NFR = 384; TRIM = 16; NI = NFR - 2 * TRIM
P20 = 5.371775932700897; TAU = 0.1 * P20
QL = (0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90, 0.95, 0.99); QAL = (0.10, 0.25, 0.50, 0.75, 0.90)
BANDS = ((0.3, 1.0, (0, 1, 2)), (1.0, 2.0, (0, 1, 2)), (2.0, 3.0, (0, 1)))
CWW = 125; LHW = 13
TERMS = ('Q', 'QA', 'ST', 'ST_sil', 'LH', 'CW', 'AMP', 'BP')
SOS_LP = butter(4, 3.125, fs=FPS, output='sos')


def lowpass_matrix(n):
    assert n >= 30
    return np.ascontiguousarray(sosfiltfilt(SOS_LP, np.eye(n), axis=0))


def d25_t(x, dim=1):
    x = x.transpose(dim, 0)
    g = torch.empty_like(x); g[1:-1] = (x[2:] - x[:-2]) / 2.0; g[0] = x[1] - x[0]; g[-1] = x[-1] - x[-2]
    return (g * FPS).transpose(0, dim)


class Stats:
    def __init__(self, device):
        self.dev = device; T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=device)
        self.A = T(lowpass_matrix(NFR)); self.ql = T(QL); self.qal = T(QAL)
        self.win = T(np.hanning(NI + 1)[:-1]); fr = np.fft.rfftfreq(NI, 1.0 / FPS)
        self.bm = [(torch.as_tensor((fr >= lo) & (fr < hi), device=device), ax) for lo, hi, ax in BANDS]

    def frame(self, R):
        LP = torch.einsum('ij,bjk->bik', self.A, R); v = d25_t(LP, 1); sl = slice(TRIM, NFR - TRIM)
        return LP[:, sl], v[:, sl]

    def stats(self, R, sil):
        """R [N, 384, 3] float64, sil [N, 384] bool -> dict of statistic vectors (torch, differentiable)"""
        LPi, vi = self.frame(R); N = R.shape[0]; si = sil[:, TRIM:NFR - TRIM]
        sp = torch.sqrt((vi ** 2).sum(-1) + 1e-12); m = torch.sigmoid((P20 - sp) / TAU); o = {}
        o['Q'] = torch.log(torch.quantile(sp.reshape(-1), self.ql))
        o['QA'] = torch.cat([torch.log(torch.quantile(vi[..., a].abs().reshape(-1), self.qal) + 1e-9) for a in range(3)])
        o['ST'] = m.mean()[None]
        o['ST_sil'] = (m[si].mean() if si.any() else torch.full((), float('nan'), dtype=m.dtype, device=m.device))[None]
        L = NI - LHW + 1; h = torch.ones(N, L, dtype=m.dtype, device=m.device)
        for w in range(LHW): h = h * m[:, w:w + L]
        o['LH'] = h.mean()[None]
        nw = NI // CWW; cw = m[:, :nw * CWW].reshape(N, nw, CWW).mean(-1).reshape(-1); o['CW'] = torch.quantile(cw, torch.as_tensor([0.1, 0.5, 0.9], dtype=m.dtype, device=m.device))
        sd = torch.sqrt(((LPi - LPi.mean(1, keepdim=True)) ** 2).mean(1) + 1e-30); o['AMP'] = torch.log(sd.mean(0))
        vc = vi - vi.mean(1, keepdim=True); X = torch.fft.rfft(vc * self.win[None, :, None], dim=1); Pw = X.real ** 2 + X.imag ** 2
        o['BP'] = torch.cat([torch.log(Pw[:, msk][:, :, list(ax)].mean(1).mean(0)) for msk, ax in self.bm])
        return o


def sil_tok_stat(drot_norm, silent, voiced):
    """log(mean |drot| silent / mean |drot| voiced) over a token batch (torch)"""
    return torch.log(drot_norm[silent].mean() / drot_norm[voiced].mean())[None]


class RangeLoss:
    def __init__(self, ref, null, c, device, terms=TERMS, sil_tok=False):
        """ref: dict term -> numpy vector (real reference pool); null: dict term -> (m, s) numpy vectors"""
        self.S = Stats(device); self.c = float(c); self.terms = tuple(terms) + (('SIL_TOK',) if sil_tok else ())
        T = lambda a: torch.as_tensor(np.asarray(a, np.float64), device=device)
        self.ref = {j: T(ref[j]) for j in self.terms}; self.m = {j: T(null[j][0]) for j in self.terms}; self.s = {j: T(null[j][1]) for j in self.terms}

    def deltas(self, st):
        return {j: st[j] - self.ref[j] for j in self.terms if j in st}

    def hinge(self, D):
        out = {}
        for j, d in D.items():
            z = (d - self.m[j]).abs() / self.s[j]
            if torch.isnan(z).any(): z = z[~torch.isnan(z)]
            out[j] = (torch.relu(z - self.c) ** 2).mean() if z.numel() else torch.zeros((), dtype=torch.float64, device=d.device)
        return out

    def loss(self, R, sil, tok=None):
        st = self.S.stats(R, sil)
        if tok is not None and 'SIL_TOK' in self.terms: st['SIL_TOK'] = sil_tok_stat(*tok)
        D = self.deltas(st); L = self.hinge(D); return sum(L.values()), L, D

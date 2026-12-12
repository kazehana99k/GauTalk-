#!/usr/bin/env python3
"""SG BUILD-2 SG-K model.  All hyper-parameters fixed by the plan.
Motion encoder (residual trajectory tokens + z(log dur)) and speech/semantic context encoder (CTX frames t-13..t+36), pre-LN Transformers,
L2-normalised 64-d embeddings; symmetric InfoNCE with masked same-video logits; GRL state adversary on STATE154."""
from gtlib import paths as _gtpaths   # root directories and data-file names (gtlib.paths)
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

J = Path(_gtpaths.src('J')); SGK_DIR = J / 'sg/sgk'; TAB = SGK_DIR / 'out/tables'
SOFF = np.arange(-13, 37)                    # speech window (V5 Bank / harness), 50 frames
KMAX = 76                                    # motion tokens k = 0..dur (dur <= 75)
CLAMP = 10.0                                 # CTX z-scores clamped to +-10
D_MODEL, N_LAYER, N_HEAD, FF, P_DROP, EMB = 128, 2, 4, 256, 0.1, 64
TAU0, WS_FAR = 0.07, 100
CTX_FILE = TAB / _gtpaths.fname('ctx_table')   # context table [Nf, 158] (set by the caller)


class Tables:
    """GPU-resident tables and batch gathers"""
    def __init__(self, dev='cuda', rf='rf'):
        self.dev = dev
        self.ctx = torch.as_tensor(np.load(CTX_FILE), device=dev)                                  # fp16 [Nf, 158]
        self.rf = torch.as_tensor(np.load(TAB / f'{rf}.npy'), device=dev)                                   # [Nf, 3]
        self.state = torch.as_tensor(np.load(TAB / 'state.npy'), device=dev)                               # [N, 154]
        z = np.load(TAB / 'seg.npz'); self.np = {k: z[k] for k in z.files}
        g = lambda k: torch.as_tensor(self.np[k].astype(np.int64), device=dev)
        self.t, self.dur, self.fs, self.n, self.vid, self.utime = g('t'), g('dur'), g('fs'), g('n'), g('vid'), g('utime')
        self.split = self.np['split']
        self.sd_p = torch.as_tensor(self.np['sd_p'], device=dev, dtype=torch.float32); self.sd_v = torch.as_tensor(self.np['sd_v'], device=dev, dtype=torch.float32)
        if rf != 'rf':                                                                                     # addendum A2 filtered residual inputs
            zz = np.load(TAB / f'{rf}_sd.npz'); self.sd_p = torch.as_tensor(zz['sd_p'], device=dev, dtype=torch.float32); self.sd_v = torch.as_tensor(zz['sd_v'], device=dev, dtype=torch.float32)
        self.ld_mu, self.ld_sd = float(self.np['logdur_mu']), float(self.np['logdur_sd'])
        self.soff = torch.as_tensor(SOFF, device=dev); self.kk = torch.arange(KMAX, device=dev)

    def speech(self, idx):
        t, n, fs = self.t[idx, None], self.n[idx, None], self.fs[idx, None]
        pos = t + self.soff[None]; valid = (pos >= 0) & (pos < n)
        x = self.ctx[fs + pos.clamp(min=0).minimum(n - 1)].float().clamp(-CLAMP, CLAMP)
        return x * valid[..., None], ~valid

    def motion(self, idx):
        t, n, fs, dur = self.t[idx, None], self.n[idx, None], self.fs[idx, None], self.dur[idx, None]
        valid = self.kk[None] <= dur; pos = (t + self.kk[None]).minimum(n - 1)
        P = self.rf[fs + pos] - self.rf[fs + t][:, :1]
        V = torch.diff(P, dim=1, prepend=P[:, :1]); V[:, 0] = 0
        x = torch.cat([P / self.sd_p, V / self.sd_v], -1) * valid[..., None]
        ld = ((torch.log(dur.float()) - self.ld_mu) / self.ld_sd)
        return x, ~valid, ld


class Enc(nn.Module):
    def __init__(self, din, L, extra=0, p_in=0.0):
        super().__init__()
        self.drop_in = nn.Dropout(p_in); self.inp = nn.Linear(din, D_MODEL)
        self.cls = nn.Parameter(torch.randn(1, 1, D_MODEL) * 0.02); self.pos = nn.Parameter(torch.randn(1, L + 1, D_MODEL) * 0.02)
        layer = nn.TransformerEncoderLayer(D_MODEL, N_HEAD, FF, P_DROP, activation='gelu', batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, N_LAYER, enable_nested_tensor=False); self.norm = nn.LayerNorm(D_MODEL)
        self.head = nn.Sequential(nn.Linear(D_MODEL + extra, D_MODEL), nn.GELU(), nn.Linear(D_MODEL, EMB))

    def forward(self, x, pad, extra=None):
        B = x.shape[0]; h = self.inp(self.drop_in(x))
        h = torch.cat([self.cls.expand(B, -1, -1), h], 1) + self.pos[:, :h.shape[1] + 1]
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), pad], 1)
        c = self.norm(self.tf(h, src_key_padding_mask=pad)[:, 0])
        if extra is not None: c = torch.cat([c, extra], 1)
        return Fn.normalize(self.head(c), dim=-1)


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam; return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class SGK(nn.Module):
    def __init__(self, n_state=154):
        super().__init__()
        self.mot = Enc(6, KMAX, extra=1); self.sp = Enc(158, len(SOFF), p_in=0.1)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / TAU0)))
        self.adv = nn.Sequential(nn.Linear(EMB, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, n_state))

    def embed_m(self, T, idx):
        x, pad, ld = T.motion(idx); return self.mot(x, pad, ld)

    def embed_s(self, T, idx):
        x, pad = T.speech(idx); return self.sp(x, pad)

    def tau(self):
        return float(1 / self.logit_scale.clamp(0, math.log(100)).exp())


def neg_mask(T, idx, variant):
    """True = logit removed (same video, off-diagonal; XW keeps same-video pairs >= WS_FAR frames apart)"""
    v = T.vid[idx]; same = v[:, None] == v[None]
    if variant == 'XW':
        u = T.utime[idx]; same = same & ((u[:, None] - u[None]).abs() < WS_FAR)
    return same & ~torch.eye(len(idx), dtype=torch.bool, device=idx.device)


def infonce(s, m, scale, mask):
    lg = scale * s @ m.T; lg = lg.masked_fill(mask, float('-inf')); y = torch.arange(len(s), device=s.device)
    return 0.5 * (Fn.cross_entropy(lg, y) + Fn.cross_entropy(lg.T, y))


def retrieval_acc(sp, mo, B=32, n_rep=5, seed=0):
    """harness S4 grouping (random groups of B rows, cosine, speech -> motion top-1), point accuracy only"""
    sp = sp / (np.linalg.norm(sp, axis=1, keepdims=True) + 1e-12); mo = mo / (np.linalg.norm(mo, axis=1, keepdims=True) + 1e-12)
    n = len(sp); rng = np.random.default_rng(seed); hit = 0; cnt = 0
    for _ in range(n_rep):
        perm = rng.permutation(n)
        for a in range(0, n - B + 1, B):
            g = perm[a:a + B]; S = sp[g] @ mo[g].T; hit += int((S.argmax(1) == np.arange(B)).sum()); cnt += B
    return hit / cnt


@torch.no_grad()
def embed_all(model, T, rows, bs=2048):
    model.eval(); M = []; Sx = []
    for a in range(0, len(rows), bs):
        idx = torch.as_tensor(rows[a:a + bs], device=T.dev)
        M.append(model.embed_m(T, idx).float().cpu().numpy()); Sx.append(model.embed_s(T, idx).float().cpu().numpy())
    return np.concatenate(M), np.concatenate(Sx)

#!/usr/bin/env python3
"""SG-K2 STABILISE-vq model.
Encoders = sgk_model.py byte copy (phase-1 SG-K, variant X negatives), no GRL / no state adversary.
M-C: InfoNCE(s, m) only.  M-VQ: + EMA cosine VQ on m (K codes), loss NCE(s,m) + w_q NCE(s, z_st) + beta * commitment."""
from gtlib import paths as _gtpaths
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from gtlib.sg import sgk_model as SM                                                                     # byte copy of sg/sgk/scripts/sgk_model.py

J = Path ( _gtpaths.src('J') )
SM.TAB = J / 'sg/sgk2/resid/tables'                                                        # causal residual tables (STEP RESIDUAL)
VQD = J / 'sg/sgk2/vq'
ORIG_SGK_MODEL_MD5 = 'ce03664afd48c8cf8aa04defee6f3747'
BS = 512
AMP = True                                                                                 # plan addendum A1: bf16 autocast for encoder forwards; NCE / VQ / commitment in fp32


class VQ(nn.Module):
    """EMA vector quantiser on the unit sphere (cosine assignment, unit-norm codewords)"""
    def __init__(self, K, d=SM.EMB, decay=0.99, dead=0.1):
        super().__init__()
        self.K, self.decay, self.dead = K, decay, dead
        self.register_buffer('E', torch.zeros(K, d)); self.register_buffer('N', torch.zeros(K)); self.register_buffer('S', torch.zeros(K, d))
        self.register_buffer('on', torch.zeros((), dtype=torch.bool)); self.register_buffer('n_restart', torch.zeros((), dtype=torch.long))

    def assign(self, m):
        return (m @ self.E.T).argmax(1)

    @torch.no_grad()
    def init_codebook(self, m, gen, iters=20):
        """spherical k-means++ + Lloyd on unit rows m [n, d] (CPU generator)"""
        mc = m.detach().float().cpu(); n = len(mc); K = self.K
        idx = [int(torch.randint(n, (1,), generator=gen))]
        d2 = (2 - 2 * (mc @ mc[idx[0]])).clamp(min=0)
        for _ in range(1, K):
            p = d2 / d2.sum() if float(d2.sum()) > 0 else torch.full((n,), 1.0 / n)
            j = int(torch.multinomial(p, 1, generator=gen)); idx.append(j); d2 = torch.minimum(d2, (2 - 2 * (mc @ mc[j])).clamp(min=0))
        C = mc[idx].clone()
        for _ in range(iters):
            a = (mc @ C.T).argmax(1)
            for k in range(K):
                sel = a == k
                if sel.any(): C[k] = Fn.normalize(mc[sel].mean(0), dim=0)
        a = (mc @ C.T).argmax(1); share = torch.bincount(a, minlength=K).float() / n
        dev = self.E.device
        self.E.copy_(C.to(dev)); self.N.copy_((BS * share).to(dev)); self.S.copy_(self.E * self.N[:, None]); self.on.fill_(True)

    def quantize(self, m):
        k = self.assign(m.detach()); q = self.E[k]
        z = m + (q - m).detach(); commit = ((m - q) ** 2).sum(1).mean()
        return z, k, commit

    @torch.no_grad()
    def ema_update(self, m, k, gen):
        m = m.detach().float(); oh = Fn.one_hot(k, self.K).float()
        n_k = oh.sum(0); s_k = oh.T @ m; g = self.decay
        self.N.mul_(g).add_((1 - g) * n_k); self.S.mul_(g).add_((1 - g) * s_k)
        self.E.copy_(Fn.normalize(self.S, dim=1))
        dead = torch.nonzero(self.N < self.dead * BS / self.K).flatten()
        for kk in dead.tolist():
            j = int(torch.randint(len(m), (1,), generator=gen))
            self.E[kk] = Fn.normalize(m[j], dim=0); self.N[kk] = BS / self.K; self.S[kk] = self.E[kk] * self.N[kk]
        self.n_restart.add_(len(dead))


class SGK2(nn.Module):
    def __init__(self, K=0, decay=0.99):
        super().__init__()
        self.mot = SM.Enc(6, SM.KMAX, extra=1); self.sp = SM.Enc(158, len(SM.SOFF), p_in=0.1)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / SM.TAU0)))
        self.K = K
        if K:
            self.logit_scale_q = nn.Parameter(torch.tensor(math.log(1 / SM.TAU0))); self.vq = VQ(K, decay=decay)

    def embed_m(self, T, idx):
        x, pad, ld = T.motion(idx); return self.mot(x, pad, ld)

    def embed_s(self, T, idx):
        x, pad = T.speech(idx); return self.sp(x, pad)

    def em(self, T, idx):
        dt = next(self.parameters()).device.type                                  # bf16 autocast on CUDA only (as before); on the CPU fp32
        with torch.autocast(dt, dtype=torch.bfloat16, enabled=AMP and dt == 'cuda'): m = self.embed_m(T, idx)
        return Fn.normalize(m.float(), dim=-1)

    def es(self, T, idx):
        dt = next(self.parameters()).device.type
        with torch.autocast(dt, dtype=torch.bfloat16, enabled=AMP and dt == 'cuda'): s = self.embed_s(T, idx)
        return Fn.normalize(s.float(), dim=-1)

    def tau(self, q=False):
        p = self.logit_scale_q if q else self.logit_scale
        return float(1 / p.detach().clamp(0, math.log(100)).exp())

    def scale(self, q=False):
        p = self.logit_scale_q if q else self.logit_scale
        return p.clamp(0, math.log(100)).exp()


@torch.no_grad()
def embed_all(model, T, rows, bs=2048):
    """continuous m, s (float32 numpy) and, for M-VQ, the VQ index of m"""
    model.eval(); M = []; Sx = []; C = []
    for a in range(0, len(rows), bs):
        idx = torch.as_tensor(rows[a:a + bs], device=T.dev); m = model.em(T, idx)
        M.append(m.cpu().numpy()); Sx.append(model.es(T, idx).cpu().numpy())
        if model.K: C.append(model.vq.assign(m).cpu().numpy())
    return np.concatenate(M), np.concatenate(Sx), (np.concatenate(C) if model.K else None)

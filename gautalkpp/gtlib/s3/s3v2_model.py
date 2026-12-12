#!/usr/bin/env python3
"""S3V2: cumulative method-fix ladder on top of s3r4_model.
level 0 = s3r4_model.L2 / rollout unchanged (reproduces T3).  level >= 1 = L2V2 with:
  1  brow hurdle head: per AU a Bernoulli(x > 0.01) logit + Gaussian on the standardized log level; brow leaves the MDN
  2  path dims (16-D shape PCA) removed from the model input and the MDN; the path is only retrieved at decode time
  3  (training only) grad clip 10 instead of 1 + closed-loop MMD masks segments starting past the span end
  4  integer duration head: categorical over 2..75 frames masked to the coarse bucket, replaces the log-duration MDN dim
  5  blink position inside a blink segment = apex + delta, delta ~ Gaussian head conditioned on the sampled apex
Raw fine layout (s3r4_prep): 0:3 drot, 3:6 dtr, 6:22 path PCA, 22:24 AU01/AU02 end level, 24 apex_rel, 25 log dur."""
import math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from gtlib.s3 import s3r4_model as B
from gtlib.s3.s3r4_model import J, DEV, CTX, NDIR, NBK, STATE, Bank, TfBackbone, GruBackbone, MambaBackbone, n_params   # noqa: F401
NF, K = B.NF, B.K
DMIN, DMAX = 2, 75; ND = DMAX - DMIN + 1
BK_LO = [2, 13, 16, 20, 26]; BK_HI = [13, 16, 20, 26, 76]          # half-open duration ranges of the 5 buckets
ZTH = 0.01


def in_idx(level):
    return list(range(NF)) if level < 2 else [0, 1, 2, 3, 4, 5, 22, 23, 24, 25]


def mdn_idx(level):
    if level == 0: return list(range(NF))
    if level == 1: return [i for i in range(NF) if i not in (22, 23)]
    if level < 4: return [0, 1, 2, 3, 4, 5, 24, 25]
    return [0, 1, 2, 3, 4, 5, 24]


def dur_mask(bk):
    """bk [...] long -> bool [..., ND] allowed integer durations"""
    d = torch.arange(DMIN, DMAX + 1, device=bk.device)
    lo = torch.as_tensor(BK_LO, device=bk.device)[bk]; hi = torch.as_tensor(BK_HI, device=bk.device)[bk]
    return (d >= lo[..., None]) & (d < hi[..., None])


class L2V2(nn.Module):
    def __init__(self, level, backbone='tf', d=192):
        super().__init__(); self.level = level
        self.iin, self.imd = in_idx(level), mdn_idx(level); nin, self.nmd = len(self.iin), len(self.imd)
        self.e_dir, self.e_bk, self.e_bl = nn.Embedding(NDIR + 1, d), nn.Embedding(NBK + 1, d), nn.Embedding(3, d)
        self.e_fine = nn.Linear(nin, d); self.e_state = nn.Linear(STATE, d); self.e_hub = nn.Sequential(nn.LayerNorm(640), nn.Linear(640, d))
        self.bb = {'tf': TfBackbone, 'gru': GruBackbone, 'mamba': MambaBackbone}[backbone](d)
        self.h_dir = nn.Linear(d, NDIR)
        mlp = lambda o: nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, o))
        self.c_dir, self.c_bk, self.c_bl = nn.Embedding(NDIR, d), nn.Embedding(NBK, d), nn.Embedding(2, d)
        self.h_bk, self.h_bl, self.h_mdn = mlp(NBK), mlp(2), mlp(K * (1 + 2 * self.nmd))
        if level >= 1: self.h_brow = mlp(6)
        if level >= 4: self.h_dur = mlp(ND)
        if level >= 5: self.h_blk = nn.Sequential(nn.Linear(d + 1, d), nn.GELU(), nn.Linear(d, 2))
        self.nobrow = False

    def inputs(self, pdir, pbk, pbl, pfine26, state, hub):
        return self.e_dir(pdir) + self.e_bk(pbk) + self.e_bl(pbl) + self.e_fine(pfine26[..., self.iin]) + self.e_state(state) + self.e_hub(hub)

    def _chain(self, h, dir_, bk, bl):
        o_dir = self.h_dir(h); h1 = h + self.c_dir(dir_); o_bk = self.h_bk(h1); h2 = h1 + self.c_bk(bk); o_bl = self.h_bl(h2); h3 = h2 + self.c_bl(bl)
        return o_dir, o_bk, o_bl, h3

    def _mdn(self, h3):
        m = self.h_mdn(h3).reshape(*h3.shape[:-1], K, 1 + 2 * self.nmd)
        return m[..., 0], m[..., 1:1 + self.nmd], m[..., 1 + self.nmd:].clamp(-5, 3)

    def loss(self, x, dir_, bk, bl, fine, ex, bm):
        """fine: normalized 26-D; ex: dict(dur long, browraw [..,2], brel raw, apexraw); bm: brow log standardization (mu[2], sd[2])"""
        h = self.bb(x); o_dir, o_bk, o_bl, h3 = self._chain(h, dir_, bk, bl)
        ce = lambda o, y: F.cross_entropy(o.reshape(-1, o.shape[-1]), y.reshape(-1), reduction='none').reshape(y.shape)
        pi, mu, ls = self._mdn(h3); f = fine[..., self.imd]
        lp = (-0.5 * (((f[..., None, :] - mu) / ls.exp()) ** 2 + 2 * ls + math.log(2 * math.pi))).sum(-1)
        out = dict(dir=ce(o_dir, dir_), bk=ce(o_bk, bk), bl=ce(o_bl, bl), fine=-torch.logsumexp(F.log_softmax(pi, -1) + lp, -1))
        if self.level >= 1:
            o = self.h_brow(h3).reshape(*h3.shape[:-1], 2, 3); x_ = ex['browraw']; z = (x_ > ZTH).float()
            y = (torch.log(x_.clamp(min=1e-3)) - bm[0]) / bm[1]; s = o[..., 2].clamp(-5, 3)
            nll_pos = 0.5 * ((y - o[..., 1]) / s.exp()) ** 2 + s + 0.5 * math.log(2 * math.pi)
            out['brow'] = (F.binary_cross_entropy_with_logits(o[..., 0], z, reduction='none') + z * nll_pos).sum(-1)
        if self.level >= 4:
            lg = self.h_dur(h3).masked_fill(~dur_mask(bk), -1e9); tgt = (ex['dur'].clamp(DMIN, DMAX) - DMIN)
            out['dur'] = ce(lg, tgt)
        if self.level >= 5:
            a = self.h_blk(torch.cat([h3, fine[..., 24:25]], -1)); dlt = ex['brel'] - ex['apexraw']; ok = torch.isfinite(dlt) & (bl == 1)
            s = a[..., 1].clamp(-5, 3); nll = 0.5 * ((torch.nan_to_num(dlt) - a[..., 0]) / s.exp()) ** 2 + s + 0.5 * math.log(2 * math.pi)
            out['blk'] = torch.where(ok, nll, torch.zeros_like(nll))
        return out

    def sample(self, h, fmu, fsd, bm, temp=1.0, reparam=False):
        """h [B,d] -> dir, bk, bl, normalized 26-D fine (unmodelled dims = 0), extras dict(dur, brow, brel)"""
        o_dir = self.h_dir(h); dir_ = torch.multinomial(F.softmax(o_dir / temp, -1), 1)[:, 0]
        h1 = h + self.c_dir(dir_); bk = torch.multinomial(F.softmax(self.h_bk(h1) / temp, -1), 1)[:, 0]
        h2 = h1 + self.c_bk(bk); bl = torch.multinomial(F.softmax(self.h_bl(h2) / temp, -1), 1)[:, 0]; h3 = h2 + self.c_bl(bl)
        pi, mu, ls = self._mdn(h3); n = len(h); ar = torch.arange(n, device=h.device)
        comp = torch.multinomial(F.softmax(pi.detach(), -1), 1)[:, 0]
        fm = mu[ar, comp] + ls[ar, comp].exp() * torch.randn(n, self.nmd, device=h.device)
        if not reparam: fm = fm.detach()
        fine = torch.zeros(n, NF, device=h.device); fine[:, self.imd] = fm; ex = {}
        if self.level >= 1:
            o = self.h_brow(h3).reshape(n, 2, 3); z = torch.bernoulli(torch.sigmoid(o[..., 0])).detach()
            y = o[..., 1] + o[..., 2].clamp(-5, 3).exp() * torch.randn(n, 2, device=h.device)
            lv = (y * bm[1] + bm[0]).clamp(max=math.log(5.0))                  # OpenFace AU intensity range is 0..5
            x_ = torch.where(z > 0, torch.exp(lv), torch.zeros_like(lv)); x_ = x_ if reparam else x_.detach(); ex['brow'] = x_
            fine = fine.clone(); fine[:, 22:24] = (x_ - fmu[22:24]) / fsd[22:24]
        if self.level >= 4:
            lg = self.h_dur(h3).masked_fill(~dur_mask(bk), -1e9); dur = torch.multinomial(F.softmax(lg, -1), 1)[:, 0] + DMIN
            ex['dur'] = dur; fine = fine.clone(); fine[:, 25] = (torch.log(dur.float()) - fmu[25]) / fsd[25]
        if self.level >= 5:
            a = self.h_blk(torch.cat([h3, fine[:, 24:25]], -1)); dlt = a[:, 0] + a[:, 1].clamp(-5, 3).exp() * torch.randn(n, device=h.device)
            apex = fine[:, 24] * fsd[24] + fmu[24]; ex['brel'] = (apex + dlt).clamp(0, 0.999).detach()
        return dir_, bk, bl, fine, ex


def make(level, backbone='tf'):
    return B.L2(backbone) if level == 0 else L2V2(level, backbone)


def rollout(model, bank, sid, t0, pose0, nseg, fmu, fsd, bm=None, reparam=False, prev=None, temp=1.0):
    """level 0 -> s3r4_model.rollout (unchanged); otherwise the same loop with the v2 heads.  Extra outputs: brel [B,S] (level 5)."""
    if not isinstance(model, L2V2):
        return B.rollout(model, bank, sid, t0, pose0, nseg, fmu, fsd, reparam=reparam, prev=prev, temp=temp)
    Bn = len(sid); dv = sid.device; fmu_t = torch.as_tensor(fmu, device=dv).float(); fsd_t = torch.as_tensor(fsd, device=dv).float()
    bm_t = (torch.as_tensor(bm[0], device=dv).float(), torch.as_tensor(bm[1], device=dv).float())
    t = t0.clone(); pose = pose0.clone(); hist = []
    if prev is None:
        pdir = torch.full((Bn,), NDIR, device=dv, dtype=torch.long); pbk = torch.full((Bn,), NBK, device=dv, dtype=torch.long)
        pbl = torch.full((Bn,), 2, device=dv, dtype=torch.long); pfine = torch.zeros(Bn, NF, device=dv)
    else:
        pdir, pbk, pbl, pfine = prev
    out = dict(dev=[], fine=[], dir=[], bk=[], bl=[], t=[], dur=[], pose=[], brel=[])
    for k in range(nseg):
        st, hub, devn = bank.state(sid, t, pose)
        hist.append(model.inputs(pdir, pbk, pbl, pfine, st, hub)); hist = hist[-CTX:]
        h = model.bb(torch.stack(hist, 1))[:, -1]
        dir_, bk, bl, fine, ex = model.sample(h, fmu_t, fsd_t, bm_t, temp=temp, reparam=reparam)
        raw = fine * fsd_t + fmu_t
        if model.level >= 4:
            dur = ex['dur']
        else:
            lo = torch.log(torch.tensor(B.BK_LO, device=dv, dtype=torch.float32))[bk]; hi = torch.log(torch.tensor(B.BK_HI, device=dv, dtype=torch.float32) - 0.5)[bk]
            dur = torch.clamp(torch.round(torch.exp(torch.clamp(raw[:, NF - 1].detach(), lo, hi))), 2, 60).long()
        out['dev'].append(devn); out['fine'].append(raw); out['dir'].append(dir_); out['bk'].append(bk); out['bl'].append(bl)
        out['t'].append(t.clone()); out['dur'].append(dur); out['pose'].append(pose)
        out['brel'].append(ex['brel'] if 'brel' in ex else torch.full((Bn,), float('nan'), device=dv))
        pose = torch.cat([pose[:, :6] + raw[:, :6], raw[:, 22:24].clamp(min=0)], 1); t = t + dur
        pdir, pbk, pbl, pfine = dir_, bk, bl, fine
    out = {k: torch.stack(v, 1) for k, v in out.items()}
    out['prev'] = (pdir, pbk, pbl, pfine); out['pose_end'] = pose; out['t_end'] = t
    return out


def frames_from(out, b, meta, n_frames, rng):
    """s3r4_model.frames_from, but blink positions come from out['brel'] when the model provides them (level 5)"""
    traj, blinks = B.frames_from(out, b, meta, n_frames, rng)
    if 'brel' not in out or not torch.isfinite(out['brel'][b]).any(): return traj, blinks
    T = out['t'][b].cpu().numpy(); D = out['dur'][b].cpu().numpy(); BL = out['bl'][b].cpu().numpy(); R = out['brel'][b].cpu().numpy(); t00 = T[0]; bl = []
    for k in range(len(T)):
        s = T[k] - t00
        if s >= n_frames: break
        if BL[k] == 1: bl.append(s + int(R[k] * D[k]))
    return traj, np.array([x for x in bl if x < n_frames], int)

#!/usr/bin/env python3
"""S3 revision 8 T2: copy of s3r2_model with NF = 26 (apex_rel at 24, log dur last).
S3 repair R2 (revision 5): brow = absolute end level (clamped >= 0), optional no-brow control.
S3 repair round R1 (revision 4): 8-D state (head + brow), speech-event features.
S3 L2 event model: shared input / output modules + Transformer / GRU / Mamba backbones,
GPU data bank, teacher-forced batches and batched rollouts (state, timing, audio context re-read at generated times)."""
from gtlib import paths as _gtpaths
import math, pickle
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

J = Path(_gtpaths.src('J')); DEV = 'cuda'
import os as _os
if _os.environ.get('RT_CPU') == '1':                                                     # CPU switch: hide the GPU before torch initialises CUDA
    _os.environ['CUDA_VISIBLE_DEVICES'] = '99'; DEV = 'cpu'
    assert not torch.cuda.is_available(), 'RT_CPU=1 but CUDA is visible'
CTX, NDIR, NBK, NF, K = 16, 7, 5, 26, 4   # revision 8 T2: + apex_rel (index 24)
STATE = 8 + 3 + 12 + 6
IDX_POSE = [0, 1, 2, 3, 4, 5, 22, 23]                     # fine dims that move the 8-D state (head 6 + brow 2)
BK_LO = [2, 13, 16, 20, 26]; BK_HI = [13, 16, 20, 26, 60]
PROS_OFF = (-12, 0, 12, 25); HUB_OFF = torch.arange(-13, 37)


# ------------------------------------------------------------------ data bank
class Bank:
    """frame-level streams concatenated on GPU; a 'stream' is a span (training) or a concatenation of spans (evaluation)."""
    def __init__(self, frames_list, meta, dev_sd=None):
        self.meta = meta
        n = [len(f['L1']) for f in frames_list]; self.start = torch.tensor(np.r_[0, np.cumsum(n)[:-1]], device=DEV); self.len = torch.tensor(n, device=DEV)
        cat = lambda k, dt=torch.float32: torch.from_numpy(np.concatenate([f[k] for f in frames_list]).astype(np.float32)).to(DEV, dt)
        self.L1, self.X, self.PA = cat('L1'), cat('x'), cat('pa'); self.HUB = cat('hub', torch.float16)
        self.EV = (cat('ev') - torch.as_tensor(meta['ev_mu'], device=DEV).float()) / torch.as_tensor(meta['ev_sd'], device=DEV).float()
        self.OFF = torch.from_numpy(np.concatenate([np.broadcast_to(f['off'], (len(f['L1']), 8)) if f['off'].ndim == 1 else f['off'] for f in frames_list]).astype(np.float32)).to(DEV)
        self.POSE = cat('pose') if all('pose' in f for f in frames_list) else None
        self.dev_sd = torch.as_tensor(dev_sd if dev_sd is not None else np.ones(8), dtype=torch.float32, device=DEV)

    def state(self, sid, t, pose):
        """sid, t: LongTensor [B]; pose [B,8] -> state vector [B, 8+3+12+6] and hub [B, 640]"""
        L = self.len[sid]; g0 = self.start[sid]; tt = torch.clamp(t, max=L - 1); gi = g0 + tt
        dev = (pose - self.L1[gi] - self.OFF[gi]) / self.dev_sd
        pr = torch.cat([self.PA[g0 + torch.minimum(torch.clamp(t + o, min=0), L - 1)] for o in PROS_OFF], 1)
        hi = g0[:, None] + torch.minimum(torch.clamp(t[:, None] + HUB_OFF.to(DEV)[None], min=0), (L - 1)[:, None])
        hub = self.HUB[hi].float().reshape(len(t), 5, 10, -1).mean(2).reshape(len(t), -1)
        return torch.cat([dev, self.X[gi], pr, self.EV[gi]], 1), hub, dev


# ------------------------------------------------------------------ backbones
class TfBackbone(nn.Module):
    def __init__(self, d, nl=4, nh=4):
        super().__init__(); self.pos = nn.Parameter(torch.zeros(1, CTX, d))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, nh, 4 * d, 0.1, 'gelu', batch_first=True, norm_first=True), nl)
    def forward(self, x):
        L = x.shape[1]; m = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)
        return self.enc(x + self.pos[:, :L], mask=m, is_causal=True)


class GruBackbone(nn.Module):
    def __init__(self, d, h=384, nl=2):
        super().__init__(); self.g = nn.GRU(d, h, nl, batch_first=True, dropout=0.1); self.o = nn.Linear(h, d)
    def forward(self, x):
        return self.o(self.g(x)[0])


class MambaBlock(nn.Module):
    """Mamba (Gu & Dao 2023) selective SSM block, plain PyTorch sequential scan (L <= 16)."""
    def __init__(self, d, expand=2, N=16, kconv=4):
        super().__init__(); E = expand * d; self.E, self.N = E, N; self.R = math.ceil(d / 16)
        self.norm = nn.LayerNorm(d); self.inp = nn.Linear(d, 2 * E); self.conv = nn.Conv1d(E, E, kconv, groups=E, padding=kconv - 1)
        self.xp = nn.Linear(E, self.R + 2 * N, bias=False); self.dt = nn.Linear(self.R, E)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, N + 1, dtype=torch.float32)).repeat(E, 1)); self.D = nn.Parameter(torch.ones(E))
        self.out = nn.Linear(E, d)
        with torch.no_grad():
            dt = torch.exp(torch.rand(E) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)); self.dt.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
    def forward(self, x):
        B, L, _ = x.shape; h = self.norm(x); u, z = self.inp(h).chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :L].transpose(1, 2))
        dbc = self.xp(u); dt, Bm, Cm = dbc.split([self.R, self.N, self.N], -1); dt = F.softplus(self.dt(dt))   # [B,L,E]
        A = -torch.exp(self.A_log)                                                                            # [E,N]
        s = torch.zeros(B, self.E, self.N, device=x.device); ys = []
        for t in range(L):
            dA = torch.exp(dt[:, t, :, None] * A); s = dA * s + (dt[:, t, :, None] * Bm[:, t, None, :]) * u[:, t, :, None]
            ys.append((s * Cm[:, t, None, :]).sum(-1))
        y = torch.stack(ys, 1) + u * self.D
        return x + self.out(y * F.silu(z))


class MambaBackbone(nn.Module):
    def __init__(self, d, nl=7):
        super().__init__(); self.blocks = nn.ModuleList([MambaBlock(d) for _ in range(nl)]); self.n = nn.LayerNorm(d)
    def forward(self, x):
        for b in self.blocks: x = b(x)
        return self.n(x)


# ------------------------------------------------------------------ full model
class L2(nn.Module):
    def __init__(self, backbone='tf', d=192, joint=True, nobrow=False):
        super().__init__(); self.joint = joint; self.nobrow = nobrow
        self.e_dir, self.e_bk, self.e_bl = nn.Embedding(NDIR + 1, d), nn.Embedding(NBK + 1, d), nn.Embedding(3, d)
        self.e_fine = nn.Linear(NF, d); self.e_state = nn.Linear(STATE, d); self.e_hub = nn.Sequential(nn.LayerNorm(640), nn.Linear(640, d))
        self.bb = {'tf': TfBackbone, 'gru': GruBackbone, 'mamba': MambaBackbone}[backbone](d)
        self.h_dir = nn.Linear(d, NDIR)
        mlp = lambda o: nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, o))
        self.c_dir, self.c_bk, self.c_bl = nn.Embedding(NDIR, d), nn.Embedding(NBK, d), nn.Embedding(2, d)
        self.h_bk, self.h_bl, self.h_mdn = mlp(NBK), mlp(2), mlp(K * (1 + 2 * NF))

    def inputs(self, pdir, pbk, pbl, pfine, state, hub):
        if self.nobrow:
            state = torch.cat([state[..., :6], torch.zeros_like(state[..., 6:8]), state[..., 8:]], -1); pfine = torch.cat([pfine[..., :22], torch.zeros_like(pfine[..., 22:24]), pfine[..., 24:]], -1)
        return self.e_dir(pdir) + self.e_bk(pbk) + self.e_bl(pbl) + self.e_fine(pfine) + self.e_state(state) + self.e_hub(hub)

    def heads(self, h, dir_, bk, bl):
        o_dir = self.h_dir(h); h1 = h + self.c_dir(dir_); o_bk = self.h_bk(h1); h2 = h1 + self.c_bk(bk); o_bl = self.h_bl(h2)
        m = self.h_mdn(h2 + self.c_bl(bl)).reshape(*h.shape[:-1], K, 1 + 2 * NF)
        return o_dir, o_bk, o_bl, m[..., 0], m[..., 1:1 + NF], m[..., 1 + NF:].clamp(-5, 3)

    def loss(self, x, dir_, bk, bl, fine):
        h = self.bb(x); o_dir, o_bk, o_bl, pi, mu, ls = self.heads(h, dir_, bk, bl)
        ce = lambda o, y: F.cross_entropy(o.reshape(-1, o.shape[-1]), y.reshape(-1), reduction='none').reshape(y.shape)
        lp = -0.5 * (((fine[..., None, :] - mu) / ls.exp()) ** 2 + 2 * ls + math.log(2 * math.pi))
        if self.nobrow: lp = torch.cat([lp[..., :22], lp[..., 24:]], -1)
        lp = lp.sum(-1)
        nll_f = -torch.logsumexp(F.log_softmax(pi, -1) + lp, -1)
        return dict(dir=ce(o_dir, dir_), bk=ce(o_bk, bk), bl=ce(o_bl, bl), fine=nll_f)

    def sample(self, h, temp=1.0, reparam=False):
        """h [B,d] -> dir, bk, bl (Long) and fine (normalized, [B,9]); fine differentiable if reparam"""
        o_dir = self.h_dir(h); dir_ = torch.multinomial(F.softmax(o_dir / temp, -1), 1)[:, 0]
        h1 = h + self.c_dir(dir_); bk = torch.multinomial(F.softmax(self.h_bk(h1) / temp, -1), 1)[:, 0]
        h2 = h1 + self.c_bk(bk); bl = torch.multinomial(F.softmax(self.h_bl(h2) / temp, -1), 1)[:, 0]
        m = self.h_mdn(h2 + self.c_bl(bl)).reshape(len(h), K, 1 + 2 * NF)
        comp = torch.multinomial(F.softmax(m[..., 0].detach(), -1), 1)[:, 0]
        mu = m[torch.arange(len(h)), comp, 1:1 + NF]; sd = m[torch.arange(len(h)), comp, 1 + NF:].clamp(-5, 3).exp()
        eps = torch.randn_like(mu); fine = mu + sd * eps
        return dir_, bk, bl, (fine if reparam else fine.detach())


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ------------------------------------------------------------------ rollout
def rollout(model, bank, sid, t0, pose0, nseg, fmu, fsd, reparam=False, record=False, prev=None, temp=1.0):
    """Free-run nseg segments for B streams. sid,t0 [B]; pose0 [B,6]. Returns dict with per-segment tensors and
    (if record) the list of (t, dur, pose_start, delta, prof coefs, blink) for frame-level reconstruction."""
    B = len(sid); dev_ = sid.device; fmu_t = torch.as_tensor(fmu, device=dev_); fsd_t = torch.as_tensor(fsd, device=dev_)
    t = t0.clone(); pose = pose0.clone(); hist = []
    if prev is None:
        pdir = torch.full((B,), NDIR, device=dev_, dtype=torch.long); pbk = torch.full((B,), NBK, device=dev_, dtype=torch.long)
        pbl = torch.full((B,), 2, device=dev_, dtype=torch.long); pfine = torch.zeros(B, NF, device=dev_)
    else:
        pdir, pbk, pbl, pfine = prev
    out = dict(dev=[], fine=[], dir=[], bk=[], bl=[], t=[], dur=[], pose=[])
    alive = torch.ones(B, dtype=torch.bool, device=dev_)
    for k in range(nseg):
        st, hub, devn = bank.state(sid, t, pose)
        hist.append(model.inputs(pdir, pbk, pbl, pfine, st, hub)); hist = hist[-CTX:]
        h = model.bb(torch.stack(hist, 1))[:, -1]
        dir_, bk, bl, fine = model.sample(h, temp=temp, reparam=reparam)
        raw = fine * fsd_t + fmu_t
        lo = torch.log(torch.tensor(BK_LO, device=dev_, dtype=torch.float32))[bk]; hi = torch.log(torch.tensor(BK_HI, device=dev_, dtype=torch.float32) - 0.5)[bk]
        dur = torch.clamp(torch.round(torch.exp(torch.clamp(raw[:, NF - 1].detach(), lo, hi))), 2, 60).long()
        out['dev'].append(devn); out['fine'].append(raw); out['dir'].append(dir_); out['bk'].append(bk); out['bl'].append(bl)
        out['t'].append(t.clone()); out['dur'].append(dur); out['pose'].append(pose)
        brow = pose[:, 6:8] if model.nobrow else raw[:, 22:24].clamp(min=0)
        pose = torch.cat([pose[:, :6] + raw[:, :6], brow], 1); t = t + dur
        pdir, pbk, pbl, pfine = dir_, bk, bl, fine
    out = {k: torch.stack(v, 1) for k, v in out.items()}
    out['prev'] = (pdir, pbk, pbl, pfine); out['pose_end'] = pose; out['t_end'] = t
    return out


def frames_from(out, b, meta, n_frames, rng):
    """frame-level pose trajectory [n_frames, 6] and blink onset frames for stream b of a recorded rollout (numpy)."""
    pm, pv = meta['pm'], meta['pv']; T = out['t'][b].cpu().numpy(); D = out['dur'][b].cpu().numpy(); P0 = out['pose'][b].detach().cpu().numpy()
    Fi = out['fine'][b].detach().cpu().numpy(); BL = out['bl'][b].cpu().numpy(); t00 = T[0]
    traj = np.full((n_frames, 8), np.nan); blinks = []
    for k in range(len(T)):
        s = T[k] - t00; d = D[k]
        if s >= n_frames: break
        NP = meta['npath']; tk = np.linspace(0, 1, NP); res = (pm + Fi[k, 6:22] @ pv).reshape(NP, 3)
        q = tk[:, None] * Fi[k, None, :3] + res; tau = np.linspace(0, 1, d + 1)[:-1]
        e = min(s + d, n_frames)
        traj[s:e, :3] = P0[k, :3] + np.stack([np.interp(tau, tk, q[:, j]) for j in range(3)], 1)[:e - s]
        traj[s:e, 3:6] = P0[k, 3:6] + tau[:e - s, None] * Fi[k, None, 3:6]
        traj[s:e, 6:8] = P0[k, 6:8] + tau[:e - s, None] * (np.maximum(Fi[k, None, 22:24], 0) - P0[k, None, 6:8]) if not meta.get('nobrow') else P0[k, 6:8]
        if BL[k] == 1: blinks.append(s + int(round(rng.choice(meta['brel']) * d)))
    return traj, np.array([b for b in blinks if b < n_frames], int)

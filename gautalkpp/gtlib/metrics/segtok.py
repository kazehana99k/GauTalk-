#!/usr/bin/env python3
"""R91 / M2 §段码变体 —— the token unit is the person's OWN motion segment, not a fixed 1 s window.

The 1 s grid forced a cut every 25 frames whether or not anything was happening, and every cut
was a real jump in a real trajectory: event rate 1.59, seam compatibility 0.23 (§码-4).
Here the token unit is E1's velocity-peak OPTION: 8-75 frames, boundaries at velocity VALLEYS,
contiguously tiling the take (r294a.segment_sentence_group: boundaries = valleys between spaced
peaks, then long intervals split / short ones merged until every interval is in [8,75]).
Nothing about that segmentation is re-written here -- it is imported through m2p_common.event_rows.

  code      : one VQ code per segment, computed on the TIME-NORMALISED segment (resampled to a
              fixed number of points), so segments of different length share one alphabet.
  duration  : a separate small head over quantile buckets of the segment length.
  continue  : at a segment end the prior may name the code of the library's NATURAL SUCCESSOR of
              the segment just played; then that successor is played and the seam is exactly
              zero, because the two segments were adjacent in the real recording.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

pass
from gtlib.metrics import m2p_common as M

NPT = 16                      # points a segment is resampled to
DBINS = 5                     # duration buckets


def segments(p, thr=None):
    """E1's contiguous velocity-peak tiling of a whole take -> list of (start, end)."""
    ev = M.event_rows(p['rot'], thr=thr)
    rows = sorted(ev['rows'], key=lambda r: r['start'])
    return [(int(r['start']), int(r['end_exclusive'])) for r in rows], ev


def seg_feat(rot, tr, s, e, s_a, s_t, npt=NPT):
    """time-normalised SHAPE of one segment: [npt,6], relative to its own first frame,
    divided by the person's own two amplitude scalars (the scale leaves to the library)."""
    n = e - s
    x = np.arange(n) / max(n - 1, 1)
    g = np.linspace(0, 1, npt)
    r = rot[s:e] - rot[s]
    t = tr[s:e] - tr[s]
    out = np.empty((npt, 6), np.float32)
    for j in range(3):
        out[:, j] = np.interp(g, x, r[:, j]) / s_a
        out[:, 3 + j] = np.interp(g, x, t[:, j]) / s_t
    return out


def dur_edges(durs, nb=DBINS):
    q = np.percentile(durs, np.linspace(0, 100, nb + 1)[1:-1])
    return np.unique(q)


def dur_bucket(d, edges):
    return int(np.searchsorted(edges, d, side='right'))


class SegVQ(nn.Module):
    """One code per segment.  MLP encoder/decoder over the npt x 6 time-normalised shape,
    shared 256 x 64 codebook with EMA updates and dead-code restart (same recipe as the
    window codec, so the two variants' code-usage numbers are comparable)."""

    def __init__(self, npt=NPT, din=6, codes=256, cdim=64, h=256, decay=0.99, eps=1e-5):
        super().__init__()
        self.npt, self.din, self.codes, self.cdim = npt, din, codes, cdim
        self.decay, self.eps = decay, eps
        d = npt * din
        self.enc = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, h), nn.GELU(),
                                 nn.Linear(h, cdim))
        self.dec = nn.Sequential(nn.Linear(cdim, h), nn.GELU(), nn.Linear(h, h), nn.GELU(),
                                 nn.Linear(h, d))
        self.register_buffer('emb', torch.randn(codes, cdim) * 0.1)
        self.register_buffer('cluster', torch.ones(codes))
        self.register_buffer('avg', self.emb.clone())

    def lookup(self, z):
        d = (z.pow(2).sum(1, keepdim=True) - 2 * z @ self.emb.t() + self.emb.pow(2).sum(1)[None])
        return d.argmin(1)

    def _ema(self, z, idx):
        with torch.no_grad():
            oh = F.one_hot(idx, self.codes).to(z.dtype)
            self.cluster.mul_(self.decay).add_(oh.sum(0), alpha=1 - self.decay)
            self.avg.mul_(self.decay).add_(oh.t() @ z, alpha=1 - self.decay)
            tot = self.cluster.sum()
            c = (self.cluster + self.eps) / (tot + self.codes * self.eps) * tot
            self.emb.copy_(self.avg / c.unsqueeze(1))
            dead = self.cluster < 1e-2
            if dead.any():
                pick = z[torch.randint(0, len(z), (int(dead.sum()),), device=z.device)]
                self.emb[dead] = pick; self.avg[dead] = pick; self.cluster[dead] = 1.0

    def forward(self, x):
        B = x.shape[0]
        z = self.enc(x.reshape(B, -1))
        idx = self.lookup(z)
        q = self.emb[idx]
        if self.training:
            self._ema(z.detach(), idx)
        commit = F.mse_loss(z, q.detach())
        qs = z + (q - z).detach()
        y = self.dec(qs).reshape(B, self.npt, self.din)
        return y, idx, commit

    @torch.no_grad()
    def encode(self, x):
        return self.lookup(self.enc(x.reshape(len(x), -1)))


class SegPrior(nn.Module):
    """Causal classifier over the segment sequence: two heads, next CODE and next DURATION
    BUCKET.  4 layers / d=256 / 8 heads, context = the last `ctx` segments (codes + buckets).
    The prior only ever fires at a segment END; inside a segment nothing is cut."""

    def __init__(self, V=256, nb=DBINS, d=256, nl=4, nh=8, ctx=24):
        super().__init__()
        self.V, self.nb, self.ctx = V, nb, ctx
        self.ce = nn.Embedding(V + 1, d)                  # V = BOS
        self.de = nn.Embedding(nb + 1, d)
        self.pos = nn.Parameter(torch.zeros(1, ctx, d))
        lay = nn.TransformerEncoderLayer(d, nh, 4 * d, 0.1, 'gelu', batch_first=True,
                                         norm_first=True)
        self.tf = nn.TransformerEncoder(lay, nl)
        self.hc = nn.Linear(d, V)
        self.hd = nn.Linear(d, nb)

    def forward(self, c, b):
        n = c.shape[1]
        h = self.ce(c) + self.de(b) + self.pos[:, :n]
        m = torch.triu(torch.ones(n, n, dtype=torch.bool, device=c.device), 1)
        h = self.tf(h, mask=m)
        return self.hc(h), self.hd(h)


# --------------------------------------------------------------------- CHANGE (delta) tokens
def seg_delta(p_rot, p_tr, s, e, s_a, s_t, npt=NPT):
    """The segment as a CHANGE, not as an absolute pose (user adjudication).

      dR_k = R_start^-1 R_{s+k}   (head's OWN axes, a proper SO(3) relative rotation)
      dt_k = t_{s+k} - t_start    (head-size units)
    The absolute starting point is gone; what is left is shape / amplitude / direction / the
    time course.  Then time-normalised to `npt` points and divided by the person's own two
    amplitude scalars, exactly as the absolute version, so the two are comparable.
    """
    from scipy.spatial.transform import Rotation as Rot
    n = e - s
    Q = Rot.from_rotvec(np.deg2rad(p_rot[s:e]))
    d = (Q[0].inv() * Q).as_rotvec()                      # [n,3] rad, relative to the start pose
    d = np.rad2deg(d)
    t = p_tr[s:e] - p_tr[s]
    x = np.arange(n) / max(n - 1, 1)
    g = np.linspace(0, 1, npt)
    out = np.empty((npt, 6), np.float32)
    for j in range(3):
        out[:, j] = np.interp(g, x, d[:, j]) / s_a
        out[:, 3 + j] = np.interp(g, x, t[:, j]) / s_t
    return out


def apply_delta(rot_cur, tr_cur, p_rot, p_tr, s, e):
    """Play a library CHANGE segment starting from the CURRENT pose: Q_new = Q_cur . dR.
    Position is continuous by construction -- dR[0] = I, dt[0] = 0."""
    from scipy.spatial.transform import Rotation as Rot
    Q = Rot.from_rotvec(np.deg2rad(p_rot[s:e]))
    dR = Q[0].inv() * Q
    new = Rot.from_rotvec(np.deg2rad(rot_cur)) * dR
    return np.rad2deg(new.as_rotvec()), tr_cur + (p_tr[s:e] - p_tr[s])


def seg_vel(p_rot, s, e, k=3):
    """incoming / outgoing angular speed of a segment (deg/frame), averaged over k frames."""
    sp, _ = M.speed_deg(p_rot)
    a = float(np.mean(sp[max(s, 1):min(s + k, e)])) if e > s else 0.0
    b = float(np.mean(sp[max(e - k, s + 1):e])) if e - 1 > s else 0.0
    return a, b


def sub_windows(n, lo=4, hi=8):
    """tile a segment of n frames into 4-8 frame sub-segments (the optional fine layer)."""
    out, i = [], 0
    while i < n:
        r = n - i
        L = hi if r >= hi else (r if r >= lo else 0)
        if L == 0:
            if out:
                out[-1] = (out[-1][0], n)
            break
        out.append((i, i + L)); i += L
    return out

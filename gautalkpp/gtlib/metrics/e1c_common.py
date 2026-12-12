#!/usr/bin/env python3
"""R90/E1c shared layer.  Nothing new is defined here except plumbing.

Everything that matters is IMPORTED from E1's frozen code (which itself imports 294A/294C):
  * labels / segmentation / amplitude / 5-D kinematics / 24-D prosody / AP / AUC / block bootstrap
        <- E1_TIMING_TRANSFER/scripts/common.py
  * the OpenFace euler convention, the BFM scene reader, omega(), rest-frame helpers
        <- E1b_NORMALIZATION/scripts/e1b_common.py
  * the GRU form (1 layer, hidden 64, lr 3e-3, Adam, BCEWithLogits + pos_weight,
    WIN 250 / STRIDE 125, 12 epochs, seeds 294/295/296, epoch picked by calib AP)
        <- copied verbatim below so that E1c can
           re-use it with different training pools; NO hyper-parameter is changed.
"""
from __future__ import annotations
from gtlib import paths as _gtpaths
import sys, json, math
from pathlib import Path
import numpy as np

R90 = Path(_gtpaths.src('R90'))
E1 = R90 / 'E1_TIMING_TRANSFER'
E1B = R90 / 'E1b_NORMALIZATION'
OUT = R90 / 'E1c_LOSO_GRU'
pass
pass
sys.dont_write_bytecode = True

from gtlib.metrics import common as C            # noqa: E402   E1's frozen definitions
from gtlib.metrics import e1b_common as E        # noqa: E402   E1b's instrument layer

# ---- E1 hyper-parameters, verbatim -------------------------------
WIN, STRIDE, HID, EPOCHS = 250, 125, 64, 12
SEEDS = (294, 295, 296)
LR = 3e-3
BATCH = 64
# ---- E1 split fractions, verbatim ------------------------------
FIT_F, CAL_F = 3552 / 5556, 4413 / 5556


def bands(T):
    return int(round(T * FIT_F)), int(round(T * CAL_F))


def zs(X, ref):
    return (X - ref.mean(0)) / (ref.std(0) + 1e-9)


def windows(X, y, win=WIN, stride=STRIDE):
    xs, ys = [], []
    for s in range(0, max(len(y) - win + 1, 1), stride):
        xs.append(X[s:s + win]); ys.append(y[s:s + win])
    if len(xs[-1]) < win:
        xs, ys = xs[:-1], ys[:-1]
    return np.stack(xs), np.stack(ys)


# ---------------------------------------------------------------- torch model
def make_gru(d, h=HID):
    import torch.nn as nn

    class G(nn.Module):
        def __init__(self):
            super().__init__()
            self.g = nn.GRU(d, h, batch_first=True)
            self.o = nn.Linear(h, 1)

        def forward(self, x, hx=None):
            o, hn = self.g(x, hx)
            return self.o(o).squeeze(-1), hn
    return G()


def train_gru(Xtr, ytr, sel_fn, seed, dev, epochs=EPOCHS, lr=LR, batch=BATCH, pos_weight=None):
    """Train the E1 GRU on stacked windows.  `sel_fn(net) -> float` is the epoch-selection
    score (always computed on a calib band that is NEVER the evaluation band).  Returns the
    net state at the best epoch plus the best epoch index.

    pos_weight=None reproduces E1 exactly: (1-p)/p, the class-balancing weight
    that is right for a ranking metric.  pos_weight=1.0 gives plain BCE, which is what a
    SAMPLER needs (E1's weight multiplies the event odds by ~1/p and would make a roll-out
    emit ~1/p times too many events)."""
    import torch, torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed)
    Xt = torch.as_tensor(Xtr, dtype=torch.float32, device=dev)
    yt = torch.as_tensor(ytr, dtype=torch.float32, device=dev)
    pos = float(yt.mean())
    pw = torch.tensor((1 - pos) / max(pos, 1e-9) if pos_weight is None else float(pos_weight),
                      device=dev)
    net = make_gru(Xt.shape[-1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    best = None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(perm), batch):
            j = perm[i:i + batch]
            opt.zero_grad()
            out, _ = net(Xt[j])
            lossf(out, yt[j]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            s = sel_fn(net)
        if best is None or s > best[0]:
            best = (float(s), ep, {k: v.detach().clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[2])
    net.eval()
    return net, best[1], best[0]


def score_seq(net, X, dev):
    import torch
    with torch.no_grad():
        out, _ = net(torch.as_tensor(X[None], dtype=torch.float32, device=dev))
    return out[0].cpu().numpy()


# ---------------------------------------------------------------- stats
def wilcoxon(d):
    from scipy.stats import wilcoxon as W
    d = np.asarray(d, float)
    nz = d[d != 0]
    if len(nz) < 3:
        return {'stat': float('nan'), 'p': float('nan'), 'n_nonzero': int(len(nz))}
    r = W(nz, alternative='two-sided', zero_method='wilcox')
    return {'stat': float(r.statistic), 'p': float(r.pvalue), 'n_nonzero': int(len(nz)),
            'n_pos': int((d > 0).sum()), 'n_neg': int((d < 0).sum()), 'n_zero': int((d == 0).sum())}


def sign_test(d):
    from scipy.stats import binomtest
    d = np.asarray(d, float)
    npos, n = int((d > 0).sum()), int((d != 0).sum())
    return {'n_pos': npos, 'n': n, 'p': float(binomtest(npos, n, 0.5).pvalue) if n else float('nan')}


def dist(v):
    v = np.asarray(v, float)
    return {'median': float(np.median(v)), 'q1': float(np.percentile(v, 25)),
            'q3': float(np.percentile(v, 75)), 'mean': float(v.mean()),
            'min': float(v.min()), 'max': float(v.max()), 'n': int(len(v))}


def boot_median_ci(v, B=10000, seed=20260913):
    rng = np.random.default_rng(seed)
    v = np.asarray(v, float)
    m = [np.median(v[rng.integers(0, len(v), len(v))]) for _ in range(B)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

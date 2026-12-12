#!/usr/bin/env python3
"""r73 readout.  samples -> out/R73_SAMPLES.md5 (every raw input, the listing, the scripts);  read -> out/R73_READ.json (ONCE).
Word-window quantities of the head rotation relative to the upper chest at lexicon-class words vs same-stratum control words (words of no class),
speaker-cluster bootstrap B 10,000; primary family (Holm 4): AFF nod, AFF vp, NEG shake, NEG vy."""
from gtlib import paths as _gtpaths                                                        # 根目录来自命令行（--data_root 等）；收进 gtlib 时由 r73_beatpc/scripts/r73_read.py 改写
import os, sys, json, re, time, hashlib
sys.dont_write_bytecode = True
import numpy as np
from gtlib.metrics import r73_lib as L
from gtlib.ob import os_common as O                                                                       # noqa: E402  (project lexicon, read-only import)
C73 = L.C73; D73 = L.D73; NB = 10000; SEED = 73001
FOUR_H = (1, 2, 3, 4, 6, 7, 8, 9, 11, 21); Q = L.Q9; PRIMARY = (('AFF', 'nod'), ('AFF', 'vp'), ('NEG', 'shake'), ('NEG', 'vy'))
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


def fmd5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()








def residuals(x, ev, ctrl, strata):
    """p3sem.residuals statements"""
    ev = np.asarray(ev, bool); ctrl = np.asarray(ctrl, bool) & ~ev; ug, inv = np.unique(np.asarray(strata), return_inverse=True)
    sc = np.bincount(inv, weights=np.where(ctrl, x, 0.0), minlength=len(ug)); nc = np.bincount(inv, weights=ctrl.astype(float), minlength=len(ug))
    use = np.flatnonzero(ev & (nc[inv] > 0)); return x[use] - sc[inv[use]] / nc[inv[use]], use


def effect(x, ev, ctrl, strata, spk, W1):
    res, idx = residuals(x, ev, ctrl, strata); nS = W1.shape[1]; S = np.bincount(spk[idx], weights=res, minlength=nS); n = np.bincount(spk[idx], minlength=nS).astype(float)
    den = W1 @ n; bs = (W1 @ S) / np.maximum(den, 1e-12); bs[den == 0] = np.nan; b = bs[1:]; b = b[np.isfinite(b)]
    p = float(min(1.0, 2 * min((1 + (b <= 0).sum()) / (len(b) + 1), (1 + (b >= 0).sum()) / (len(b) + 1)))) if len(b) else float('nan'); sd = float(res.std()) if len(res) else float('nan')
    return dict(est=float(bs[0]) if len(idx) else None, ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) else [None, None], p=p, n_used=int(len(idx)),
                n_speakers=int((n > 0).sum()), sd_res=sd, d=float(bs[0] / sd) if len(idx) and sd > 0 else None, event_mean=float(x[idx].mean()) if len(idx) else None)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj





#!/usr/bin/env python3
"""r45: head TRANSLATION at lexicon-class words, 22 HDTF persons (test pieces).  POST HOC description, CPU, read-only on existing
streams.  Arms REAL (tracked, pose cols 3:6), REALSEG (real through the model's representation: segment start + linear displacement), FTSF, FTSFNULL
(r40 streams; translation rebuilt from the saved tokens with the p2b_common.tr_from statements, no new generation).
  samples -> out/X5_SAMPLES.md5      read -> out/X5_TRANS.json"""
from gtlib import paths as _gtpaths                                                        # 根目录来自命令行（--data_root 等）；收进 gtlib 时由 r45_semcmp/scripts/r45_trans.py 改写
import sys, os, json, pickle, time
import numpy as np
sys.dont_write_bytecode = True
from gtlib.gen import r45_dims as D                                                                        # noqa: E402  (read-only import)
S40 = D.S40; S37 = D.S37; PS = D.PS; pat = D.pat; C = D.C; D40 = D.D40; fmd5 = D.fmd5; log = D.log
FPS = 25; ARMS = ('FTSF', 'FTSFNULL'); QT = ('tvx', 'tvy', 'tvz', 'tvxy', 'tvt', 'trx', 'try', 'trz')
CLASSES = ('NEG', 'SELF', 'WE', 'ADDR', 'NUM', 'CONTR', 'QUEST', 'DEIX', 'TEMP', 'INCL', 'COMP', 'EMO')


def tr_from(tt, du, P0, Fi, n):
    """copy of p2b_common.tr_from: head translation = P0[k, 3:6] + tau * Fi[k, 3:6] per segment, last value held"""
    tr = np.full((n, 3), np.nan); t00_ = tt[0]
    for k in range(len(tt)):
        s = int(tt[k] - t00_); d = int(du[k])
        if s >= n: break
        tau = np.linspace(0, 1, d + 1)[:-1]; e = min(s + d, n)
        tr[s:e] = np.asarray(P0[k, 3:6], float) + tau[:e - s, None] * np.asarray(Fi[k, None, 3:6], float)
    bad = np.isnan(tr).any(1)
    if bad.any() and (~bad).any(): last = np.flatnonzero(~bad)[-1]; tr[last + 1:] = tr[last]
    assert np.isfinite(tr).all(); return tr


def tstats(tr_list, rows_list):
    """per word row on the low-passed translation, window [w0, w1) (r45_dims.ext_stats statements): RMS speed x / y / z / xy / all (per s), range x / y / z"""
    NR = sum(len(r) for r in rows_list); X = np.zeros((NR, len(QT))); i = 0
    for tr, rows in zip(tr_list, rows_list):
        lp = pat.lowpass(np.asarray(tr, float)); v = np.diff(lp, axis=0, prepend=lp[:1]); c2 = np.cumsum(v ** 2, 0)
        for r in rows:
            w0 = max(int(r['w0']), 1); w1 = min(int(r['w1']), len(lp)); n = max(w1 - w0, 1); e = c2[w1 - 1] - c2[w0 - 1]; seg = lp[w0:w1]
            rg = (seg.max(0) - seg.min(0)) if w1 > w0 else np.zeros(3)
            X[i] = (np.sqrt(e[0] / n) * FPS, np.sqrt(e[1] / n) * FPS, np.sqrt(e[2] / n) * FPS, np.sqrt((e[0] + e[1]) / n) * FPS, np.sqrt(e.sum() / n) * FPS,
                    rg[0], rg[1], rg[2])
            i += 1
    return X






def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj





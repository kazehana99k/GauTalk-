#!/usr/bin/env python3
"""r45: head translation under the system rule T1, 22 HDTF persons.  POST HOC description.
Arms REAL (tracked), REALT1 (real segment-linear + M1 of the REAL rotation), FTSF, FTSFNULL (r45_trans token translation + M1 of the generated
rotation).  vreg / preg / t1 statements copied from sg/p3d/fix/p3dlib/p3d_fix.py and sg/p3d/diag/stiff.py; beta = ref_fit.npz (fit on the system's
own speaker, used unchanged).   samples -> out/X6_SAMPLES.md5      read -> out/X6_TRANST1.json"""
from gtlib import paths as _gtpaths                                                        # 根目录来自命令行（--data_root 等）；收进 gtlib 时由 r45_semcmp/scripts/r45_trans2.py 改写
import sys, os, json, pickle, time
import numpy as np
from scipy.signal import butter, sosfiltfilt
sys.dont_write_bytecode = True
from gtlib.gen import r45_trans as T5                                                                      # noqa: E402
D = T5.D; S40 = D.S40; S37 = D.S37; PS = D.PS; C = D.C; D40 = D.D40; fmd5 = D.fmd5; log = D.log
ARMS = T5.ARMS; QT = T5.QT; CLASSES = T5.CLASSES; FPS = 25
REF_FIT = D.J / 'sg/p3d/diag/out/ref_fit.npz'
SOS_LP = butter(4, 3.125, fs=FPS, output='sos'); LAGS = tuple(range(-4, 5))


def lowpass(x):
    x = np.asarray(x, np.float64)
    if len(x) < 30: return x.copy()
    return sosfiltfilt(SOS_LP, x, axis=0)


def d25(x):
    x = np.asarray(x, np.float64)
    if len(x) < 2: return np.zeros_like(x)
    return np.gradient(x, axis=0) * FPS


def vreg(rot, beta):
    v = d25(lowpass(np.asarray(rot, np.float64))); n = len(v); L = max(LAGS)
    if n == 0: return np.zeros((0, 3))
    vp = np.pad(v, ((L, L), (0, 0)), mode='edge')
    X = np.concatenate([np.ones((n, 1))] + [vp[L + l:L + l + n] for l in LAGS], 1)
    return X @ np.asarray(beta, np.float64)


def preg(rot, beta):
    vr = vreg(rot, beta); P = np.zeros_like(vr)
    if len(vr) > 1: P[1:] = np.cumsum(0.5 * (vr[1:] + vr[:-1]), 0) / FPS
    return P


def t1_zero(tr_sq, rot, T, Dd, beta):
    """p3d_fix.t1_translation with zero_res=True"""
    tr = np.array(tr_sq, np.float64, copy=True); n = len(tr); P = preg(rot, beta); t00 = int(T[0]); mx = 0.0
    for k in range(len(T)):
        s = int(T[k] - t00); d = int(Dd[k])
        if s >= n: break
        e = min(s + d, n); Dk = min(s + d, n - 1) - s; j = np.arange(e - s)
        if Dk > 0: q = P[s:e] - P[s] - (j / Dk)[:, None] * (P[s + Dk] - P[s])
        else: q = np.zeros((e - s, 3))
        mx = max(mx, float(np.abs(q[0]).max())); tr[s:e] = tr[s:e] + q
    assert mx == 0.0; return tr









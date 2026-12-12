#!/usr/bin/env python3
"""r33 helpers.  No Macron raw frame is read in r33."""
from gtlib import paths as _gtpaths
import os, sys, re, json, time, hashlib
from pathlib import Path
import numpy as np
J = Path(_gtpaths.src('J')); LANE = J / 'r33_morestd'; OUT = LANE / 'out'
RT33 = Path(_gtpaths.src('RT/r33_morestd')); RT32 = Path(_gtpaths.src('RT/r32_videometrics'))
S13 = Path(_gtpaths.src('RT/r13_density/streams')); S20 = Path(_gtpaths.src('RT/r20_repro/streams')); RT31 = Path(_gtpaths.src('RT/r31_stdmetrics'))
PLAN_MD5 = '2a87617d70bc50532de532b559b0c06e'
SEED = 20261026
BASE = ['SADT', 'DPT', 'DSHEG', 'DAWN', 'ANIP', 'KDT', 'UNILS', 'DITTO', 'A2H', 'LSP']
ARMS = [('G4', S13 / 'G4.npz'), ('R3PAS', S13 / 'R3PAS.npz')] + [(b, S20 / f'{b}.npz') for b in BASE]
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()






def plan_check():
    p = LANE / 'PLAN_zh.md'; pass


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def dump(o, p):
    json.dump(o, open(p, 'w'), indent=1, ensure_ascii=False, default=lambda x: x.tolist() if hasattr(x, 'tolist') else (float(x) if np.isscalar(x) else str(x)))


def ci(v):
    v = np.asarray(v, np.float64)
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] if np.isfinite(v).any() else None


def fit_split(unit):
    return int(unit.split('_')[1]) % 10

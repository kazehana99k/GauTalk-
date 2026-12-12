#!/usr/bin/env python3
"""r10/train common module.
Import ORDER: this module sets the library environment BEFORE the p4 library is imported:
  RT_MODE=main (default): library sg/p4/build/p4lib (P4-TRAIN library, read-only), P3_OUT = r10/train/work, fit splits 0-6.
  RT_MODE=fold RT_FOLD=<f>: library sg/p4/cv/cvp4lib with the P4-CV fold environment (CV confirmation of a selected cell only).
Large artefacts (token libraries, checkpoints, generations) live under <runtime_root>/r10 (RT); json / gates / logs under J/r10/train (TR).
Nothing outside r10/train, RT and share_now/r10 is written."""
from gtlib import paths as _gtpaths   # root directories and data-file names (gtlib.paths)
import os, sys, json, time, hashlib, subprocess
from pathlib import Path
import numpy as np
J = Path(_gtpaths.src('J')); TR = J / 'r10/train'; SG = J / 'sg'; RT = Path(_gtpaths.src('RT/r10'))
MODE = os.environ.get('RT_MODE', 'main'); FOLD = os.environ.get('RT_FOLD'); assert MODE in ('main', 'fold')
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
amd5 = lambda a : hashlib . md5 ( np . ascontiguousarray ( a ) . tobytes ( ) ) . hexdigest ( )
CRIT_FILE = J / 'r10/RANGE_TRAIN_CRITERION.md'; CRIT_MD5 = 'd0ca5e7872e80571ef0b60af06ae6392'
PLAN_FILE = J / 'r10/RANGE_TRAIN_PLAN.md'; PLAN_MD5 = 'a9ec9838e94f926c3683b3f30e982736'
pass
# ------------------------------------------------------------------ frozen inputs (criterion 0.2; gate G-IN at start and end)
P4LIB = SG / 'p4/build/p4lib'; CVP4LIB = SG / 'p4/cv/cvp4lib'; OL_DIR = SG / 'p4/train/runs'; P4T = SG / 'p4/train'; KL = J / 'r2/kinl'
CAL4 = P4T / 'calib' / _gtpaths.fname('cal4'); CAL4_MD5 = 'aabd28ad6321cb1f0ff8adca77cd1d46'
T2C_FIT = SG / 'p4d/fix/d4fit/T2C_fit_s0-6.json'; T2C_FIT_MD5 = 'c0514ad475765bf561aba19e762a3dfe'
OL_MD5 = {0: 'ad1942639ad2f06779f329cef01c646c', 1: '576aeb40d8d65e0daa83ee17ccc0be77', 2: '2a040cc9b2cb4434862a23fb739620b8'}
CL_FROZEN_STATE = {0: 'f43afedf30fe4f128bf872122bd0542f', 1: '6efbe985fd62acc05ce45a26b1c82405', 2: 'b76da6c3eb2e4cb768684e0bc18a7673'}   # == kl_common
G4_GEN = P4T / 'gen/s7'; G4_STEM = 'P4E3_k3_{c}_cfg1.5_g3'
PY = os.environ.get('GT_PYTHON') or sys.executable                                    # python for child processes (GT_PYTHON, default: this interpreter)
CFG, GSEM, KB = 1.5, 3.0, 3
GEN_SEEDS = (0, 1, 2, 3, 4); TRAIN_SEEDS = (0, 1, 2); ND = 4
NFR = 384; TRIM = 16; NLL_STRIDE = 10
BETA_GRID = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125); NLL_MEAN_LIMIT = 0.02; NLL_SEED_LIMIT = 0.03; NLL_PRUNE = 0.06
P20 = 5.371775932700897                                                                  # thresholds_fit still_speed == er_ref_fit P20 (criterion 4.1)
SIL_MIN = 10                                                                              # silence run length (measure A1-4)
NULL_SEED = 20261012; NULL_R = 50; BHALF_SEED = 20261013
for d in ('scripts', 'logs', 'gates', 'out', 'ref', 'status'): _gtpaths.mkdir(TR / d)
for d in ('runs', 'lib', 'gen', 'work'): _gtpaths.mkdir(RT / d)

if MODE == 'main':
    os.environ['P3_OUT'] = str(RT / 'work')
    for _k in ('P3CV_FOLD_DIR', 'P3_RUNS', 'P3_FIT', 'P3_SEL', 'P4_ATTR_DIR', 'P3_CLASSES', 'P3_K', 'P3_EMT_FILE'): os.environ.pop(_k, None)
    LIB = P4LIB
else:
    assert FOLD in ('f0', 'f1', 'f2', 'f3'), FOLD
    FJ = json.load(open(SG / 'p3/cv/folds' / FOLD / 'fold.json')); assert FJ['name'] == FOLD
    os.environ.update(P3_OUT=str(RT / 'cv' / FOLD / 'work'), P3CV_FOLD_DIR=str(SG / 'p3/cv/folds' / FOLD), P3_K='4', P3_FIT=','.join(str(x) for x in FJ['fit']), P3_SEL=str(FJ['es']))
    os.environ.pop('P3_RUNS', None)
    LIB = CVP4LIB
pass
if os.environ.get('RT_CPU') == '1':                                                       # CPU jobs: the frozen model module hard-codes DEV = 'cuda'
    os.environ['CUDA_VISIBLE_DEVICES'] = '99'; pass
    from gtlib.s3 import s3r4_model as _M; _M.DEV = 'cpu'


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def dump(o, p):
    json.dump(o, open(p, 'w'), indent=1, ensure_ascii=False, default=lambda x: x.tolist() if hasattr(x, 'tolist') else (float(x) if np.isscalar(x) else str(x)))








def summ(x):
    x = np.asarray(x, np.float64); return dict(est=float(x[0]), ci=[float(np.percentile(x[1:], 2.5)), float(np.percentile(x[1:], 97.5))])


def beta_tag(b):
    return {1.0: '1', 0.5: '05', 0.25: '025', 0.125: '0125', 0.0625: '00625', 0.03125: '003125'}[float(b)]


def arm_tag(arm, beta):
    return f'RT{arm}b{beta_tag(beta)}'

#!/usr/bin/env python3
"""r10 round 3 common module.  No model library is imported here.
== round-2 statements (copied) with the round-3 constants:
  paths        J, R3 (= J/r10/round3), RT3 (= <runtime_root>/r10/round3); round-1 TR / RT and round-2 R2 / RT2 read only
  gates        G-CODEVER helpers (md5 of every r3_*.py / *.sh)
  G-RAWSTOP    incident(gate, text): gates/INCIDENT_<gate>_<n>.txt with the next unused n (never overwritten)
  env          setup(mode, fold): library + P3 environment BEFORE any p3 / p4 module is imported.
                 main  -> sg/p4/build/p4lib (P4-TRAIN library, read only), P3_OUT = RT3/work, fit splits 0-6
                 fold  -> sg/p4/cv/cvp4lib with the P4-CV fold environment, P3_OUT = RT3/cv/<f>/work
Writes only under R3 / RT3 / share_now/r10c."""
from gtlib import paths as _gtpaths   # roots from the command line (--data_root / --runtime_root / --work_root)
import os, sys, json, time, hashlib, subprocess
from pathlib import Path
import numpy as np
J = Path(_gtpaths.src('J')); R3 = J / 'r10/round3'; RT3 = Path(_gtpaths.src('RT/r10/round3'))
R2 = J / 'r10/round2'; RT2 = Path(_gtpaths.src('RT/r10/round2')); TR = J / 'r10/train'; RT = Path(_gtpaths.src('RT/r10')); SG = J / 'sg'
SHARE = Path(_gtpaths.src('HDD/share_now/r10c'))
SCR = R3 / 'scripts'; CODE = R3 / 'code'; GATES = R3 / 'gates'; OUT = R3 / 'out'; LOGS = R3 / 'logs'; STAT = R3 / 'status'
CRIT_MD5 = 'fc9f1f6de1890ade734a25ded370b8f0'                                                  # criterion C (recorded in outputs)
PY = os.environ.get('GT_PYTHON') or sys.executable                                    # python for child processes (GT_PYTHON, default: this interpreter)
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
amd5 = lambda a : hashlib . md5 ( np . ascontiguousarray ( a ) . tobytes ( ) ) . hexdigest ( )
for _d in (CODE, GATES, OUT, LOGS, STAT, R3 / 'cv', R3 / 'render'): _gtpaths.mkdir(_d)
for _d in ('runs', 'ref', 'gen', 'work', 'cv'): _gtpaths.mkdir(RT3 / _d)
FOLDS = ('f0', 'f1', 'f2', 'f3'); FOLD_IDX = {f: i for i, f in enumerate(FOLDS)}
P4LIB = SG / 'p4/build/p4lib'; CVP4LIB = SG / 'p4/cv/cvp4lib'; OL_DIR = SG / 'p4/train/runs'; P4T = SG / 'p4/train'; P4CV = SG / 'p4/cv'; P4DCV = SG / 'p4d/cv'
CAL4 = P4T / 'calib' / _gtpaths.fname('cal4'); CAL4_MD5 = 'aabd28ad6321cb1f0ff8adca77cd1d46'
CAL4_FOLD = {'f0': 'd70cb81b4c32fe5d1ccc07f7577c938c', 'f1': 'ec097dca893b7505c0c91b8de9b06430', 'f2': '34582eac41907ac6c74921f0d6d150c5', 'f3': '80bbf3f6e7ff1ccb5114902009806f54'}
E3CL_FILE_MD5 = {0: '2d60f7e1ced9854e1b2fa7d363791dc5'}                                     # file md5 (G_IN_C group I); full list read from the criterion json
LD0_MD5 = {0: '2204430d35c2fbe51eec190f82883a8a', 1: '3f5387f6ab1961d93551e2e13ffaa0fc', 2: '3b6f15bbb06aa73c7e6fb7bb421b7978'}
CFG, GSEM, KB = 1.5, 3.0, 3
GEN_SEEDS = (0, 1, 2, 3, 4); TRAIN_SEEDS = (0, 1, 2); ND = 4
NFR = 384; TRIM = 16
P20 = 5.371775932700897; SIL_MIN = 10
NULL_SEED = 20261012; NULL_R = 50; BHALF_SEED = 20261013
RR_REF_MAIN = TR / 'ref/RR_REF_main.npz'; RR_REF_MAIN_MD5 = '8e2d01bf5c749dabcdab6ae0e9d571a8'
RR_NULL_D = TR / 'ref/RR_NULL_D.npz'; RR_NULL_D_MD5 = '92d643ff71bd98fb20f3f6291827edf6'
RR_REF_V_MAIN = RT2 / 'ref/RR_REF_V_main.npz'; RR_REF_V_MAIN_MD5 = '286b1cfe3d19b6cbf9ae72072bcc052e'
RR_NULL_V_D = RT2 / 'ref/RR_NULL_V_D.npz'; RR_NULL_V_D_MD5 = 'cff602b23f9405d05ae2a8d3a4065938'
THR_FIT = J / 'r10/measure/out/thresholds_fit.json'; THR_FIT_MD5 = 'ea9376b5f56fb7684cbbacab9a02ba92'
ARMS = {'P': dict(name='LD-P', cells=('R3PS', 'R3PT'), terms=('P', 'B')), 'PA': dict(name='LD-PA', cells=('R3PAS', 'R3PAT'), terms=('P', 'B', 'AX', 'K')),
        'R0': dict(name='G-LD-REPRO (L_R only)', cells=(), terms=())}
CELL_ARM = {'R3PS': 'P', 'R3PT': 'P', 'R3PAS': 'PA', 'R3PAT': 'PA'}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def dump(o, p):
    json.dump(o, open(p, 'w'), indent=1, ensure_ascii=False, default=lambda x: x.tolist() if hasattr(x, 'tolist') else (float(x) if np.isscalar(x) else str(x)))


def summ(x):
    x = np.asarray(x, np.float64); b = x[1:]; b = b[np.isfinite(b)]
    return dict(est=float(x[0]), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) else [None, None])






def check_codever(md5s):
    miss = []
    for name, m in md5s.items():
        st, ext = os.path.splitext(name)
        if not (CODE / f'{st}@{m[:8]}{ext}').exists(): miss.append(name)
    return miss


def setup(mode='main', fold=None):
    """library + P3 environment (call BEFORE importing any p3 / p4 module)"""
    assert mode in ('main', 'fold')
    for _k in ('P3CV_FOLD_DIR', 'P3_RUNS', 'P3_FIT', 'P3_SEL', 'P4_ATTR_DIR', 'P3_CLASSES', 'P3_K', 'P3_EMT_FILE'): os.environ.pop(_k, None)
    if mode == 'main':
        wd = RT3 / 'work'; wd.mkdir(parents=True, exist_ok=True); os.environ['P3_OUT'] = str(wd); lib = P4LIB; FJ = None
    else:
        assert fold in FOLDS, fold
        FJ = json.load(open(SG / 'p3/cv/folds' / fold / 'fold.json')); assert FJ['name'] == fold and not ({8, 9} & set(FJ['fit']))
        wd = RT3 / 'cv' / fold / 'work'; wd.mkdir(parents=True, exist_ok=True)
        os.environ.update(P3_OUT=str(wd), P3CV_FOLD_DIR=str(SG / 'p3/cv/folds' / fold), P3_K='4', P3_FIT=','.join(str(x) for x in FJ['fit']), P3_SEL=str(FJ['es']),
                          P3_RUNS=str(P4CV / 'out' / fold / 'runs'))
        lib = CVP4LIB
    for p in (str(P4LIB), str(CVP4LIB)):
        while p in sys.path: pass
    pass
    for p in (str(TR / 'scripts'), str(R2 / 'scripts')):                                   # round-1 rt_ld / rt_loss, round-2 r2_aty (imported, never edited)
        if p not in sys.path: pass
    if str(SCR) not in sys.path: pass
    return dict(mode=mode, fold=fold, lib=str(lib), FJ=FJ, P3_OUT=os.environ['P3_OUT'])


def fold_dir(fold):
    d = RT3 / 'cv' / fold; d.mkdir(parents=True, exist_ok=True); return d


def write_gate(g, name):
    p = GATES / f'{name}.json'; dump(g, p); return p


def incident(gate, text):
    """G-RAWSTOP: write gates/INCIDENT_<gate>_<n>.txt (next unused n, never overwritten)"""
    n = 1
    while (GATES / f'INCIDENT_{gate}_{n}.txt').exists(): n += 1
    p = GATES / f'INCIDENT_{gate}_{n}.txt'
    with open(p, 'x') as fh: fh.write(time.strftime('%Y-%m-%dT%H:%M:%S') + '\n' + text + '\n')
    os.chmod(p, 0o444)
    return p

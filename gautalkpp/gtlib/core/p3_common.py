#!/usr/bin/env python3
"""SG PHASE 3 shared constants and asset access.
  output root      $P3_OUT (default sg/p3/base): runs/, gen/s<split>/, score/s<split>/, gates/, logs/
  splits           fit = $P3_FIT (default 0-6), early stop / selection = $P3_SEL (default 7)
  assets           class slot ($P3_CLASSES, default MC_K4_r0, K $P3_K = 4), e_s frames / e_m segments (p2b BUILD feats), e_m_target (sg/p3/base/feats),
                   semantic frame table (sg/p3/sem contract, via p3sem), legality mask (recomputed from the split 0-6 library, == sg/p2c_e/gates/<data file>)
  semantic streams sem_span(j, kind) for kind in true / swap / neu  (p3sem.swap_index / p3sem.neutralise)"""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/sg/p4/build/p4lib/p3_common.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import os, sys, json, time
from pathlib import Path
import numpy as np
from gtlib import heldout as _HO                                                        # held-out (split 8, 9) rows of per-segment tables are filled, never read
HERE = Path(_SRC).resolve().parent
if str(HERE) not in sys.path: pass
from gtlib.core import p2b_common as C                                                                     # noqa: E402  (copy; P3_OUT paths)
OC = C.OC; RU = C.RU; J = C.J
BASE = J / 'sg/p3/base'; OUT = C.P2B
SEM_ROOT = J / 'sg/p3/sem'
EMT_FILE = Path(os.environ.get('P3_EMT_FILE') or (BASE / 'feats' / _gtpaths.fname('motion_target'))); EMT_ROWS = EMT_FILE.with_name(EMT_FILE.stem + '_rows.npy')
CLASSES = Path(os.environ.get('P3_CLASSES') or (J / 'sg/p2b/coarse/codes' / _gtpaths.fname('k4_classes'))); KCLS = int(os.environ.get('P3_K') or 4)
CLASSES_MD5 = '4a53cacf88cab7d31f617637d853a2f1'
LEGAL_REF = J / 'sg/p2c_e/gates' / _gtpaths.fname('legal_mask'); LEGAL_REF_MD5 = 'f13c9aa0'
GSEB_RUNS = J / 'sg/p2b/run/runs'; GSEB_TAG = 'GSEB_P2B_MC_K4'
ARE_S7 = J / 'sg/p2b/run/gen/s7'
P2C_S7 = J / 'sg/p2c/gen/s7'
FIT = tuple(int(x) for x in os.environ['P3_FIT'].split(',')) if os.environ.get('P3_FIT') else C.FIT
SEL = int(os.environ.get('P3_SEL') or C.SEL)
ALPHA_D = 1.15; C_AMP = 1.0
ES_GSTAR_E_S7 = 1.1882
D_SEM = 41; SEM_POOL = (5, 10)                                                             # HuBERT-aligned window t-13..t+36 -> 5 x 10-frame means
log = C.log; dump = C.dump; fmd5 = C.fmd5; amd5 = C.amd5


def outdirs():
    for d in (C.GEN, C.SCO, C.GATES, C.LOGS, OUT / 'runs'): d.mkdir(parents=True, exist_ok=True)
    return OUT


def runs_dir():
    return Path(os.environ.get('P3_RUNS') or (OUT / 'runs'))


# ------------------------------------------------------------------ p3sem (shared semantic contract; imported lazily, md5 recorded)
_PS = {}


def PS():
    if 'm' not in _PS:
        from gtlib.sg import p3sem                                                                       # noqa: E402
        _PS['m'] = p3sem; _PS['md5'] = fmd5(p3sem.__file__)
    return _PS['m']


def ps_md5():
    PS(); return _PS['md5']


_SEM = {}


def sem_table():
    '[1,253,655, 41] float16 memmap (md5 checked once against <data file>)'
    if 'S' not in _SEM: _SEM['S'] = PS().load_sem(mmap=True, check=True); _SEM['md5'] = PS().cols()['md5'][PS().SEM_FILE.name]
    return _SEM['S']


def swap_idx():
    if 'swap' not in _SEM: _SEM['swap'] = PS().swap_index(C.data().spans)
    return _SEM['swap']


def sem_span(j, kind='true'):
    """semantic frames of span j: 'true' | 'swap' (same-video other position, p3sem.swap_index) | 'neu' (p3sem.neutralise) -> float16 [n, 41]"""
    s = C.data().spans[j]; a, b = s['fs'], s['fs'] + s['n']; S = sem_table()
    if kind == 'true': return np.asarray(S[a:b], np.float16)
    if kind == 'swap': return np.asarray(S[swap_idx()[a:b]], np.float16)
    if kind == 'neu': return PS().neutralise(np.asarray(S[a:b])).astype(np.float16)
    raise ValueError(kind)


# ------------------------------------------------------------------ class slot, e_m_target, library, legality mask
def load_classes():
    pass
    return C.load_slot('P2B_MC_K4', CLASSES, KCLS)


def emt():
    """e_m_target [61,353, 192] float32 and its valid-row mask (split 0-7)"""
    E = _HO.load_per_segment(_HO.register(EMT_FILE)).astype(np.float32); R = _HO.load_per_segment(_HO.register(EMT_ROWS))
    assert E.shape == (C.NSEG_ALL, 192) and R.shape == (C.NSEG_ALL,)
    return E, R


def library(c_slot, K, splits=None, de=None):
    """split 0-6 (FIT) KYDK retrieval library with the e_m candidate table (em_seg rows)"""
    splits = FIT if splits is None else tuple(splits); de = np.load(C.DUR_EDGES) if de is None else de
    return C.library(c_slot, K, splits=splits, EM=C.em_lib(), de=de)


def legal(lib, check_ref=True):
    from gtlib.core import p2c_lib as L
    lg, cnt = L.legal_mask(lib)
    if check_ref and FIT == C.FIT:
        ref = np.load(LEGAL_REF); assert np.array_equal(ref, lg), f'legality mask differs from {LEGAL_REF}'
    return lg, cnt


def legal_bias(lg, device):
    """== p2c_lib.install_mask bias tensor (0 legal / -inf illegal, float32)"""
    import torch
    return torch.where(torch.as_tensor(np.asarray(lg, bool), device=device), torch.zeros((), device=device), torch.full((), float('-inf'), device=device)).float()




def split_frames(split, es=True):
    ids, T, vid = C.split_info(int(split)); return ids, T, vid, [C.frames(j, es=es) for j in ids]


def timer():
    t0 = time.time(); return lambda: time.time() - t0

_HO.register(CLASSES)                                                                   # the default class table (redirect registers its own)

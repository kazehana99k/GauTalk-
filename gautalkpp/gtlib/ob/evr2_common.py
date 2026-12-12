#!/usr/bin/env python3
"""OB_BASE_R2 shared code.  Import this module FIRST in every evr2_* script:
  - imports gtlib/ob/hgr_common.py;
  - constants of criterion section 4, copied incr (F7),
    read access to the unit cache build/cache (memory-mapped).
R1 / R93 / OB_HGR scripts are imported read-only and never edited; design_event_unit/scripts/evu_*.py are never imported (F7)."""
from gtlib import paths as _gtpaths
import os, sys, json, hashlib, time
from pathlib import Path
import numpy as np

J = Path ( _gtpaths.src('J') )
OB2 = J / 'ob_base_r2'; R1 = J / 'ob_base_r1'; HG = J / 'ob_hgr'
SC = OB2 / 'scripts'; BUILD = OB2 / 'build'; CA = BUILD / 'cache'; RUNS = OB2 / 'runs'; LOGS = OB2 / 'logs'
pass
from gtlib.ob import hgr_common as HC                                                                    # noqa: E402  (shared OB_HGR code)
from gtlib.ob import hgr_rules as RL                                                                     # noqa: E402  pure functions
pass
from gtlib.ob import obr_common as OC; from gtlib.ob import pat                                                               # noqa: E402

CRIT_FILE = J / 'OB_BASE_R2_CRITERION.txt'
CRIT_MD5 = '4d4bdc3c70283ecf7fc1e280a93226bd'
FPS = 25
md5 = lambda a: hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()






def incr(p):
    """copied (F7), body convention verified in F0: [0; log(R_{t-1}^-1 R_t)] in degrees"""
    from scipy.spatial.transform import Rotation as Rot
    R = Rot.from_rotvec(np.deg2rad(np.asarray(p, float)))
    return np.r_[np.zeros((1, 3)), np.degrees((R[:-1].inv() * R[1:]).as_rotvec())]




# ------------------------------------------------------------------ criterion section 4 constants
TYPES = ['hold', 'nod', 'shake', 'tilt', 'turn', 'up', 'down']; NTYPE = 7
PRIM = {1: 0, 2: 1, 3: 2, 4: 1, 5: 0, 6: 0}                               # primary axis per gesture type (0 pitch +down, 1 yaw, 2 roll)
GMAX, DMAX, DMIN = 50, 100, 2; ND = DMAX - DMIN + 1                       # hold split length, gesture split length, min unit length
HS = np.array([1.0, 1.25, 1.5])                                           # 6 Hz turning-point hysteresis for ns / F1st (0.5 x labeller A_min)
HYST_SPLIT = 2.5                                                          # up/down and turn monotone split hysteresis (pat low-pass)
BK_EDGES = [[7, 11, 16, 23], [13, 20, 28, 42], [11, 16, 21, 30], [8, 10, 13, 17], [7, 9, 12, 18], [9, 11, 13, 17], [8, 11, 13, 19]]
NBK = 5; NNS = 5
NS_ALLOWED_LIST = {0: [1, 2, 3, 4, 5], 1: [2, 3, 4, 5], 2: [1, 2, 3, 4, 5], 3: [1, 2, 3], 4: [1, 2, 3, 4, 5], 5: [1, 2, 3, 4], 6: [1, 2, 3, 4, 5]}
NS_ALLOWED = np.zeros((NTYPE, NNS), bool)
for _c, _l in NS_ALLOWED_LIST.items(): NS_ALLOWED[_c, np.asarray(_l) - 1] = True
NS_MAX = np.array([max(NS_ALLOWED_LIST[c]) for c in range(NTYPE)])
FINE_COLS = ['dth_p', 'dth_y', 'dth_r', 'dtr_0', 'dtr_1', 'dtr_2', 'apex_rel', 'logX', 'YD', 'logpeak', 'F1st', 'logdur', 'brow_1', 'brow_2']
NFE = len(FINE_COLS); MDN_IDX = list(range(11)); I_APEX, I_LOGDUR, I_BROW = 6, 11, [12, 13]
INT_COLS = ['span', 's', 'e', 'dur', 'type', 'ns', 'bk', 'bl', 'ax', 'plen', 'split', 'ns_raw', 'nbl']
AUX_COLS = ['brel', 'O', 'vin_p', 'vin_y', 'vin_r', 'X_deg']
KEY_COLS = ['dth_p', 'dth_y', 'dth_r', 'logdur', 'apex_rel', 'logX', 'YD', 'logpeak', 'F1st']
KEY_FINE_IDX = [0, 1, 2, I_LOGDUR, 6, 7, 8, 9, 10]                        # columns of u_fine forming the retrieval key (logdur = log(dur))
FINE_ATTRS_IN_KEY = ['apex_rel', 'logX', 'YD', 'logpeak', 'F1st']        # criterion 4.3: these reach the output only through the key
PMAX = DMAX + 1
IC = {c: i for i, c in enumerate(INT_COLS)}; FC = {c: i for i, c in enumerate(FINE_COLS)}; AC = {c: i for i, c in enumerate(AUX_COLS)}


def bk_of(c, dur):
    return int(np.searchsorted(BK_EDGES[int(c)], int(dur), side='right'))


def dur_range(c, b):
    """[lo, hi) integer durations of bucket b of type c"""
    e = BK_EDGES[int(c)]; lo = DMIN if b == 0 else e[b - 1]; hi = DMAX + 1 if b == NBK - 1 else e[b]
    return lo, hi


DUR_MASK = np.zeros((NTYPE, NBK, ND), bool)                               # [type, bk, dur - DMIN]
for _c in range(NTYPE):
    for _b in range(NBK):
        _lo, _hi = dur_range(_c, _b); DUR_MASK[_c, _b, _lo - DMIN:_hi - DMIN] = True


def cell_of(c, ns):
    """retrieval cell (type, ns group): nod {2, 3+}; shake {1, 2, 3+}; tilt {1, 2+}; others one cell (group 1)"""
    c = int(c); ns = int(ns)
    if c in (1, 2): return (c, min(ns, 3))
    if c == 3: return (c, min(ns, 2))
    return (c, 1)


def consistent(c, dth):
    """type consistency (criterion section 6 / ADDENDUM F2): up dpitch < 0, down dpitch > 0, turn |dyaw| >= |dpitch|"""
    c = int(c)
    if c == 5: return dth[0] < 0
    if c == 6: return dth[0] > 0
    if c == 4: return abs(dth[1]) >= abs(dth[0])
    return True


# ------------------------------------------------------------------ unit cache
class Units:
    def __init__(self, check=True):
        self.man = json.load(open(CA / 'manifest.json')); self.meta = json.load(open(CA / 'meta.json')); self.sp = json.load(open(CA / 'spans.json'))
        self.I = np.load(CA / 'u_int.npy', mmap_mode='r'); self.F = np.load(CA / 'u_fine.npy', mmap_mode='r')
        self.A = np.load(CA / 'u_aux.npy', mmap_mode='r'); self.P = np.load(CA / 'u_path.npy', mmap_mode='r')
        self.fmu = np.asarray(self.meta['fmu'], np.float32); self.fsd = np.asarray(self.meta['fsd'], np.float32)
        self.sigma_ax = np.asarray(self.meta['sigma_ax'], float)
        self.split = np.asarray(self.I[:, IC['split']]); self.span = np.asarray(self.I[:, IC['span']])

    def rows(self, j):
        a = self.sp['ustart'][j]; return np.arange(a, a + self.sp['nunit'][j])

    def verify(self):
        bad = [k for k, v in self.man['files_md5'].items() if fmd5(CA / k) != v]
        return bad

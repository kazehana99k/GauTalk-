#!/usr/bin/env python3
"""r10 round 3 copy of the round-2 code (token sets and crop pools; == round-1 rt_data.py 515c0c61 statements).  Token libraries are READ from round 1 (main RT/lib) and round 2 (fold RT2/cv/<f>/lib); nothing is written.
Import AFTER r3_common.setup(mode, fold).
  library_check   P3.library (fit splits of the environment) LF == the exemplar library (main sg/p3d/fix/out/exlib.npz; fold sg/p4d/cv/out/<f>/assets/exlib_<f>.npz)
  load_lib        <data file>{0,1,2}.npz of a directory (main: round-1 RT/lib; fold: round-2 RT2/cv/<f>/lib)
  CropPool        token-aligned 384-frame crops (rt_ld.crop_plan), slow base, silence mask, unit per crop; realise_batch = the torch proxy on pool crops"""
from gtlib import paths as _gtpaths   # root directories and data-file names (gtlib.paths)
import json
from pathlib import Path
import numpy as np
import torch
from gtlib.r3 import r3_common as K
from gtlib.core import p3_common as P3
C = P3.C
from gtlib.core import p3b_core as B3                                                                      # noqa: E402
from gtlib.core import p4_common as P4C                                                                    # noqa: E402
from gtlib.rt import rt_ld as LDM                                                                        # noqa: E402

_BASE = {}; _SIL = {}; _CTX = {}
LIB_PREFIX = _gtpaths.fname('token_lib_prefix')   # token-library file-name prefix inside the library directory (set by the caller)


def sil_mask(vad, smin=K.SIL_MIN):
    x = np.r_[0, (~vad).astype(np.int8), 0]; d = np.diff(x); s = np.flatnonzero(d == 1); e = np.flatnonzero(d == -1); m = np.zeros(len(vad), bool)
    for a, b in zip(s, e):
        if b - a >= smin: m[a:b] = True
    return m


def span_base(j):
    if j not in _BASE: _BASE[j] = B3.slow_base(C.frames(j, es=False))
    return _BASE[j]


def span_sil(j):
    if j not in _SIL:
        D = C.data(); s = D.spans[j]; pa = np.asarray(D.F['pa'][s['fs']:s['fs'] + s['n']], np.float64); vad = pa[:, 0] > 0.5
        _SIL[j] = sil_mask(vad); _CTX[j] = (vad, pa[:, 1])
    return _SIL[j]


def exlib_path(fold):
    return (K.SG / 'p3d/fix/out/exlib.npz') if fold is None else (K.P4DCV / 'out' / fold / 'assets' / f'exlib_{fold}.npz')


def library_check(fold=None):
    """P3.library of the environment's fit splits + cache rows; LF asserted equal to the exemplar library used by T1 / the scorer"""
    from gtlib.core import p3d_fix as FX
    de = np.load(C.DUR_EDGES); c_slot, Kc = P3.load_classes(); lib, linfo = P3.library(c_slot, Kc, de=de)
    ex = FX.ExLib.load(exlib_path(fold)); assert np.array_equal(np.asarray(lib.LF), ex.LF), 'library LF != exemplar library'
    if fold is None: pass
    return lib, linfo, c_slot, Kc


class TokSet:
    def __init__(self, tok, streams):
        self.tok = tok; self.str = streams

    @property
    def ntok(self): return len(self.tok['t'])


def lib_dir(fold):
    return (K.RT / 'lib') if fold is None else (K.RT2 / 'cv' / fold / 'lib')


def load_lib(fold=None, seeds=(0, 1, 2), d=None):
    D = C.data(); TK = {}; ST = {k: [] for k in ('span', 'n', 'a', 'b', 'unit', 'seed', 'draw')}; off = 0; d = lib_dir(fold) if d is None else Path(d)
    for s in seeds:
        p = d / f'{LIB_PREFIX}{s}.npz'; js = json.load(open(p.with_suffix('.json'))); assert __import__('hashlib').md5(open(p, 'rb').read()).hexdigest() == js['out_md5'] and js['illegal'] == 0 and js['fallbacks'] == 0
        z = np.load(p); strm = z['tok_stream'] - z['tok_stream'].min(); ns = len(z['str_span'])
        order = np.lexsort((z['tok_t'], strm)); assert np.array_equal(order, np.arange(len(order))), 'library tokens must be stream / time ordered'
        b = np.searchsorted(strm, np.arange(ns + 1))
        for k in ('t', 'dur', 'cls', 'bk', 'bl', 'fine', 'pose', 'att', 'ix'): TK.setdefault(k, []).append(z['tok_' + k])
        for i in range(ns):
            j = int(z['str_span'][i]); ST['span'].append(j); ST['n'].append(int(z['str_n'][i])); ST['a'].append(off + int(b[i])); ST['b'].append(off + int(b[i + 1]))
            ST['unit'].append(D.spans[j]['unit']); ST['seed'].append(s); ST['draw'].append(int(z['str_draw'][i]))
        off += len(z['tok_t'])
    tok = {k: np.concatenate(v) for k, v in TK.items()}; tok['rows'] = tok.pop('ix').astype(np.int64)
    return TokSet(tok, {k: np.asarray(v) for k, v in ST.items()})


class CropPool:
    def __init__(self, ts, LC, mode, stride=384, nfr=384, units=None, max_per_stream=None):
        self.ts = ts; self.mode = mode; self.nfr = nfr; plans = []; meta = []
        for i in range(len(ts.str['span'])):
            if units is not None and ts.str['unit'][i] not in units: continue
            a, b = int(ts.str['a'][i]), int(ts.str['b'][i]); t = ts.tok['t'][a:b].astype(np.int64); n = int(ts.str['n'][i]); j = int(ts.str['span'][i])
            ends = t + ts.tok['dur'][a:b].astype(np.int64); cov = np.maximum.accumulate(ends)
            m = 0; c = 0
            while True:
                k0 = int(np.searchsorted(t, m * stride))
                if k0 >= len(t) or t[k0] + nfr > n: break
                if cov[-1] >= t[k0] + nfr:
                    pl = LDM.crop_plan(t[k0:], ts.tok['dur'][a + k0:b], ts.tok['rows'][a + k0:b], 0, LC, mode, nfr)
                    pl['k0'] = a + k0; plans.append(pl); meta.append((i, a + k0, int(t[k0]), j)); c += 1
                    if max_per_stream and c >= max_per_stream: break
                m = max(m + 1, int(np.ceil((t[k0] + 1) / stride)))
        self.plans = plans; self.meta = np.asarray(meta, np.int64); self.n = len(plans)
        self.unit = np.asarray([ts.str['unit'][x] for x in self.meta[:, 0]]) if self.n else np.zeros(0)
        Bs, Ss = [], []
        for (i, k0, s0, j) in self.meta:
            Bs.append(span_base(int(j))[s0:s0 + nfr]); Ss.append(span_sil(int(j))[s0:s0 + nfr])
        self.B = np.stack(Bs) if Bs else np.zeros((0, nfr, 3)); self.sil = np.stack(Ss) if Ss else np.zeros((0, nfr), bool)

    def torch(self, device):
        kf = np.concatenate([p['kf'] + p['k0'] for p in self.plans]); x = np.concatenate([p['x'] for p in self.plans]); c0 = np.concatenate([p['c0'] for p in self.plans])
        det = np.concatenate([p['det'] for p in self.plans]); optr = np.cumsum([0] + [len(p['hf']) for p in self.plans])
        hf = np.concatenate([p['hf'] for p in self.plans]); hs = np.concatenate([p['hs'] for p in self.plans]); hw = np.concatenate([p['hw'] for p in self.plans])
        T = lambda a, dt=torch.float64: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)
        self.G = dict(kf=T(kf, torch.long), x=T(x)[:, None], c0=T(c0), det=T(det), B=T(self.B.reshape(-1, 3)), sil=T(self.sil.reshape(-1), torch.bool),
                      optr=optr, hf=hf, hs=hs, hw=hw, dev=device)
        return self.G

    def batch_index(self, crops):
        G = self.G; nfr = self.nfr; crops = np.asarray(crops, np.int64)
        fidx = (crops[:, None] * nfr + np.arange(nfr)[None]).reshape(-1)
        hf, hs, hw = [], [], []
        for bi, c in enumerate(crops):
            a, b = G['optr'][c], G['optr'][c + 1]; hf.append(G['hf'][a:b] + bi * nfr); hs.append(G['hs'][a:b] + bi * nfr); hw.append(G['hw'][a:b])
        T = lambda a, dt=torch.float64: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=G['dev'])
        return T(fidx, torch.long), T(np.concatenate(hf), torch.long), T(np.concatenate(hs), torch.long), T(np.concatenate(hw))


def realise_batch(pool, crops, P0, Fi3, Gtok, s, idx=None):
    G = pool.G; fidx, hf, hs, hw = pool.batch_index(crops) if idx is None else idx
    kf = G['kf'][fidx]; B = G['B'][fidx]
    traj = P0[kf] + G['x'][fidx] * Fi3[kf] + G['c0'][fidx] + Gtok[kf] * G['det'][fidx]
    r = B + s[None] * (traj - B); out = r.clone(); out[hf] = (hw[:, :, None] * r[hs]).sum(1)
    return out.reshape(len(crops), pool.nfr, 3), G['sil'][fidx].reshape(len(crops), pool.nfr)

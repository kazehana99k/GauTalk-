#!/usr/bin/env python3
"""r10/train token sets and crop pools for the LD stage D / gates (fit splits only).  Import AFTER rt_common.
  TokSet       tokens of a set of streams (G4* fit library or REAL fit tokens): t, dur, bk, cls, att (z), fine (raw 26), pose (8), rows (library row), stream
  load_g4lib   RT/lib/<data file>{0,1,2}.npz (E3_cl rollouts on the 697 fit spans, own0 retrieval rows into the split 0-6 exlib)
  CropPool     token-aligned 384-frame crops (first token at or after every multiple of `stride` frames, crop inside the span) with numpy plans (rt_ld.crop_plan),
               slow base B and silence mask per frame, unit (video) per crop; .torch(device) stacks everything for batched gathers."""
from gtlib import paths as _gtpaths   # root directories and data-file names (gtlib.paths)
import json
import numpy as np
import torch
from gtlib.rt import rt_common as K
from gtlib.core import p3_common as P3
C = P3.C
from gtlib.core import p3b_core as B3                                                                      # noqa: E402
from gtlib.core import p4_common as P4C                                                                    # noqa: E402
from gtlib.rt import rt_ld as LDM                                                                        # noqa: E402
from gtlib.rt import rt_ref as RF                                                                        # noqa: E402

_BASE = {}; _SIL = {}; _CTX = {}
from pathlib import Path
LIB_STEM = str(K.RT / 'lib' / _gtpaths.fname('token_lib_prefix'))   # token-library path stem; the seed and .npz are appended (set by the caller)


def span_base(j):
    if j not in _BASE: _BASE[j] = B3.slow_base(C.frames(j, es=False))
    return _BASE[j]


def span_sil(j):
    if j not in _SIL:
        D = C.data(); s = D.spans[j]; pa = np.asarray(D.F['pa'][s['fs']:s['fs'] + s['n']], np.float64); vad = pa[:, 0] > 0.5
        _SIL[j] = RF.sil_mask(vad); _CTX[j] = (vad, pa[:, 1])
    return _SIL[j]


def span_ctx(j):
    span_sil(j); return _CTX[j]


def library_main():
    """split 0-6 own0 library (P3.library) + its cache rows; asserted equal to the exlib rows used by T1"""
    from gtlib.core import p3d_fix as FX
    de = np.load(C.DUR_EDGES); c_slot, Kc = P3.load_classes(); lib, linfo = P3.library(c_slot, Kc, de=de)
    ex = FX.ExLib.load(P4C.EXLIB); assert np.array_equal(np.asarray(lib.LF), ex.LF)
    return lib, linfo, c_slot, Kc


class TokSet:
    def __init__(self, tok, streams):
        self.tok = tok; self.str = streams                                               # tok: dict of arrays; streams: dict span, n, a, b, unit, seed, draw

    @property
    def ntok(self): return len(self.tok['t'])


def load_g4lib(seeds=(0, 1, 2)):
    D = C.data(); TK = {}; ST = {k: [] for k in ('span', 'n', 'a', 'b', 'unit', 'seed', 'draw')}; off = 0
    for s in seeds:
        p = Path(f'{LIB_STEM}{s}.npz'); js = json.load(open(p.with_suffix('.json'))); assert __import__('hashlib').md5(open(p, 'rb').read()).hexdigest() == js['out_md5'] and js['illegal'] == 0 and js['fallbacks'] == 0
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


def tok_h_extra(ts, i_stream):
    """H features of the tokens of one stream that come from the audio (VAD share, mean envelope z of the token frames); pause / state set by the caller"""
    a, b = int(ts.str['a'][i_stream]), int(ts.str['b'][i_stream]); j = int(ts.str['span'][i_stream]); n = int(ts.str['n'][i_stream]); vad, env = span_ctx(j)
    t = ts.tok['t'][a:b].astype(np.int64); d = ts.tok['dur'][a:b].astype(np.int64)
    return np.array([[vad[x:min(x + y, n)].mean(), env[x:min(x + y, n)].mean()] for x, y in zip(t, d)])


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
        """global stacked arrays: frame arrays [n*nfr], token index = global token id (k0 + local), Hermite ops in CSR by crop"""
        kf = np.concatenate([p['kf'] + p['k0'] for p in self.plans]); x = np.concatenate([p['x'] for p in self.plans]); c0 = np.concatenate([p['c0'] for p in self.plans])
        det = np.concatenate([p['det'] for p in self.plans]); optr = np.cumsum([0] + [len(p['hf']) for p in self.plans])
        hf = np.concatenate([p['hf'] for p in self.plans]); hs = np.concatenate([p['hs'] for p in self.plans]); hw = np.concatenate([p['hw'] for p in self.plans])
        T = lambda a, dt=torch.float64: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)
        self.G = dict(kf=T(kf, torch.long), x=T(x)[:, None], c0=T(c0), det=T(det), B=T(self.B.reshape(-1, 3)), sil=T(self.sil.reshape(-1), torch.bool),
                      optr=optr, hf=hf, hs=hs, hw=hw, dev=device)
        return self.G

    def batch_index(self, crops):
        """frame index into the stacked arrays + batch-local Hermite ops for crop ids `crops`"""
        G = self.G; nfr = self.nfr; crops = np.asarray(crops, np.int64)
        fidx = (crops[:, None] * nfr + np.arange(nfr)[None]).reshape(-1)
        hf, hs, hw = [], [], []
        for bi, c in enumerate(crops):
            a, b = G['optr'][c], G['optr'][c + 1]; hf.append(G['hf'][a:b] + bi * nfr); hs.append(G['hs'][a:b] + bi * nfr); hw.append(G['hw'][a:b])
        T = lambda a, dt=torch.float64: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=G['dev'])
        return T(fidx, torch.long), T(np.concatenate(hf), torch.long), T(np.concatenate(hs), torch.long), T(np.concatenate(hw))


def realise_batch(pool, crops, P0, Fi3, Gtok, s, idx=None):
    """torch proxy on pool crops: P0 / Fi3 / Gtok indexed by GLOBAL token id (tensors over all tokens of the TokSet, or callables)"""
    G = pool.G; fidx, hf, hs, hw = pool.batch_index(crops) if idx is None else idx
    kf = G['kf'][fidx]; B = G['B'][fidx]
    traj = P0[kf] + G['x'][fidx] * Fi3[kf] + G['c0'][fidx] + Gtok[kf] * G['det'][fidx]
    r = B + s[None] * (traj - B); out = r.clone(); out[hf] = (hw[:, :, None] * r[hs]).sum(1)
    return out.reshape(len(crops), pool.nfr, 3), G['sil'][fidx].reshape(len(crops), pool.nfr)

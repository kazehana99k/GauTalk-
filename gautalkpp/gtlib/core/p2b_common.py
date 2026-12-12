#!/usr/bin/env python3
"""SG PHASE2B part B (generator) shared code -- STEP P2B-BUILD.
Contents
  constants / paths / criterion md5 checks; Data (obr_common.Data, memory-mapped R93 cache, split 0-8 only)
  class slot loader (any per-segment int array + K; default dir7 = cache s_dir)
  frame streams per span incl. e_s (feats/<data file>) and ctx (sg/sgk2/resid/tables/<data file>)
  mismatched-audio streams (CLAR1 sec. 2): donor = next unit of the same split, concatenated span streams, position modulo donor length
  KYDK: copy of obr_common.KYD (w = 0 key K0) for K classes + decode-level XR rerank; realisation helpers (copies of R1 / R2 functions)
R93 / R1 / R2 / SG-K2 scripts are imported read-only and never edited."""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/sg/p4/build/p4lib/p2b_common.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import os, sys, json, time, hashlib
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('CUDA_VISIBLE_DEVICES') or '0'   # eval_panel (head_apex) setdefault('') would hide the GPU
os.environ.setdefault('OMP_NUM_THREADS', '8')
from pathlib import Path
import numpy as np
from gtlib import heldout as _HO                                                        # held-out (split 8, 9) rows of per-segment tables are filled, never read

J = Path ( _gtpaths.src('J') )
P2B = Path(os.environ.get('P3_OUT') or (J / 'sg/p3/base')); SCR = Path(_SRC).resolve().parent; FE = J / 'sg/p2b/gen/feats'; RUNS = J / 'sg/p2b/run/runs'; RUNS_SMOKE = P2B / 'runs_smoke'  # P3-BASE copy: outputs -> $P3_OUT (default sg/p3/base), GSEB checkpoints read-only from sg/p2b/run/runs, frozen BUILD feats from sg/p2b/gen/feats
GEN = P2B / 'gen'; SCO = P2B / 'score'; GATES = P2B / 'gates'; LOGS = P2B / 'logs'
pass
from gtlib.sg import sg_harness as SH                                                                    # noqa: E402  (SG harness)
pass
from gtlib.ob import evr2_common as E2                                                                   # noqa: E402  (R1 OC, pat)
from gtlib.ob import evr2_ruler as RU                                                                    # noqa: E402
OC = E2.OC; pat = E2.pat
pass
from gtlib.s3 import s3r4_model as M; from gtlib.s3 import s3v2_model as V                                                    # noqa: E402  (read-only)

CRIT = {'SG_CRITERION.md': '5e2ba24b66cddebd78b4a0924eafacf7', 'SG_CRITERION_ADDENDUM1.md': '463394773cbd5892699ba7db6e82f686',
        'SG_PHASE2_CRITERION.md': '3cd7f981b50a7aaedb9b1847fbe46dec', 'SG_PHASE2_CLAR1.md': '0b7b4f1a1dc2701aaf313768c7326e7d',
        'SG_PHASE2B_CRITERION.md': '7dbd5d484c510d172d81bbb81e963174', 'SG_PHASE2C_ADDENDUM.md': '02c9d5ab28e530e2e02b6a6cd7b7d2ed',
        'SG_PHASE2C_ERRATUM1.md': '207ad01a19bff17880af054aa8c26a3b', 'SG_PHASE3_CRITERION.md': 'c3e729593a856112b9d52d1c04393137',
        'SG_PHASE3_SEM_ADDENDUM.md': '5544f46298113c4eae820a8ddb3fdd1b'}
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
amd5 = lambda a : hashlib . md5 ( np . ascontiguousarray ( a ) . tobytes ( ) ) . hexdigest ( )
for _f, _m in CRIT.items():
    pass
FIT = (0, 1, 2, 3, 4, 5, 6); SEL = 7; FINAL = 8
LIB_SPLITS = FIT                                                                           # retrieval library = split 0-6
NSEG_ALL = 61353; NF_ALL = 1253655
TAB = J / 'sg/sgk2/resid/tables'; VQR = J / 'sg/sgk2/vq/runs'; ENC_TAGS = ('VQ_c1_K8_s0', 'VQ_c1_K8_s1', 'VQ_c1_K8_s2')
ES_FILE = FE / _gtpaths.fname('speech_frames'); EM_FILE = FE / _gtpaths.fname('motion_emb'); CTX_FILE = TAB / _gtpaths.fname('ctx_table')
R1 = J / 'ob_base_r1'; R2 = J / 'ob_base_r2'
H_REF = R1 / 'build' / _gtpaths.fname('ref_hyst'); DUR_EDGES = R1 / 'build/dur_edges.npy'
NU_PAD = 20; TAU = 1.0; ND = 4; SEEDS = (0, 1, 2, 3, 4); SEED0 = 91000
PA_COLS = slice(11, 23); EV_COLS = slice(23, 29); X_COLS = slice(8, 11); DEV_COLS = slice(0, 8)  # s3r4_model.Bank.state layout


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)




def dump(obj, p):
    json.dump(obj, open(p, 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else (float(o) if np.isscalar(o) else str(o)))


_D = {}


def data():
    if 'D' not in _D:
        D = OC.Data(); assert not (D.split == 9).any() and int(sum(s['nseg'] for s in D.spans)) == NSEG_ALL; _D['D'] = D
    return _D['D']


# ------------------------------------------------------------------ class slot
def load_slot(name, path=None, K=None):
    """per-segment class array (cache order, 61,353) and K.  'dir7' = cache s_dir (K 7); otherwise an int npy + explicit K."""
    D = data()
    if name == 'dir7':
        c = np.asarray(D.S['dir']).astype(np.int64); K = 7
    else:
        assert path is not None and K is not None, 'non-dir7 slots need --classes and --K'
        c = _HO.load_per_segment(path).astype(np.int64)
    assert c.shape == (NSEG_ALL,) and c.min() >= 0 and c.max() < K, (c.shape, c.min(), c.max(), K)
    return c, int(K)


def smoke_slot_k4():
    """smoke-only K = 4 slot (mechanism test of the bottleneck head): dir7 merged {0}, {1,2}, {3,4}, {5,6}"""
    d = np.asarray(data().S['dir']).astype(np.int64); return np.array([0, 1, 1, 2, 2, 3, 3])[d]


def span_slot(c, j):
    s = data().spans[j]; return c[s['ss']:s['ss'] + s['nseg']]


# ------------------------------------------------------------------ frame streams
_MM = {}


def es_table():
    if 'es' not in _MM: _MM['es'] = np.load(ES_FILE, mmap_mode='r'); assert _MM['es'].shape == (NF_ALL, 192)
    return _MM['es']


def ctx_table():
    if 'ctx' not in _MM: _MM['ctx'] = np.load(CTX_FILE, mmap_mode='r'); assert _MM['ctx'].shape == (NF_ALL, 158)
    return _MM['ctx']


def frames(j, es=True, ctx=False):
    """obr_common.Data.frames (pose, L1, x, pa, hub, ev, off, unit, a) + e_s [n,192] float16 (+ ctx [n,158] float16)"""
    D = data(); d = D.frames(j); s = D.spans[j]; a, b = s['fs'], s['fs'] + s['n']
    if es: d['es'] = np.asarray(es_table()[a:b])
    if ctx: d['ctx'] = np.asarray(ctx_table()[a:b])
    return d


AUDIO_KEYS = ('hub', 'pa', 'ev', 'L1', 'x', 'es', 'ctx')                                 # CLAR1 sec. 2: audio-derived streams (plan section 2)


def donor_map(ids):
    """split-level donor rule: units of the spans `ids` sorted by number, donor(v_i) = v_{(i+1) mod n}"""
    D = data(); units = sorted({D.spans[j]['unit'] for j in ids}, key=lambda u: int(u.split('_')[1]))
    assert len(units) >= 2; return {u: units[(i + 1) % len(units)] for i, u in enumerate(units)}


def mismatch(ids, frs, split_ids=None):
    """mismatched-audio copies of the frame dicts frs (aligned with ids).  For every unit, its spans in the split (split_ids; default ids) are
    concatenated in order of the span start a; target frame p takes donor frame p mod L_donor of the donor's concatenated stream, for every
    key in AUDIO_KEYS present in the dicts.  pose, off and everything else are kept.  Returns (new frame dicts, info, index maps)."""
    D = data(); split_ids = list(ids) if split_ids is None else list(split_ids)
    dm = donor_map(split_ids); bu = {}
    for j in split_ids: bu.setdefault(D.spans[j]['unit'], []).append(j)
    for u in bu: bu[u] = sorted(bu[u], key=lambda j: D.spans[j]['a'])
    off_in_unit = {}; Lu = {}
    for u, js in bu.items():
        o = 0
        for j in js: off_in_unit[j] = o; o += D.spans[j]['n']
        Lu[u] = o
    keys = [k for k in AUDIO_KEYS if k in frs[0]]
    cache = {}

    def donor_stream(v, k):
        if (v, k) not in cache:
            parts = []
            for j in bu[v]:
                s = D.spans[j]; a, b = s['fs'], s['fs'] + s['n']
                if k == 'es': parts.append(np.asarray(es_table()[a:b]))
                elif k == 'ctx': parts.append(np.asarray(ctx_table()[a:b]))
                else: parts.append(np.asarray(D.F[k][a:b]))
            cache[(v, k)] = np.concatenate(parts)
        return cache[(v, k)]
    gcat = {u: np.concatenate([np.arange(D.spans[j]['fs'], D.spans[j]['fs'] + D.spans[j]['n']) for j in js]) for u, js in bu.items()}
    out = []; maps = []; info = dict(donor=dm, unit_len=Lu)
    for j, f in zip(ids, frs):
        u = D.spans[j]['unit']; v = dm[u]; n = D.spans[j]['n']
        pos = (off_in_unit[j] + np.arange(n)) % Lu[v]; g = dict(f)
        for k in keys: g[k] = donor_stream(v, k)[pos]
        out.append(g); maps.append(dict(donor=v, pos=pos, gidx=gcat[v][pos]))                # gidx = donor frames, global cache order
    info['looped_spans'] = int(sum(1 for j in ids if off_in_unit[j] + D.spans[j]['n'] > Lu[dm[D.spans[j]['unit']]]))
    return out, info, maps


# ------------------------------------------------------------------ retrieval library: K-class copy of obr_common.KYD (w = 0) + XR
class KYDK:
    """obr_common.KYD with w = 0 (key K0) generalised to K classes; cell = (class, bk); empty cells fall back to the nearest bk of the same class,
    else 'any' (gen_inj.Lib rule).  EM [n_lib, 192] (3 x unit-norm 64-d motion embeddings) enables the XR rerank."""
    def __init__(self, LF, LD, LB, fsd, K, EM=None, flag=None):
        from scipy.spatial import cKDTree
        self.LF = np.asarray(LF); self.LD = np.asarray(LD); self.LB = np.asarray(LB); self.sd = np.asarray(fsd); self.K = int(K)
        self.EM = None if EM is None else np.asarray(EM, np.float32)
        self.flag = np.ones(len(self.LF), bool) if flag is None else np.asarray(flag, bool)
        self.cell = {}; self.members = {}
        for d in range(self.K):
            for b in range(5):
                m = np.flatnonzero((self.LD == d) & (self.LB == b) & self.flag)
                if len(m): self.cell[(d, b)] = (cKDTree(self.K0(self.LF[m])), m); self.members[(d, b)] = m
        self.fallback = {}
        for d in range(self.K):
            for b in range(5):
                if (d, b) not in self.cell:
                    cand = [(abs(bb - b), bb) for bb in range(5) if (d, bb) in self.cell]
                    self.fallback[(d, b)] = (d, min(cand)[1]) if cand else 'any'
        ma = np.flatnonzero(self.flag); self.cell['any'] = (cKDTree(self.K0(self.LF[ma])), ma); self.members['any'] = ma
        self.n_query = 0; self.n_fallback = 0

    def K0(self, F):
        sd = self.sd
        return np.c_[F[:, :3] / sd[:3], 0.5 * F[:, 3:6] / sd[3:6], F[:, 25:26] / sd[25], F[:, 24:25] / sd[24]]

    def cell_of(self, d, b):
        if (d, b) in self.cell: return (d, b), False
        return self.fallback[(d, b)], True

    def query(self, F, d, b):
        c, fb = self.cell_of(d, b); t, m = self.cell[c]
        self.n_query += len(F); self.n_fallback += len(F) * int(fb)
        return m[t.query(self.K0(F))[1]]

    def query_xr(self, F, d, b, ESq, w):
        """argmin over all members of the cell of  ||K0(q) - K0(c)|| + w (1 - mean_g cos(e_s^g(q), e_m^g(c)))"""
        c, fb = self.cell_of(d, b); m = self.members[c]
        self.n_query += len(F); self.n_fallback += len(F) * int(fb)
        kq = self.K0(np.asarray(F, np.float64)); km = self.K0(np.asarray(self.LF[m], np.float64)); EMm = self.EM[m].astype(np.float64)
        out = np.empty(len(F), np.int64)
        for a in range(0, len(F), 512):
            q = kq[a:a + 512]; d2 = (q * q).sum(1)[:, None] + (km * km).sum(1)[None] - 2 * q @ km.T
            dk = np.sqrt(np.maximum(d2, 0)); cs = (np.asarray(ESq[a:a + 512], np.float64) @ EMm.T) / 3.0
            out[a:a + 512] = m[np.argmin(dk + w * (1.0 - cs), 1)]
        return out

    def index(self, Fi, dr, bk, mask=None, w=0.0, ESq=None):
        """library row index per token [B,S] (-1 where not queried); w = 0 -> KD-tree (== KYD.paths order); w > 0 -> XR"""
        ix = np.full(dr.shape, -1, np.int64); sel = np.ones(dr.shape, bool) if mask is None else mask
        for d in range(self.K):
            for b in range(5):
                m = sel & (dr == d) & (bk == b)
                if not m.any(): continue
                if w == 0: ix[m] = self.query(Fi[m][:, :26], d, b)
                else: ix[m] = self.query_xr(Fi[m][:, :26], d, b, ESq[m], w)
        return ix

    def paths(self, Fi, dr, bk, mask=None, base=None, w=0.0, ESq=None):
        co = np.zeros(Fi.shape[:2] + (16,), Fi.dtype) if base is None else base.copy()
        ix = self.index(Fi, dr, bk, mask, w, ESq); m = ix >= 0; co[m] = self.LF[ix[m], 6:22]
        return co, ix

    def empty_cells(self):
        return sorted(self.fallback)


def library(c_slot, K, splits=LIB_SPLITS, EM=None, cat_flag=None, de=None):
    """retrieval library from all spans with split in `splits` (file order): fine, slot class, bk (+ NEG flag via obr_common.library rule)"""
    D = data(); ids = [s['j'] for s in D.spans if s['split'] in splits]
    LF, LD, LB, FL = OC.library(D, ids, cat_flag=cat_flag, de=de)
    LC = np.concatenate([span_slot(c_slot, j) for j in ids]); assert len(LC) == len(LF)
    rows = np.concatenate([np.arange(D.spans[j]['ss'], D.spans[j]['ss'] + D.spans[j]['nseg']) for j in ids])
    lib = KYDK(LF, LC, LB, D.meta['fsd'], K, EM=None if EM is None else EM[rows])
    neg = KYDK(LF, LC, LB, D.meta['fsd'], K, flag=FL) if cat_flag else None
    return lib, dict(ids=ids, rows=rows, flag=FL, LD=LD, neg=neg)


def em_lib():
    E = _HO.load_per_segment(_HO.register(EM_FILE)).astype(np.float32); assert E.shape == (NSEG_ALL, 192); return E


# ------------------------------------------------------------------ realisation (copies of R1 / R2 code paths)
def v5_brow_blink(tt, du, P0, Fi, bl, brel, n):
    """copy of evr2_gen.v5_brow_blink"""
    brow = np.full((n, 2), np.nan); bls = []; t00_ = tt[0]
    for k in range(len(tt)):
        s = int(tt[k] - t00_); d = int(du[k])
        if s >= n: break
        tau = np.linspace(0, 1, d + 1)[:-1]; e = min(s + d, n)
        brow[s:e] = np.asarray(P0[k, 6:8], float) + tau[:e - s, None] * (np.maximum(np.asarray(Fi[k, None, 22:24], float), 0) - np.asarray(P0[k, None, 6:8], float))
        if bl[k] == 1: bls.append(s + int(brel[k] * du[k]))
    bad = np.isnan(brow).any(1)
    if bad.any() and (~bad).any(): last = np.flatnonzero(~bad)[-1]; brow[last + 1:] = brow[last]
    return brow, np.array([b for b in bls if b < n], np.int64)


def tr_from(tt, du, P0, Fi, n):
    """head translation per V5 frames_from (s3r4_model.frames_from cols 3:6): P0 + tau * dtr, last value held"""
    tr = np.full((n, 3), np.nan); t00_ = tt[0]
    for k in range(len(tt)):
        s = int(tt[k] - t00_); d = int(du[k])
        if s >= n: break
        tau = np.linspace(0, 1, d + 1)[:-1]; e = min(s + d, n)
        tr[s:e] = np.asarray(P0[k, 3:6], float) + tau[:e - s, None] * np.asarray(Fi[k, None, 3:6], float)
    bad = np.isnan(tr).any(1)
    if bad.any() and (~bad).any(): last = np.flatnonzero(~bad)[-1]; tr[last + 1:] = tr[last]
    return tr


def seams(rot, starts):
    """R1 obr_score_gen.seams"""
    v = np.diff(rot, axis=0); jmp = np.linalg.norm(np.diff(v, axis=0), axis=1)
    return [float(jmp[s_ - 1]) for s_ in starts if 2 <= s_ < len(jmp)]


_EP = {}


def head_apex(r):
    if 'EP' not in _EP:
        pass; pass
        try: import eval_panel as EP                                                       # noqa: E402
        except ImportError as _e: raise ImportError("head_apex needs the module 'eval_panel', which is not part of this repository (train.sh and the entry programs do not use head_apex)") from _e
        _EP['EP'] = EP
    return np.asarray(_EP['EP'].head_apex(r), int)


def analyse_draw(rots, starts, durs, ROWS, h):
    """per-draw quantities (subset of evr2_gen.analyse_draw used by the SG phase-2 metrics): word-window X (float64), monitors, seams at valid
    starts, apex frames per span, per-segment peak speed (pk), axis energy"""
    X, mon = OC.stats_of(rots, ROWS, h)
    sm = []; apx = []; Eax = np.zeros(3); pk = []
    for i, r in enumerate(rots):
        n = len(r); st_ = np.asarray(starts[i], np.int64); du_ = np.asarray(durs[i], np.int64)
        sm += seams(r, st_); apx.append(head_apex(r))
        S = pat.Stream(r, h); Eax += S.v2.sum(0); spd = S.sp * 25
        for s, d in zip(st_, du_): pk.append(float(spd[s:min(s + d, n - 1) + 1].max()))
    return dict(X=X, mon=mon, seams=np.asarray(sm, np.float64), apex=apx, Eax=Eax, pk=np.asarray(pk, np.float32))


def split_info(split):
    D = data(); ids = D.ids([split]); T = np.array([D.spans[j]['n'] for j in ids])
    vid = np.array([int(D.spans[j]['unit'].split('_')[1]) for j in ids])
    return ids, T, vid

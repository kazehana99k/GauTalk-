#!/usr/bin/env python3
"""OB_BASE_R1 shared code.  Reads ONLY the memory-mapped cache built by the cache step
(split 0-8 spans), the snapped ASR words (.scratch_r91/m13/asr_snapped, read-only) and V5 / new
checkpoints.  Copies (not edits) of: ca_k1c.seg_yd, s3r4t_eval.retrieve_path key, gen_inj.sample_inj / rot_from, ob_run3 RB3 tables,
ob_run.stats_of.  Lexicon = os_common.tag_words (verbatim copy, md5 9e56b4d1; the criterion's 'lexicon v3').
Word events / strata / event_delta = l4c (verbatim copy, md5 5dbab196); window stats = pat (verbatim copy, md5 63a37aea)."""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/ob_base_r1/scripts/obr_common.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import sys, json, pickle, hashlib, math
from pathlib import Path
import numpy as np
from gtlib import heldout as _HO                                                        # held-out spans of per-span tables are filled, never read
J = Path(_gtpaths.src('J')); OB = J / 'ob_base_r1'; CA = OB / 'cache'; BUILD = OB / 'build'
HERE = Path(_SRC).resolve().parent; pass
M13 = Path(_gtpaths.src('HDD/.scratch_r91/m13'))
CRIT = 'dda1c0d4de0ec151ec4fe55be2bfcf19'
FPS = 25
LABELS6 = ('NEG', 'SELF', 'WE', 'NUM', 'THANK', 'ADDR')                 # l4c.LABELS (word label set of the event metrics)
PRI = ['NEG', 'NUM', 'THANK', 'SELF', 'ADDR', 'WE']                      # ob_run3.PRI (one label per word)
FLAGS = ('NEG', 'NUM', 'SELF', 'WE')                                     # criterion: 4 text flags
md5 = lambda a: hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()



# ------------------------------------------------------------------ cache
class Data:
    def __init__(self):
        self.man = json.load(open(CA / 'manifest.json')); sp = json.load(open(CA / 'spans.json'))
        self.meta = pickle.load(open(CA / 'meta.pkl', 'rb'))
        self.F = {k: np.load(CA / f'f_{k}.npy', mmap_mode='r') for k in self.man['frame_keys']}
        self.S = {k: np.load(CA / f's_{k}.npy', mmap_mode='r') for k in self.man['seg_keys']}
        self.off = _HO.load_per_span(CA / 'sp_off.npy')
        self.spans = [dict(j=j, unit=u, a=a, n=n, nseg=ns, split=s, fs=fs, ss=ss) for j, (u, a, n, ns, s, fs, ss) in
                      enumerate(zip(sp['unit'], sp['a'], sp['n'], sp['nseg'], sp['split'], sp['fstart'], sp['sstart']))]
        self.split = np.array([s['split'] for s in self.spans])

    def frames(self, j, keys=('pose', 'L1', 'x', 'pa', 'hub', 'ev')):
        s = self.spans[j]; a, b = s['fs'], s['fs'] + s['n']
        d = {k: np.asarray(self.F[k][a:b]) for k in keys}; d['off'] = self.off[j]; d['unit'] = s['unit']; d['a'] = s['a']; return d

    def segs(self, j, keys=('s', 'dur', 'dir', 'bk', 'blink', 'brel', 'fine')):
        s = self.spans[j]; a, b = s['ss'], s['ss'] + s['nseg']
        return {k: np.asarray(self.S[k][a:b]) for k in keys}

    def ids(self, splits, min_seg=0):
        return [s['j'] for s in self.spans if s['split'] in splits and s['nseg'] >= min_seg]

    def verify(self):
        """cache arrays == source md5 recorded while the pickle was open"""
        bad = []
        for k in self.man['frame_keys']:
            if md5(np.asarray(self.F[k])) != self.man['src_md5']['f_' + k]: bad.append('f_' + k)
        for k in self.man['seg_keys']:
            if md5(np.asarray(self.S[k])) != self.man['src_md5']['s_' + k]: bad.append('s_' + k)
        return bad


# ------------------------------------------------------------------ segment yaw share (copy of seg_yd)
class SegYD:
    def __init__(self, meta):
        self.pm, self.pv, self.NP = np.asarray(meta['pm'], float), np.asarray(meta['pv'], float), int(meta['npath']); self.tk = np.linspace(0, 1, self.NP)

    def __call__(self, F):
        pm, pv, NP, tk = self.pm, self.pv, self.NP, self.tk; F = np.asarray(F, float)
        q = tk[None, :, None] * F[:, None, :3] + (pm[None] + F[:, 6:22] @ pv).reshape(len(F), NP, 3)
        v = np.diff(q, axis=1); E = (v ** 2).sum(1); return E[:, 1] / (E[:, 0] + E[:, 1] + 1e-12)


# ------------------------------------------------------------------ K-YD retrieval (key of s3r4t_eval.retrieve_path + w * z(segYD))
class KYD:
    """library = given segments (raw 26-D fine, dir, bk, optional flag for a restricted sub-library).  key(F, y) = K0(F) if w == 0 else
    [K0(F), w * (y - ymu) / ysd] with ymu / ysd the library's segYD mean / sd.  Empty (dir, bk) cells fall back to the nearest bk of the same
    dir (gen_inj.Lib rule); s3r4t_eval has no fallback (raises), so the gate also asserts no cell is empty on the val rollouts."""
    def __init__(self, LF, LD, LB, fsd, w=0.0, segyd=None, flag=None):
        from scipy.spatial import cKDTree
        self.LF = np.asarray(LF); self.LD = np.asarray(LD); self.LB = np.asarray(LB); self.sd = np.asarray(fsd); self.w = float(w)
        self.LY = segyd(self.LF) if segyd is not None else None
        self.ymu = float(self.LY.mean()) if self.LY is not None else None; self.ysd = float(self.LY.std()) if self.LY is not None else None
        self.flag = np.ones(len(self.LF), bool) if flag is None else np.asarray(flag, bool)
        self.cell = {}
        for d in range(7):
            for b in range(5):
                m = np.flatnonzero((self.LD == d) & (self.LB == b) & self.flag)
                if len(m): self.cell[(d, b)] = (cKDTree(self.key(self.LF[m], None if self.LY is None else self.LY[m])), m)
        self.fallback = {}
        for d in range(7):
            for b in range(5):
                if (d, b) not in self.cell:
                    cand = [(abs(bb - b), bb) for bb in range(5) if (d, bb) in self.cell]
                    self.fallback[(d, b)] = (d, min(cand)[1]) if cand else 'any'
        ma = np.flatnonzero(self.flag)                                     # gen_inj.Lib any_s: all flagged segments, any cell
        self.cell['any'] = (cKDTree(self.key(self.LF[ma], None if self.LY is None else self.LY[ma])), ma)

    def K0(self, F):
        sd = self.sd
        return np.c_[F[:, :3] / sd[:3], 0.5 * F[:, 3:6] / sd[3:6], F[:, 25:26] / sd[25], F[:, 24:25] / sd[24]]

    def key(self, F, y):
        if self.w == 0: return self.K0(F)
        return np.c_[self.K0(F), self.w * (np.asarray(y, float)[:, None] - self.ymu) / self.ysd]

    def query(self, F, d, b, y=None):
        c = (d, b) if (d, b) in self.cell else self.fallback[(d, b)]; t, m = self.cell[c]
        return m[t.query(self.key(F, y))[1]]

    def paths(self, Fi, dr, bk, y=None, mask=None, base=None):
        """Fi [B,S,26+] raw (numpy, original dtype), dr/bk [B,S]; y [B,S] predicted segYD (w > 0); mask [B,S] -> only those; base: path array to fill"""
        co = np.zeros(Fi.shape[:2] + (16,), Fi.dtype) if base is None else base.copy()
        sel = np.ones(dr.shape, bool) if mask is None else mask
        for d in range(7):
            for b in range(5):
                m = sel & (dr == d) & (bk == b)
                if not m.any(): continue
                ix = self.query(Fi[m][:, :26], d, b, None if y is None else y[m]); co[m] = self.LF[ix, 6:22]
        return co

    def empty_cells(self):
        return sorted(self.fallback)


# ------------------------------------------------------------------ words, labels, flags (lexicon = os_common.tag_words)
_W = {}


def unit_words(u):
    """snapped ASR words of unit u: list of dict(on_s, off_s, word, prob, tok, cats17 bool)"""
    from gtlib.ob import os_common as O
    if u in _W: return _W[u]
    W = json.load(open(M13 / 'asr_snapped' / f'{u}.json'))['words']
    raw = [w['word'] for w in W]; toks, C, sid, pos, isq = O.tag_words(raw)
    out = [dict(on_s=float(w['start']), off_s=float(w['end']), word=w['word'], prob=float(w.get('prob', 1.0)), tok=t, cats=C[i]) for i, (w, t) in enumerate(zip(W, toks))]
    _W[u] = out; return out


def cat_index():
    from gtlib.ob import os_common as O
    return {c: i for i, c in enumerate(O.CATS)}


def span_words(sp):
    """p0_extract word format, span-local frames: (j, on, off, word, prob, label) with label = first of PRI present (lexicon), else None"""
    ci = cat_index(); a, n = sp['a'], sp['n']; out = []
    for j, w in enumerate(unit_words(sp['unit'])):
        s, e = int(round(w['on_s'] * FPS)), int(round(w['off_s'] * FPS))
        if not w['tok'] or s - a < 0 or e - a >= n: continue
        lab = next((c for c in PRI if w['cats'][ci[c]]), None)
        out.append((j, s - a, e - a, w['word'], w['prob'], lab))
    return out


def unit_flag_track(u, L, minp=0.5):
    """[L, 4] uint8 frame flags NEG/NUM/SELF/WE on the unit timeline: 1 on [round(on*25), max(round(off*25), on+1)) of every word (prob >= minp)"""
    ci = cat_index(); T = np.zeros((L, len(FLAGS)), np.uint8)
    for w in unit_words(u):
        if w['prob'] < minp or not w['tok']: continue
        s = int(round(w['on_s'] * FPS)); e = max(int(round(w['off_s'] * FPS)), s + 1)
        for k, c in enumerate(FLAGS):
            if w['cats'][ci[c]]: T[max(s, 0):min(e, L), k] = 1
    return T


def unit_lengths(D):
    L = {}
    for s in D.spans: L[s['unit']] = max(L.get(s['unit'], 0), s['a'] + s['n'])
    for u in list(L):
        we = max([int(round(w['off_s'] * FPS)) + 1 for w in unit_words(u)] or [0]); L[u] = max(L[u], we)
    return L


PLACEBO_SEED = 20261006


def placebo_shifts(units, L):
    """criterion P-YD: per video one circular shift ~ U[30 s, len - 30 s] (frames), fixed seed, sorted unit order"""
    rng = np.random.default_rng(PLACEBO_SEED); out = {}
    for u in sorted(units):
        lo, hi = 30 * FPS, L[u] - 30 * FPS; assert hi > lo, (u, L[u]); out[u] = int(rng.integers(lo, hi + 1))
    return out


def span_flags(D, placebo=False):
    """list over cached spans of [n, 4] float32 flags (real, or per-unit circularly shifted for the placebo arm)"""
    L = unit_lengths(D); sh = placebo_shifts(sorted(L), L) if placebo else None; tracks = {}; out = []
    for s in D.spans:
        u = s['unit']
        if u not in tracks:
            T = unit_flag_track(u, L[u]); tracks[u] = np.roll(T, sh[u], axis=0) if placebo else T
        out.append(tracks[u][s['a']:s['a'] + s['n']].astype(np.float32))
    return out, sh


# ------------------------------------------------------------------ word rows (l4c.word_table on lexicon labels)
def h_ref(D):
    from gtlib.ob import l4c as C
    return C.h_from([np.asarray(D.F['pose'][s['fs']:s['fs'] + s['n'], :3], np.float32) for s in D.spans if s['split'] <= 7])


def dur_edges(D):
    d = [b - a for s in D.spans if s['split'] <= 7 for j, a, b, w, p, l in span_words(s) if p >= 0.5]
    return np.percentile(d, [100 / 3, 200 / 3])


def rows_for(D, ids, de):
    from gtlib.ob import l4c as C
    return [C.word_table(span_words(D.spans[j]), D.spans[j]['n'], de, vid=int(D.spans[j]['unit'][3:])) for j in ids]


# ------------------------------------------------------------------ trajectories and window statistics (copies of gen_inj.rot_from, ob_run.stats_of)
def rot_from(T, Dd, P0, Fi, co, meta, n):
    """frames_from rotation for one stream: T, Dd [S] seg starts/durs, P0 [S,>=3] pose at seg start, Fi [S,>=3] raw fine, co [S,16] path -> [n,3]"""
    pm, pv, NP = np.asarray(meta['pm'], float), np.asarray(meta['pv'], float), int(meta['npath']); tk = np.linspace(0, 1, NP)
    traj = np.full((n, 3), np.nan); t00 = T[0]; P0 = np.asarray(P0, float); Fi = np.asarray(Fi, float)
    for k in range(len(T)):
        s = int(T[k] - t00); d = int(Dd[k])
        if s >= n: break
        res = (pm + co[k] @ pv).reshape(NP, 3); q = tk[:, None] * Fi[k, None, :3] + res; tau = np.linspace(0, 1, d + 1)[:-1]; e = min(s + d, n)
        traj[s:e] = P0[k, :3] + np.stack([np.interp(tau, tk, q[:, j]) for j in range(3)], 1)[:e - s]
    bad = np.isnan(traj).any(1)
    if bad.any() and (~bad).any(): last = np.flatnonzero(~bad)[-1]; traj[last + 1:] = traj[last]
    return traj


def stats_of(rot_list, rows_list, h):
    """== ob_run.stats_of: window stats (shake, nod, yd, path) for all rows + monitor pieces"""
    from gtlib.ob import pat
    from scipy.signal import find_peaks
    NROW = sum(len(r) for r in rows_list); X = np.zeros((NROW, 4)); i = 0; var = np.zeros(3); nfr = 0; sp_all = []; pk = 0
    for r_, rows in zip(rot_list, rows_list):
        st = pat.Stream(r_, h)
        for r in rows:
            w = st.window(r['w0'], r['w1']); X[i] = (w['shake'], w['nod'], w['yd'], w['path']); i += 1
        var += len(r_) * np.asarray(r_, float).var(0); nfr += len(r_); sp = st.sp * 25; sp_all.append(sp)
        pk += len(find_peaks(sp, prominence=10.0)[0])
    sp = np.concatenate(sp_all)
    return X, dict(rot_std=np.sqrt(var / nfr).tolist(), kin_p50=float(np.percentile(sp, 50)), kin_p90=float(np.percentile(sp, 90)), speed_peaks_per_min=pk / nfr * 1500)


# ------------------------------------------------------------------ RB3 (copy of ob_run3.tables / cat_libs, NEG only, lexicon labels)
def rb3_tables(D, ids, de, cat='NEG'):
    from gtlib.ob import l4c as C
    cn = np.ones((8, 7)); cc = np.ones((8, 7)); kn = np.ones((7, 5)); kc = np.ones((7, 5))
    for j in ids:
        s = D.spans[j]; rows = C.word_table(span_words(s), s['n'], de); g = D.segs(j); n = s['n']
        ev = np.zeros(n + 1, bool); lab = np.zeros(n + 1, bool); ctl = np.zeros(n + 1, bool)
        for r in rows:
            if r['label'] == cat: ev[r['w0']:r['w1']] = True
            if r['label'] is not None: lab[r['w0']:r['w1']] = True
            else: ctl[r['w0']:r['w1']] = True
        ctl &= ~lab; pd = np.r_[7, g['dir'][:-1]]
        for k in range(len(g['s'])):
            t = int(g['s'][k])
            if t >= n: continue
            if ev[t]: cn[pd[k], g['dir'][k]] += 1; kn[g['dir'][k], g['bk'][k]] += 1
            elif ctl[t]: cc[pd[k], g['dir'][k]] += 1; kc[g['dir'][k], g['bk'][k]] += 1
    return (np.log(cn / cn.sum(1, keepdims=True)) - np.log(cc / cc.sum(1, keepdims=True)),
            np.log(kn / kn.sum(1, keepdims=True)) - np.log(kc / kc.sum(1, keepdims=True)), int(cn.sum() - 56))


def library(D, ids, cat_flag=None, de=None):
    """retrieval library from spans ids (file order): LF, LD, LB and, if cat_flag, the per-segment flag 'overlaps a cat word window [w0, w1)'"""
    from gtlib.ob import l4c as C
    LF, LD, LB, FL = [], [], [], []
    for j in ids:
        g = D.segs(j); LF.append(g['fine']); LD.append(g['dir']); LB.append(g['bk'])
        if cat_flag:
            s = D.spans[j]; win = [(r['w0'], r['w1']) for r in C.word_table(span_words(s), s['n'], de, vid=int(s['unit'][3:])) if r['label'] == cat_flag]
            for k in range(len(g['s'])):
                a, b = int(g['s'][k]), int(min(g['s'][k] + g['dur'][k], s['n'])); FL.append(any(a < w1 and w0 < b for w0, w1 in win))
    return np.concatenate(LF), np.concatenate(LD), np.concatenate(LB), (np.asarray(FL, bool) if cat_flag else None)


# ------------------------------------------------------------------ bootstrap helpers (video-clustered, B = 2000)
def boot_weights(vids, B=2000, seed=0):
    u = np.unique(vids); rng = np.random.default_rng(seed); W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B).astype(float)
    return u, W


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [None, None]
